import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

# Load RV observations
df = pd.read_csv("../RV_data.csv")
t = df["time (day)"].values
rv = df["RV (m/s)"].values
err = df["sigma_RV (m/s)"].values

# Constants (SI)
G = 6.67430e-11
M_sun = 1.98847e30
M_jup = 1.89813e27
M_earth = 5.9722e24
day_to_sec = 86400.0
M_star = 1.1 * M_sun  # Edge-on: sin(i) = 1


def calc_Mp(K, P):
    P_sec = P * day_to_sec
    factor = (2.0 * np.pi * G / P_sec) ** (1.0 / 3.0)
    M_p_kg = abs(K) * (M_star ** (2.0 / 3.0)) / factor
    return M_p_kg / M_jup, M_p_kg / M_earth


def rv_2planet(t_arr, K1, P1, phi1, K2, P2, phi2):
    return K1 * np.cos(2.0 * np.pi * t_arr / P1 + phi1) + K2 * np.cos(
        2.0 * np.pi * t_arr / P2 + phi2
    )


# 1. Single-planet circular fit & residual periodogram seeds
P_grid = np.linspace(15, 550, 536)
best1 = (np.inf, None)
W = 1.0 / err

for P in P_grid:
    w = 2.0 * np.pi / P
    X = np.column_stack([np.cos(w * t), np.sin(w * t)])
    beta, _, _, _ = np.linalg.lstsq(X * W[:, None], rv * W, rcond=None)
    pred = X @ beta
    chi2 = np.sum(((rv - pred) / err) ** 2)
    if chi2 < best1[0]:
        K = np.hypot(beta[0], beta[1])
        phi = np.arctan2(-beta[1], beta[0])
        best1 = (chi2, (K, P, phi, pred))

K1_0, P1_0, phi1_0, pred1 = best1[1]
res1 = rv - pred1

best2_seeds = []
for P2 in P_grid:
    w = 2.0 * np.pi / P2
    X = np.column_stack([np.cos(w * t), np.sin(w * t)])
    beta, _, _, _ = np.linalg.lstsq(X * W[:, None], res1 * W, rcond=None)
    pred2 = X @ beta
    chi2 = np.sum(((res1 - pred2) / err) ** 2)
    K2 = np.hypot(beta[0], beta[1])
    phi2 = np.arctan2(-beta[1], beta[0])
    best2_seeds.append((chi2, P2, K2, phi2))

best2_seeds.sort(key=lambda x: x[0])

seeds = []
for _, P2_0, K2_0, phi2_0 in best2_seeds[:15]:
    seeds.append([K1_0, P1_0, phi1_0, K2_0, P2_0, phi2_0])
    seeds.append([K2_0, P2_0, phi2_0, K1_0, P1_0, phi1_0])

# 2. 2D coarse period scan for global certainty
P_coarse = np.linspace(30, 550, 53)
for i, P1_g in enumerate(P_coarse):
    for P2_g in P_coarse[i:]:
        w1, w2 = 2.0 * np.pi / P1_g, 2.0 * np.pi / P2_g
        X = np.column_stack(
            [np.cos(w1 * t), np.sin(w1 * t), np.cos(w2 * t), np.sin(w2 * t)]
        )
        beta, _, _, _ = np.linalg.lstsq(X * W[:, None], rv * W, rcond=None)
        pred = X @ beta
        chi2 = np.sum(((rv - pred) / err) ** 2)
        if chi2 < 45.0:
            K1_g, phi1_g = np.hypot(beta[0], beta[1]), np.arctan2(-beta[1], beta[0])
            K2_g, phi2_g = np.hypot(beta[2], beta[3]), np.arctan2(-beta[3], beta[2])
            seeds.append([K1_g, P1_g, phi1_g, K2_g, P2_g, phi2_g])

# 3. Joint bounded nonlinear least-squares refinement
lb = [0.0, 10.0, -2.0 * np.pi, 0.0, 10.0, -2.0 * np.pi]
ub = [500.0, 550.0, 2.0 * np.pi, 500.0, 550.0, 2.0 * np.pi]

best_fit = None
best_chi2 = np.inf

for s in seeds:
    s0 = np.clip(s, np.array(lb) + 1e-4, np.array(ub) - 1e-4)
    sol = least_squares(
        lambda p: (rv - rv_2planet(t, *p)) / err,
        s0,
        bounds=(lb, ub),
        max_nfev=30000,
    )
    chi2 = np.sum(sol.fun**2)
    if chi2 < best_chi2:
        best_chi2 = chi2
        best_fit = sol

K1, P1, phi1, K2, P2, phi2 = best_fit.x
if P1 > P2:
    K1, P1, phi1, K2, P2, phi2 = K2, P2, phi2, K1, P1, phi1

dof = len(t) - 6
chi2_red = best_chi2 / dof
Mp1_jup, Mp1_earth = calc_Mp(K1, P1)
Mp2_jup, Mp2_earth = calc_Mp(K2, P2)

print(f"chi2 = {best_chi2:.2f}, dof = {dof}, red_chi2 = {chi2_red:.2f}")
print(f"Planet 1: P1 = {P1:.2f} d, K1 = {K1:.2f} m/s, Mp1 = {Mp1_jup:.3f} M_J ({Mp1_earth:.1f} M_E)")
print(f"Planet 2: P2 = {P2:.2f} d, K2 = {K2:.2f} m/s, Mp2 = {Mp2_jup:.3f} M_J ({Mp2_earth:.1f} M_E)")

# 4. Overlay plot on the 3.1 error-bar scatter plot
t_fine = np.linspace(0, 1220, 1000)
rv_fit_2p = rv_2planet(t_fine, K1, P1, phi1, K2, P2, phi2)
rv_p1 = K1 * np.cos(2.0 * np.pi * t_fine / P1 + phi1)
rv_p2 = K2 * np.cos(2.0 * np.pi * t_fine / P2 + phi2)

plt.figure(figsize=(9.5, 5.2))
plt.errorbar(
    t,
    rv,
    yerr=err,
    fmt="o",
    color="#1f77b4",
    ecolor="#4c78a8",
    elinewidth=1.2,
    capsize=3,
    markersize=5,
    label="RV observations",
)
plt.plot(
    t_fine,
    rv_fit_2p,
    "-",
    color="#2ca02c",
    linewidth=2.0,
    label=f"2-planet circular fit ($\\chi^2_\\nu={chi2_red:.2f}$)",
)
plt.plot(
    t_fine,
    rv_p1,
    "--",
    color="#d62728",
    linewidth=1.2,
    alpha=0.8,
    label=f"Planet 1: $P_1={P1:.1f}$ d, $M_{{p,1}}={Mp1_jup:.2f}\\,M_J$",
)
plt.plot(
    t_fine,
    rv_p2,
    ":",
    color="#9467bd",
    linewidth=1.5,
    alpha=0.9,
    label=f"Planet 2: $P_2={P2:.1f}$ d, $M_{{p,2}}={Mp2_jup:.2f}\\,M_J$",
)
plt.axhline(0, color="gray", linestyle="--", linewidth=1, alpha=0.6)
plt.xlabel("Time (day)", fontsize=12)
plt.ylabel("Radial Velocity (m/s)", fontsize=12)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(frameon=True, fontsize=9, loc="lower left")
plt.tight_layout()
plt.savefig("../assets/HW5_fig_3.png", dpi=200)