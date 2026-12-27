import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

# Load RV data
df = pd.read_csv("../RV_data.csv")
t = df["time (day)"].values
rv = df["RV (m/s)"].values
err = df["sigma_RV (m/s)"].values

# Constants (SI)
G = 6.67430e-11
M_sun = 1.98847e30
M_jup = 1.89813e27
day_to_sec = 86400.0
M_star = 1.1 * M_sun  # i = 90 deg -> sin(i) = 1


def true_anomaly_approx(t_arr, P, e, tau):
    M = 2.0 * np.pi * (t_arr - tau) / P
    return (
        M
        + (2.0 * e - 0.25 * e**3) * np.sin(M)
        + (1.25 * e**2) * np.sin(2.0 * M)
        + (13.0 / 12.0 * e**3) * np.sin(3.0 * M)
    )


def solve_kepler(M, e):
    M_mod = np.mod(M, 2.0 * np.pi)
    E = M_mod.copy()
    for _ in range(50):
        dE = (E - e * np.sin(E) - M_mod) / (1.0 - e * np.cos(E))
        E -= dE
        if np.max(np.abs(dE)) < 1e-12:
            break
    cos_theta = (np.cos(E) - e) / (1.0 - e * np.cos(E))
    sin_theta = (np.sqrt(1.0 - e**2) * np.sin(E)) / (1.0 - e * np.cos(E))
    return np.arctan2(sin_theta, cos_theta)


def rv_model_approx(t_arr, K, P, e, omega, tau):
    theta = true_anomaly_approx(t_arr, P, e, tau)
    return K * (np.cos(theta + omega) + e * np.cos(omega))


def rv_model_exact(t_arr, K, P, e, omega, tau):
    M = 2.0 * np.pi * (t_arr - tau) / P
    theta = solve_kepler(M, e)
    return K * (np.cos(theta + omega) + e * np.cos(omega))


# Coarse grid search for global basin
best_chi2 = np.inf
best_params = None

for P in np.linspace(50, 550, 201):
    for e in np.linspace(0.02, 0.4, 9):
        for omega in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            for tau in np.linspace(0, P, 8, endpoint=False):
                theta = true_anomaly_approx(t, P, e, tau)
                basis = np.cos(theta + omega) + e * np.cos(omega)
                denom = np.sum(basis**2 / err**2)
                if denom == 0:
                    continue
                K = np.sum(rv * basis / err**2) / denom
                chi2 = np.sum(((rv - K * basis) / err) ** 2)
                if chi2 < best_chi2:
                    best_chi2 = chi2
                    best_params = (K, P, e, omega, tau)

bounds_lo = [-500, 10, 0.0, -2 * np.pi, -1000]
bounds_hi = [500, 550, 0.4, 4 * np.pi, 2000]
p0 = np.clip(best_params, np.array(bounds_lo) + 1e-6, np.array(bounds_hi) - 1e-6)

# Refine series-expansion fit
res_approx = least_squares(
    lambda p: (rv - rv_model_approx(t, *p)) / err,
    p0,
    bounds=(bounds_lo, bounds_hi),
    max_nfev=20000,
)
K_a, P_a, e_a, om_a, tau_a = res_approx.x
chi2_a = np.sum(res_approx.fun**2)
dof = len(t) - 5

# Refine exact Kepler fit
res_exact = least_squares(
    lambda p: (rv - rv_model_exact(t, *p)) / err,
    res_approx.x,
    bounds=(bounds_lo, bounds_hi),
    max_nfev=20000,
)
K_e, P_e, e_e, om_e, tau_e = res_exact.x
chi2_e = np.sum(res_exact.fun**2)


def calc_Mp_jup(K, P, e):
    P_sec = P * day_to_sec
    factor = (2.0 * np.pi * G / P_sec) ** (1.0 / 3.0)
    M_p_kg = abs(K) * np.sqrt(1.0 - e**2) * (M_star ** (2.0 / 3.0)) / factor
    return M_p_kg / M_jup


Mp_jup_a = calc_Mp_jup(K_a, P_a, e_a)

# Overlay fitted curves on the 3.1 scatter plot
t_fine = np.linspace(0, 1220, 1000)
rv_fit_a = rv_model_approx(t_fine, K_a, P_a, e_a, om_a, tau_a)
rv_fit_e = rv_model_exact(t_fine, K_e, P_e, e_e, om_e, tau_e)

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
    rv_fit_a,
    "-",
    color="#d62728",
    linewidth=1.8,
    label=f"1-planet fit (approx): $P={P_a:.1f}$ d, $e={e_a:.2f}$, $M_p={Mp_jup_a:.2f}\\,M_J$",
)
plt.plot(
    t_fine,
    rv_fit_e,
    "--",
    color="#ff7f0e",
    linewidth=1.3,
    alpha=0.85,
    label=f"1-planet fit (exact Kepler): $\\chi^2_\\nu={chi2_e / dof:.1f}$",
)
plt.axhline(0, color="gray", linestyle="--", linewidth=1, alpha=0.6)
plt.xlabel("Time (day)", fontsize=12)
plt.ylabel("Radial Velocity (m/s)", fontsize=12)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(frameon=True, fontsize=9.5, loc="lower left")
plt.tight_layout()
plt.savefig("../assets/HW5_fig_2.png", dpi=200)