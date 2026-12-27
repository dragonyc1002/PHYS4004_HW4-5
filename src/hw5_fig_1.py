import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("../RV_data.csv")

plt.figure(figsize=(9, 5))
plt.errorbar(
    df["time (day)"],
    df["RV (m/s)"],
    yerr=df["sigma_RV (m/s)"],
    fmt="o",
    color="#1f77b4",
    ecolor="#4c78a8",
    elinewidth=1.2,
    capsize=3,
    markersize=5,
    label="RV measurements",
)
plt.axhline(0, color="gray", linestyle="--", linewidth=1, alpha=0.7)
plt.xlabel("Time (day)", fontsize=12)
plt.ylabel("Radial Velocity (m/s)", fontsize=12)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(frameon=True)
plt.tight_layout()
plt.savefig("../assets/HW5_fig.png", dpi=200)