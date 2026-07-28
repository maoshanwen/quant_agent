#!/usr/bin/env python3
"""Figure — MSE-PPL decoupling scatter plot.

Data source: results/warped_full.json (full 40-layer warping experiment)
Shows that MSE is not a reliable proxy for PPL.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
})

# Load data
json_path = os.path.join(os.path.dirname(__file__), "..", "results", "warped_full.json")
with open(json_path) as f:
    data = json.load(f)

# Extract MSE and PPL for each method
mse_results = data["mse_results"]
ppl_results = {r["method"]: r["ppl"] for r in data["ppl_results"]}

# Build scatter data: (MSE vs uniform ratio, PPL)
points = []
for method, mse_info in mse_results.items():
    mse_ratio = mse_info["vs_uniform"]
    ppl = ppl_results.get(method, None)
    if ppl is not None and ppl < 100:  # exclude catastrophic failures from main view
        points.append((method, mse_ratio * 100, ppl))

# Add E-WSQ separately (catastrophic)
ewsq_mse = mse_results.get("3.E-WSQ (Empirical CDF)", {}).get("vs_uniform", 1.0)
ewsq_ppl = ppl_results.get("3.E-WSQ (Empirical CDF)", 0)

fig, ax = plt.subplots(figsize=(10, 4))

# Plot main points
colors = {
    "WSQ": "#4CAF50",
    "Uniform": "#2196F3",
    "WSQ-Quantile": "#FF9800",
    "E-WSQ": "#E53935",
    "other": "#9E9E9E",
}

for method, mse_pct, ppl in points:
    if "WSQ (Lloyd" in method:
        c, s, marker = colors["WSQ"], 140, "*"
        label = "WSQ (Lloyd-Max)"
    elif "Uniform" in method:
        c, s, marker = colors["Uniform"], 140, "s"
        label = "Uniform"
    elif "Quantile" in method:
        c, s, marker = colors["WSQ-Quantile"], 140, "D"
        label = "WSQ-Quantile"
    elif "Laplace" in method:
        c, s, marker = "#66c2a5", 140, "^"
        label = "Laplace WSQ"
    elif "Asym" in method:
        c, s, marker = "#984ea3", 140, "v"
        label = "Asym (zero_point)"
    elif "Tukey" in method and "0.14" in method:
        c, s, marker = "#888888", 140, "o"
        label = "Tukey (Normal)"
    elif "Tukey" in method and "0.0" in method:
        c, s, marker = "#a8b89c", 140, "X"
        label = "Tukey (Logistic)"
    elif "Tukey" in method and "-0.1" in method:
        c, s, marker = "#c4a882", 140, "X"
        label = "Tukey (Heavy-tail)"
    elif "mu-law" in method:
        c, s, marker = "#ff7f00", 140, "P"
        label = "μ-law"
    else:
        c, s, marker = colors["other"], 140, "X"
        label = method.split(".")[-1].split("(")[0].strip()[:20]

    ax.scatter(mse_pct, ppl, s=s, marker=marker, color=c, label=label,
               edgecolors="black", linewidths=0.5, zorder=5)


# E-WSQ annotation (off-chart)
ax.annotate(f"E-WSQ: MSE={ewsq_mse*100:.0f}%, PPL={ewsq_ppl:.0f}",
            xy=(0.98, 0.05), xycoords="axes fraction",
            fontsize=9, color="#E53935", fontweight="bold",
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFEBEE", edgecolor="#E53935", alpha=0.8))

# Key finding: red dashed box connecting WSQ and WSQ-Quantile
wsq_point = next((m, mse, ppl) for m, mse, ppl in points if "Lloyd" in m)
wq_point = next((m, mse, ppl) for m, mse, ppl in points if "Quantile" in m)
ax.plot([wsq_point[1], wq_point[1]], [wsq_point[2], wq_point[2]],
        "r--", linewidth=1.5, alpha=0.7)
mid_x = (wsq_point[1] + wq_point[1]) / 2
mid_y = (wsq_point[2] + wq_point[2]) / 2
ax.annotate("<1% MSE diff\nPPL gap: 0.34",
            xy=(mid_x, mid_y), xytext=(mid_x + 15, mid_y + 0.15),
            fontsize=9, color="#E53935", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#E53935", lw=1.2),
            ha="center")

# Big arrow annotation
ax.annotate("MSE ≠ PPL", xy=(80, 8.35), fontsize=16, color="#E53935",
            fontweight="bold", ha="center", rotation=0,
            arrowprops=dict(arrowstyle="->", color="#E53935", lw=2.0),
            xytext=(55, 8.6))

ax.set_xlabel("Weight MSE (% of Uniform)", fontsize=13)
ax.set_ylabel("WikiText-2 PPL", fontsize=13)

ax.legend(fontsize=9, loc="center left", bbox_to_anchor=(1.02, 0.5), framealpha=0.9)
ax.grid(True, alpha=0.2, linestyle="-")
ax.set_xlim(40, 125)
ax.set_ylim(8.2, 8.8)

plt.tight_layout()
out_png = os.path.join(os.path.dirname(__file__), "..", "results", "fig_mse_ppl_scatter.png")
out_pdf = out_png.replace(".png", ".pdf")
fig.savefig(out_png, dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")
