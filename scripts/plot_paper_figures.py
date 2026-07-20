"""
生成论文 Figure 2: 方法图 — 扭曲空间量化三明治结构
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams['font.size'] = 11
plt.rcParams['font.family'] = 'serif'

fig, ax = plt.subplots(1, 1, figsize=(10, 7))
ax.set_xlim(0, 10)
ax.set_ylim(0, 8)
ax.axis('off')

# === Title ===
ax.text(5, 7.6, 'From Jump Discovery to WSQ: The Warped-Space Solution',
        ha='center', va='top', fontsize=14, fontweight='bold')

# === Layer 1: What happens? (Observation) ===
y1 = 6.2
ax.text(5, y1 + 0.5, 'What happens?', ha='center', fontsize=12, fontweight='bold', color='#c0392b')
# Draw transformer layers
for i, layer_name in enumerate(['L0', 'L6', 'L20', 'L33', 'L39']):
    x = 1.5 + i * 1.8
    color = '#e74c3c' if layer_name == 'L6' else ('#e67e22' if layer_name in ['L33','L39'] else '#3498db')
    rect = FancyBboxPatch((x-0.5, y1-0.3), 1.0, 0.6, boxstyle="round,pad=0.05",
                          facecolor=color, alpha=0.3, edgecolor=color, linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x, y1, layer_name, ha='center', va='center', fontsize=9, color=color, fontweight='bold')
# Error wave annotation
ax.annotate('', xy=(3.3, y1+0.15), xytext=(2.5, y1+0.05),
            arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5))
ax.text(3.0, y1+0.35, 'jump!', fontsize=8, color='#e74c3c', ha='center')
ax.text(5, y1-0.55, 'Atomic gradual quantization + lifecycle tracing reveals jump degradation points.',
        ha='center', fontsize=9, style='italic', color='#555')

# === Layer 2: Why? (Diagnosis) ===
y2 = 4.0
ax.text(5, y2 + 0.7, 'Why?', ha='center', fontsize=12, fontweight='bold', color='#c0392b')
# Draw distribution
x_center = 3.5
x_w = np.linspace(-2, 2, 200)
gauss = np.exp(-x_w**2 / 2) / np.sqrt(2 * np.pi)
ax.plot(x_center + x_w * 1.2, y2 + gauss * 0.8, 'k-', lw=1.5)
# Uniform levels
for lvl in np.linspace(-1, 1, 8):
    ax.plot([x_center + lvl * 1.2, x_center + lvl * 1.2], [y2 - 0.1, y2 + 0.1],
            'b|', markersize=8, alpha=0.7)
# Annotations
ax.text(x_center - 1.8, y2 + 0.55, 'Precision\ninsufficient', fontsize=7, color='#e74c3c', ha='center')
ax.text(x_center + 1.8, y2 + 0.55, 'Wasted\ncodes', fontsize=7, color='#e67e22', ha='center')
# Causal arrow
ax.text(6.5, y2, 'uniform levels ⊥ normal weights\n→ jump degradation',
        ha='center', fontsize=9, color='#555', style='italic')

# === Layer 3: How to fix? (WSQ Solution) ===
y3 = 1.8
ax.text(5, y3 + 1.0, 'How to fix?', ha='center', fontsize=12, fontweight='bold', color='#27ae60')

# Sandwich structure
boxes = [
    (1.0, 'Original\nSpace', '#3498db', 'W ~ N(0,1)'),
    (3.0, 'T: Warp', '#9b59b6', 'CDF companding\n+ Hadamard rot'),
    (5.0, 'Q_Λ: Uniform\nLattice', '#2ecc71', 'Uniform levels\nin warped space'),
    (7.0, 'T⁻¹: Unwarp', '#9b59b6', 'Map back →\nnon-uniform levels'),
    (9.0, 'Ŵ', '#e74c3c', 'Optimal\nquantized W'),
]
for (x, label, color, desc) in boxes:
    rect = FancyBboxPatch((x-0.7, y3-0.3), 1.4, 0.7, boxstyle="round,pad=0.05",
                          facecolor=color, alpha=0.2, edgecolor=color, linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x, y3 + 0.05, label, ha='center', va='center', fontsize=8, fontweight='bold', color=color)
    ax.text(x, y3 - 0.55, desc, ha='center', fontsize=7, color='#555')

# Arrows between boxes
for i in range(4):
    x_start = boxes[i][0] + 0.7
    x_end = boxes[i+1][0] - 0.7
    ax.annotate('', xy=(x_end, y3 + 0.05), xytext=(x_start, y3 + 0.05),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

# Formula box
formula_box = FancyBboxPatch((2.5, 0.3), 5.0, 0.6, boxstyle="round,pad=0.1",
                             facecolor='#ecf0f1', edgecolor='#2c3e50', linewidth=1.5)
ax.add_patch(formula_box)
ax.text(5, 0.6, r'$\hat{W} = T^{-1}(Q_\Lambda(T(W)))$',
        ha='center', va='center', fontsize=13, fontweight='bold')

# Special cases labels
ax.text(2.2, 0.15, 'Scalar WSQ\n(1D lattice)', ha='center', fontsize=7, color='#3498db')
ax.text(5.0, 0.15, 'Rotation\n(geometric warp H)', ha='center', fontsize=7, color='#9b59b6')
ax.text(7.8, 0.15, 'VQ\n(high-dim lattice E₈)', ha='center', fontsize=7, color='#2ecc71')

plt.tight_layout()
plt.savefig('docs/paper_wsq/figures/fig2_method_pipeline.png', dpi=200, bbox_inches='tight')
plt.close()
print("✓ fig2_method_pipeline.png saved")


# ============================================================
# Figure: MSE-PPL Decoupling Scatter
# ============================================================
fig, ax = plt.subplots(1, 1, figsize=(7, 5))

# Data from Table 4
data = [
    ('WSQ\n(Lloyd-Max)', 62.5, 8.133, '#2ecc71', 'o', 120),
    ('Asym\n(zero_point)', 71.2, 8.138, '#3498db', 's', 100),
    ('μ-law\n(μ=255)', 353.6, 8.154, '#9b59b6', '^', 100),
    ('Uniform', 100.0, 8.239, '#95a5a6', 'D', 100),
    ('WSQ-Quantile', 63.2, 8.387, '#e67e22', 'v', 100),
    ('E-WSQ\n(empirical CDF)', 196.3, 50166.7, '#e74c3c', '*', 200),
]

for label, mse, ppl, color, marker, size in data:
    ax.scatter(mse, ppl, c=color, marker=marker, s=size, zorder=5, edgecolors='k', linewidth=0.5)
    offset_y = 2000 if label.startswith('E-WSQ') else 0.05
    ax.annotate(label, (mse, ppl), textcoords="offset points", xytext=(8, 5 + offset_y),
                fontsize=8, color=color, fontweight='bold')

# Highlight μ-law vs E-WSQ: MSE worse but PPL better
ax.plot([353.6, 196.3], [8.154, 50166.7], 'r--', alpha=0.6, lw=1.5)
ax.text(275, 500, 'MSE worse\nbut PPL better!', fontsize=8, color='red', ha='center',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#ffeaa7', edgecolor='red', alpha=0.8))

# MSE != PPL annotation
ax.annotate('', xy=(196.3, 50166.7), xytext=(353.6, 8.154),
            arrowprops=dict(arrowstyle='->', color='red', lw=2, connectionstyle='arc3,rad=0.3'))
ax.text(280, 2000, 'MSE ≠ PPL', fontsize=14, fontweight='bold', color='red',
        ha='center', rotation=45, alpha=0.7)

ax.set_xlabel('Weight MSE (% of Uniform)', fontsize=11)
ax.set_ylabel('Perplexity (log scale)', fontsize=11)
ax.set_yscale('log')
ax.set_title('MSE-PPL Decoupling: Quantile vs Lloyd-Max Centroid', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 400)

plt.tight_layout()
plt.savefig('docs/paper_wsq/figures/fig_mse_ppl_scatter.png', dpi=200, bbox_inches='tight')
plt.close()
print("✓ fig_mse_ppl_scatter.png saved")


# ============================================================
# Figure: GPTQ Negative Interaction 2×2
# ============================================================
fig, ax = plt.subplots(1, 1, figsize=(6, 5))

# Data from Table 5
ppl_data = np.array([
    [8.2393, 8.1333],  # RTN: Uniform, WSQ
    [8.1601, 8.1436],  # GPTQ: Uniform, WSQ
])

im = ax.imshow(ppl_data, cmap='RdYlGn_r', aspect='auto', vmin=8.10, vmax=8.28)

ax.set_xticks([0, 1])
ax.set_xticklabels(['Uniform', 'WSQ'], fontsize=11, fontweight='bold')
ax.set_yticks([0, 1])
ax.set_yticklabels(['RTN', 'GPTQ'], fontsize=11, fontweight='bold')

# Cell annotations
for i in range(2):
    for j in range(2):
        val = ppl_data[i, j]
        text_color = 'white' if val > 8.20 or val < 8.14 else 'black'
        ax.text(j, i, f'{val:.4f}', ha='center', va='center', fontsize=12,
                fontweight='bold', color=text_color)

# Colorbar
cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('Perplexity ↓', fontsize=10)

# Arrows showing gains
ax.annotate('', xy=(1, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle='->', color='#27ae60', lw=2.5))
ax.text(0.5, -0.35, 'Δ = -0.106\n(big gain)', ha='center', fontsize=8, color='#27ae60', fontweight='bold')

ax.annotate('', xy=(1, 1), xytext=(0, 1),
            arrowprops=dict(arrowstyle='->', color='#95a5a6', lw=1.5, linestyle='dashed'))
ax.text(0.5, 1.35, 'Δ = -0.016\n(almost no gain)', ha='center', fontsize=8, color='#95a5a6', fontweight='bold')

# Conclusion box
ax.text(0.5, 1.7, 'Optimal levels > Optimal rounding',
        ha='center', fontsize=11, fontweight='bold', color='#2c3e50',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='#dfe6e9', edgecolor='#2c3e50', linewidth=1.5))

ax.set_title('GPTQ × Quantization Level Interaction', fontsize=12, fontweight='bold', pad=15)

plt.tight_layout()
plt.savefig('docs/paper_wsq/figures/fig_gptq_interaction.png', dpi=200, bbox_inches='tight')
plt.close()
print("✓ fig_gptq_interaction.png saved")
