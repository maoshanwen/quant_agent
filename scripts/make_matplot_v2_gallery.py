#!/usr/bin/env python3
"""制作v2旗舰版MatPlot优势样本2×2拼接图"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE, 'docs', 'paper_agent', 'figures', 'edge_samples', 'v2')
OUT_PATH = os.path.join(BASE, 'docs', 'paper_agent', 'figures', 'matplot_v2_gallery.png')

# 4个子图: v2 #36(完美) | v2 #11(良好) | v2 #9(部分) | #36 GT(参考)
panels = [
    ('v2 #36 output', os.path.join(FIG_DIR, 'matplot_v2_36_output.png'), '(a) v2 #36  completeness=1.00'),
    ('v2 #11 output', os.path.join(FIG_DIR, 'matplot_v2_11_output.png'), '(b) v2 #11  completeness=0.75'),
    ('v2 #9 output',  os.path.join(FIG_DIR, 'matplot_v2_9_output.png'),  '(c) v2 #9   completeness=0.25'),
    ('#36 ground truth', os.path.join(FIG_DIR, 'matplot_v2_36_gt.png'), '(d) #36 Ground Truth'),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, (name, path, label) in zip(axes.flatten(), panels):
    if os.path.exists(path):
        img = mpimg.imread(path)
        ax.imshow(img)
        ax.set_title(label, fontsize=11, fontweight='bold', pad=8)
    else:
        ax.text(0.5, 0.5, f'Missing:\n{name}', ha='center', va='center', fontsize=12, color='red')
        ax.set_title(label, fontsize=11, fontweight='bold', pad=8)
    ax.axis('off')

plt.suptitle('v2 Flagship MatPlotAgent Representative Outputs (2-bit Full-Stack Quantization)',
             fontsize=13, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(OUT_PATH, dpi=180, bbox_inches='tight', facecolor='white')
plt.close()
print(f'Saved: {OUT_PATH}')
