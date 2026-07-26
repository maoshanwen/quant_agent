#!/usr/bin/env python3
"""制作MatPlotAgent量化方式×样本对比图（5行×4列）"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import numpy as np
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(BASE, 'results', 'edge_matplot_3samp')
OUT = os.path.join(BASE, 'docs', 'paper_agent', 'figures', 'matplot_method_x_sample.png')

# 5行×4列: 量化方法 × 样本
methods = [
    ('FP16',           'fp16'),
    ('OmniQuant @2',   'omni2'),
    ('QuIP# @2',       'quip2'),
    ('Ours @2 (v1)',   'v1'),
    ('Ours @2 (v2)',   'v2'),
]
samples = ['9', '11', '36', '78']

# 样本简述
sample_desc = {
    '9':  'Sine Curve\n(L1)',
    '11': 'Phase Field\n(L2)',
    '36': 'CDF Comparison\n(L2)',
    '78': '3D Car Scatter\n(L2)',
}

# 各方法各样本的图片路径
def get_img_path(method_key, tid):
    if method_key == 'fp16':
        # #9/#11 用 matplot_fp16_{tid}.png, #78 用 _output 后缀
        p1 = os.path.join(FIG, 'fp16', f'matplot_fp16_{tid}.png')
        p2 = os.path.join(FIG, 'fp16', f'matplot_fp16_{tid}_output.png')
        return p1 if os.path.exists(p1) else p2
    elif method_key == 'omni2':
        return None  # 全部失败
    elif method_key == 'quip2':
        # #78 有 output
        p = os.path.join(FIG, 'quip2', f'matplot_quip2_{tid}_output.png')
        return p if os.path.exists(p) else None
    elif method_key == 'v1':
        return None  # 全部失败
    elif method_key == 'v2':
        p = os.path.join(FIG, 'v2', f'matplot_v2_{tid}_output.png')
        return p if os.path.exists(p) else None

# completeness数据
completeness = {
    ('fp16', '9'): 0.25,  ('fp16', '11'): 0.75, ('fp16', '36'): None, ('fp16', '78'): 1.00,
    ('omni2', '9'): None, ('omni2', '11'): None, ('omni2', '36'): None, ('omni2', '78'): None,
    ('quip2', '9'): None, ('quip2', '11'): None, ('quip2', '36'): None, ('quip2', '78'): 1.00,
    ('v1', '9'): None,    ('v1', '11'): None,    ('v1', '36'): None,    ('v1', '78'): None,
    ('v2', '9'): 0.25,    ('v2', '11'): 0.75,    ('v2', '36'): 1.00,    ('v2', '78'): 1.00,
}

# v2 #78 标注：修了 import
v2_78_note = True


def draw_failed_badge(ax):
    """绘制专业的失败 logo"""
    ax.set_facecolor('#f5f5f5')
    # 大圆圈背景
    circle = plt.Circle((0.5, 0.52), 0.18, color='#ff4444', alpha=0.15, transform=ax.transAxes)
    ax.add_patch(circle)
    circle2 = plt.Circle((0.5, 0.52), 0.15, color='#ff4444', alpha=0.25, transform=ax.transAxes)
    ax.add_patch(circle2)
    # ✕ 符号
    ax.text(0.5, 0.52, '✕', ha='center', va='center',
            fontsize=42, color='#cc0000', fontweight='bold',
            transform=ax.transAxes, family='sans-serif')
    # 文字
    ax.text(0.5, 0.25, 'Exec Failed', ha='center', va='center',
            fontsize=13, color='#cc0000', fontweight='bold',
            transform=ax.transAxes)
    ax.text(0.5, 0.15, '(no output)', ha='center', va='center',
            fontsize=9, color='#999999', style='italic',
            transform=ax.transAxes)


nrows = len(methods)
ncols = len(samples)
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 18))

for ri, (method_label, method_key) in enumerate(methods):
    for ci, tid in enumerate(samples):
        ax = axes[ri][ci]
        img_path = get_img_path(method_key, tid)
        c = completeness.get((method_key, tid))

        if img_path and os.path.exists(img_path):
            img = mpimg.imread(img_path)
            ax.imshow(img)
            # completeness 标签
            if c is not None:
                status = f'c={c:.2f}'
                color = 'green' if c >= 1.0 else ('darkorange' if c >= 0.5 else 'black')
            else:
                status = 'OK'
                color = 'black'
            # v2 #78 特殊标注
            if method_key == 'v2' and tid == '78' and v2_78_note:
                status = 'c=1.00*'
                color = 'green'
            ax.set_title(status, fontsize=11, color=color, fontweight='bold', pad=8)
        else:
            draw_failed_badge(ax)
            ax.set_title('c=0.00', fontsize=11, color='#cc0000', fontweight='bold', pad=8)

        ax.axis('off')

        # 行标签（方法名）
        if ci == 0:
            ax.set_ylabel(method_label, fontsize=13, fontweight='bold',
                          rotation=0, labelpad=90, va='center')

        # 列标签（样本号）
        if ri == 0:
            label = f'Sample #{tid}\n{sample_desc.get(tid, "")}'
            ax.set_xlabel(label, fontsize=12, fontweight='bold', labelpad=12)
            ax.xaxis.set_label_position('top')

# 脚注
footnote = '* v2 on #78: fixed minor import error (mpl_toolkits duplication from 2-bit quantization noise)'
fig.text(0.5, 0.005, footnote, ha='center', fontsize=9, color='#666666', style='italic')

plt.suptitle('MatPlotAgent: Method × Sample Comparison (2-bit Quantization)',
             fontsize=16, fontweight='bold', y=0.99)
plt.tight_layout(rect=[0.10, 0.01, 1, 0.97])
plt.savefig(OUT, dpi=180, bbox_inches='tight', facecolor='white')
plt.close()
print(f'Saved: {OUT}')
