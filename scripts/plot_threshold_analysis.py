"""生成跳变阈值分析的实验数据图."""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from scipy import stats

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    """加载实验数据."""
    results_dir = Path('./results/continuous_scan')

    data = {}
    for layer in ['L10', 'L20', 'L25']:
        file_path = results_dir / f'{layer}_q_proj_2bit_500neurons.json'
        if not file_path.exists():
            # 尝试200神经元的版本
            file_path = results_dir / f'{layer}_q_proj_2bit.json'

        if file_path.exists():
            with open(file_path) as f:
                data[layer] = json.load(f)

    return data

def compute_statistics(layer_data):
    """计算统计量."""
    scan = layer_data['scan']
    sims = np.array([p['cosine_similarity'] for p in scan])
    logits_errors = np.array([p['logits_error_max'] for p in scan])

    # 梯度
    grads = sims[:-1] - sims[1:]

    # 统计量
    stats_dict = {
        'sims': sims,
        'logits': logits_errors,
        'grads': grads,
        'n_samples': len(scan),
        'sim_mean': np.mean(sims),
        'sim_std': np.std(sims),
        'sim_min': np.min(sims),
        'logits_mean': np.mean(logits_errors),
        'logits_std': np.std(logits_errors),
        'logits_max': np.max(logits_errors),
        'grads_mean': np.mean(grads),
        'grads_std': np.std(grads),
        'kurtosis': stats.kurtosis(grads, fisher=True),
        'skewness': stats.skew(grads),
        'jump_sim_count': np.sum(sims < 0.9999),
        'jump_logits_count': np.sum(logits_errors > 0.3),
    }

    return stats_dict

def plot_1_kurtosis_vs_depth(data_dict, output_dir):
    """图1: 峰度随深度变化."""
    fig, ax = plt.subplots(figsize=(8, 3))

    layers = []
    kurtoses = []

    for layer in sorted(data_dict.keys(), key=lambda x: int(x[1:])):
        stats_dict = compute_statistics(data_dict[layer])
        layers.append(int(layer[1:]))
        kurtoses.append(stats_dict['kurtosis'])

    ax.bar(layers, kurtoses, color='steelblue', alpha=0.7, edgecolor='black')
    ax.axhline(y=0, color='red', linestyle='--', label='Normal Distribution (Kurtosis=0)')
    ax.set_xlabel('Layer Index', fontsize=17)
    ax.set_ylabel('Kurtosis', fontsize=17)
    ax.legend(fontsize=14)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(axis='y', alpha=0.3)

    # 标注值（置于柱子右侧，避免大数值标注超出 y 轴上限）
    for l, k in zip(layers, kurtoses):
        ax.text(l + 0.4, k / 2, f'{k:.1f}', ha='left', va='center',
                fontsize=14, fontweight='bold')
    ax.set_xlim(min(layers) - 2, max(layers) + 3)

    plt.tight_layout()
    plt.savefig(output_dir / 'fig1_kurtosis_vs_depth.png', dpi=300)
    plt.close()
    print(f'✓ 生成 fig1_kurtosis_vs_depth.png')

def plot_2_jump_rate_vs_depth(data_dict, output_dir):
    """图2: 跳变神经元比例随深度变化."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    layers = sorted(data_dict.keys(), key=lambda x: int(x[1:]))
    layer_nums = [int(l[1:]) for l in layers]

    # 子图1: 基于相似度
    jump_sim_rates = []
    jump_logits_rates = []

    for layer in layers:
        stats_dict = compute_statistics(data_dict[layer])
        jump_sim_rates.append(stats_dict['jump_sim_count'] / stats_dict['n_samples'] * 100)
        jump_logits_rates.append(stats_dict['jump_logits_count'] / stats_dict['n_samples'] * 100)

    ax1.bar(layer_nums, jump_sim_rates, color='coral', alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Layer Index', fontsize=12)
    ax1.set_ylabel('Jump Neuron Rate (%)', fontsize=12)
    ax1.set_title('Jump Rate by Similarity Threshold (sim<0.9999)', fontsize=13)
    ax1.grid(axis='y', alpha=0.3)

    for l, r in zip(layer_nums, jump_sim_rates):
        if r > 0:
            ax1.text(l, r + 0.05, f'{r:.2f}%', ha='center', fontsize=10)

    # 子图2: 基于logits误差
    ax2.bar(layer_nums, jump_logits_rates, color='lightgreen', alpha=0.7, edgecolor='black')
    ax2.set_xlabel('Layer Index', fontsize=12)
    ax2.set_ylabel('Jump Neuron Rate (%)', fontsize=12)
    ax2.set_title('Jump Rate by Logits Error (error>0.3)', fontsize=13)
    ax2.grid(axis='y', alpha=0.3)

    for l, r in zip(layer_nums, jump_logits_rates):
        if r > 0:
            ax2.text(l, r + 0.05, f'{r:.2f}%', ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / 'fig2_jump_rate_vs_depth.png', dpi=300)
    plt.close()
    print(f'✓ 生成 fig2_jump_rate_vs_depth.png')

def plot_3_distribution_comparison(data_dict, output_dir):
    """图3: 多层相似度分布对比."""
    fig, ax = plt.subplots(figsize=(8, 3))

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    all_sim_drops = []
    for i, layer in enumerate(sorted(data_dict.keys(), key=lambda x: int(x[1:]))):
        stats_dict = compute_statistics(data_dict[layer])
        sims = stats_dict['sims']

        # 转换为相似度下降 (1 - similarity) 以便可视化
        sim_drops = 1 - sims
        all_sim_drops.append(sim_drops)

        # KDE
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(sim_drops)
        x_range = np.linspace(sim_drops.min(), sim_drops.max(), 200)
        y = kde(x_range)

        ax.plot(x_range, y, color=colors[i], linewidth=2.5, label=f'Layer {layer[1:]}')
        ax.fill_between(x_range, y, alpha=0.3, color=colors[i])

    # 裁掉 x 轴右侧空旷区域
    x_max = max(np.percentile(d, 99.5) for d in all_sim_drops)
    ax.set_xlim(0, x_max)

    ax.set_xlabel('1 - Cosine Similarity', fontsize=16)
    ax.set_ylabel('Density', fontsize=16)
    ax.legend(fontsize=14)
    ax.tick_params(axis='both', labelsize=13)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'fig3_distribution_comparison.png', dpi=300)
    plt.close()
    print(f'✓ 生成 fig3_distribution_comparison.png')

def plot_4_threshold_sensitivity(data_dict, output_dir):
    """图4: 阈值敏感性分析."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 合并所有数据
    all_sims = []
    all_logits = []

    for layer in data_dict.values():
        scan = layer['scan']
        all_sims.extend([p['cosine_similarity'] for p in scan])
        all_logits.extend([p['logits_error_max'] for p in scan])

    all_sims = np.array(all_sims)
    all_logits = np.array(all_logits)

    # 相似度阈值扫描
    sim_thresholds = np.array([0.999, 0.9995, 0.9999, 0.99995, 0.99999])
    sim_rates = [np.sum(all_sims < t) / len(all_sims) * 100 for t in sim_thresholds]

    ax1.plot(sim_thresholds, sim_rates, marker='o', linewidth=2, markersize=8, color='steelblue')
    ax1.set_xlabel('Similarity Threshold', fontsize=12)
    ax1.set_ylabel('Detected Jump Rate (%)', fontsize=12)
    ax1.set_title('Similarity Threshold Sensitivity', fontsize=13)
    ax1.grid(True, alpha=0.3)

    # logits阈值扫描
    logits_thresholds = np.array([0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4])
    logits_rates = [np.sum(all_logits > t) / len(all_logits) * 100 for t in logits_thresholds]

    ax2.plot(logits_thresholds, logits_rates, marker='s', linewidth=2, markersize=8, color='coral')
    ax2.set_xlabel('Logits Error Threshold', fontsize=12)
    ax2.set_ylabel('Detected Jump Rate (%)', fontsize=12)
    ax2.set_title('Logits Error Threshold Sensitivity', fontsize=13)
    ax2.grid(True, alpha=0.3)

    # 标记推荐阈值
    ax2.axvline(x=0.3, color='red', linestyle='--', alpha=0.7, label='Recommended (0.3)')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_dir / 'fig4_threshold_sensitivity.png', dpi=300)
    plt.close()
    print(f'✓ 生成 fig4_threshold_sensitivity.png')

def plot_5_layered_threshold(data_dict, output_dir):
    """图5: 分层阈值方案可视化."""
    fig, ax = plt.subplots(figsize=(10, 6))

    layers = sorted([int(l[1:]) for l in data_dict.keys()])

    # 浅层/深层分界线
    boundary = 15

    # 收集数据
    shallow_sims = []
    deep_sims = []
    shallow_logits = []
    deep_logits = []

    for layer in data_dict.keys():
        layer_num = int(layer[1:])
        stats_dict = compute_statistics(data_dict[layer])

        if layer_num < boundary:
            shallow_sims.extend(stats_dict['sims'].tolist())
            shallow_logits.extend(stats_dict['logits'].tolist())
        else:
            deep_sims.extend(stats_dict['sims'].tolist())
            deep_logits.extend(stats_dict['logits'].tolist())

    # 绘制
    shallow_sims = np.array(shallow_sims)
    deep_sims = np.array(deep_sims)
    shallow_logits = np.array(shallow_logits)
    deep_logits = np.array(deep_logits)

    # 散点图
    ax.scatter(1 - shallow_sims, shallow_logits, alpha=0.5, s=20,
               color='blue', label='Shallow Layers (<L15)')
    ax.scatter(1 - deep_sims, deep_logits, alpha=0.5, s=20,
               color='red', label='Deep Layers (≥L15)')

    # 分层阈值线
    # 浅层: sim=0.99995, logits=0.25
    # 深层: sim=0.9999, logits=0.3
    ax.axvline(x=1-0.99995, color='blue', linestyle='--', alpha=0.5)
    ax.axhline(y=0.25, color='blue', linestyle='--', alpha=0.5)
    ax.axvline(x=1-0.9999, color='red', linestyle='--', alpha=0.5)
    ax.axhline(y=0.3, color='red', linestyle='--', alpha=0.5)

    ax.set_xlabel('1 - Cosine Similarity', fontsize=12)
    ax.set_ylabel('Max Logits Error', fontsize=12)
    ax.set_title('Layered Threshold Strategy\nBlue: Shallow (sim<0.99995, logits>0.25) | Red: Deep (sim<0.9999, logits>0.3)', fontsize=13)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlim(-0.0001, max(1 - np.concatenate([shallow_sims, deep_sims])) * 1.2)
    ax.set_ylim(0, max(np.concatenate([shallow_logits, deep_logits])) * 1.1)

    plt.tight_layout()
    plt.savefig(output_dir / 'fig5_layered_threshold.png', dpi=300)
    plt.close()
    print(f'✓ 生成 fig5_layered_threshold.png')

def plot_6_qq_plot(data_dict, output_dir):
    """图6: Q-Q图验证非正态分布."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 4))

    for i, layer in enumerate(sorted(data_dict.keys(), key=lambda x: int(x[1:]))):
        stats_dict = compute_statistics(data_dict[layer])
        grads = stats_dict['grads']

        ax = axes[i]
        stats.probplot(grads, dist='norm', plot=ax)

        # 裁剪横纵轴到数据实际范围，去掉空白区域
        lines = ax.get_lines()
        if lines:
            xs = np.array(lines[0].get_xdata())
            ys = np.array(lines[0].get_ydata())
            x_margin = (xs.max() - xs.min()) * 0.08
            y_margin = (ys.max() - ys.min()) * 0.08
            ax.set_xlim(xs.min() - x_margin, xs.max() + x_margin)
            ax.set_ylim(ys.min() - y_margin, ys.max() + y_margin)

        ax.set_xlabel('Theoretical Quantiles', fontsize=20)
        ax.set_ylabel('Ordered Values', fontsize=20)
        ax.tick_params(axis='both', labelsize=16)
        ax.grid(True, alpha=0.3)
        ax.text(0.02, 0.98, f'Layer {layer[1:]}', transform=ax.transAxes,
                fontsize=20, fontweight='bold', va='top', ha='left',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    plt.savefig(output_dir / 'fig6_qq_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f'✓ 生成 fig6_qq_plot.png')

def generate_summary_table(data_dict, output_dir):
    """生成汇总表格."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('tight')
    ax.axis('off')

    # 表格数据
    rows = []
    for layer in sorted(data_dict.keys(), key=lambda x: int(x[1:])):
        stats_dict = compute_statistics(data_dict[layer])
        rows.append([
            layer[1:],
            f'{stats_dict["kurtosis"]:.1f}',
            f'{stats_dict["sim_min"]:.8f}',
            f'{stats_dict["jump_sim_count"]}/{stats_dict["n_samples"]}',
            f'{stats_dict["jump_sim_count"]/stats_dict["n_samples"]*100:.2f}%',
            f'{stats_dict["jump_logits_count"]}/{stats_dict["n_samples"]}',
            f'{stats_dict["jump_logits_count"]/stats_dict["n_samples"]*100:.2f}%',
        ])

    columns = ['Layer', 'Kurtosis', 'Min Sim', 'Jump(sim)', 'Rate(%)', 'Jump(logits)', 'Rate(%)']

    table = ax.table(cellText=rows, colLabels=columns, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    # 设置表头样式
    for i in range(len(columns)):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')

    plt.title('Experimental Data Summary\n(Multi-layer jump detection results)', fontsize=14, y=1.05)
    plt.savefig(output_dir / 'summary_table.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f'✓ 生成 summary_table.png')

def main():
    """主函数."""
    print('='*70)
    print('生成跳变阈值分析实验数据图')
    print('='*70)

    # 加载数据
    data_dict = load_data()
    print(f'\n加载数据: {list(data_dict.keys())}')

    # 输出目录
    output_dir = Path('./results/figures')
    output_dir.mkdir(parents=True, exist_ok=True)

    # 生成图表
    print(f'\n生成图表:')
    plot_1_kurtosis_vs_depth(data_dict, output_dir)
    plot_2_jump_rate_vs_depth(data_dict, output_dir)
    plot_3_distribution_comparison(data_dict, output_dir)
    plot_4_threshold_sensitivity(data_dict, output_dir)
    plot_5_layered_threshold(data_dict, output_dir)
    plot_6_qq_plot(data_dict, output_dir)
    generate_summary_table(data_dict, output_dir)

    print(f'\n所有图表已保存到: {output_dir}/')

if __name__ == '__main__':
    main()
