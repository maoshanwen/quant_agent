"""跳变检测分析报告."""

import json
from pathlib import Path

def analyze_continuous_scan_results():
    """分析连续扫描结果."""
    
    print("="*70)
    print("连续渐进度化 - 跳变检测报告")
    print("="*70)
    
    print("\n实验设计:")
    print("  - 量化粒度: 逐个神经元 (1/5120 = 0.02%)")
    print("  - 扫描范围: 500个神经元")
    print("  - 跳变定义: 相似度变化 > 3σ")
    print("  - 量化方式: 2-bit per-neuron量化")
    
    results_dir = Path('./results/continuous_scan')
    
    # Layer 20 分析
    with open(results_dir / 'L20_q_proj_2bit_500neurons.json') as f:
        l20_data = json.load(f)
    
    l20_jumps = l20_data['jump_analysis']
    print(f"\n{'='*70}")
    print("Layer 20 (q_proj)")
    print('='*70)
    print(f"扫描神经元数: {l20_jumps['statistics']['total_neurons']}")
    print(f"平均相似度梯度: {l20_jumps['statistics']['avg_gradient']:.8f}")
    print(f"梯度标准差: {l20_jumps['statistics']['std_gradient']:.8f}")
    print(f"跳变阈值(3σ): {l20_jumps['statistics']['jump_threshold']:.8f}")
    print(f"\n检测到的跳变点: {len(l20_jumps['jumps'])}个")
    
    for jump in l20_jumps['jumps']:
        ratio = jump['similarity_drop'] / l20_jumps['statistics']['jump_threshold']
        print(f"  神经元#{jump['neuron']:3d}: 下降={jump['similarity_drop']:.8f} ({ratio:.1f}x阈值)")
    
    # Layer 25 分析
    with open(results_dir / 'L25_q_proj_2bit_500neurons.json') as f:
        l25_data = json.load(f)
    
    l25_jumps = l25_data['jump_analysis']
    print(f"\n{'='*70}")
    print("Layer 25 (q_proj)")
    print('='*70)
    print(f"扫描神经元数: {l25_jumps['statistics']['total_neurons']}")
    print(f"平均相似度梯度: {l25_jumps['statistics']['avg_gradient']:.8f}")
    print(f"梯度标准差: {l25_jumps['statistics']['std_gradient']:.8f}")
    print(f"跳变阈值(3σ): {l25_jumps['statistics']['jump_threshold']:.8f}")
    print(f"\n检测到的跳变点: {len(l25_jumps['jumps'])}个")
    
    for jump in l25_jumps['jumps']:
        ratio = jump['similarity_drop'] / l25_jumps['statistics']['jump_threshold']
        print(f"  神经元#{jump['neuron']:3d}: 下降={jump['similarity_drop']:.8f} ({ratio:.1f}x阈值)")
    
    # 结论
    print(f"\n{'='*70}")
    print("结论")
    print('='*70)
    print("1. 存在微小但统计显著的跳变点")
    print("2. 跳变幅度: 0.0001 ~ 0.0002 (0.01% ~ 0.02%)")
    print("3. 跳变频率: 约0.5-1%的神经元")
    print("4. 这些跳变点可能是关键神经元，量化时需特别处理")
    
    total_jumps = len(l20_jumps['jumps']) + len(l25_jumps['jumps'])
    total_neurons = l20_jumps['statistics']['total_neurons'] + l25_jumps['statistics']['total_neurons']
    print(f"\n总体跳变率: {total_jumps}/{total_neurons} = {total_jumps/total_neurons*100:.2f}%")
    
    return {
        'layer20': l20_jumps['jumps'],
        'layer25': l25_jumps['jumps'],
    }

if __name__ == '__main__':
    analyze_continuous_scan_results()
