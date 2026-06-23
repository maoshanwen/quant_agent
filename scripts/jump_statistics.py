"""跳变神经元统计分析."""

import json
from pathlib import Path

def analyze_jump_statistics():
    """分析跳变神经元的统计特征."""
    
    results_dir = Path('./results/continuous_scan')
    
    # 读取数据
    with open(results_dir / 'L20_q_proj_2bit_500neurons.json') as f:
        l20 = json.load(f)
    with open(results_dir / 'L25_q_proj_2bit_500neurons.json') as f:
        l25 = json.load(f)
    
    print("="*70)
    print("跳变神经元统计分析")
    print("="*70)
    
    # 提取跳变数据
    l20_jumps = l20['jump_analysis']['jumps']
    l25_jumps = l25['jump_analysis']['jumps']
    l20_stats = l20['jump_analysis']['statistics']
    l25_stats = l25['jump_analysis']['statistics']
    
    # 当前扫描范围的比例
    total_neurons_per_layer = 5120  # Qwen3-14B的隐藏层维度
    scanned_neurons = l20_stats['total_neurons']
    scan_ratio = scanned_neurons / total_neurons_per_layer
    
    print(f"\n扫描范围:")
    print(f"  每层总神经元: {total_neurons_per_layer}")
    print(f"  实际扫描: {scanned_neurons} ({scan_ratio:.1%})")
    print(f"  推算全层: 基于扫描比例推算")
    
    # 跳变神经元统计
    l20_jump_count = len(l20_jumps)
    l25_jump_count = len(l25_jumps)
    
    print(f"\n{'='*70}")
    print("跳变神经元数量统计")
    print('='*70)
    
    print(f"\nLayer 20:")
    print(f"  扫描范围内: {l20_jump_count}/500 = {l20_jump_count/500*100:.2f}%")
    print(f"  推算全层: ~{l20_jump_count/scan_ratio:.0f} 个神经元 ({l20_jump_count/scan_ratio/total_neurons_per_layer*100:.2f}%)")
    
    print(f"\nLayer 25:")
    print(f"  扫描范围内: {l25_jump_count}/500 = {l25_jump_count/500*100:.2f}%")
    print(f"  推算全层: ~{l25_jump_count/scan_ratio:.0f} 个神经元 ({l25_jump_count/scan_ratio/total_neurons_per_layer*100:.2f}%)")
    
    print(f"\n平均: ~{(l20_jump_count + l25_jump_count)/2/scan_ratio/total_neurons_per_layer*100:.2f}%")
    
    # 阈值分析
    print(f"\n{'='*70}")
    print("跳变阈值设计分析")
    print('='*70)
    
    print(f"\n当前阈值: 3σ原则")
    print(f"  Layer 20:")
    print(f"    平均梯度: {l20_stats['avg_gradient']:.8f}")
    print(f"    标准差: {l20_stats['std_gradient']:.8f}")
    print(f"    阈值(3σ): {l20_stats['jump_threshold']:.8f}")
    
    print(f"  Layer 25:")
    print(f"    平均梯度: {l25_stats['avg_gradient']:.8f}")
    print(f"    标准差: {l25_stats['std_gradient']:.8f}")
    print(f"    阈值(3σ): {l25_stats['jump_threshold']:.8f}")
    
    # 不同阈值的影响
    print(f"\n不同阈值标准的影响 (以Layer 20为例):")
    sims = [p['cosine_similarity'] for p in l20['scan']]
    grads = [sims[i-1] - sims[i] for i in range(1, len(sims))]
    
    for threshold_std in [2, 3, 4, 5]:
        avg_grad = l20_stats['avg_gradient']
        std_grad = l20_stats['std_gradient']
        threshold = avg_grad + threshold_std * std_grad
        count = sum(1 for g in grads if g > threshold)
        print(f"  {threshold_std}σ: 阈值={threshold:.8f}, 跳变数={count}")
    
    # 跳变幅度分布
    print(f"\n跳变幅度分布:")
    all_drops = sorted([g for g in grads if g > l20_stats['jump_threshold']], reverse=True)
    for i, drop in enumerate(all_drops[:5]):
        print(f"  #{i+1}: {drop:.8f} (阈值的 {drop/l20_stats['jump_threshold']:.1f}x)")
    
    return {
        'estimated_jump_rate': (l20_jump_count + l25_jump_count) / 2 / scan_ratio,
        'total_neurons': total_neurons_per_layer,
    }

if __name__ == '__main__':
    stats = analyze_jump_statistics()
    
    print(f"\n{'='*70}")
    print("结论")
    print('='*70)
    print(f"1. 跳变神经元比例: 约 {stats['estimated_jump_rate']:.0f} 个/每层 ({stats['estimated_jump_rate']/stats['total_neurons']*100:.2f}%)")
    print(f"2. 阈值设计: 3σ是统计学常用标准，平衡误报和漏报")
    print(f"3. 建议: 需要扫描全层(5120神经元)获得准确统计")
