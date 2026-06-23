"""跳变阈值科学性分析."""

import json
import numpy as np
from pathlib import Path

def analyze_threshold_design():
    """分析不同阈值设定的科学性."""
    
    results_dir = Path('./results/continuous_scan')
    
    with open(results_dir / 'L20_q_proj_2bit_500neurons.json') as f:
        l20 = json.load(f)
    
    sims = [p['cosine_similarity'] for p in l20['scan']]
    grads = [sims[i-1] - sims[i] for i in range(1, len(sims))]
    
    print("="*70)
    print("跳变阈值科学性分析")
    print("="*70)
    
    # 1. 梯度分布特征
    print(f"\n1. 梯度分布统计:")
    mean_grad = np.mean(grads)
    median_grad = np.median(grads)
    std_grad = np.std(grads)
    
    print(f"   均值: {mean_grad:.8f}")
    print(f"   中位数: {median_grad:.8f}")
    print(f"   标准差: {std_grad:.8f}")
    
    # 偏度和峰度
    centered_grads = [g - mean_grad for g in grads]
    skewness = sum([g**3 for g in centered_grads]) / (len(grads) * (std_grad**3 + 1e-10))
    kurtosis = sum([g**4 for g in centered_grads]) / (len(grads) * (std_grad**4 + 1e-10)) - 3
    print(f"   偏度: {skewness:.2f} ({'对称' if abs(skewness) < 0.5 else '偏态'})")
    print(f"   峰度: {kurtosis:.2f} ({'正态峰度' if abs(kurtosis) < 1 else '非正态峰度'})")
    
    # 2. 不同阈值方法
    print(f"\n2. 不同阈值设定方法:")
    
    # 方法1: 固定阈值
    fixed_threshold = 0.0001  # 绝对阈值
    count_fixed = sum(1 for g in grads if g > fixed_threshold)
    print(f"   固定阈值(0.0001): {fixed_threshold:.8f}, 跳变数={count_fixed}")
    
    # 方法2: 分位数阈值
    percentile_95 = np.percentile(grads, 95)
    count_p95 = sum(1 for g in grads if g > percentile_95)
    print(f"   95分位数阈值: {percentile_95:.8f}, 跳变数={count_p95}")
    
    # 方法3: 3σ阈值
    sigma_3 = mean_grad + 3 * std_grad
    count_3sigma = sum(1 for g in grads if g > sigma_3)
    print(f"   3σ阈值: {sigma_3:.8f}, 跳变数={count_3sigma}")
    
    # 方法4: IQR方法
    q75, q25 = np.percentile(grads, [75, 25])
    iqr = q75 - q25
    iqr_threshold = q75 + 1.5 * iqr
    count_iqr = sum(1 for g in grads if g > iqr_threshold)
    print(f"   IQR阈值(1.5×IQR): {iqr_threshold:.8f}, 跳变数={count_iqr}")
    
    # 方法5: MAD方法（中位数绝对偏差）
    med = np.median(grads)
    mad = np.median([abs(g - med) for g in grads])
    mad_threshold = med + 3 * mad * 1.4826  # 转换为标准差等价
    count_mad = sum(1 for g in grads if g > mad_threshold)
    print(f"   MAD阈值(3×MAD): {mad_threshold:.8f}, 跳变数={count_mad}")
    
    # 3. 阈值比较
    print(f"\n3. 阈值方法比较:")
    print(f"   {'方法':20} {'阈值':15} {'跳变数':8} {'特点':20}")
    print(f"   {'-'*70}")
    print(f"   {'固定阈值':20} {'0.0001000':15} {count_fixed:8} {'简单但需人工调参':20}")
    print(f"   {'95分位数':20} {f'{percentile_95:.7f}':15} {count_p95:8} {'数据驱动，稳健':20}")
    print(f"   {'3σ原则':20} {f'{sigma_3:.7f}':15} {count_3sigma:8} {'统计标准，正态适用':20}")
    print(f"   {'IQR方法':20} {f'{iqr_threshold:.7f}':15} {count_iqr:8} {'非正态适用，稳健':20}")
    print(f"   {'MAD方法':20} {f'{mad_threshold:.7f}':15} {count_mad:8} {'极端值稳健':20}")
    
    # 4. 推荐方案
    print(f"\n4. 推荐阈值方案:")
    
    if abs(skewness) < 0.5 and abs(kurtosis) < 1:
        print(f"   ✓ 数据接近正态分布")
        print(f"   推荐: 3σ原则")
        print(f"   理由: 统计学标准，99.7%置信区间")
    else:
        print(f"   ✗ 数据偏离正态分布")
        print(f"   推荐: IQR或MAD方法")
        print(f"   理由: 对非正态和异常值更稳健")
    
    # 5. 实际跳变验证
    print(f"\n5. 跳变点验证:")
    sigma_3_jumps = [(i+1, grads[i]) for i in range(len(grads)) if grads[i] > sigma_3]
    print(f"   3σ检测到的跳变点:")
    for idx, (neuron, drop) in enumerate(sigma_3_jumps):
        print(f"     神经元#{neuron}: 下降={drop:.8f} ({drop/sigma_3:.1f}x阈值)")
    
    return {
        '3sigma_count': count_3sigma,
        'iqr_count': count_iqr,
        'mad_count': count_mad,
    }

if __name__ == '__main__':
    analyze_threshold_design()
