#!/usr/bin/env python
"""超细粒度连续扫描 - 真正的跳变检测."""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import numpy as np
from pathlib import Path


def load_model(device="cuda"):
    model = AutoModelForCausalLM.from_pretrained(
        '/home/wangsf/maosw/used/model/qwen3_14B',
        torch_dtype=torch.float16,
        device_map=device,
        trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/wangsf/maosw/used/model/qwen3_14B',
        trust_remote_code=True
    )
    return model, tokenizer


def quantize_neuron(weight, neuron_idx, num_bits=2):
    """量化单个神经元（一行）."""
    qmin = -(2 ** (num_bits - 1))
    qmax = 2 ** (num_bits - 1) - 1
    
    row = weight[neuron_idx]
    max_val = row.abs().max()
    
    if max_val > 0:
        scale = max_val / qmax
        q_row = torch.clamp(torch.round(row / scale), qmin, qmax)
        return q_row * scale
    return row.clone()


def get_weight(layer, proj_name):
    """获取指定投影的权重."""
    if proj_name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
        return getattr(layer.self_attn, proj_name).weight
    else:
        return getattr(layer.mlp, proj_name).weight


def continuous_quantization_scan(
    model, tokenizer, sample_text, layer_idx, proj_name='q_proj', num_bits=2, max_neurons=500
):
    """连续扫描量化：逐个神经元量化并测量影响."""
    inputs = tokenizer(sample_text, return_tensors='pt').to('cuda')
    
    layer = model.model.layers[layer_idx]
    weight = get_weight(layer, proj_name)
    
    num_neurons = min(max_neurons, weight.shape[0])
    
    # 获取FP16 baseline
    model.eval()
    with torch.no_grad():
        fp_output = model(**inputs)
        fp_logits = fp_output.logits.float()
    
    original_weight = weight.data.clone()
    
    results = {
        'layer': layer_idx,
        'proj': proj_name,
        'bits': num_bits,
        'neurons_tested': num_neurons,
        'baseline': {
            'logits_mean': fp_logits.mean().item(),
            'logits_std': fp_logits.std().item(),
        },
        'scan': []
    }
    
    for neuron_idx in range(num_neurons):
        quantized_row = quantize_neuron(weight, neuron_idx, num_bits)
        original_row = weight.data[neuron_idx].clone()
        weight.data[neuron_idx] = quantized_row.to(weight.dtype)
        
        model.eval()
        with torch.no_grad():
            q_output = model(**inputs)
            q_logits = q_output.logits.float()
        
        logits_diff = (fp_logits - q_logits).abs()
        cos_sim = (fp_logits * q_logits).sum() / (torch.norm(fp_logits) * torch.norm(q_logits) + 1e-8)
        
        results['scan'].append({
            'neuron_idx': neuron_idx,
            'cosine_similarity': float(cos_sim),
            'logits_error_max': float(logits_diff.max()),
        })
        
        weight.data[neuron_idx] = original_row
        
        if (neuron_idx + 1) % 100 == 0:
            sim = results['scan'][-1]['cosine_similarity']
            print(f"  已量化 {neuron_idx + 1}/{num_neurons}, 相似度={sim:.8f}")
    
    weight.data = original_weight
    return results


def detect_jumps_detailed(scan_data):
    """更精确的跳变检测."""
    sims = [p['cosine_similarity'] for p in scan_data['scan']]
    
    # 计算梯度
    grads = [sims[i-1] - sims[i] for i in range(1, len(sims))]
    
    # 统计特征
    avg_grad = sum(grads) / len(grads)
    std_grad = (sum((g - avg_grad)**2 for g in grads) / len(grads)) ** 0.5
    
    # 3σ阈值
    threshold = avg_grad + 3 * std_grad
    
    jumps = []
    for i, grad in enumerate(grads):
        if grad > threshold:
            jumps.append({
                'neuron': i + 1,
                'similarity_drop': grad,
                'before': sims[i],
                'after': sims[i+1],
                'threshold': threshold,
            })
    
    return {
        'jumps': jumps,
        'statistics': {
            'avg_gradient': avg_grad,
            'std_gradient': std_grad,
            'jump_threshold': threshold,
            'total_neurons': len(sims),
        }
    }


def main():
    print("加载模型...")
    model, tokenizer = load_model()
    
    sample_text = "The capital of France is Paris."
    print(f"测试样本: {sample_text}")
    
    output_dir = './results/continuous_scan'
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 扫描更多神经元
    test_configs = [
        {'layer': 20, 'proj': 'q_proj', 'bits': 2, 'max_neurons': 500},
        {'layer': 25, 'proj': 'q_proj', 'bits': 2, 'max_neurons': 500},
    ]
    
    all_results = {}
    
    for config in test_configs:
        print(f"\n{'='*60}")
        print(f"扫描: Layer {config['layer']}, {config['proj']}, {config['bits']}-bit")
        print(f"神经元数量: {config['max_neurons']}")
        print('='*60)
        
        scan_result = continuous_quantization_scan(
            model, tokenizer, sample_text,
            layer_idx=config['layer'],
            proj_name=config['proj'],
            num_bits=config['bits'],
            max_neurons=config['max_neurons']
        )
        
        key = f"L{config['layer']}_{config['proj']}_{config['bits']}bit_{config['max_neurons']}neurons"
        all_results[key] = scan_result
        
        jump_analysis = detect_jumps_detailed(scan_result)
        
        print(f"\n跳变分析:")
        print(f"  平均梯度: {jump_analysis['statistics']['avg_gradient']:.8f}")
        print(f"  梯度标准差: {jump_analysis['statistics']['std_gradient']:.8f}")
        print(f"  跳变阈值(3σ): {jump_analysis['statistics']['jump_threshold']:.8f}")
        print(f"  发现跳变点: {len(jump_analysis['jumps'])}个")
        
        for jump in jump_analysis['jumps']:
            print(f"    神经元#{jump['neuron']}: 相似度下降={jump['similarity_drop']:.8f}")
        
        scan_result['jump_analysis'] = jump_analysis
        
        with open(f'{output_dir}/{key}.json', 'w') as f:
            json.dump(scan_result, f, indent=2)
    
    with open(f'{output_dir}/summary.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n完成! 结果保存到: {output_dir}")


if __name__ == '__main__':
    main()
