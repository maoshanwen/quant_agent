#!/usr/bin/env python
"""单样本链式追踪 - 完整追踪KV Cache、激活、权重、输出的量化影响."""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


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


def quantize_weight(weight, num_bits=2):
    """量化权重（per-neuron量化）."""
    qmin = -(2 ** (num_bits - 1))
    qmax = 2 ** (num_bits - 1) - 1
    weight_quant = weight.clone().float()
    
    for neuron_idx in range(weight.shape[0]):
        row = weight[neuron_idx]
        max_val = row.abs().max()
        if max_val > 0:
            scale = max_val / qmax
            q_row = torch.clamp(torch.round(row / scale), qmin, qmax)
            weight_quant[neuron_idx] = q_row * scale
    return weight_quant


def trace_single_sample(model, tokenizer, sample_text, quant_bits=2, quant_layers=None):
    """对单个样本进行完整链式追踪."""
    if quant_layers is None:
        quant_layers = []
    
    inputs = tokenizer(sample_text, return_tensors='pt').to('cuda')
    
    # 先获取FP16 baseline
    model.eval()
    with torch.no_grad():
        fp_outputs = model(**inputs, output_hidden_states=True)
        fp_hidden_states = fp_outputs.hidden_states
        fp_kv = fp_outputs.past_key_values
    
    # 逐层量化并收集差异
    layer_data = {}
    kv_data = {}
    
    for layer_idx in range(len(model.model.layers)):
        layer = model.model.layers[layer_idx]
        
        # 保存当前层的原始权重
        orig_weights = {
            'q_proj': layer.self_attn.q_proj.weight.data.clone(),
            'k_proj': layer.self_attn.k_proj.weight.data.clone(),
            'v_proj': layer.self_attn.v_proj.weight.data.clone(),
            'o_proj': layer.self_attn.o_proj.weight.data.clone(),
            'gate_proj': layer.mlp.gate_proj.weight.data.clone(),
            'up_proj': layer.mlp.up_proj.weight.data.clone(),
        }
        
        # 分析FP16激活
        fp_input = fp_hidden_states[layer_idx]
        fp_output = fp_hidden_states[layer_idx + 1]
        
        fp_input_flat = fp_input.flatten().float()
        fp_output_flat = fp_output.flatten().float()
        
        # 如果是量化层，量化并重新前向传播
        if layer_idx in quant_layers:
            # 量化attention投影
            for proj_name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
                weight = getattr(layer.self_attn, proj_name).weight
                weight_quant = quantize_weight(weight, quant_bits)
                getattr(layer.self_attn, proj_name).weight.data = weight_quant.to(weight.dtype)

            # 量化MLP投影
            for proj_name in ['gate_proj', 'up_proj']:
                weight = getattr(layer.mlp, proj_name).weight
                weight_quant = quantize_weight(weight, quant_bits)
                getattr(layer.mlp, proj_name).weight.data = weight_quant.to(weight.dtype)
            
            for proj_name in ['gate_proj', 'up_proj']:
                weight = getattr(layer.mlp, proj_name).weight
                weight_quant = quantize_weight(weight, quant_bits)
                getattr(layer.mlp, proj_name).weight.data = weight_quant.to(weight.dtype)
            
            # 重新前向传播获取量化后的输出
            with torch.no_grad():
                q_outputs = model(**inputs, output_hidden_states=True)
                q_hidden_states = q_outputs.hidden_states
                q_kv = q_outputs.past_key_values
            
            q_input = q_hidden_states[layer_idx]
            q_output = q_hidden_states[layer_idx + 1]
            
            q_input_flat = q_input.flatten().float()
            q_output_flat = q_output.flatten().float()
            
            # 计算量化误差
            input_error = (fp_input - q_input).abs().float()
            output_error = (fp_output - q_output).abs().float()
        else:
            q_input_flat = None
            q_output_flat = None
            input_error = None
            output_error = None
        
        # 收集层数据
        layer_info = {
            'input_fp16': {
                'mean': fp_input_flat.mean().item(),
                'std': fp_input_flat.std().item(),
                'min': fp_input_flat.min().item(),
                'max': fp_input_flat.max().item(),
                'p99': torch.quantile(fp_input_flat.abs(), 0.99).item(),
                'p999': torch.quantile(fp_input_flat.abs(), 0.999).item(),
            },
            'output_fp16': {
                'mean': fp_output_flat.mean().item(),
                'std': fp_output_flat.std().item(),
                'min': fp_output_flat.min().item(),
                'max': fp_output_flat.max().item(),
                'p99': torch.quantile(fp_output_flat.abs(), 0.99).item(),
                'p999': torch.quantile(fp_output_flat.abs(), 0.999).item(),
            },
            'is_quantized': layer_idx in quant_layers,
        }
        
        if layer_idx in quant_layers:
            layer_info['input_quant'] = {
                'mean': q_input_flat.mean().item(),
                'max': q_input_flat.max().item(),
                'p999': torch.quantile(q_input_flat.abs(), 0.999).item(),
            }
            layer_info['output_quant'] = {
                'mean': q_output_flat.mean().item(),
                'max': q_output_flat.max().item(),
                'p999': torch.quantile(q_output_flat.abs(), 0.999).item(),
            }
            layer_info['input_error'] = {
                'mean': input_error.mean().item(),
                'max': input_error.max().item(),
                'p999': torch.quantile(input_error, 0.999).item(),
            }
            layer_info['output_error'] = {
                'mean': output_error.mean().item(),
                'max': output_error.max().item(),
                'p999': torch.quantile(output_error, 0.999).item(),
            }
        
        layer_data[layer_idx] = layer_info
        
        # 收集KV cache数据
        if fp_kv is not None:
            fp_layer_cache = fp_kv.layers[layer_idx]
            fp_keys = fp_layer_cache.keys
            fp_values = fp_layer_cache.values
            
            fp_key_flat = fp_keys.flatten().float()
            fp_val_flat = fp_values.flatten().float()
            
            kv_info = {
                'key_fp16': {
                    'mean': fp_key_flat.mean().item(),
                    'std': fp_key_flat.std().item(),
                    'max': fp_key_flat.abs().max().item(),
                    'p999': torch.quantile(fp_key_flat.abs(), 0.999).item(),
                },
                'value_fp16': {
                    'mean': fp_val_flat.mean().item(),
                    'std': fp_val_flat.std().item(),
                    'max': fp_val_flat.abs().max().item(),
                    'p999': torch.quantile(fp_val_flat.abs(), 0.999).item(),
                }
            }
            
            if layer_idx in quant_layers and q_kv is not None:
                q_layer_cache = q_kv.layers[layer_idx]
                q_keys = q_layer_cache.keys
                q_values = q_layer_cache.values
                
                q_key_flat = q_keys.flatten().float()
                q_val_flat = q_values.flatten().float()
                
                kv_info['key_quant'] = {
                    'mean': q_key_flat.mean().item(),
                    'max': q_key_flat.abs().max().item(),
                }
                kv_info['value_quant'] = {
                    'mean': q_val_flat.mean().item(),
                    'max': q_val_flat.abs().max().item(),
                }
                
                # KV误差
                key_error = (fp_keys - q_keys).abs().float()
                val_error = (fp_values - q_values).abs().float()
                
                kv_info['key_error'] = {
                    'mean': key_error.mean().item(),
                    'max': key_error.max().item(),
                }
                kv_info['value_error'] = {
                    'mean': val_error.mean().item(),
                    'max': val_error.max().item(),
                }
            
            kv_data[layer_idx] = kv_info
        
        # 恢复权重
        for proj_name, weight in orig_weights.items():
            if proj_name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                getattr(layer.self_attn, proj_name).weight.data = weight
            else:
                getattr(layer.mlp, proj_name).weight.data = weight
        
        # 清理GPU缓存
        torch.cuda.empty_cache()
    
    return {
        'layers': layer_data,
        'kv_cache': kv_data,
        'sample': sample_text,
        'quant_bits': quant_bits,
        'quant_layers': quant_layers,
    }


def visualize_chain_trace(trace_data, output_dir):
    """可视化链式追踪结果."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    num_layers = len(trace_data['layers'])
    layers = list(range(num_layers))
    quant_layers = trace_data['quant_layers']
    quant_bits = trace_data['quant_bits']
    
    # 图1: 激活值分布趋势
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    input_maxs = [trace_data['layers'][i]['input_fp16']['max'] for i in layers]
    input_p999s = [trace_data['layers'][i]['input_fp16']['p999'] for i in layers]
    
    axes[0, 0].plot(layers, input_maxs, 'r-', label='Max', linewidth=2)
    axes[0, 0].plot(layers, input_p999s, 'b-', label='99.9%ile', linewidth=2)
    for ql in quant_layers:
        axes[0, 0].axvline(x=ql, color='orange', linestyle='--', alpha=0.7, linewidth=2)
    axes[0, 0].set_xlabel('Layer', fontsize=12)
    axes[0, 0].set_ylabel('Activation Value', fontsize=12)
    axes[0, 0].set_title('Input Activation Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_yscale('log')
    
    output_maxs = [trace_data['layers'][i]['output_fp16']['max'] for i in layers]
    output_p999s = [trace_data['layers'][i]['output_fp16']['p999'] for i in layers]
    
    axes[0, 1].plot(layers, output_maxs, 'r-', label='Max', linewidth=2)
    axes[0, 1].plot(layers, output_p999s, 'b-', label='99.9%ile', linewidth=2)
    for ql in quant_layers:
        axes[0, 1].axvline(x=ql, color='orange', linestyle='--', alpha=0.7, linewidth=2)
    axes[0, 1].set_xlabel('Layer', fontsize=12)
    axes[0, 1].set_ylabel('Activation Value', fontsize=12)
    axes[0, 1].set_title('Output Activation Distribution', fontsize=14, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_yscale('log')
    
    outlier_ratios = [
        trace_data['layers'][i]['input_fp16']['max'] / (trace_data['layers'][i]['input_fp16']['p999'] + 1e-8)
        for i in layers
    ]
    
    axes[1, 0].plot(layers, outlier_ratios, 'g-', linewidth=2)
    for ql in quant_layers:
        axes[1, 0].axvline(x=ql, color='orange', linestyle='--', alpha=0.7, linewidth=2)
    axes[1, 0].set_xlabel('Layer', fontsize=12)
    axes[1, 0].set_ylabel('Outlier Ratio (max/99.9%ile)', fontsize=12)
    axes[1, 0].set_title('Activation Outlier Ratio', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # KV cache分析
    if trace_data['kv_cache']:
        key_p999s = [trace_data['kv_cache'][i]['key_fp16']['p999'] for i in layers]
        val_p999s = [trace_data['kv_cache'][i]['value_fp16']['p999'] for i in layers]
        
        axes[1, 1].plot(layers, key_p999s, 'b-', label='Key 99.9%ile', linewidth=2)
        axes[1, 1].plot(layers, val_p999s, 'r-', label='Value 99.9%ile', linewidth=2)
        for ql in quant_layers:
            axes[1, 1].axvline(x=ql, color='orange', linestyle='--', alpha=0.7, linewidth=2)
        axes[1, 1].set_xlabel('Layer', fontsize=12)
        axes[1, 1].set_ylabel('KV Cache Value', fontsize=12)
        axes[1, 1].set_title('KV Cache Distribution', fontsize=14, fontweight='bold')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/activation_distribution.png', dpi=150, bbox_inches='tight')
    print(f"保存: {output_dir}/activation_distribution.png")
    plt.close()
    
    # 图2: KV Cache热力图
    if trace_data['kv_cache']:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        key_data = []
        for i in layers:
            layer = trace_data['kv_cache'][i]['key_fp16']
            key_data.append([layer['p999'], layer['max']])
        
        im0 = axes[0].imshow(np.array(key_data).T, aspect='auto', cmap='viridis')
        axes[0].set_yticks([0, 1])
        axes[0].set_yticklabels(['99.9%ile', 'Max'])
        axes[0].set_xlabel('Layer', fontsize=12)
        axes[0].set_title('Key Cache Distribution', fontsize=14, fontweight='bold')
        plt.colorbar(im0, ax=axes[0])
        
        val_data = []
        for i in layers:
            layer = trace_data['kv_cache'][i]['value_fp16']
            val_data.append([layer['p999'], layer['max']])
        
        im1 = axes[1].imshow(np.array(val_data).T, aspect='auto', cmap='viridis')
        axes[1].set_yticks([0, 1])
        axes[1].set_yticklabels(['99.9%ile', 'Max'])
        axes[1].set_xlabel('Layer', fontsize=12)
        axes[1].set_title('Value Cache Distribution', fontsize=14, fontweight='bold')
        plt.colorbar(im1, ax=axes[1])
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/kv_cache_heatmap.png', dpi=150, bbox_inches='tight')
        print(f"保存: {output_dir}/kv_cache_heatmap.png")
        plt.close()
    
    # 图3: 量化层误差分析
    if quant_layers:
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # 激活误差
        for ql in quant_layers:
            if 'input_error' in trace_data['layers'][ql]:
                err = trace_data['layers'][ql]['output_error']
                axes[0].bar(f'L{ql}', err['max'], alpha=0.7, label=f'L{ql}' if ql == quant_layers[0] else '')
        
        axes[0].set_ylabel('Max Error', fontsize=12)
        axes[0].set_title(f'Output Activation Error at Quantized Layers ({quant_bits}-bit)', fontsize=14, fontweight='bold')
        axes[0].set_yscale('log')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # KV误差
        if trace_data['kv_cache']:
            for ql in quant_layers:
                if 'key_error' in trace_data['kv_cache'][ql]:
                    k_err = trace_data['kv_cache'][ql]['key_error']['max']
                    v_err = trace_data['kv_cache'][ql]['value_error']['max']
                    axes[1].bar(f'L{ql}_K', k_err, alpha=0.7)
                    axes[1].bar(f'L{ql}_V', v_err, alpha=0.7)
        
        axes[1].set_ylabel('Max Error', fontsize=12)
        axes[1].set_title('KV Cache Error at Quantized Layers', fontsize=14, fontweight='bold')
        axes[1].set_yscale('log')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/quantization_error.png', dpi=150, bbox_inches='tight')
        print(f"保存: {output_dir}/quantization_error.png")
        plt.close()


def main():
    print("加载模型...")
    model, tokenizer = load_model()
    
    sample_text = "The capital of France is Paris, which is known for the Eiffel Tower and beautiful cuisine."
    
    print(f"\n测试样本: {sample_text}")
    print(f"Token数量: {len(tokenizer(sample_text)['input_ids'])}")
    
    output_dir = './results/chain_trace'
    
    test_scenarios = [
        {'bits': 2, 'layers': [10, 20, 25, 30], 'name': '2bit_specific'},
        {'bits': 4, 'layers': [10, 20, 25, 30], 'name': '4bit_specific'},
    ]
    
    for scenario in test_scenarios:
        print(f"\n{'='*60}")
        print(f"测试: {scenario['name']}, {scenario['bits']}-bit, 层{scenario['layers']}")
        
        trace_data = trace_single_sample(
            model, tokenizer, sample_text,
            quant_bits=scenario['bits'],
            quant_layers=scenario['layers']
        )
        
        scenario_dir = f'{output_dir}/{scenario["name"]}'
        Path(scenario_dir).mkdir(parents=True, exist_ok=True)
        
        with open(f'{scenario_dir}/trace_data.json', 'w') as f:
            json.dump(trace_data, f, indent=2)
        
        print(f"数据保存: {scenario_dir}/trace_data.json")
        
        visualize_chain_trace(trace_data, scenario_dir)
    
    print(f"\n完成! 结果目录: {output_dir}")


if __name__ == '__main__':
    main()
