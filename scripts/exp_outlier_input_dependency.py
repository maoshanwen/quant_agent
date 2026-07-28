#!/usr/bin/env python3
"""
实验：验证异常神经元是输入依赖的，而非通道固有属性。

方法：
1. 将 wikitext2 分成 N 个不重叠的 chunk（模拟不同输入分布）
2. 对每个 chunk，检测每层的异常神经元（激活幅值 > mean + 3*std）
3. 计算不同 chunk 之间异常神经元的重合度

预期：重合度低，证明异常是输入依赖的。
"""

import torch
import json
import numpy as np
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/home/wangsf/maosw/used/model/qwen3_14B"
CACHE_DIR = "/home/wangsf/.cache/huggingface"
OUTPUT_PATH = "/home/wangsf/quant_agent_results/outlier_input_dependency.json"
N_CHUNKS = 5  # 分成 5 个 chunk
SEQ_LEN = 512
TOP_K = 50  # 每层取 top-k 异常神经元

import os as _os
PROJECT_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WIKI_RAW = _os.path.join(PROJECT_ROOT, "eval", "general", "wikitext2", "raw")
SIMUHOME_BENCH = _os.path.join(PROJECT_ROOT, "eval", "edge_task", "SimuHome", "data", "benchmark")


def load_model(model_path=MODEL_PATH):
    print(f"Loading model: {model_path} ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="cuda",
        cache_dir=CACHE_DIR,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir=CACHE_DIR)
    return model, tokenizer


def load_different_datasets():
    """加载不同数据集的样本，验证异常神经元的输入依赖性。"""
    import os
    import json
    
    datasets = {}
    
    # 1. wikitext2（维基百科文章）
    wiki_path = WIKI_RAW
    wiki_texts = []
    for split in ["train.txt", "valid.txt"]:
        fpath = os.path.join(wiki_path, split)
        if os.path.exists(fpath):
            with open(fpath, "r") as f:
                for line in f:
                    line = line.strip()
                    if len(line) > 50:  # 取较长的文章
                        wiki_texts.append(line)
    datasets["wikitext2"] = wiki_texts[:100]  # 取前 100 篇
    
    # 2. SimuHome（智能家居对话指令）
    simuhome_path = SIMUHOME_BENCH
    simuhome_texts = []
    if os.path.exists(simuhome_path):
        for fname in os.listdir(simuhome_path)[:50]:  # 取前 50 个任务
            if fname.endswith(".json"):
                fpath = os.path.join(simuhome_path, fname)
                with open(fpath, "r") as f:
                    data = json.load(f)
                    # 提取任务指令（query 字段为字符串）
                    q = data.get("query")
                    if isinstance(q, str) and len(q) > 20:
                        simuhome_texts.append(q)
    datasets["simuhome"] = simuhome_texts[:100]
    
    # 3. 混合文本（用不同风格的文本）
    mixed_texts = [
        "The quick brown fox jumps over the lazy dog. " * 20,
        "In a hole in the ground there lived a hobbit. " * 20,
        "It was the best of times, it was the worst of times. " * 20,
        "Call me Ishmael. Some years ago. " * 20,
        "Happy families are all alike. " * 20,
    ]
    datasets["mixed"] = mixed_texts
    
    print(f"Loaded {len(datasets)} different datasets:")
    for name, texts in datasets.items():
        print(f"  {name}: {len(texts)} samples")
    
    return datasets


def detect_outlier_neurons(model, tokenizer, text, layer_idx=0):
    """
    对给定文本，检测指定层的异常神经元。
    异常定义：激活幅值 > mean + 3*std（按神经元维度）。
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    
    activations = {}
    
    def hook_fn(module, input, output):
        # output: (batch, seq, hidden)
        act = output[0] if isinstance(output, tuple) else output
        activations["act"] = act.detach().cpu()
    
    # 注册 hook
    layer = model.model.layers[layer_idx]
    handle = layer.register_forward_hook(hook_fn)
    
    with torch.no_grad():
        model(**inputs)
    
    handle.remove()
    
    act = activations["act"]  # (1, seq, hidden)
    # 按神经元维度统计（先展平 batch 和 seq 维度）
    act_flat = act.reshape(-1, act.shape[-1])  # (batch*seq, hidden)
    mean_per_neuron = act_flat.mean(dim=0)  # (hidden,)
    std_per_neuron = act_flat.std(dim=0)
    
    # 异常阈值：mean + 3*std
    threshold = mean_per_neuron + 3 * std_per_neuron
    
    # 取 top-k 最大激活的神经元
    max_act_per_neuron = act_flat.abs().max(dim=0)[0]  # (hidden,)
    top_k_indices = torch.topk(max_act_per_neuron, min(TOP_K, max_act_per_neuron.shape[0]))[1]
    
    return set(top_k_indices.cpu().numpy().tolist())


def compute_overlap(set_a, set_b):
    """计算两个集合的 Jaccard 相似度。"""
    if len(set_a) == 0 or len(set_b) == 0:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union


def main():
    global TOP_K
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--layers", default="6,33,39")
    ap.add_argument("--output", default=OUTPUT_PATH)
    ap.add_argument("--top-k", type=int, default=TOP_K)
    args = ap.parse_args()

    TOP_K = args.top_k

    model, tokenizer = load_model(args.model)
    datasets = load_different_datasets()

    # 选 3 个代表性层（默认 L6/L33/L39 对应 Qwen3-14B；其他模型请按层数调整）
    target_layers = [int(x) for x in args.layers.split(",") if x.strip()]
    
    results = {
        "model": args.model,
        "datasets": list(datasets.keys()),
        "top_k": TOP_K,
        "target_layers": target_layers,
        "layers": {}
    }
    
    for layer_idx in target_layers:
        print(f"\n=== Layer {layer_idx} ===")
        outlier_sets = {}
        for ds_name, texts in datasets.items():
            # 拼接该数据集的所有文本
            combined = " ".join(texts[:20])  # 取前 20 个样本
            outliers = detect_outlier_neurons(model, tokenizer, combined, layer_idx)
            outlier_sets[ds_name] = outliers
            print(f"  {ds_name}: {len(outliers)} outlier neurons")
        
        # 计算不同数据集之间的重合度
        overlaps = []
        ds_names = list(outlier_sets.keys())
        for i in range(len(ds_names)):
            for j in range(i + 1, len(ds_names)):
                overlap = compute_overlap(outlier_sets[ds_names[i]], outlier_sets[ds_names[j]])
                overlaps.append(overlap)
                print(f"  {ds_names[i]} vs {ds_names[j]}: Jaccard = {overlap:.3f}")
        
        avg_overlap = np.mean(overlaps)
        print(f"  Average cross-dataset overlap: {avg_overlap:.3f}")
        
        results["layers"][str(layer_idx)] = {
            "n_outliers_per_dataset": {k: len(v) for k, v in outlier_sets.items()},
            "pairwise_overlaps": overlaps,
            "avg_overlap": float(avg_overlap),
        }
    
    # 保存
    out_path = args.output
    _os.makedirs(_os.path.dirname(_os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")
    
    # 打印总结
    print("\n=== 总结 ===")
    for layer_idx in target_layers:
        avg = results["layers"][str(layer_idx)]["avg_overlap"]
        print(f"Layer {layer_idx}: 不同数据集的异常神经元平均重合度 = {avg:.1%}")
    print("\n预期：跨数据集重合度低，证明异常是输入依赖的，而非通道固有属性。")


if __name__ == "__main__":
    main()
