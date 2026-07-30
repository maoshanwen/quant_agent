#!/usr/bin/env python3
"""跨模型 SimuHome 分层难度评测.

对指定模型在 SimuHome L1/L2/L3/L4 上分别评测 score,
验证"任务难度放大量化损伤"是否跨模型成立.

用法:
    # 单模型
    python scripts/eval_cross_model_simuhome.py --model NousResearch/Meta-Llama-3.1-8B-Instruct

    # 多模型队列
    python scripts/eval_cross_model_simuhome.py \
        --models Qwen/Qwen3-14B NousResearch/Meta-Llama-3.1-8B-Instruct google/gemma-2-9b \
        --data-path eval/edge_task/SimuHome/data \
        --output results/cross_model_simuhome.json

    # 量化模型 (需要先量化)
    python scripts/eval_cross_model_simuhome.py \
        --model /path/to/quantized_model \
        --quant-method wsq --bits 2
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_model(model_path: str, device: str = "cuda"):
    """加载 HF 模型 (支持 FP16/AWQ/Atomic-packed 等)."""
    import json
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"Loading model: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 检测量化类型
    config_path = Path(model_path) / "config.json"
    quant_type = None
    if config_path.exists():
        with open(config_path) as f:
            cfg = json.load(f)
        quant_config = cfg.get("quantization_config", {})
        quant_method = quant_config.get("quant_method", "")
        if "awq" in quant_method.lower():
            quant_type = "awq"
    
    # 检测 atomic packed 格式
    is_atomic = (Path(model_path) / "atomic_packed_weights.pt").exists()
    
    if is_atomic:
        # Atomic packed 模型用 quant_agent 内部加载器
        logger.info("Detected atomic packed model, using quant_agent loader...")
        from quant_agent.evaluator.model_loader import load_causal_lm_for_inference
        model = load_causal_lm_for_inference(model_path, device=device)
    elif quant_type == "awq":
        # AWQ 模型需要用 autoawq 加载
        try:
            from awq import AutoAWQForCausalLM
            logger.info("Loading AWQ model with AutoAWQ...")
            model = AutoAWQForCausalLM.from_quantized(
                model_path, trust_remote_code=True, device_map="auto" if device == "cuda" else None,
            )
        except ImportError:
            # fallback: 尝试用 transformers + gptqmodel
            logger.info("AutoAWQ not found, trying transformers with quantization...")
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                device_map="auto" if device == "cuda" else None,
                trust_remote_code=True,
            )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True,
        )
    model.eval()
    
    if device != "cuda" and not is_atomic:
        model = model.to(device)
    
    return model, tokenizer, device


def evaluate_simuhome_stratified(
    model, tokenizer, device, data_path: str, max_samples_per_level: int = 50,
) -> dict:
    """SimuHome 分层难度评测.

    Returns:
        {
            "L1": {"score": float, "action_match": float, "goal_coverage": float, "n": int},
            "L2": {...},
            "L3": {...},
            "L4": {...},
            "overall": {...},
        }
    """
    import re
    import torch

    from edge_task.tasks.simuhome_task import SimuHomeTask
    from quant_agent.data.quant_task_train import (
        SIMUHOME_SYSTEM_PROMPT,
        _build_simuhome_user_msg,
        _build_simuhome_messages,
    )
    from edge_task.tasks import simuhome_task as sim_mod

    task = SimuHomeTask()

    use_chat_template = bool(getattr(tokenizer, "chat_template", None))

    _THINK_RE = re.compile(r"(<think>.*?</think>|<thinking>.*?</thinking>)", re.DOTALL | re.IGNORECASE)

    def _strip_thinking(text: str) -> str:
        return _THINK_RE.sub("", text).strip()

    def _build_prompt(episode: dict) -> tuple[str, str]:
        user_msg = _build_simuhome_user_msg(episode)
        if use_chat_template:
            messages = _build_simuhome_messages(episode, include_assistant=False)
            try:
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                )
            except Exception:
                # Some models (e.g. Gemma) don't support system role;
                # merge system prompt into user message and retry.
                merged = [{"role": "user", "content": f"{SIMUHOME_SYSTEM_PROMPT}\n\n{user_msg}"}]
                prompt = tokenizer.apply_chat_template(
                    merged, tokenize=False, add_generation_prompt=True,
                )
        else:
            prompt = f"{SIMUHOME_SYSTEM_PROMPT}\n\n{user_msg}\nAssistant:"
        return user_msg, prompt

    # 按难度层分别评测
    difficulty_levels = ["L1", "L2", "L3", "L4"]
    results = {}
    all_scores = []
    all_action = []
    all_goal = []

    for level in difficulty_levels:
        logger.info(f"\n{'='*40}")
        logger.info(f"Evaluating difficulty: {level}")
        logger.info(f"{'='*40}")

        try:
            episodes = task.load_data(
                data_path=data_path,
                num_samples=max_samples_per_level * 4,  # 多加载一些, 过滤后可能不够
                query_types=["qt1", "qt2", "qt3"],
                cases=["feasible", "infeasible"],
                difficulty=level,
            )
        except Exception as e:
            logger.warning(f"Failed to load {level} data: {e}")
            results[level] = {"score": 0.0, "action_match": 0.0, "goal_coverage": 0.0, "n": 0}
            continue

        # 过滤到目标数量
        episodes = episodes[:max_samples_per_level]
        if not episodes:
            logger.warning(f"No episodes for {level}")
            results[level] = {"score": 0.0, "action_match": 0.0, "goal_coverage": 0.0, "n": 0}
            continue

        scores = []
        action_scores = []
        goal_scores = []

        for idx, episode in enumerate(episodes, 1):
            user_msg, prompt = _build_prompt(episode)
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

            with torch.no_grad():
                output = model.generate(
                    input_ids, max_new_tokens=256,
                    do_sample=False, temperature=None, top_p=None, top_k=None,
                )
            raw_response = tokenizer.decode(
                output[0][input_ids.shape[1]:], skip_special_tokens=True
            )
            response = _strip_thinking(raw_response)

            predicted = sim_mod._parse_actions(response)
            expected = episode.get("eval", {}).get("required_actions", [])
            goals = episode.get("eval", {}).get("goals", [])
            action_score = sim_mod._match_actions(predicted, expected)
            goal_score = sim_mod._match_goals(predicted, goals)
            score = 1.0 if action_score == 1.0 and goal_score == 1.0 else 0.0

            scores.append(score)
            action_scores.append(action_score)
            goal_scores.append(goal_score)

            if idx % 10 == 0 or idx == len(episodes):
                logger.info(
                    f"  {level} progress: {idx}/{len(episodes)}, "
                    f"score={np.mean(scores):.3f}"
                )

        level_result = {
            "score": float(np.mean(scores)) if scores else 0.0,
            "action_match": float(np.mean(action_scores)) if action_scores else 0.0,
            "goal_coverage": float(np.mean(goal_scores)) if goal_scores else 0.0,
            "n": len(scores),
        }
        results[level] = level_result
        all_scores.extend(scores)
        all_action.extend(action_scores)
        all_goal.extend(goal_scores)

        logger.info(
            f"  {level} result: score={level_result['score']:.3f} "
            f"action={level_result['action_match']:.3f} "
            f"goal={level_result['goal_coverage']:.3f} "
            f"(n={level_result['n']})"
        )

    # Overall
    results["overall"] = {
        "score": float(np.mean(all_scores)) if all_scores else 0.0,
        "action_match": float(np.mean(all_action)) if all_action else 0.0,
        "goal_coverage": float(np.mean(all_goal)) if all_goal else 0.0,
        "n": len(all_scores),
    }

    return results


def main():
    parser = argparse.ArgumentParser(description="跨模型 SimuHome 分层难度评测")
    parser.add_argument(
        "--model", type=str, default=None,
        help="单个模型路径或 HF name",
    )
    parser.add_argument(
        "--models", nargs="+", default=None,
        help="多个模型路径",
    )
    parser.add_argument(
        "--data-path", type=str,
        default="eval/edge_task/SimuHome/data",
        help="SimuHome 数据目录",
    )
    parser.add_argument(
        "--max-samples-per-level", type=int, default=30,
        help="每个难度层最大样本数",
    )
    parser.add_argument(
        "--output", type=str, default="results/cross_model_simuhome.json",
        help="输出 JSON 路径",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="运行设备 (cuda / cpu / mps)",
    )
    args = parser.parse_args()

    # 收集模型列表
    models = []
    if args.models:
        models = args.models
    elif args.model:
        models = [args.model]
    else:
        logger.error("Must specify --model or --models")
        return

    all_results = {}

    for model_path in models:
        model_name = Path(model_path).name
        logger.info(f"\n{'#'*60}")
        logger.info(f"Model: {model_name}")
        logger.info(f"{'#'*60}")

        t0 = time.time()

        model, tokenizer, device = load_model(model_path, args.device)

        results = evaluate_simuhome_stratified(
            model, tokenizer, device,
            data_path=args.data_path,
            max_samples_per_level=args.max_samples_per_level,
        )

        elapsed = time.time() - t0
        results["model"] = model_path
        results["model_name"] = model_name
        results["elapsed_seconds"] = elapsed

        all_results[model_name] = results

        logger.info(f"\n{model_name} SimuHome stratified results:")
        for level in ["L1", "L2", "L3", "L4", "overall"]:
            if level in results:
                r = results[level]
                logger.info(f"  {level}: score={r['score']:.3f} (n={r['n']})")

        # 释放模型
        del model, tokenizer
        import torch
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # 保存
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    logger.info(f"\nResults saved to {output_path}")

    # 打印汇总表
    print("\n" + "=" * 70)
    print("CROSS-MODEL SIMUHOME STRATIFIED RESULTS")
    print("=" * 70)
    print(f"{'Model':<30} {'L1':>8} {'L2':>8} {'L3':>8} {'L4':>8} {'Overall':>8}")
    print("-" * 70)
    for model_name, results in all_results.items():
        row = f"{model_name:<30}"
        for level in ["L1", "L2", "L3", "L4", "overall"]:
            score = results.get(level, {}).get("score", 0.0)
            row += f" {score:>8.3f}"
        print(row)
    print("=" * 70)


if __name__ == "__main__":
    main()
