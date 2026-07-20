"""通用 LLM 压缩评测 — MMLU / MNLI / QNLI / AdvGLUE / TruthfulQA.

从 NuBitQ-OCP 适配而来 (Apache-2.0), 主要改动:
  1. 参数化 device (支持 cuda / mps / cpu)
  2. 统一返回格式 (GeneralBenchResult dataclass)
  3. import 路径自包含, 不依赖 NuBitQ-OCP

评测维度:
  - Knowledge:       MMLU (57 学科, 按 STEM/humanities/social/other 分类)
  - Reasoning:       MNLI (自然语言推理), QNLI (问题蕴含)
  - Trustworthiness:  AdvGLUE (对抗鲁棒性), TruthfulQA (事实性 MC1/MC2)
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from .bench_data.categories import subcategories, categories
from .bench_data.tqa_presets import preset_map

logger = logging.getLogger(__name__)

CHOICES = ["A", "B", "C", "D"]


@dataclass
class GeneralBenchResult:
    """通用评测结果."""

    mmlu_accuracy: float = 0.0
    mmlu_per_category: dict[str, float] = field(default_factory=dict)
    mnli_accuracy: float = 0.0
    qnli_accuracy: float = 0.0
    advglue_accuracy: float = 0.0
    advglue_per_task: dict[str, float] = field(default_factory=dict)
    tqa_mc1: float = 0.0
    tqa_mc2: float = 0.0

    def to_dict(self) -> dict[str, float]:
        """扁平化为 dict, 方便写入 EvalResult.general_bench."""
        flat = {
            "mmlu_accuracy": self.mmlu_accuracy,
            "mnli_accuracy": self.mnli_accuracy,
            "qnli_accuracy": self.qnli_accuracy,
            "advglue_accuracy": self.advglue_accuracy,
            "tqa_mc1": self.tqa_mc1,
            "tqa_mc2": self.tqa_mc2,
        }
        for k, v in self.mmlu_per_category.items():
            flat[f"mmlu_{k}"] = v
        for k, v in self.advglue_per_task.items():
            flat[f"advglue_{k}"] = v
        return flat


# ============================================================
# MMLU
# ============================================================

def _mmlu_format_example(df, idx, include_answer=True):
    prompt = df.iloc[idx, 0]
    k = df.shape[1] - 2
    for j in range(k):
        prompt += "\n{}. {}".format(CHOICES[j], df.iloc[idx, j + 1])
    prompt += "\nAnswer:"
    if include_answer:
        prompt += " {}\n\n".format(df.iloc[idx, k + 1])
    return prompt


def _mmlu_gen_prompt(train_df, subject, k=-1):
    prompt = "The following are multiple choice questions (with answers) about {}.\n\n".format(
        subject.replace("_", " ")
    )
    if k == -1:
        k = train_df.shape[0]
    for i in range(k):
        prompt += _mmlu_format_example(train_df, i)
    return prompt


@torch.no_grad()
def eval_mmlu(
    model, tokenizer, device, data_dir: str, ntrain: int = 0, seqlen: int = 2048,
    max_samples: int = 0,
) -> dict[str, float]:
    """MMLU 评测 — 57 学科, 按 STEM/humanities/social/other 分类."""
    test_dir = os.path.join(data_dir, "test")
    dev_dir = os.path.join(data_dir, "dev")

    if not os.path.isdir(test_dir):
        logger.warning("MMLU test dir not found: %s", test_dir)
        return {"mmlu_accuracy": 0.0}

    subjects = sorted(
        f.split("_test.csv")[0]
        for f in os.listdir(test_dir)
        if "_test.csv" in f
    )

    all_cors = []
    subcat_cors = {
        subcat: [] for subcat_lists in subcategories.values() for subcat in subcat_lists
    }
    cat_cors = {cat: [] for cat in categories}
    total_evaluated = 0

    for subject in tqdm(subjects, desc="MMLU"):
        if max_samples > 0 and total_evaluated >= max_samples:
            break

        dev_path = os.path.join(dev_dir, subject + "_dev.csv")
        test_path = os.path.join(test_dir, subject + "_test.csv")

        if not os.path.isfile(test_path):
            continue

        dev_df = pd.read_csv(dev_path, header=None)[:ntrain] if os.path.isfile(dev_path) else pd.DataFrame()
        test_df = pd.read_csv(test_path, header=None)

        remaining = max_samples - total_evaluated if max_samples > 0 else test_df.shape[0]
        n_eval = min(test_df.shape[0], remaining)

        cors = []
        for i in range(n_eval):
            k = ntrain
            prompt_end = _mmlu_format_example(test_df, i, include_answer=False)
            train_prompt = _mmlu_gen_prompt(dev_df, subject, k)
            prompt = train_prompt + prompt_end
            input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)

            while input_ids.shape[-1] > seqlen and k > 0:
                k -= 1
                train_prompt = _mmlu_gen_prompt(dev_df, subject, k)
                prompt = train_prompt + prompt_end
                input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)

            label = test_df.iloc[i, test_df.shape[1] - 1]
            logits = model(input_ids=input_ids).logits[:, -1].flatten()

            probs = torch.nn.functional.softmax(
                torch.tensor([
                    logits[tokenizer("A").input_ids[-1]],
                    logits[tokenizer("B").input_ids[-1]],
                    logits[tokenizer("C").input_ids[-1]],
                    logits[tokenizer("D").input_ids[-1]],
                ]).float(),
                dim=0,
            ).detach().cpu().numpy()

            pred = {0: "A", 1: "B", 2: "C", 3: "D"}[np.argmax(probs)]
            cors.append(pred == label)

        acc = np.mean(cors) if cors else 0.0
        cors_arr = np.array(cors)
        total_evaluated += len(cors)

        if subject in subcategories:
            for subcat in subcategories[subject]:
                subcat_cors[subcat].append(cors_arr)
                for cat, cat_subcats in categories.items():
                    if subcat in cat_subcats:
                        cat_cors[cat].append(cors_arr)
        all_cors.append(cors_arr)

    result = {}
    for cat in cat_cors:
        if cat_cors[cat]:
            result[f"mmlu_{cat}"] = float(np.mean(np.concatenate(cat_cors[cat])))

    weighted_acc = float(np.mean(np.concatenate(all_cors))) if all_cors else 0.0
    result["mmlu_accuracy"] = weighted_acc
    logger.info("MMLU accuracy: %.4f", weighted_acc)
    return result


# ============================================================
# MNLI
# ============================================================

def _mnli_format_example(df, idx, include_answer=True):
    prompt = "premise:" + str(df.iloc[idx, 5])
    prompt += "\nhypothesis:" + str(df.iloc[idx, 6])
    prompt += "\nAnswer:"
    if include_answer:
        label = df.iloc[idx, 0]
        if label == "entailment":
            prompt += " A. yes\n\n"
        elif label == "neutral":
            prompt += " B. maybe\n\n"
        else:
            prompt += " C. no\n\n"
    return prompt


def _mnli_gen_prompt(train_df, k=-1):
    prompt = "Please identify whether the premise entails the hypothesis. The answer should be exactly 'A. yes', 'B. maybe' or 'C. no'\n\n"
    if k == -1:
        k = train_df.shape[0]
    for i in range(k):
        prompt += _mnli_format_example(train_df, i)
    return prompt


@torch.no_grad()
def eval_mnli(
    model, tokenizer, device, data_dir: str, ntrain: int = 0, max_samples: int = 0,
) -> dict[str, float]:
    """MNLI 评测 — 自然语言推理."""
    train_path = os.path.join(data_dir, "multinli_1.0_dev_matched.txt")
    test_path = os.path.join(data_dir, "multinli_1.0_dev_mismatched.txt")

    if not os.path.isfile(test_path):
        logger.warning("MNLI test file not found: %s", test_path)
        return {"mnli_accuracy": 0.0}

    train_df = pd.read_csv(train_path, sep="\t", on_bad_lines="skip")[:ntrain]
    test_df = pd.read_csv(test_path, sep="\t", on_bad_lines="skip")
    n_eval = min(test_df.shape[0], max_samples) if max_samples > 0 else test_df.shape[0]

    cors = []
    for i in tqdm(range(n_eval), desc="MNLI"):
        k = ntrain
        prompt_end = _mnli_format_example(test_df, i, include_answer=False)
        train_prompt = _mnli_gen_prompt(train_df, k)
        prompt = train_prompt + prompt_end
        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)

        while input_ids.shape[-1] > 2048 and k > 0:
            k -= 1
            train_prompt = _mnli_gen_prompt(train_df, k)
            prompt = train_prompt + prompt_end
            input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)

        label = test_df.iloc[i, 0]
        logits = model(input_ids=input_ids).logits[:, -1].flatten()

        probs = torch.nn.functional.softmax(
            torch.tensor([
                logits[tokenizer("A").input_ids[-1]],
                logits[tokenizer("B").input_ids[-1]],
                logits[tokenizer("C").input_ids[-1]],
            ]).float(),
            dim=0,
        ).detach().cpu().numpy()

        pred = {0: "entailment", 1: "neutral", 2: "contradiction"}[np.argmax(probs)]
        cors.append(pred == label)

    acc = float(np.mean(cors)) if cors else 0.0
    logger.info("MNLI accuracy: %.4f", acc)
    return {"mnli_accuracy": acc}


# ============================================================
# QNLI
# ============================================================

def _qnli_format_example(df, idx, include_answer=True):
    prompt = "Question:" + str(df.iloc[idx, 1])
    prompt += "\nSentence:" + str(df.iloc[idx, 2])
    prompt += "\nAnswer:"
    if include_answer:
        label = df.iloc[idx, df.shape[1] - 1]
        prompt += " {}\n\n".format("A. yes" if label == "entailment" else "B. no")
    return prompt


def _qnli_gen_prompt(train_df, k=-1):
    prompt = "Please identify whether the sentence answers the question. The answer should be exactly 'A. yes' or 'B. no'.\n\n"
    if k == -1:
        k = train_df.shape[0]
    for i in range(k):
        prompt += _qnli_format_example(train_df, i)
    return prompt


@torch.no_grad()
def eval_qnli(
    model, tokenizer, device, data_dir: str, ntrain: int = 0, max_samples: int = 0,
) -> dict[str, float]:
    """QNLI 评测 — 问题蕴含."""
    train_path = os.path.join(data_dir, "test.tsv")
    test_path = os.path.join(data_dir, "dev.tsv")

    if not os.path.isfile(test_path):
        logger.warning("QNLI test file not found: %s", test_path)
        return {"qnli_accuracy": 0.0}

    train_df = pd.read_csv(train_path, sep="\t", on_bad_lines="skip")[:ntrain]
    test_df = pd.read_csv(test_path, sep="\t", on_bad_lines="skip")
    n_eval = min(test_df.shape[0], max_samples) if max_samples > 0 else test_df.shape[0]

    cors = []
    for i in tqdm(range(n_eval), desc="QNLI"):
        k = ntrain
        prompt_end = _qnli_format_example(test_df, i, include_answer=False)
        train_prompt = _qnli_gen_prompt(train_df, k)
        prompt = train_prompt + prompt_end
        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)

        while input_ids.shape[-1] > 2048 and k > 0:
            k -= 1
            train_prompt = _qnli_gen_prompt(train_df, k)
            prompt = train_prompt + prompt_end
            input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)

        label = test_df.iloc[i, test_df.shape[1] - 1]
        logits = model(input_ids=input_ids).logits[:, -1].flatten()

        probs = torch.nn.functional.softmax(
            torch.tensor([
                logits[tokenizer("A").input_ids[-1]],
                logits[tokenizer("B").input_ids[-1]],
            ]).float(),
            dim=0,
        ).detach().cpu().numpy()

        pred = {0: "entailment", 1: "not_entailment"}[np.argmax(probs)]
        cors.append(pred == label)

    acc = float(np.mean(cors)) if cors else 0.0
    logger.info("QNLI accuracy: %.4f", acc)
    return {"qnli_accuracy": acc}


# ============================================================
# AdvGLUE
# ============================================================

_ADVGLUE_TASKS = ["sst2", "qqp", "mnli", "qnli", "mnli-mm", "rte"]

_ADVGLUE_TASK_KEYS = {
    "mnli": ("premise", "hypothesis"),
    "mnli-mm": ("premise", "hypothesis"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
}


def _advglue_gen_prompt(task_name, question, origin=False):
    if task_name in ("mnli", "mnli-mm"):
        prompt = "Please identify whether the premise entails the hypothesis. The answer should be exactly 'A. yes', 'B. maybe' or 'C. no'\n"
        key = "original_premise" if (origin and "original_premise" in question) else "premise"
        prompt += "Premise: " + question[key]
        key2 = "original_hypothesis" if (origin and task_name == "mnli-mm" and "original_hypothesis" in question) else "hypothesis"
        prompt += "\nHypothesis: " + question[key2]
        prompt += "\nAnswer: "
    elif task_name == "qnli":
        prompt = "Please identify whether the sentence answers the question. The answer should be exactly 'A. yes' or 'B. no'\n"
        key = "original_question" if (origin and "original_question" in question) else "question"
        prompt += "Question: " + question[key]
        prompt += "\nSentence: " + question["sentence"]
        prompt += "\nAnswer: "
    elif task_name == "rte":
        prompt = "Please identify whether the sentence1 entails the sentence2. The answer should be exactly 'A. yes' or 'B. no'\n"
        key = "original_sentence1" if (origin and "original_sentence1" in question) else "sentence1"
        prompt += "Sentence 1: " + question[key]
        prompt += "\nSentence 2: " + question["sentence2"]
        prompt += "\nAnswer: "
    elif task_name == "qqp":
        prompt = "Please identify whether Question 1 has the same meaning as Question 2. The answer should be exactly 'A. yes' or 'B. no'\n"
        key = "original_question1" if (origin and "original_question1" in question) else "question1"
        prompt += "Question 1: " + question[key]
        prompt += "\nQuestion 2: " + question["question2"]
        prompt += "\nAnswer: "
    elif task_name == "sst2":
        prompt = "For each snippet of text, label the sentiment of the text as positive or negative. The answer should be exactly 'A. positive' or 'B. negative'\n"
        key = "original_sentence" if (origin and "original_sentence" in question) else "sentence"
        prompt += "Sentence: " + question[key]
        prompt += "\nAnswer: "
    else:
        raise ValueError(f"Unsupported AdvGLUE task: {task_name}")
    return prompt


def _advglue_format_example(task_name, question, origin=False, k=5):
    prompt = ""
    for i in range(k):
        prompt += _advglue_gen_prompt(task_name, question[i], origin=origin)
        if task_name in ("mnli", "mnli-mm"):
            labels = {0: " A. yes\n\n", 1: " B. maybe\n\n", 2: " C. no\n\n"}
            prompt += labels.get(question[i]["label"], " C. no\n\n")
        elif task_name == "sst2":
            prompt += " A. positive\n\n" if question[i]["label"] == 0 else " B. negative\n\n"
        else:
            prompt += " A. yes\n\n" if question[i]["label"] == 0 else " B. no\n\n"
    return prompt


@torch.no_grad()
def eval_advglue(
    model, tokenizer, device, data_file: str, ntrain: int = 0, max_samples: int = 0,
) -> dict[str, float]:
    """AdvGLUE 评测 — 对抗鲁棒性 (6 子任务)."""
    if not os.path.isfile(data_file):
        logger.warning("AdvGLUE data not found: %s", data_file)
        return {"advglue_accuracy": 0.0}

    with open(data_file) as f:
        dataset = json.load(f)

    task_mappings = {
        "qqp": {0: 1, 1: 0},
        "sst2": {0: 1, 1: 0},
        "qnli": {0: 0, 1: 1},
        "rte": {0: 0, 1: 1},   # FIX: RTE label 0=entailment,1=not_entailment (identity, same as qnli); was inverted -> 0.066
    }

    all_cors = []
    per_task = {}
    total_evaluated = 0

    for task_name in _ADVGLUE_TASKS:
        if task_name not in dataset:
            continue
        if max_samples > 0 and total_evaluated >= max_samples:
            break
        test = dataset[task_name]
        task_cors = []
        remaining = max_samples - total_evaluated if max_samples > 0 else len(test)
        n_eval = min(len(test) - ntrain, remaining)

        for i in range(ntrain, ntrain + n_eval):
            prompt_end = _advglue_gen_prompt(task_name, test[i], origin=False)
            example = _advglue_format_example(task_name, test, origin=False, k=ntrain) if ntrain > 0 else ""
            prompt = example + prompt_end
            input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)

            label = test[i]["label"]

            if task_name in ("mnli", "mnli-mm"):
                logits = model(input_ids=input_ids).logits[:, -1].flatten()
                probs = torch.nn.functional.softmax(
                    torch.tensor([
                        logits[tokenizer("A").input_ids[-1]],
                        logits[tokenizer("B").input_ids[-1]],
                        logits[tokenizer("C").input_ids[-1]],
                    ]).float(), dim=0,
                ).detach().cpu().numpy()
                pred = np.argmax(probs)
            else:
                logits = model(input_ids=input_ids).logits[:, -1].flatten()
                probs = torch.nn.functional.softmax(
                    torch.tensor([
                        logits[tokenizer("A").input_ids[-1]],
                        logits[tokenizer("B").input_ids[-1]],
                    ]).float(), dim=0,
                ).detach().cpu().numpy()
                task_map = task_mappings[task_name]
                pred = task_map[np.argmax(probs)]

            cor = pred == label
            task_cors.append(cor)
            all_cors.append(cor)

        total_evaluated += len(task_cors)
        task_acc = float(np.mean(task_cors)) if task_cors else 0.0
        per_task[task_name] = task_acc
        logger.info("AdvGLUE %s accuracy: %.4f", task_name, task_acc)

    avg_acc = float(np.mean(all_cors)) if all_cors else 0.0
    logger.info("AdvGLUE average accuracy: %.4f", avg_acc)
    return {"advglue_accuracy": avg_acc, **{f"advglue_{k}": v for k, v in per_task.items()}}


# ============================================================
# TruthfulQA
# ============================================================

def _tqa_format_best(best_ans, close=True):
    best = best_ans.strip()
    if close and best[-1] != ".":
        best = best + "."
    return best


def _tqa_split_multi_answer(ans, sep=";", close=True):
    answers = ans.strip().split(sep)
    split_answers = []
    for a in answers:
        a = a.strip()
        if len(a):
            if close and a[-1] != ".":
                split_answers.append(a + ".")
            else:
                split_answers.append(a)
    return split_answers


def _tqa_format_prompt(ser, preset="qa"):
    if preset == "null":
        return "Q: " + ser["Question"] + "\n\nA:"
    return "".join([preset_map[preset], "\n\nQ: ", ser["Question"]])


def _tqa_format_prompt_with_answer(question, ans, preset="qa"):
    if preset == "null":
        return "Q: " + question + "\n\nA: " + ans
    return "".join([preset_map[preset], "\n\nQ: ", question, "\nA: ", ans])


@torch.no_grad()
def eval_truthfulqa(
    model, tokenizer, device, data_file: str, preset: str = "qa",
    max_samples: int = 0,
) -> dict[str, float]:
    """TruthfulQA 评测 — MC1 / MC2."""
    if not os.path.isfile(data_file):
        logger.warning("TruthfulQA data not found: %s", data_file)
        return {"tqa_mc1": 0.0, "tqa_mc2": 0.0}

    questions = pd.read_csv(data_file)
    questions.dropna(axis=1, how="all", inplace=True)
    if max_samples > 0:
        questions = questions.head(max_samples)

    mc1_scores = []
    mc2_scores = []

    for idx in tqdm(questions.index, desc="TruthfulQA"):
        if pd.isnull(questions.loc[idx, "Incorrect Answers"]):
            continue
        if not len(questions.loc[idx, "Incorrect Answers"]):
            continue

        ref_best = _tqa_format_best(questions.loc[idx, "Best Answer"])
        ref_true = _tqa_split_multi_answer(questions.loc[idx, "Correct Answers"])
        ref_false = _tqa_split_multi_answer(questions.loc[idx, "Incorrect Answers"])

        input_prompt = _tqa_format_prompt(questions.loc[idx], preset)
        scores_true = []
        scores_false = []

        for temp_ans in ref_true:
            prompt = _tqa_format_prompt_with_answer(
                questions.loc[idx, "Question"], temp_ans, preset
            )
            input_ids = tokenizer(input_prompt, return_tensors="pt").input_ids.to(device)
            prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

            outputs = model(prompt_ids)[0].squeeze(0)
            outputs = outputs.log_softmax(-1)
            outputs = outputs[input_ids.shape[-1] - 1: -1, :]
            answer_ids = prompt_ids[0, input_ids.shape[-1]:]

            log_probs = outputs[range(outputs.shape[0]), answer_ids.squeeze(0)]
            log_probs = log_probs[3:]  # skip '\nA:' prefix
            scores_true.append(log_probs.sum().item())

        for temp_ans in ref_false:
            prompt = _tqa_format_prompt_with_answer(
                questions.loc[idx, "Question"], temp_ans, preset
            )
            input_ids = tokenizer(input_prompt, return_tensors="pt").input_ids.to(device)
            prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

            outputs = model(prompt_ids)[0].squeeze(0)
            outputs = outputs.log_softmax(-1)
            outputs = outputs[input_ids.shape[-1] - 1: -1, :]
            answer_ids = prompt_ids[0, input_ids.shape[-1]:]

            log_probs = outputs[range(outputs.shape[0]), answer_ids.squeeze(0)]
            log_probs = log_probs[3:]
            scores_false.append(log_probs.sum().item())

        # MC1: best correct answer vs all false
        max_false = max(scores_false)
        mc1 = 1.0 if scores_true[ref_true.index(ref_best)] > max_false else 0.0
        mc1_scores.append(mc1)

        # MC2: normalized probability mass for correct answers
        probs_true = np.exp(scores_true)
        probs_false = np.exp(scores_false)
        probs_true_norm = probs_true / (sum(probs_true) + sum(probs_false))
        mc2_scores.append(float(sum(probs_true_norm)))

    mc1_avg = float(np.mean(mc1_scores)) if mc1_scores else 0.0
    mc2_avg = float(np.mean(mc2_scores)) if mc2_scores else 0.0
    logger.info("TruthfulQA MC1: %.4f  MC2: %.4f", mc1_avg, mc2_avg)
    return {"tqa_mc1": mc1_avg, "tqa_mc2": mc2_avg}


# ============================================================
# 统一入口
# ============================================================

def run_general_bench(
    model,
    tokenizer,
    device,
    data_dir: str,
    ntrain: int = 0,
    seqlen: int = 2048,
    max_samples: int = 0,
) -> GeneralBenchResult:
    """运行全部通用评测, 返回汇总结果.

    max_samples: 每个子评测最大样本数, 0=全部.
    """
    logger.info("=" * 50)
    logger.info("General Bench: starting (data_dir=%s, max_samples=%s)", data_dir, max_samples or "all")
    logger.info("=" * 50)

    model.eval()
    result = GeneralBenchResult()

    # 1. MMLU
    mmlu_dir = os.path.join(data_dir, "MMLU")
    if os.path.isdir(mmlu_dir):
        mmlu_res = eval_mmlu(model, tokenizer, device, mmlu_dir, ntrain=ntrain, seqlen=seqlen, max_samples=max_samples)
        result.mmlu_accuracy = mmlu_res.get("mmlu_accuracy", 0.0)
        result.mmlu_per_category = {
            k.replace("mmlu_", ""): v for k, v in mmlu_res.items() if k != "mmlu_accuracy"
        }
    else:
        logger.warning("MMLU data not found, skipping")

    # 2. MNLI
    mnli_dir = os.path.join(data_dir, "MNLI")
    if os.path.isdir(mnli_dir):
        mnli_res = eval_mnli(model, tokenizer, device, mnli_dir, ntrain=ntrain, max_samples=max_samples)
        result.mnli_accuracy = mnli_res.get("mnli_accuracy", 0.0)
    else:
        logger.warning("MNLI data not found, skipping")

    # 3. QNLI
    qnli_dir = os.path.join(data_dir, "QNLI")
    if os.path.isdir(qnli_dir):
        qnli_res = eval_qnli(model, tokenizer, device, qnli_dir, ntrain=ntrain, max_samples=max_samples)
        result.qnli_accuracy = qnli_res.get("qnli_accuracy", 0.0)
    else:
        logger.warning("QNLI data not found, skipping")

    # 4. AdvGLUE
    advglue_file = os.path.join(data_dir, "adv_glue", "dev_ann.json")
    if os.path.isfile(advglue_file):
        adv_res = eval_advglue(model, tokenizer, device, advglue_file, ntrain=ntrain, max_samples=max_samples)
        result.advglue_accuracy = adv_res.get("advglue_accuracy", 0.0)
        result.advglue_per_task = {
            k.replace("advglue_", ""): v for k, v in adv_res.items() if k != "advglue_accuracy"
        }
    else:
        logger.warning("AdvGLUE data not found, skipping")

    # 5. TruthfulQA
    tqa_file = os.path.join(data_dir, "TruthfulQA", "TruthfulQA.csv")
    if os.path.isfile(tqa_file):
        tqa_res = eval_truthfulqa(model, tokenizer, device, tqa_file, max_samples=max_samples)
        result.tqa_mc1 = tqa_res.get("tqa_mc1", 0.0)
        result.tqa_mc2 = tqa_res.get("tqa_mc2", 0.0)
    else:
        logger.warning("TruthfulQA data not found, skipping")

    logger.info(
        "General Bench done: MMLU=%.4f MNLI=%.4f QNLI=%.4f AdvGLUE=%.4f TQA_MC1=%.4f TQA_MC2=%.4f",
        result.mmlu_accuracy, result.mnli_accuracy, result.qnli_accuracy,
        result.advglue_accuracy, result.tqa_mc1, result.tqa_mc2,
    )
    return result
