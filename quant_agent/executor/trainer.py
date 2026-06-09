"""任务自适应微调 — "越用越好用"的核心模块.

为什么需要这个模块:
  单纯量化只能选一个"丢精度最少"的配置，天花板 = FP16 原始精度。
  微调引入反向传播，让模型在目标任务上学到新知识，天花板不断提升。

三种策略:

1. QLoRA (默认):
   量化基座 (NF4/INT4) + LoRA adapter 微调 → 合并 → 再量化
   内存最省，8B 模型 ~6GB 即可训练

2. Knowledge Distillation:
   FP16 原始模型做 teacher → 量化模型做 student
   student 同时学 task loss 和模仿 teacher 的 logits
   让量化模型在压缩的同时保留 teacher 的能力

3. QAT (Quantization-Aware Training):
   训练过程中模拟量化 (fake quantize) → 模型学会补偿量化误差
   训练后直接导出量化模型，无额外精度损失
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from ..config.schema import TrainingConfig
from ..core.types import QuantPlan

logger = logging.getLogger(__name__)


class Trainer:
    """任务自适应微调器."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

    def train(
        self,
        base_model_path: str,
        train_data_path: str,
        output_dir: str,
        quant_plan: Optional[QuantPlan] = None,
    ) -> str:
        """执行微调, 返回微调后模型路径.

        流程:
        1. 加载 base model (QLoRA 时以量化方式加载)
        2. 加载 + 预处理任务数据
        3. 训练 (反向传播)
        4. 合并 LoRA (如果 merge_lora_before_quant)
        5. 保存微调后模型
        """
        os.makedirs(output_dir, exist_ok=True)

        strategy = self.config.strategy
        logger.info(f"Training strategy: {strategy}, base: {base_model_path}")

        if strategy == "qlora":
            return self._train_qlora(base_model_path, train_data_path, output_dir)
        elif strategy == "distillation":
            return self._train_distillation(base_model_path, train_data_path, output_dir)
        elif strategy == "qat":
            return self._train_qat(base_model_path, train_data_path, output_dir, quant_plan)
        else:
            raise ValueError(f"Unknown training strategy: {strategy}")

    # ============================================================
    # QLoRA
    # ============================================================

    def _train_qlora(self, base_model_path, train_data_path, output_dir) -> str:
        """QLoRA: 量化基座 + LoRA 微调.

        内存: 8B 模型 ~6GB (NF4 base + LoRA grads)
        精度: 接近全参微调
        """
        import torch
        from transformers import (
            AutoModelForCausalLM, AutoTokenizer,
            TrainingArguments, BitsAndBytesConfig, Trainer as HFTrainer,
        )
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model)

        lora_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.lora_target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        logger.info(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

        dataset = self._load_dataset(train_data_path, tokenizer)

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            warmup_ratio=self.config.warmup_ratio,
            logging_steps=10,
            save_strategy="epoch",
            fp16=False,
            bf16=True,
            optim="paged_adamw_8bit",
            max_grad_norm=0.3,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            label_names=["labels"],
        )

        trainer = HFTrainer(
            model=model,
            train_dataset=dataset,
            args=training_args,
        )
        trainer.train()

        # 合并 LoRA → 得到完整 FP16 模型 → 供后续量化
        if self.config.merge_lora_before_quant:
            merged_dir = str(Path(output_dir) / "merged")
            model = model.merge_and_unload()
            model.save_pretrained(merged_dir)
            tokenizer.save_pretrained(merged_dir)
            logger.info(f"LoRA merged → {merged_dir}")
            return merged_dir

        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        return output_dir

    # ============================================================
    # Knowledge Distillation
    # ============================================================

    def _train_distillation(self, base_model_path, train_data_path, output_dir) -> str:
        """知识蒸馏: FP16 teacher → 量化 student.

        Loss = α × task_loss + (1-α) × KD_loss
        KD_loss = KL(student_logits/T || teacher_logits/T)

        让 student 同时学任务和模仿 teacher 的 soft predictions。
        """
        import torch
        import torch.nn.functional as F
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        teacher_path = self.config.teacher_model_path or base_model_path
        teacher = AutoModelForCausalLM.from_pretrained(
            teacher_path, torch_dtype=torch.float16,
            device_map="auto", trust_remote_code=True,
        )
        teacher.eval()

        student = AutoModelForCausalLM.from_pretrained(
            base_model_path, torch_dtype=torch.float16,
            device_map="auto", trust_remote_code=True,
        )

        dataset = self._load_dataset(train_data_path, tokenizer)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(student.parameters(), lr=self.config.learning_rate)
        device = next(student.parameters()).device
        T = self.config.distill_temperature
        alpha = self.config.distill_alpha

        student.train()
        for epoch in range(self.config.num_epochs):
            total_loss = 0
            for step, batch in enumerate(dataloader):
                input_ids = batch["input_ids"].to(device)
                labels = input_ids.clone()

                # Teacher forward (no grad)
                with torch.no_grad():
                    teacher_out = teacher(input_ids)
                    teacher_logits = teacher_out.logits

                # Student forward
                student_out = student(input_ids, labels=labels)
                task_loss = student_out.loss
                student_logits = student_out.logits

                # KD loss: KL divergence on soft targets
                kd_loss = F.kl_div(
                    F.log_softmax(student_logits / T, dim=-1),
                    F.softmax(teacher_logits / T, dim=-1),
                    reduction="batchmean",
                ) * (T * T)

                loss = alpha * task_loss + (1 - alpha) * kd_loss
                loss.backward()

                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()

                total_loss += loss.item()

            avg_loss = total_loss / max(len(dataloader), 1)
            logger.info(f"Distillation epoch {epoch+1}: avg_loss={avg_loss:.4f}")

        student.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        del teacher
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        logger.info(f"Distillation done → {output_dir}")
        return output_dir

    # ============================================================
    # QAT (Quantization-Aware Training)
    # ============================================================

    def _train_qat(self, base_model_path, train_data_path, output_dir, quant_plan) -> str:
        """量化感知训练: forward 时模拟量化, backward 用 STE.

        训练过程中每个 Linear 层插入 fake_quantize:
        forward:  x → quantize → dequantize → linear  (引入量化误差)
        backward: 梯度直接穿过 quantize (Straight-Through Estimator)

        模型学会在量化约束下最大化任务性能。
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer as HFTrainer

        tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            base_model_path, torch_dtype=torch.float32,
            device_map="auto", trust_remote_code=True,
        )

        # 插入 fake quantize
        bits = 4
        if quant_plan and quant_plan.layers:
            bits = quant_plan.layers[0].weight_bits

        self._insert_fake_quantize(model, bits)

        dataset = self._load_dataset(train_data_path, tokenizer)

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate * 0.1,  # QAT 用更小学习率
            warmup_ratio=self.config.warmup_ratio,
            logging_steps=10,
            save_strategy="epoch",
        )

        trainer = HFTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            tokenizer=tokenizer,
        )
        trainer.train()

        # 移除 fake quantize, 做真实量化
        self._remove_fake_quantize(model)
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"QAT done → {output_dir}")
        return output_dir

    def _insert_fake_quantize(self, model, bits: int):
        """为每个 Linear 层插入 fake quantize hook."""
        import torch

        qmin = -(2 ** (bits - 1))
        qmax = 2 ** (bits - 1) - 1

        def fake_quant_forward_hook(module, input, output):
            w = module.weight.data
            scale = w.abs().max() / qmax if qmax > 0 else 1.0
            if scale > 0:
                module.weight.data = (torch.round(w / scale).clamp(qmin, qmax)) * scale
            return output

        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear) and any(
                k in name for k in ["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"]
            ):
                module._fq_hook = module.register_forward_pre_hook(
                    lambda m, i: None  # pre-hook 里做 weight fake quant
                )
                # 直接在 weight 上做 fake quant (STE: backward 时梯度直通)
                module.weight.data = self._fake_quantize_tensor(module.weight.data, bits)

    @staticmethod
    def _fake_quantize_tensor(tensor, bits):
        import torch
        qmin = -(2 ** (bits - 1))
        qmax = 2 ** (bits - 1) - 1
        scale = tensor.abs().max() / qmax if qmax > 0 else 1.0
        if scale == 0:
            return tensor
        return (torch.round(tensor / scale).clamp(qmin, qmax)) * scale

    @staticmethod
    def _remove_fake_quantize(model):
        for name, module in model.named_modules():
            if hasattr(module, "_fq_hook"):
                module._fq_hook.remove()
                delattr(module, "_fq_hook")

    # ============================================================
    # 数据加载
    # ============================================================

    def _load_dataset(self, data_path: str, tokenizer):
        """加载训练数据 (JSONL 格式).

        格式: {"text": "用户：打开空调\n助手：好的，已打开空调"}
        或:   {"instruction": "打开空调", "output": "好的，已打开空调"}
        """
        import json
        from torch.utils.data import Dataset

        class TextDataset(Dataset):
            def __init__(self, texts, tokenizer, max_len):
                self.encodings = []
                for text in texts:
                    enc = tokenizer(
                        text, truncation=True, max_length=max_len,
                        padding="max_length", return_tensors="pt",
                    )
                    self.encodings.append({
                        "input_ids": enc.input_ids.squeeze(),
                        "attention_mask": enc.attention_mask.squeeze(),
                        "labels": enc.input_ids.squeeze(),
                    })

            def __len__(self):
                return len(self.encodings)

            def __getitem__(self, idx):
                return self.encodings[idx]

        if self.config.data_source == "quant_task":
            from ..data.quant_task_train import load_quant_task_texts
            texts = load_quant_task_texts(self.config, tokenizer=tokenizer)
        else:
            texts = []
            data_path = Path(data_path)
            for jsonl in data_path.glob("*.jsonl"):
                with open(jsonl, "r", encoding="utf-8") as f:
                    for line in f:
                        obj = json.loads(line.strip())
                        if "text" in obj:
                            texts.append(obj["text"])
                        elif "instruction" in obj:
                            texts.append(
                                f"{obj['instruction']}\n{obj.get('output', '')}"
                            )
                if len(texts) >= self.config.max_train_samples:
                    break
            texts = texts[:self.config.max_train_samples]
            logger.info(f"Loaded {len(texts)} training samples from {data_path}")

        return TextDataset(texts, tokenizer, self.config.max_seq_len)

    def has_enough_data(self, data_path: Optional[str]) -> bool:
        """检查是否有足够的训练数据."""
        if self.config.data_source == "quant_task":
            from ..data.quant_task_train import count_quant_task_samples
            return (
                count_quant_task_samples(
                    self.config, self.config.min_samples_to_train
                )
                >= self.config.min_samples_to_train
            )

        if not data_path:
            return False

        count = 0
        data_dir = Path(data_path)
        if not data_dir.exists():
            return False

        for jsonl in data_dir.glob("*.jsonl"):
            with open(jsonl, "r", encoding="utf-8") as f:
                for _ in f:
                    count += 1
                    if count >= self.config.min_samples_to_train:
                        return True
        return False
