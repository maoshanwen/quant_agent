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
        """LoRA-QAT: 冻结基座 + WSQ fake-quant(STE) + 只训 LoRA adapter.

        每个目标 Linear 换成 WSQFakeQuantLinear:
          forward:  x → WSQ(quantize→dequantize) 基座 + LoRA  (引入真实 WSQ 量化误差)
          backward: STE 直通, 只有 LoRA 有梯度, 学习补偿量化误差

        训练时的量化格点 == 部署格点 (都走 AtomicOps.quantize_wsq)。
        """
        import torch
        from transformers import (
            AutoModelForCausalLM, AutoTokenizer,
            TrainingArguments, Trainer as HFTrainer,
        )
        from .qat_linear import (
            replace_linears_with_qat, freeze_base_train_lora, merge_and_restore_linears,
        )

        os.makedirs(output_dir, exist_ok=True)

        tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            base_model_path, torch_dtype=torch.bfloat16,
            device_map="auto", trust_remote_code=True,
        )
        model.config.use_cache = False

        n_replaced = replace_linears_with_qat(model, quant_plan, self.config)
        if n_replaced == 0:
            logger.warning(
                "QAT: no Linear replaced — plan kept everything FP16? "
                "Check quant_plan.base_bits / cfg.qat_target_bits."
            )
        freeze_base_train_lora(model)
        # 冻结基座 + 梯度检查点时, 必须让 embedding 输出 requires_grad, 否则无梯度回传
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        dataset = self._load_dataset(train_data_path, tokenizer)

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate * 0.1,  # QAT 用更小学习率
            warmup_ratio=self.config.warmup_ratio,
            logging_steps=10,
            save_strategy="no",
            bf16=True,
            fp16=False,
            optim="paged_adamw_8bit",
            max_grad_norm=0.3,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            label_names=["labels"],
        )

        trainer = HFTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
        )
        trainer.train()

        # 导出: 自定义 WSQFakeQuantLinear 无法经 from_pretrained 还原, 因此合并 LoRA 到
        # 基座并还原为标准 nn.Linear 后保存 (FP)。
        #   - merge_requant: 下游用 AtomicQuantizer 按目标 bits 做真实 WSQ 打包部署。
        #   - adapter (默认): 忠实的低比特数值由 run_wsq_qat.py 在内存中(WSQFakeQuantLinear
        #     原样)直接评测, 此处保存的合并模型仅作记录/上界参考。
        export_mode = getattr(self.config, "qat_export_mode", "adapter")
        merge_and_restore_linears(model)
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"QAT done (export_mode={export_mode}) → {output_dir}")
        return output_dir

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
        elif self.config.data_source == "general":
            from ..data.quant_task_train import load_general_texts
            texts = load_general_texts(self.config, tokenizer=tokenizer)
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
