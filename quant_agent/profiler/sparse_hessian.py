"""测试驱动的稀疏 Hessian 量化.

核心创新：
- 不是用Hessian选样本（这会变成循环依赖）
- 而是用测试结果选样本（测试驱动）
- 粗略量化 → 测试 → 找出失败样本 → 只对失败样本计算Hessian

与传统方法的对比：
    传统方法                | 我们的方法
    ------------------------|------------------------
    全量校准集(512+)        | 任务样本(50-100)
    计算完整Hessian         | 粗略量化+测试
    Hessian驱动             | 测试驱动
    通用数据                | 任务数据
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class TestResult:
    """测试结果."""
    sample_id: str
    passed: bool  # 是否通过测试
    output_match: float  # 输出匹配度（与FP16模型对比）
    error: Optional[str] = None
    fp_output: Optional[any] = None  # FP16模型的输出（用于后续分析）
    quant_output: Optional[any] = None  # 量化模型的输出


@dataclass
class SampleSensitivity:
    """样本敏感度."""
    sample_id: str
    sensitivity_score: float  # 0-1，越高越敏感
    degradation_layers: list[int]  # 劣化发生的层
    per_layer_error: dict[int, float]  # 每层的误差
    input_data: Optional[dict] = None


@dataclass
class SparseHessianResult:
    """稀疏 Hessian 结果."""
    selected_samples: list[SampleSensitivity]  # 选出的敏感样本
    hessian_per_layer: dict[int, any]  # 每层的 Hessian（只基于敏感样本）
    computation_ratio: float  # 相对于全量的计算比例
    metadata: dict = field(default_factory=dict)


class TestDrivenSelector:
    """测试驱动的样本选择器.

    核心思想：不是通过Hessian预测敏感样本，而是通过实际测试找出敏感样本。

    流程：
    1. 用粗略量化模型测试一批任务样本
    2. 找出量化后失败的样本
    3. 只对失败样本计算Hessian

    优势：
    - 不需要预先计算Hessian来选样本
    - 基于实际效果，不是预测
    - 任务相关，不是通用数据
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.coarse_quant_model = None

    def select_failing_samples(
        self,
        model_fp,
        model_quant,
        test_samples: list,
        sample_loader: Callable,
        evaluator: Callable,
        max_samples: int = 50,
    ) -> list[TestResult]:
        """通过测试选择失败样本.

        Args:
            model_fp: FP16 模型
            model_quant: 量化模型（可以是粗略量化的）
            test_samples: 候选测试样本 ID 列表
            sample_loader: 加载样本数据的函数
            evaluator: 评估函数，比较两个模型输出
            max_samples: 最多测试的样本数

        Returns:
            失败样本列表（按误差降序）
        """
        logger.info("=" * 60)
        logger.info("Test-Driven Sample Selection")
        logger.info("=" * 60)

        results = []

        for i, sample_id in enumerate(test_samples[:max_samples]):
            try:
                result = self._test_single_sample(
                    model_fp, model_quant, sample_id, sample_loader, evaluator
                )
                if result is not None:
                    results.append(result)
            except Exception as e:
                logger.debug(f"Failed to test {sample_id}: {e}")
                continue

        # 找出失败的样本
        failed_samples = [r for r in results if not r.passed]

        # 按误差排序
        failed_samples.sort(key=lambda r: r.output_match)

        logger.info(
            f"Tested {len(results)} samples, "
            f"{len(failed_samples)} failed "
            f"(match scores: {[f'{r.output_match:.3f}' for r in failed_samples[:5]]}...)"
        )

        return failed_samples

    def _test_single_sample(
        self,
        model_fp,
        model_quant,
        sample_id: str,
        sample_loader: Callable,
        evaluator: Callable,
    ) -> Optional[TestResult]:
        """测试单个样本."""
        import torch

        # 加载样本
        sample_data = sample_loader(sample_id)
        if sample_data is None:
            return None

        # 获取FP16模型的输出
        model_fp.eval()
        with torch.no_grad():
            if isinstance(sample_data, dict):
                fp_output = model_fp(**{k: v for k, v in sample_data.items()
                                      if isinstance(v, (torch.Tensor, int, float, bool))})
            else:
                fp_output = model_fp(sample_data)

        # 获取量化模型的输出
        model_quant.eval()
        with torch.no_grad():
            if isinstance(sample_data, dict):
                quant_output = model_quant(**{k: v for k, v in sample_data.items()
                                            if isinstance(v, (torch.Tensor, int, float, bool))})
            else:
                quant_output = model_quant(sample_data)

        # 评估输出匹配度
        match_score = evaluator(fp_output, quant_output)

        # 判断是否通过（匹配度 > 阈值）
        passed = match_score > 0.9  # 阈值可调

        return TestResult(
            sample_id=sample_id,
            passed=passed,
            output_match=match_score,
            fp_output=fp_output if not passed else None,  # 只保存失败样本的输出
            quant_output=quant_output if not passed else None,
        )

    def estimate_degradation_layers(
        self,
        model_fp,
        model_quant,
        sample_id: str,
        sample_data: dict,
    ) -> list[int]:
        """估算劣化发生的层.

        用链式追踪的思想，逐层对比输出，找出劣化点。
        """
        import torch

        degradation_layers = []
        layer_outputs_fp = {}
        layer_outputs_quant = {}

        # 捕获各层输出
        hooks_fp = []
        hooks_quant = []

        def make_hook_fp(outputs_dict, layer_idx):
            def hook_fn(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                outputs_dict[layer_idx] = out.detach().cpu()
            return hook_fn

        def make_hook_quant(outputs_dict, layer_idx):
            def hook_fn(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                outputs_dict[layer_idx] = out.detach().cpu()
            return hook_fn

        # 注册hooks（采样关键层）
        for name, module in model_fp.named_modules():
            if "layers" in name or "residual" in name:
                try:
                    parts = name.split(".")
                    if len(parts) >= 3 and parts[1].isdigit():
                        layer_idx = int(parts[1])
                        if layer_idx % 4 == 0:  # 每4层采样一次
                            hooks_fp.append(module.register_forward_hook(
                                make_hook_fp(layer_outputs_fp, layer_idx)
                            ))
                except (ValueError, IndexError):
                    continue

        for name, module in model_quant.named_modules():
            if "layers" in name or "residual" in name:
                try:
                    parts = name.split(".")
                    if len(parts) >= 3 and parts[1].isdigit():
                        layer_idx = int(parts[1])
                        if layer_idx % 4 == 0:
                            hooks_quant.append(module.register_forward_hook(
                                make_hook_quant(layer_outputs_quant, layer_idx)
                            ))
                except (ValueError, IndexError):
                    continue

        try:
            # 前向传播
            model_fp.eval()
            with torch.no_grad():
                if isinstance(sample_data, dict):
                    _ = model_fp(**{k: v for k, v in sample_data.items()
                                  if isinstance(v, (torch.Tensor, int, float, bool))})

            model_quant.eval()
            with torch.no_grad():
                if isinstance(sample_data, dict):
                    _ = model_quant(**{k: v for k, v in sample_data.items()
                                      if isinstance(v, (torch.Tensor, int, float, bool))})

            # 对比各层输出，找出劣化点
            for layer_idx in layer_outputs_fp.keys():
                if layer_idx in layer_outputs_quant:
                    fp_out = layer_outputs_fp[layer_idx].flatten()
                    quant_out = layer_outputs_quant[layer_idx].flatten()

                    # 计算余弦相似度
                    similarity = (fp_out * quant_out).sum() / (
                        torch.norm(fp_out) * torch.norm(quant_out) + 1e-8
                    )

                    # 如果相似度突然下降，标记为劣化点
                    if similarity < 0.95:
                        degradation_layers.append(layer_idx)

        except Exception as e:
            logger.debug(f"Failed to estimate degradation layers: {e}")
        finally:
            for h in hooks_fp:
                h.remove()
            for h in hooks_quant:
                h.remove()

        return degradation_layers


class SparseHessianComputer:
    """稀疏 Hessian 计算器.

    只对测试失败的样本计算 Hessian，大幅减少计算量。
    """

    def __init__(self, device: str = "cpu"):
        self.device = device

    def compute_from_test_results(
        self,
        model,
        test_results: list[TestResult],
        sample_loader: Callable,
        layer_indices: Optional[list[int]] = None,
    ) -> SparseHessianResult:
        """从测试结果计算稀疏 Hessian.

        Args:
            model: 模型
            test_results: 测试结果列表（失败样本）
            sample_loader: 样本加载器
            layer_indices: 要计算 Hessian 的层（可选）

        Returns:
            稀疏 Hessian 结果
        """
        if not test_results:
            logger.warning("No failing samples, using empty Hessian")
            return SparseHessianResult(
                selected_samples=[],
                hessian_per_layer={},
                computation_ratio=0.0,
            )

        # 将测试结果转换为样本敏感度
        sensitive_samples = []
        for result in test_results:
            sample_data = sample_loader(result.sample_id)
            degradation_layers = []  # 需要链式追踪来确定

            sensitive_samples.append(SampleSensitivity(
                sample_id=result.sample_id,
                sensitivity_score=1.0 - result.output_match,  # 误差越大，敏感度越高
                degradation_layers=degradation_layers,
                per_layer_error={},
                input_data=sample_data,
            ))

        # 收集需要计算 Hessian 的层
        if layer_indices is None:
            # 如果没有指定，计算所有关键层
            layer_indices = self._get_key_layer_indices(model)

        logger.info(
            f"Computing sparse Hessian for {len(sensitive_samples)} failing samples, "
            f"{len(layer_indices)} key layers"
        )

        hessian_per_layer = {}

        # 计算统计
        full_calibration_size = 512  # 传统方法需要的样本数
        sparse_size = len(sensitive_samples)

        for layer_idx in layer_indices:
            try:
                hessian = self._compute_layer_hessian(
                    model, layer_idx, sensitive_samples
                )
                hessian_per_layer[layer_idx] = hessian
            except Exception as e:
                logger.warning(f"Failed to compute Hessian for layer {layer_idx}: {e}")

        computation_ratio = sparse_size / full_calibration_size

        logger.info(
            f"Sparse Hessian complete: {computation_ratio:.1%} of full calibration "
            f"({sparse_size}/{full_calibration_size} samples)"
        )

        return SparseHessianResult(
            selected_samples=sensitive_samples,
            hessian_per_layer=hessian_per_layer,
            computation_ratio=computation_ratio,
            metadata={
                "num_samples": sparse_size,
                "full_calibration_size": full_calibration_size,
                "num_layers": len(layer_indices),
                "method": "test_driven",
            },
        )

    def _get_key_layer_indices(self, model) -> list[int]:
        """获取关键层的索引."""
        key_layers = []
        for name, module in model.named_modules():
            if "layers" in name or "residual" in name:
                try:
                    parts = name.split(".")
                    if len(parts) >= 3 and parts[1].isdigit():
                        layer_idx = int(parts[1])
                        # 每隔几层选一个作为关键层
                        if layer_idx % 4 == 0 and layer_idx not in key_layers:
                            key_layers.append(layer_idx)
                except (ValueError, IndexError):
                    continue
        return sorted(key_layers)

    def _compute_layer_hessian(
        self,
        model,
        layer_idx: int,
        sensitive_samples: list[SampleSensitivity],
    ) -> any:
        """计算单层的 Hessian（只基于敏感样本）."""
        import torch
        from ..profiler.hessian import make_empty_hessian, accumulate_hessian, finalize_hessian

        # 找到目标层
        target_module = None
        for name, module in model.named_modules():
            if f"layers.{layer_idx}" in name and hasattr(module, "weight"):
                target_module = module
                break

        if target_module is None:
            logger.warning(f"Layer {layer_idx} not found")
            return None

        hidden_size = target_module.out_features
        H = make_empty_hessian(hidden_size, device=self.device)
        n = 0

        # 只对敏感样本累积
        for sample in sensitive_samples:
            if sample.input_data is None:
                continue

            # 获取该样本在这一层的输入
            layer_input = self._get_layer_input(model, layer_idx, sample.input_data)
            if layer_input is None:
                continue

            # 累积 Hessian
            H, n = accumulate_hessian(layer_input, H, n)

        # 归一化
        H = finalize_hessian(H, n, damp_percent=0.01)

        return H

    def _get_layer_input(self, model, layer_idx: int, sample_data: dict):
        """获取样本在指定层的输入."""
        import torch

        try:
            # 使用 hook 捕获输入
            layer_input = None

            def capture_input(module, input, output):
                nonlocal layer_input
                inp = input[0] if isinstance(input, tuple) else input
                layer_input = inp.clone()

            # 找到目标层
            target_module = None
            for name, module in model.named_modules():
                if f"layers.{layer_idx}" in name:
                    target_module = module
                    break

            if target_module is None:
                return None

            handle = target_module.register_forward_hook(capture_input)

            model.eval()
            with torch.no_grad():
                if isinstance(sample_data, dict):
                    _ = model(**{k: v for k, v in sample_data.items()
                                if isinstance(v, (torch.Tensor, int, float, bool))})

            handle.remove()

            return layer_input

        except Exception as e:
            logger.debug(f"Failed to get layer input: {e}")
            return None


class TaskAwareQuantizationEngine:
    """任务感知量化引擎.

    结合测试驱动的样本选择和稀疏 Hessian 的量化引擎。

    流程：
    1. 用粗略量化模型测试任务样本
    2. 找出失败的样本（测试驱动）
    3. 只对失败样本计算 Hessian（稀疏化）
    4. 用 Hessian 指导原子级量化
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.test_selector = TestDrivenSelector(device)
        self.hessian_computer = SparseHessianComputer(device)

    def analyze_and_quantize(
        self,
        model_fp,
        model_quant,
        test_samples: list,
        sample_loader: Callable,
        evaluator: Callable,
        max_test_samples: int = 50,
    ) -> tuple:
        """测试驱动的分析和量化.

        Args:
            model_fp: FP16 模型
            model_quant: 量化模型（可以是粗略量化的）
            test_samples: 任务测试样本
            sample_loader: 样本加载器
            evaluator: 输出评估函数
            max_test_samples: 最多测试的样本数

        Returns:
            (sparse_hessian_result, quantization_plan)
        """
        logger.info("=" * 60)
        logger.info("Test-Driven Quantization Pipeline")
        logger.info("=" * 60)

        # Step 1: 测试驱动，选出失败样本
        logger.info("Step 1: Test-driven sample selection...")
        failing_samples = self.test_selector.select_failing_samples(
            model_fp=model_fp,
            model_quant=model_quant,
            test_samples=test_samples,
            sample_loader=sample_loader,
            evaluator=evaluator,
            max_samples=max_test_samples,
        )

        if not failing_samples:
            logger.warning("No failing samples found, quantization is already good enough")
            return None, None

        # Step 2: 只对失败样本计算 Hessian
        logger.info("Step 2: Sparse Hessian computation (failing samples only)...")
        sparse_hessian = self.hessian_computer.compute_from_test_results(
            model=model_fp,
            test_results=failing_samples,
            sample_loader=sample_loader,
        )

        # Step 3: 生成量化计划
        logger.info("Step 3: Generate atomic quantization plan...")
        quant_plan = self._generate_plan_from_sparse_hessian(sparse_hessian)

        logger.info(
            f"Pipeline complete: {sparse_hessian.computation_ratio:.1%} calibration data used "
            f"({sparse_hessian.metadata.get('num_samples', 0)}/512 samples)"
        )

        return sparse_hessian, quant_plan

    def _generate_plan_from_sparse_hessian(
        self,
        sparse_hessian: SparseHessianResult,
    ) -> dict:
        """从稀疏 Hessian 生成量化计划.

        基于 Hessian 对角线，找出需要高精度的神经元/通道。
        """
        plan = {
            "layers": {},
            "high_precision_neurons": {},  # layer_idx -> [neuron_ids]
            "high_precision_channels": {},  # layer_idx -> [channel_ids]
        }

        for layer_idx, hessian in sparse_hessian.hessian_per_layer.items():
            if hessian is None:
                continue

            # 提取 Hessian 对角线
            if hasattr(hessian, "diag"):
                hessian_diag = hessian.diag()
            elif hasattr(hessian, "diagonal"):
                hessian_diag = hessian.diagonal()
            else:
                continue

            # 找出 Hessian 值最大的神经元（这些对误差最敏感）
            import torch
            if isinstance(hessian_diag, torch.Tensor):
                hessian_np = hessian_diag.cpu().numpy()
            else:
                hessian_np = hessian_diag

            # 选择 top 10% 的神经元用高精度
            num_neurons = len(hessian_np)
            top_k = max(1, int(num_neurons * 0.1))

            import numpy as np
            top_indices = np.argsort(hessian_np)[-top_k:].tolist()

            plan["high_precision_neurons"][layer_idx] = top_indices
            plan["layers"][layer_idx] = {
                "num_neurons": num_neurons,
                "high_precision_count": len(top_indices),
                "avg_hessian": float(np.mean(hessian_np)),
                "max_hessian": float(np.max(hessian_np)),
            }

        return plan


def compare_with_full_calibration(
    model_fp,
    model_quant,
    full_calib_samples: list,
    task_samples: list,
    sample_loader: Callable,
    evaluator: Callable,
) -> dict:
    """对比全量校准和测试驱动方法.

    Args:
        model_fp: FP16 模型
        model_quant: 量化模型
        full_calib_samples: 全量校准样本（512+，仅用于对比）
        task_samples: 任务相关样本（可能只有50-100个）
        sample_loader: 样本加载器
        evaluator: 输出评估函数

    Returns:
        对比结果
    """
    engine = TaskAwareQuantizationEngine()

    # 全量方法（传统）
    full_size = len(full_calib_samples)
    logger.info(f"Traditional full calibration: {full_size} samples needed")

    # 测试驱动方法
    logger.info(f"Test-driven method: {len(task_samples)} task samples tested")
    sparse_hessian, _ = engine.analyze_and_quantize(
        model_fp=model_fp,
        model_quant=model_quant,
        test_samples=task_samples,
        sample_loader=sample_loader,
        evaluator=evaluator,
        max_test_samples=len(task_samples),
    )

    if sparse_hessian:
        return {
            "method": "test_driven",
            "full_calibration_size": full_size,
            "test_driven_size": sparse_hessian.metadata.get("num_samples", 0),
            "computation_ratio": sparse_hessian.computation_ratio,
            "reduction": 1.0 - sparse_hessian.computation_ratio,
            "layers_analyzed": sparse_hessian.metadata.get("num_layers", 0),
            "advantage": "Uses actual test failures, not predicted sensitivity",
        }

    return {"error": "Failed to compute sparse Hessian"}


def create_output_evaluator(metric: str = "cosine") -> Callable:
    """创建输出评估函数.

    Args:
        metric: 评估指标类型 ("cosine", "mse", "kl")

    Returns:
        评估函数
    """
    def evaluator(fp_output, quant_output):
        """评估两个输出的匹配度."""
        import torch

        # 提取logits
        if hasattr(fp_output, "logits"):
            fp_logits = fp_output.logits
            quant_logits = quant_output.logits
        elif hasattr(fp_output, "scores"):
            fp_logits = fp_output.scores
            quant_logits = quant_output.scores
        else:
            fp_logits = fp_output
            quant_logits = quant_output

        # Flatten
        fp_flat = fp_logits.flatten()
        quant_flat = quant_logits.flatten()

        if metric == "cosine":
            # 余弦相似度
            similarity = (fp_flat * quant_flat).sum() / (
                torch.norm(fp_flat) * torch.norm(quant_flat) + 1e-8
            )
            return float(similarity)

        elif metric == "mse":
            # 归一化MSE
            mse = ((fp_flat - quant_flat) ** 2).mean()
            range_val = fp_flat.max() - fp_flat.min()
            normalized_mse = mse / (range_val ** 2 + 1e-8)
            return float(1.0 - normalized_mse)  # 转换为相似度

        else:
            raise ValueError(f"Unknown metric: {metric}")

    return evaluator
