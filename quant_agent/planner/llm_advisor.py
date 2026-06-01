"""LLM Advisor — M2+ 阶段的 LLM 候选方案生成.

M1 阶段为空实现 (stub)。
"""

from __future__ import annotations

import logging
from typing import Optional

from ..config.schema import AgentConfig
from ..core.types import QuantPlan, SensitivityProfile

logger = logging.getLogger(__name__)


class LLMAdvisor:
    """LLM 建议器 — 生成候选量化方案供 DeterministicPlanner 筛选.

    M1: 不调用 LLM，返回空候选列表。
    M2+: 调用本地小模型或远程 API，生成 2-3 套候选方案。
    """

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.model_id = config.llm_model

    def generate_candidates(
        self,
        sensitivity: list[SensitivityProfile],
        config: AgentConfig,
    ) -> Optional[list[QuantPlan]]:
        """生成候选量化方案.

        Returns:
            候选方案列表, 或 None (M1 阶段).
        """
        if not self.config.llm_enabled:
            logger.debug("LLM disabled, skipping candidate generation.")
            return None

        # TODO M2+: 实现 LLM 调用
        # 1. 构造 prompt: 包含 sensitivity 数据、内存预算、搜索空间
        # 2. 调用 LLM 生成 2-3 套方案
        # 3. 解析 LLM 输出为 QuantPlan
        # 4. 记录 decision_log: source=llm_advisor, model=self.model_id
        logger.info("LLM candidate generation: not yet implemented (M2+).")
        return None
