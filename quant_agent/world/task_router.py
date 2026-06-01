"""TaskRouter — 请求到任务簇的路由."""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

KEYWORD_RULES: dict[str, list[str]] = {
    "code": ["代码", "code", "python", "javascript", "编程", "debug", "函数"],
    "summary": ["摘要", "summary", "总结", "概括", "归纳"],
    "chat": ["聊天", "chat", "对话", "你好", "请问"],
    "qa": ["问答", "qa", "question", "回答", "解释"],
}


class TaskRouter:
    """请求路由 — 将请求映射到 cluster_id.

    M1: 基于关键词规则
    M2+: 可接 LLM 语义分类
    """

    def __init__(self) -> None:
        self.rules = KEYWORD_RULES

    def route(self, text: str, metadata: Optional[dict] = None) -> str:
        """根据输入文本判断 cluster_id."""
        text_lower = text.lower()
        for cluster_id, keywords in self.rules.items():
            for kw in keywords:
                if kw in text_lower:
                    return cluster_id
        return "general"

    def add_rule(self, cluster_id: str, keywords: list[str]) -> None:
        if cluster_id in self.rules:
            self.rules[cluster_id].extend(keywords)
        else:
            self.rules[cluster_id] = keywords
