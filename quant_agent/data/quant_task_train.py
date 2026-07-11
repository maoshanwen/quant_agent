"""将 quant_task 基准数据转换为 QLoRA 训练样本."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

SIMUHOME_SYSTEM_PROMPT = (
    "You are a smart home assistant. Based on the home configuration, "
    "determine which actions to take for the user's request.\n\n"
    "Available tools:\n"
    "1. get_room_states(room_id) — Query room sensor readings\n"
    "2. get_room_devices(room_id) — List devices in a room\n"
    "3. set_device_attribute(device_id, attribute, value) — Control a device\n\n"
    "Respond in JSON:\n"
    '{"actions": [{"tool": "tool_name", "params": {...}}, ...], '
    '"response": "natural language reply"}\n'
    "Only output JSON."
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _ensure_quant_task_import() -> None:
    eval_dir = str(Path(_project_root()) / "eval")
    if eval_dir not in sys.path:
        sys.path.insert(0, eval_dir)


def _build_simuhome_user_msg(episode: dict) -> str:
    config = episode.get("initial_home_config", {})
    rooms = config.get("rooms", {})
    home_desc_lines = ["Home layout:"]
    for room_id, room_data in rooms.items():
        devices = room_data.get("devices", [])
        types = [d.get("device_type", "?") for d in devices]
        home_desc_lines.append(f"  - {room_id}: {', '.join(types)}")
    home_desc = "\n".join(home_desc_lines)
    location = episode.get("user_location", "unknown")
    query = episode.get("query", "")
    return f"{home_desc}\n\nUser location: {location}\nUser: {query}"


def _default_response(episode: dict) -> str:
    actions = episode.get("eval", {}).get("required_actions", [])
    if not actions:
        return "Understood. I will help with your smart home request."
    tools = [a.get("tool", "") for a in actions]
    if all(t == "get_room_states" for t in tools):
        return "Let me check the current room states for you."
    if any(t == "set_device_attribute" for t in tools):
        return "I will update the requested device settings."
    return "I will execute the required smart home actions."


def _build_simuhome_messages(
    episode: dict, include_assistant: bool = True,
) -> list[dict]:
    """OpenAI/Qwen 风格的 messages 列表.

    include_assistant=True  -> SFT 训练用 (含 assistant 回复)
    include_assistant=False -> eval/inference 用 (仅 system+user, 依赖
                              ``add_generation_prompt=True`` 让模型接着写)
    """
    user_msg = _build_simuhome_user_msg(episode)
    messages = [
        {"role": "system", "content": SIMUHOME_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    if include_assistant:
        actions = episode.get("eval", {}).get("required_actions", [])
        assistant = json.dumps(
            {"actions": actions, "response": _default_response(episode)},
            ensure_ascii=False,
        )
        messages.append({"role": "assistant", "content": assistant})
    return messages


def simuhome_episode_to_text(episode: dict, tokenizer=None) -> str:
    """SimuHome episode → SFT 文本.

    优先走 ``tokenizer.apply_chat_template`` (包含 Qwen3 的 thinking 控制),
    这样训练-推理格式一致; 没提供 tokenizer 或模型不带 chat_template
    则退回传统纯文本拼接 (老行为, 保证向后兼容)。
    """
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        messages = _build_simuhome_messages(episode, include_assistant=True)
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,    # Qwen3 关闭 reasoning, JSON 输出才可靠
            )
        except TypeError:
            # 老版本 tokenizer 没有 enable_thinking 参数
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False,
            )

    # Fallback: 原始拼接
    user_msg = _build_simuhome_user_msg(episode)
    actions = episode.get("eval", {}).get("required_actions", [])
    assistant = json.dumps(
        {"actions": actions, "response": _default_response(episode)},
        ensure_ascii=False,
    )
    return (
        f"{SIMUHOME_SYSTEM_PROMPT}\n\n"
        f"{user_msg}\n"
        f"Assistant: {assistant}"
    )


def load_simuhome_texts(
    data_path: str,
    max_samples: int = 10_000,
    query_types: list[str] | None = None,
    cases: list[str] | None = None,
    tokenizer=None,
) -> list[str]:
    _ensure_quant_task_import()
    from edge_task.tasks.simuhome_task import SimuHomeTask

    task = SimuHomeTask()
    episodes = task.load_data(
        data_path=data_path,
        num_samples=max_samples,
        query_types=query_types or ["qt1", "qt2", "qt3"],
        cases=cases or ["feasible", "infeasible"],
        difficulty="all",
    )
    texts = [simuhome_episode_to_text(ep, tokenizer=tokenizer) for ep in episodes]
    logger.info(
        f"Loaded {len(texts)} SimuHome training samples from {data_path}"
    )
    return texts[:max_samples]


def load_quant_task_texts(
    training_config, limit: int | None = None, tokenizer=None,
) -> list[str]:
    """按 training 配置加载 quant_task 训练文本."""
    source = getattr(training_config, "data_source", "calib_dir")
    if source != "quant_task":
        raise ValueError(f"Unsupported quant_task loader for data_source={source}")

    task_name = getattr(training_config, "quant_task", "simuhome")
    data_path = getattr(
        training_config,
        "quant_task_data_path",
        "./eval/edge_task/SimuHome/data/benchmark",
    )
    max_samples = limit or training_config.max_train_samples

    if task_name == "simuhome":
        return load_simuhome_texts(
            data_path=data_path,
            max_samples=max_samples,
            query_types=getattr(training_config, "quant_task_query_types", None),
            cases=getattr(training_config, "quant_task_cases", None),
            tokenizer=tokenizer,
        )
    raise ValueError(f"Unsupported quant_task: {task_name}")


def count_quant_task_samples(training_config, min_needed: int) -> int:
    """统计可用训练样本数（需加载全集，不能用 min_needed 作为 limit）。"""
    del min_needed
    return len(load_quant_task_texts(training_config, limit=None))


def load_general_texts(training_config, tokenizer=None) -> list[str]:
    """加载通用语料 (WikiText-2 raw) 作为 QAT 训练文本.

    按空行切分段落, 过滤太短段落与 wikitext 标题行 ('= Title =').
    优先读 train 分片; general_data_path 可指向目录或单个文件。
    """
    path = getattr(training_config, "general_data_path", None) or str(
        _project_root() / "eval" / "general" / "wikitext2" / "raw"
    )
    max_samples = training_config.max_train_samples

    p = Path(path)
    files: list[Path] = []
    if p.is_dir():
        for pat in ("*train*.txt", "*train*.raw", "*train*", "*.txt", "*.raw"):
            files = sorted(p.glob(pat))
            if files:
                break
    elif p.is_file():
        files = [p]

    texts: list[str] = []
    buf: list[str] = []

    def _flush() -> None:
        if not buf:
            return
        para = " ".join(buf).strip()
        # 过滤 wikitext 标题行与过短段落
        if len(para) > 200 and not para.startswith("="):
            texts.append(para)

    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    _flush()
                    buf.clear()
                    if len(texts) >= max_samples:
                        break
                    continue
                buf.append(s)
        if len(texts) >= max_samples:
            break
    if len(texts) < max_samples:
        _flush()

    logger.info(f"Loaded {len(texts)} general-corpus training samples from {path}")
    return texts[:max_samples]
