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
    root = str(_project_root())
    if root not in sys.path:
        sys.path.insert(0, root)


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


def simuhome_episode_to_text(episode: dict) -> str:
    """SimuHome episode → 与 quant_task 离线评测一致的 SFT 文本."""
    user_msg = _build_simuhome_user_msg(episode)
    actions = episode.get("eval", {}).get("required_actions", [])
    assistant = json.dumps(
        {
            "actions": actions,
            "response": _default_response(episode),
        },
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
) -> list[str]:
    _ensure_quant_task_import()
    from quant_task.tasks.simuhome_task import SimuHomeTask

    task = SimuHomeTask()
    episodes = task.load_data(
        data_path=data_path,
        num_samples=max_samples,
        query_types=query_types or ["qt1", "qt2", "qt3"],
        cases=cases or ["feasible", "infeasible"],
        difficulty="all",
    )
    texts = [simuhome_episode_to_text(ep) for ep in episodes]
    logger.info(
        f"Loaded {len(texts)} SimuHome training samples from {data_path}"
    )
    return texts[:max_samples]


def load_quant_task_texts(training_config, limit: int | None = None) -> list[str]:
    """按 training 配置加载 quant_task 训练文本."""
    source = getattr(training_config, "data_source", "calib_dir")
    if source != "quant_task":
        raise ValueError(f"Unsupported quant_task loader for data_source={source}")

    task_name = getattr(training_config, "quant_task", "simuhome")
    data_path = getattr(
        training_config,
        "quant_task_data_path",
        "./quant_task/SimuHome/data/benchmark",
    )
    max_samples = limit or training_config.max_train_samples

    if task_name == "simuhome":
        return load_simuhome_texts(
            data_path=data_path,
            max_samples=max_samples,
            query_types=getattr(training_config, "quant_task_query_types", None),
            cases=getattr(training_config, "quant_task_cases", None),
        )
    raise ValueError(f"Unsupported quant_task: {task_name}")


def count_quant_task_samples(training_config, min_needed: int) -> int:
    """统计可用训练样本数（需加载全集，不能用 min_needed 作为 limit）。"""
    del min_needed
    return len(load_quant_task_texts(training_config, limit=None))
