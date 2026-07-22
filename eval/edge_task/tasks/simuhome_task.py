"""SimuHome benchmark adapter — wraps the original project's full pipeline.

Uses the original SimuHome infrastructure:
  1. FastAPI simulator server simulates a smart home environment
  2. ReAct agent interacts with simulator via tool calls (get_room_states,
     get_room_devices, set_device_attribute, etc.)
  3. Evaluation compares final simulator state against expected goals

Two modes:
  - Full mode (simulator running): uses SmartHomeClient + real agent loop
  - Offline mode (no simulator): static action matching against eval.required_actions

No API key needed — LLM points to local vLLM/Ollama endpoint.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from glob import glob
from pathlib import Path
from typing import Optional

from .base import BaseTask, EvalResult

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
QUANT_TASK_ROOT = PROJECT_ROOT / "eval" / "edge_task"
SIMUHOME_ROOT = QUANT_TASK_ROOT / "SimuHome"


def _ensure_simuhome_path():
    sh_root = str(SIMUHOME_ROOT)
    if sh_root not in sys.path:
        sys.path.insert(0, sh_root)


def _check_simulator_health(base_url: str) -> bool:
    """Check if the SimuHome simulator is running."""
    try:
        from urllib.request import urlopen
        with urlopen(f"{base_url}/api/__health__", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def _run_with_simulator(
    episode: dict,
    llm_client,
    base_url: str,
    strategy: str,
    max_steps: int,
) -> dict:
    """Run episode through the real simulator using original pipeline."""
    _ensure_simuhome_path()

    from src.clients.smarthome_client import SmartHomeClient
    from src.agents.providers.openai_provider import OpenAIChatProvider
    from src.pipelines.episode_evaluation.runner import run_single_config

    provider = OpenAIChatProvider(
        model=llm_client.model,
        temperature=llm_client.temperature,
        api_key="EMPTY",
        api_base=llm_client._client.base_url.rstrip("/"),
    )

    import tempfile
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, dir="/tmp"
    ) as f:
        json.dump(episode, f, ensure_ascii=False)
        tmp_path = f.name

    try:
        result = run_single_config(
            cfg_path=tmp_path,
            base_url=base_url,
            timeout=30,
            max_steps=max_steps,
            agent_strategy=strategy,
            main_llm=provider,
            judge_llms=[],
        )
        return result
    except Exception as e:
        logger.error("Simulator run failed: %s", e)
        return {"evaluation_result": {"score": -1, "error_type": str(e)}}
    finally:
        os.unlink(tmp_path)


def _run_offline(episode: dict, llm_client) -> dict:
    """Run episode without simulator — static prompt + action matching."""
    query = episode.get("query", "")
    config = episode.get("initial_home_config", {})

    rooms = config.get("rooms", {})
    home_desc_lines = ["Home layout:"]
    for room_id, room_data in rooms.items():
        devices = room_data.get("devices", [])
        types = [d.get("device_type", "?") for d in devices]
        home_desc_lines.append(f"  - {room_id}: {', '.join(types)}")
    home_desc = "\n".join(home_desc_lines)

    location = episode.get("user_location", "unknown")

    system = (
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
    user_msg = f"{home_desc}\n\nUser location: {location}\nUser: {query}"

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]
    response = llm_client.chat(messages)

    predicted = _parse_actions(response)
    expected = episode.get("eval", {}).get("required_actions", [])
    goals = episode.get("eval", {}).get("goals", [])

    action_score = _match_actions(predicted, expected)
    goal_score = _match_goals(predicted, goals)

    return {
        "evaluation_result": {
            "score": 1 if action_score == 1.0 and goal_score == 1.0 else 0,
            "action_match": action_score,
            "goal_coverage": goal_score,
        },
        "tools_invoked": predicted,
        "mode": "offline",
        "response": response,
    }


def _strip_thinking(text: str) -> str:
    """Remove Qwen3-style <think>...</think> wrappers before JSON parsing."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)


def _scan_balanced_json_objects(text: str):
    """Yield candidate JSON object substrings using a brace-depth scan.

    Tracks string literals (including escapes) so braces inside strings are
    ignored. Yields each top-level ``{...}`` block in source order.
    """
    depth = 0
    start = -1
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    yield text[start : i + 1]
                    start = -1


def _parse_actions(response: str) -> list[dict]:
    response = _strip_thinking(response)

    # 1) Fenced ```json``` / ``` blocks
    for pat in [r"```json\s*\n(.*?)```", r"```\s*\n(.*?)```"]:
        m = re.search(pat, response, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(1).strip())
                return parsed.get("actions", []) if isinstance(parsed, dict) else []
            except json.JSONDecodeError:
                continue

    # 2) Whole response is valid JSON
    try:
        parsed = json.loads(response.strip())
        return parsed.get("actions", []) if isinstance(parsed, dict) else []
    except json.JSONDecodeError:
        pass

    # 3) Fallback: walk balanced {...} blocks, pick the first one that contains
    #    an ``actions`` key. Tolerates prose-mixed output ("Sure! Here it is: {...}.").
    for candidate in _scan_balanced_json_objects(response):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "actions" in parsed:
            actions = parsed.get("actions", [])
            return actions if isinstance(actions, list) else []

    return []


def _match_actions(predicted: list[dict], expected: list[dict]) -> float:
    if not expected:
        return 1.0
    if not predicted:
        return 0.0
    matched = 0
    for exp in expected:
        exp_tool = exp.get("tool", "")
        exp_params = exp.get("params", {})
        for pred in predicted:
            if pred.get("tool", "") == exp_tool:
                if all(
                    str(pred.get("params", {}).get(k, "")).lower() == str(v).lower()
                    for k, v in exp_params.items()
                ):
                    matched += 1
                    break
    return matched / len(expected)


def _match_goals(predicted: list[dict], goals: list[dict]) -> float:
    if not goals:
        return 1.0
    achieved = 0
    for goal in goals:
        target_room = goal.get("room_id", "")
        target_device = goal.get("device_id", "")
        for pred in predicted:
            params = pred.get("params", {})
            if target_room and params.get("room_id") == target_room:
                achieved += 1
                break
            if target_device and params.get("device_id") == target_device:
                achieved += 1
                break
    return achieved / len(goals)


class SimuHomeTask(BaseTask):
    name = "simuhome"

    DIFFICULTY_MAP = {
        "L1": ["qt1"],
        "L2": ["qt2"],
        "L3": ["qt3"],
        "L4": ["qt4-1", "qt4-2", "qt4-3"],
    }

    def load_data(
        self,
        data_path: str,
        num_samples: int = 50,
        query_types: list[str] | None = None,
        cases: list[str] | None = None,
        difficulty: str = "all",
        **kwargs,
    ) -> list[dict]:
        if difficulty != "all" and difficulty in self.DIFFICULTY_MAP:
            level_dirs = {difficulty: self.DIFFICULTY_MAP[difficulty]}
        elif difficulty == "all" and os.path.isdir(os.path.join(data_path, "L1_query")):
            level_dirs = {
                "L1": None, "L2": None, "L3": None, "L4": None,
            }
        else:
            level_dirs = {None: query_types or ["qt1", "qt2", "qt3"]}

        if cases is None:
            cases = ["feasible"]

        subdir_map = {"L1": "L1_query", "L2": "L2_single_action",
                      "L3": "L3_multi_action", "L4": "L4_complex"}

        items = []
        for level, qt_override in level_dirs.items():
            subdir = subdir_map.get(level, "")
            if level and subdir and os.path.isdir(os.path.join(data_path, subdir)):
                scan_dir = os.path.join(data_path, subdir)
                files = sorted(glob(os.path.join(scan_dir, "*.json")))
                per_level = num_samples // len(level_dirs) if len(level_dirs) > 1 else num_samples
                for fpath in files[:per_level]:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    data["_source_file"] = os.path.basename(fpath)
                    data["_difficulty"] = level
                    items.append(data)
            else:
                qts = qt_override or query_types or ["qt1", "qt2", "qt3"]
                per_group = max(1, num_samples // (len(qts) * len(cases)))
                for qt in qts:
                    qt_level = next((k for k, v in self.DIFFICULTY_MAP.items() if qt in v), None)
                    for case in cases:
                        pattern = os.path.join(data_path, f"{qt}_{case}_seed_*.json")
                        files = sorted(glob(pattern))
                        for fpath in files[:per_group]:
                            with open(fpath, "r", encoding="utf-8") as f:
                                data = json.load(f)
                            data["_source_file"] = os.path.basename(fpath)
                            if qt_level:
                                data["_difficulty"] = qt_level
                            items.append(data)

        logger.info("Loaded %d SimuHome tasks (difficulty=%s)", len(items), difficulty)
        return items

    def build_prompt(self, item: dict) -> list[dict]:
        return []

    def evaluate(self, item: dict, response: str) -> EvalResult:
        return EvalResult(task_name=self.name, task_id="")

    def run_item(self, item: dict, llm_client, **kwargs) -> EvalResult:
        simulator_port = kwargs.get("simulator_port", 8080)
        strategy = kwargs.get("strategy", "react")
        max_steps = kwargs.get("max_steps", 20)
        base_url = f"http://localhost:{simulator_port}"

        task_id = item.get("_source_file", "unknown")
        qt = item.get("meta", {}).get("query_type", "")
        case = item.get("meta", {}).get("case", "")

        use_simulator = _check_simulator_health(base_url)

        if use_simulator:
            logger.info("Running %s with live simulator", task_id)
            result = _run_with_simulator(item, llm_client, base_url, strategy, max_steps)
        else:
            if not hasattr(self, "_warned_offline"):
                logger.warning(
                    "SimuHome simulator not running at %s. "
                    "Using offline mode (static action matching). "
                    "For full evaluation, start the simulator: "
                    "cd quant_task/SimuHome && python -m uvicorn src.simulator.api.app:app --port %d",
                    base_url, simulator_port,
                )
                self._warned_offline = True
            result = _run_offline(item, llm_client)

        eval_result = result.get("evaluation_result", {})
        score = eval_result.get("score", 0)
        mode = result.get("mode", "simulator")

        scores = {"score": float(max(score, 0))}
        if "action_match" in eval_result:
            scores["action_match"] = eval_result["action_match"]
        if "goal_coverage" in eval_result:
            scores["goal_coverage"] = eval_result["goal_coverage"]

        return EvalResult(
            task_name=self.name,
            task_id=task_id,
            scores=scores,
            metadata={
                "query_type": qt,
                "case": case,
                "mode": mode,
                "error_type": eval_result.get("error_type"),
                "difficulty": item.get("_difficulty", "all"),
            },
            response=result.get("response", ""),
        )
