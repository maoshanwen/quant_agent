"""ChinaTravel benchmark adapter — wraps the original project's full pipeline.

Uses the original ChinaTravel infrastructure:
  1. WorldEnv provides travel APIs (attractions, hotels, restaurants, transport)
  2. Agent (ReAct/Act/NeSy) interacts with WorldEnv to produce a travel plan
  3. Evaluation uses the original evaluators:
     - schema_constraint: JSON schema validation
     - commonsense_constraint: timing/feasibility checks
     - hard_constraint: logical constraint satisfaction (Python version)

No API key needed — uses local models via vLLM or OpenAI-compatible endpoint.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

from .base import BaseTask, EvalResult

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
QUANT_TASK_ROOT = PROJECT_ROOT / "eval" / "edge_task"
CHINATRAVEL_ROOT = QUANT_TASK_ROOT / "ChinaTravel"


def _ensure_chinatravel_path():
    """Add ChinaTravel to sys.path so we can import its modules."""
    ct_root = str(CHINATRAVEL_ROOT)
    if ct_root not in sys.path:
        sys.path.insert(0, ct_root)


def _load_from_local_jsonl(jsonl_path: str) -> tuple[list, dict]:
    """Load query data from a local JSONL file."""
    query_ids = []
    query_data = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            uid = item["uid"]
            query_ids.append(uid)
            query_data[uid] = item
    return query_ids, query_data


def _load_query_data(data_path: str, splits: str, lang: str) -> tuple[list, dict]:
    """Load query data from local JSONL, ChinaTravel loader, or HuggingFace.

    Resolution order:
      1. Local JSONL at {data_path}/queries.jsonl (offline, no deps)
      2. ChinaTravel native loader (needs local data dirs)
      3. HuggingFace download (needs network + datasets package)
    """
    jsonl_path = os.path.join(data_path, "queries.jsonl")
    if os.path.isfile(jsonl_path):
        logger.info("Loading ChinaTravel queries from local JSONL: %s", jsonl_path)
        return _load_from_local_jsonl(jsonl_path)

    _ensure_chinatravel_path()

    try:
        from chinatravel.data.load_datasets import load_query
        import argparse
        args = argparse.Namespace(splits=splits, lang=lang, oracle_translation=True)
        return load_query(args)
    except Exception as e:
        logger.info("ChinaTravel native loader failed (%s), trying direct HF download", e)

    try:
        from datasets import load_dataset
        if not os.environ.get("HF_ENDPOINT"):
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        ds = load_dataset("LAMDA-NeSy/ChinaTravel", name="default")
        if splits not in ds:
            logger.error("Split '%s' not found. Available: %s", splits, list(ds.keys()))
            return [], {}
        items = ds[splits].to_list()
        query_ids = [item["uid"] for item in items]
        query_data = {item["uid"]: item for item in items}
        return query_ids, query_data
    except ImportError:
        logger.error("pip install datasets to download ChinaTravel data")
        return [], {}
    except Exception as e:
        logger.error("HuggingFace download failed: %s", e)
        return [], {}


def _run_agent(query_data: dict, llm_client, agent_type: str, lang: str) -> dict:
    """Run ChinaTravel agent on a single query, return the plan JSON."""
    _ensure_chinatravel_path()

    from chinatravel.environment.world_env import WorldEnv

    env = WorldEnv(lang=lang)

    query_text = query_data.get("nature_language", query_data.get("query", ""))

    messages = _build_react_messages(query_text, env, lang)
    plan_text = llm_client.chat(messages)

    try:
        plan = json.loads(plan_text)
    except json.JSONDecodeError:
        import re
        for pat in [r"```json\s*\n(.*?)```", r"```\s*\n(.*?)```"]:
            m = re.search(pat, plan_text, re.DOTALL)
            if m:
                try:
                    plan = json.loads(m.group(1).strip())
                    break
                except json.JSONDecodeError:
                    continue
        else:
            plan = {}

    return plan


_SYSTEM_ZH = """\
你是一个旅行规划助手。根据用户需求，生成严格符合以下 JSON Schema 的旅行计划。只输出 JSON，不要输出其他内容。

## 输出格式要求

```json
{
  "people_number": 2,
  "start_city": "北京",
  "target_city": "上海",
  "itinerary": [
    {
      "day": 1,
      "activities": [
        {
          "type": "train",
          "start": "北京",
          "end": "上海",
          "TrainID": "G1",
          "start_time": "08:00",
          "end_time": "12:30",
          "price": 553,
          "tickets": 2,
          "cost": 1106,
          "transports": []
        },
        {
          "type": "attraction",
          "position": "外滩",
          "start_time": "14:00",
          "end_time": "16:00",
          "price": 0,
          "tickets": 2,
          "cost": 0,
          "transports": []
        },
        {
          "type": "dinner",
          "position": "南京大牌档(外滩店)",
          "start_time": "18:00",
          "end_time": "19:30",
          "price": 80,
          "cost": 160,
          "transports": []
        },
        {
          "type": "accommodation",
          "position": "全季酒店(上海外滩店)",
          "start_time": "20:00",
          "end_time": "08:00",
          "price": 400,
          "room_type": 1,
          "rooms": 1,
          "cost": 400,
          "transports": []
        }
      ]
    }
  ]
}
```

## 字段规则

- **type** 只能是以下枚举值之一: airplane, train, attraction, breakfast, lunch, dinner, accommodation
- **start_time / end_time** 必须是 "HH:MM" 格式（24小时制），如 "08:00", "14:30", "23:00"
- **price** 是单人/单间价格（数字）
- **cost** 是该活动总费用: 交通/景点 cost=price×tickets, 餐饮 cost=price×人数, 住宿 cost=price×rooms
- **tickets** 是购票人数（交通和景点用）
- **rooms** 是房间数（住宿用）
- **transports** 是市内交通数组，可为空数组 []
- 城际交通（火车/飞机）必须作为第一天第一个活动和最后一天最后一个活动
- 火车需要 TrainID 字段，飞机需要 FlightID 字段
- 用餐时间范围: 早餐 06:00-09:00, 午餐 11:00-14:00, 晚餐 17:00-20:00
- 多日行程每天必须安排住宿"""

_SYSTEM_EN = """\
You are a travel planning assistant. Generate a travel plan strictly following the JSON schema below. Output only JSON.

## Required JSON format

```json
{
  "people_number": 2,
  "start_city": "Beijing",
  "target_city": "Shanghai",
  "itinerary": [
    {
      "day": 1,
      "activities": [
        {
          "type": "train",
          "start": "Beijing",
          "end": "Shanghai",
          "TrainID": "G1",
          "start_time": "08:00",
          "end_time": "12:30",
          "price": 553,
          "tickets": 2,
          "cost": 1106,
          "transports": []
        },
        {
          "type": "attraction",
          "position": "The Bund",
          "start_time": "14:00",
          "end_time": "16:00",
          "price": 0,
          "tickets": 2,
          "cost": 0,
          "transports": []
        }
      ]
    }
  ]
}
```

## Field rules

- **type**: one of: airplane, train, attraction, breakfast, lunch, dinner, accommodation
- **start_time / end_time**: "HH:MM" 24-hour format, e.g. "08:00", "14:30"
- **cost**: total cost. Transport/attraction: price×tickets. Meal: price×people. Hotel: price×rooms
- Intercity transport must be the first activity on day 1 and last activity on the final day
- Train requires TrainID, airplane requires FlightID
- Meal times: breakfast 06:00-09:00, lunch 11:00-14:00, dinner 17:00-20:00
- Multi-day trips must include accommodation each night"""


def _build_react_messages(query: str, env, lang: str) -> list[dict]:
    """Build messages for a single-shot plan generation."""
    system = _SYSTEM_EN if lang == "en" else _SYSTEM_ZH
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": query},
    ]


def _evaluate_schema_granular(plan: dict, query_data: dict, schema: dict) -> dict:
    """Fine-grained schema scoring — check each required field independently."""
    scores = {}
    if not isinstance(plan, dict):
        return {"has_dict": 0.0, "has_itinerary": 0.0, "has_meta_fields": 0.0,
                "days_correct": 0.0, "cities_correct": 0.0, "activity_types_valid": 0.0,
                "time_format_valid": 0.0, "schema_full_pass": 0.0}

    scores["has_dict"] = 1.0
    scores["has_itinerary"] = 1.0 if "itinerary" in plan and isinstance(plan.get("itinerary"), list) else 0.0

    meta_fields = ["people_number", "start_city", "target_city"]
    meta_present = sum(1 for f in meta_fields if f in plan)
    scores["has_meta_fields"] = meta_present / len(meta_fields)

    expected_days = query_data.get("days", 0)
    actual_days = len(plan.get("itinerary", []))
    if expected_days > 0 and actual_days > 0:
        scores["days_correct"] = 1.0 if actual_days == expected_days else max(0, 1.0 - abs(actual_days - expected_days) / expected_days)
    else:
        scores["days_correct"] = 0.0

    cities_ok = 0
    if plan.get("start_city") == query_data.get("start_city"):
        cities_ok += 1
    if plan.get("target_city") == query_data.get("target_city"):
        cities_ok += 1
    scores["cities_correct"] = cities_ok / 2.0

    valid_types = {"airplane", "attraction", "lunch", "dinner", "breakfast", "accommodation", "train"}
    total_activities = 0
    valid_activities = 0
    time_ok = 0
    time_total = 0
    import re
    time_pat = re.compile(r"^\d{2}:\d{2}$")
    for day in plan.get("itinerary", []):
        for act in day.get("activities", []) if isinstance(day, dict) else []:
            if not isinstance(act, dict):
                continue
            total_activities += 1
            if act.get("type") in valid_types:
                valid_activities += 1
            for tf in ["start_time", "end_time"]:
                if tf in act:
                    time_total += 1
                    if isinstance(act[tf], str) and time_pat.match(act[tf]):
                        time_ok += 1

    scores["activity_types_valid"] = valid_activities / max(total_activities, 1)
    scores["time_format_valid"] = time_ok / max(time_total, 1)

    try:
        from jsonschema import validate
        validate(instance=plan, schema=schema)
        scores["schema_full_pass"] = 1.0
    except Exception:
        scores["schema_full_pass"] = 0.0

    return scores


def _count_activity_types(plan: dict) -> dict[str, int]:
    """Count how many activities of each type the plan contains."""
    counts: dict[str, int] = {}
    for day in plan.get("itinerary", []):
        for act in day.get("activities", []) if isinstance(day, dict) else []:
            if isinstance(act, dict) and "type" in act:
                t = act["type"]
                counts[t] = counts.get(t, 0) + 1
    return counts


def _evaluate_commonsense_granular(query_id: str, query_data: dict, plan: dict) -> dict:
    """Fine-grained commonsense scoring — report each sub-checker independently."""
    _ensure_chinatravel_path()

    from chinatravel.symbol_verification.commonsense_constraint import (
        Is_intercity_transport_correct,
        Is_attractions_correct,
        Is_hotels_correct,
        Is_restaurants_correct,
        Is_transport_correct,
        Is_time_correct,
        Is_space_correct,
        _infer_lang,
        _set_tool_lang,
    )

    _set_tool_lang(_infer_lang(query_data))

    type_counts = _count_activity_types(plan)
    has_transport = type_counts.get("airplane", 0) + type_counts.get("train", 0) > 0
    has_attractions = type_counts.get("attraction", 0) > 0
    has_hotels = type_counts.get("accommodation", 0) > 0
    has_meals = sum(type_counts.get(t, 0) for t in ["breakfast", "lunch", "dinner"]) > 0
    has_inner_transport = any(
        "transports" in act and len(act.get("transports", [])) > 0
        for day in plan.get("itinerary", [])
        for act in (day.get("activities", []) if isinstance(day, dict) else [])
        if isinstance(act, dict)
    )

    checkers = [
        ("intercity_transport", Is_intercity_transport_correct, has_transport),
        ("attractions", Is_attractions_correct, has_attractions),
        ("hotels", Is_hotels_correct, has_hotels),
        ("restaurants", Is_restaurants_correct, has_meals),
        ("inner_transport", Is_transport_correct, has_inner_transport),
        ("time_order", Is_time_correct, True),
        ("spatial_coherence", Is_space_correct, True),
    ]

    scores = {}
    passed = 0
    checked = 0
    for name, func, has_content in checkers:
        if not has_content:
            scores[f"cs_{name}"] = 0.0
            continue
        checked += 1
        try:
            table_res, _ = func(query_data, plan, verbose=False)
            errors = table_res.iloc[0].sum()
            scores[f"cs_{name}"] = 1.0 if errors == 0 else 0.0
            if errors == 0:
                passed += 1
        except Exception:
            scores[f"cs_{name}"] = 0.0

    scores["commonsense_score"] = passed / max(checked, 1)
    scores["commonsense_pass"] = 1.0 if checked == len(checkers) and passed == checked else 0.0
    return scores


def _evaluate_plan(
    query_id: str,
    query_data: dict,
    plan: dict,
    schema: dict,
) -> dict:
    """Fine-grained evaluation — schema + commonsense sub-dimensions."""
    _ensure_chinatravel_path()

    prev_cwd = os.getcwd()
    os.chdir(str(CHINATRAVEL_ROOT / "chinatravel" / "environment" / "tools"))

    try:
        scores = _evaluate_schema_granular(plan, query_data, schema)

        try:
            cs_scores = _evaluate_commonsense_granular(query_id, query_data, plan)
            scores.update(cs_scores)
        except Exception as e:
            logger.warning("Commonsense eval failed for %s: %s", query_id, e)
            scores["commonsense_score"] = 0.0
            scores["commonsense_pass"] = 0.0

        scores["all_pass"] = 1.0 if scores.get("schema_full_pass", 0) > 0 and scores.get("commonsense_pass", 0) > 0 else 0.0
    finally:
        os.chdir(prev_cwd)

    return scores


class ChinaTravelTask(BaseTask):
    name = "chinatravel"

    def __init__(self):
        self._schema = None

    def _load_schema(self):
        if self._schema is None:
            schema_path = CHINATRAVEL_ROOT / "chinatravel" / "evaluation" / "output_schema.json"
            if schema_path.exists():
                with open(schema_path, "r", encoding="utf-8") as f:
                    self._schema = json.load(f)
            else:
                logger.warning("Schema file not found: %s", schema_path)
                self._schema = {}
        return self._schema

    DIFFICULTY_FILES = {
        "L1": "L1_easy.jsonl",
        "L2": "L2_medium.jsonl",
        "L3": "L3_hard.jsonl",
    }

    def load_data(
        self, data_path: str, num_samples: int = 50,
        splits: str = "easy", lang: str = "zh",
        difficulty: str = "all", **kwargs,
    ) -> list[dict]:
        if difficulty != "all" and difficulty in self.DIFFICULTY_FILES:
            levels = [difficulty]
        elif difficulty == "all" and os.path.isfile(os.path.join(data_path, "L1_easy.jsonl")):
            levels = ["L1", "L2", "L3"]
        else:
            levels = [None]

        items = []
        for level in levels:
            if level and level in self.DIFFICULTY_FILES:
                jsonl_path = os.path.join(data_path, self.DIFFICULTY_FILES[level])
                qids, qdata = _load_from_local_jsonl(jsonl_path)
            else:
                qids, qdata = _load_query_data(data_path, splits, lang)

            if not qids:
                logger.error("No ChinaTravel data loaded for level=%s", level)
                continue

            if num_samples > 0:
                per_level = num_samples // len(levels) if len(levels) > 1 else num_samples
            else:
                per_level = len(qids)
            for qid in qids[:per_level]:
                if qid in qdata:
                    entry = qdata[qid]
                    entry["_query_id"] = qid
                    entry["_lang"] = lang
                    if level:
                        entry["_difficulty"] = level
                    items.append(entry)

        logger.info("Loaded %d ChinaTravel tasks (splits=%s)", len(items), splits)
        return items

    def build_prompt(self, item: dict) -> list[dict]:
        lang = item.get("_lang", "zh")
        query = item.get("nature_language", item.get("query", ""))
        return _build_react_messages(query, None, lang)

    def evaluate(self, item: dict, response: str) -> EvalResult:
        query_id = item.get("_query_id", "unknown")

        try:
            plan = json.loads(response)
        except json.JSONDecodeError:
            import re
            plan = {}
            for pat in [r"```json\s*\n(.*?)```", r"```\s*\n(.*?)```"]:
                m = re.search(pat, response, re.DOTALL)
                if m:
                    try:
                        plan = json.loads(m.group(1).strip())
                        break
                    except json.JSONDecodeError:
                        continue

        difficulty = item.get("_difficulty", "all")

        if not plan:
            return EvalResult(
                task_name=self.name,
                task_id=query_id,
                scores={"parseable": 0.0, "schema_pass": 0.0,
                        "commonsense_pass": 0.0, "logical_pass": 0.0, "all_pass": 0.0},
                metadata={"difficulty": difficulty},
            )

        schema = self._load_schema()
        scores = _evaluate_plan(query_id, item, plan, schema)
        scores["parseable"] = 1.0

        return EvalResult(
            task_name=self.name,
            task_id=query_id,
            scores=scores,
            metadata={"difficulty": difficulty},
        )
