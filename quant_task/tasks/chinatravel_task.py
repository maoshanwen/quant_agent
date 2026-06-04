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

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
QUANT_TASK_ROOT = PROJECT_ROOT / "quant_task"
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


def _build_react_messages(query: str, env, lang: str) -> list[dict]:
    """Build messages for a single-shot plan generation."""
    if lang == "en":
        system = (
            "You are a travel planning assistant. Given a travel query and available tools, "
            "generate a complete travel itinerary in JSON format.\n\n"
            "Available information sources:\n"
            "- attractions_keys(city): list attraction fields\n"
            "- attractions_select(city, key, filter_func): search attractions\n"
            "- accommodations_select(city, key, filter_func): search hotels\n"
            "- restaurants_select(city, key, filter_func): search restaurants\n"
            "- intercity_transport_select(type, from, to, date): search flights/trains\n"
            "- goto(from_place, to_place, city): get local transport options\n\n"
            "Output a JSON travel plan with: people_number, start_city, target_city, "
            "and itinerary (list of days with activities)."
        )
    else:
        system = (
            "你是一个旅行规划助手。根据旅行需求和可用工具，生成完整的旅行计划（JSON格式）。\n\n"
            "可用信息源：\n"
            "- attractions_keys(城市): 查询景点字段\n"
            "- attractions_select(城市, 字段, 筛选函数): 搜索景点\n"
            "- accommodations_select(城市, 字段, 筛选函数): 搜索酒店\n"
            "- restaurants_select(城市, 字段, 筛选函数): 搜索餐厅\n"
            "- intercity_transport_select(类型, 出发地, 目的地, 日期): 搜索交通\n"
            "- goto(出发地, 目的地, 城市): 查询市内交通\n\n"
            "输出 JSON 旅行计划，包含：people_number, start_city, target_city, "
            "itinerary（每天的活动列表）。只输出 JSON。"
        )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": query},
    ]


def _evaluate_plan(
    query_id: str,
    query_data: dict,
    plan: dict,
    schema: dict,
) -> dict:
    """Run ChinaTravel's original evaluators on a plan."""
    _ensure_chinatravel_path()

    prev_cwd = os.getcwd()
    os.chdir(str(CHINATRAVEL_ROOT / "chinatravel" / "environment" / "tools"))

    scores = {}

    try:
        from chinatravel.evaluation.schema_constraint import evaluate_schema_constraints
        schema_rate, _, schema_pass_ids = evaluate_schema_constraints(
            [query_id], {query_id: plan}, schema=schema
        )
        scores["schema_pass"] = 1.0 if query_id in schema_pass_ids else 0.0
    except Exception as e:
        logger.warning("Schema eval failed for %s: %s", query_id, e)
        scores["schema_pass"] = 0.0

    try:
        from chinatravel.evaluation.commonsense_constraint import evaluate_commonsense_constraints
        macro, micro, _, comm_pass_ids = evaluate_commonsense_constraints(
            [query_id], {query_id: query_data}, {query_id: plan}, verbose=False
        )
        scores["commonsense_micro"] = micro / 100.0 if micro > 1.0 else micro
        scores["commonsense_pass"] = 1.0 if query_id in comm_pass_ids else 0.0
    except Exception as e:
        logger.warning("Commonsense eval failed for %s: %s", query_id, e)
        scores["commonsense_micro"] = 0.0
        scores["commonsense_pass"] = 0.0

    try:
        from chinatravel.evaluation.hard_constraint import evaluate_hard_constraints_v2
        comm_pass = [query_id] if scores.get("commonsense_pass", 0) > 0 else []
        macro, micro, _, _, _, logi_pass_ids = evaluate_hard_constraints_v2(
            [query_id], {query_id: query_data}, {query_id: plan},
            env_pass_id=comm_pass, verbose=False,
        )
        scores["logical_micro"] = micro / 100.0 if micro > 1.0 else micro
        scores["logical_pass"] = 1.0 if query_id in logi_pass_ids else 0.0
    except Exception as e:
        logger.warning("Hard constraint eval failed for %s: %s", query_id, e)
        scores["logical_micro"] = 0.0
        scores["logical_pass"] = 0.0

    os.chdir(prev_cwd)

    all_pass = all(scores.get(k, 0) > 0 for k in ["schema_pass", "commonsense_pass", "logical_pass"])
    scores["all_pass"] = 1.0 if all_pass else 0.0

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

            per_level = num_samples // len(levels) if len(levels) > 1 else num_samples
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
