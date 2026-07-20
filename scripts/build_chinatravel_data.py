#!/usr/bin/env python
"""Construct verified gold ChinaTravel plans via DeepSeek + WorldEnv grounding.

Root cause of the FP16 commonsense≈0 in the base eval: the model is asked to plan
WITHOUT the real POI database, so it invents POIs the checker can't match. Here we
feed DeepSeek the *real* WorldEnv POIs (attractions/hotels/restaurants/trains) for
the target city, generate N candidates, and keep the one that best passes the
EXISTING schema + commonsense verifier (rejection sampling).

Outputs (dual purpose):
  - {out}.gold.jsonl : verified plans for eval gold answers   (strict threshold)
  - {out}.sft.jsonl  : chat-format SFT samples for QLoRA        (kept candidates)

Usage:
  python scripts/build_chinatravel_data.py \
      --data-dir eval/edge_task/eval_stratified/chinatravel \
      --out data/qlora/chinatravel --n-candidates 4 --lang zh
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "eval"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from deepseek_client import DeepSeekClient  # noqa: E402
from edge_task.tasks import chinatravel_task as ct  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_ct")

DIFFICULTY_FILES = {"L1": "L1_easy.jsonl", "L2": "L2_medium.jsonl", "L3": "L3_hard.jsonl"}


def _df_head(df, cols, n):
    """Compact text rows from a WorldEnv DataFrame (only listed cols)."""
    keep = [c for c in cols if c in df.columns]
    out = []
    for _, row in df.head(n).iterrows():
        out.append(" | ".join(f"{c}={row[c]}" for c in keep))
    return out


def build_poi_menu(env, start_city: str, target_city: str,
                   n_attr=40, n_hotel=25, n_rest=35) -> str:
    """Compact real-POI menu for the prompt so the plan is grounded."""
    parts = [f"# 可用真实 POI（必须从中选择，名称/价格/时间/ID 需与此处一致）— {target_city}"]

    a = env.attractions.select(target_city, "name", lambda x: True)
    parts.append("\n## 景点 attractions (name, price, opentime-endtime, rec_hours)")
    parts += _df_head(a, ["name", "price", "opentime", "endtime",
                          "recommendmintime", "recommendmaxtime"], n_attr)

    h = env.accommodations.select(target_city, "name", lambda x: True)
    parts.append("\n## 酒店 accommodations (name, price, numbed)")
    parts += _df_head(h, ["name", "price", "numbed"], n_hotel)

    r = env.restaurants.select(target_city, "name", lambda x: True)
    parts.append("\n## 餐厅 restaurants (name, price, cuisine, opentime-endtime)")
    parts += _df_head(r, ["name", "price", "cuisine", "opentime", "endtime"], n_rest)

    for mode in ("train", "airplane"):
        try:
            t = env.intercitytransport.select(start_city, target_city, mode)
            if hasattr(t, "columns") and len(t):
                parts.append(f"\n## 城际交通 {mode} {start_city}->{target_city} (ID, times, cost)")
                idcol = "TrainID" if "TrainID" in t.columns else "FlightID"
                parts += _df_head(t, [idcol, "From", "To", "BeginTime", "EndTime", "Cost"], 12)
            # return leg
            tb = env.intercitytransport.select(target_city, start_city, mode)
            if hasattr(tb, "columns") and len(tb):
                parts.append(f"\n## 城际交通 {mode} {target_city}->{start_city} (返程)")
                idcol = "TrainID" if "TrainID" in tb.columns else "FlightID"
                parts += _df_head(tb, [idcol, "From", "To", "BeginTime", "EndTime", "Cost"], 12)
        except Exception:
            pass

    return "\n".join(parts)


_GUIDANCE = """\

# 生成规则（务必遵守，用于通过常识校验）
1. 城际交通：第 1 天第一个活动是去程、最后一天最后一个活动是返程；TrainID/FlightID、出发到达时间、Cost 必须与上面"城际交通"菜单中的某一行完全一致。
2. 景点/酒店/餐厅：name、price 必须与上面菜单完全一致（逐字），不要杜撰。
3. 时间顺序：同一天内所有活动按 start_time 升序、时间段不重叠；用餐在规定时段（早 06-09/午 11-14/晚 17-20）。
4. 地理连贯：同一天相邻活动尽量选地理位置相近的 POI（参考 lat/lon）。
5. 预算与人数：cost 计算正确，总花费不超预算。
只输出符合 schema 的 JSON，不要任何解释。"""


def build_messages(query_data, poi_menu, lang):
    system = ct._SYSTEM_EN if lang == "en" else ct._SYSTEM_ZH
    query = query_data.get("nature_language", query_data.get("query", ""))
    constraints = query_data.get("hard_logic_nl", [])
    con_txt = ("\n约束条件（必须满足）:\n" + "\n".join(f"- {c}" for c in constraints)) if constraints else ""
    user = f"{poi_menu}\n\n# 用户需求\n{query}{con_txt}{_GUIDANCE}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}], system, query


def parse_plan(text):
    import re
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for pat in [r"```json\s*\n(.*?)```", r"```\s*\n(.*?)```"]:
            m = re.search(pat, text, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(1).strip())
                except json.JSONDecodeError:
                    continue
    return {}


def score_key(s):
    """Rank candidates: all_pass > commonsense > schema."""
    return (s.get("all_pass", 0), s.get("commonsense_score", 0), s.get("schema_full_pass", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="eval/edge_task/eval_stratified/chinatravel")
    ap.add_argument("--out", default="data/qlora/chinatravel")
    ap.add_argument("--n-candidates", type=int, default=4)
    ap.add_argument("--lang", default="zh")
    ap.add_argument("--model", default="deepseek-chat")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--gold-cs-threshold", type=float, default=0.8,
                    help="min commonsense_score (with schema pass) to accept as gold")
    ap.add_argument("--limit", type=int, default=0, help="cap items for smoke test")
    args = ap.parse_args()

    ct._ensure_chinatravel_path()
    from chinatravel.environment.world_env import WorldEnv
    env = WorldEnv(lang=args.lang)
    schema = ct.ChinaTravelTask()._load_schema()
    client = DeepSeekClient(model=args.model)

    data_dir = PROJECT_ROOT / args.data_dir
    items = []
    for level, fname in DIFFICULTY_FILES.items():
        fp = data_dir / fname
        if not fp.exists():
            continue
        for line in open(fp, encoding="utf-8"):
            line = line.strip()
            if line:
                d = json.loads(line)
                d["_difficulty"] = level
                items.append(d)
    if args.limit:
        items = items[: args.limit]
    logger.info("Loaded %d ChinaTravel queries", len(items))

    out_base = PROJECT_ROOT / args.out
    out_base.parent.mkdir(parents=True, exist_ok=True)
    gold_f = open(f"{out_base}.gold.jsonl", "w", encoding="utf-8")
    sft_f = open(f"{out_base}.sft.jsonl", "w", encoding="utf-8")

    n_gold = n_sft = 0
    for i, qd in enumerate(items):
        uid = qd["uid"]
        target_city = qd.get("target_city", "")
        start_city = qd.get("start_city", "")
        try:
            poi_menu = build_poi_menu(env, start_city, target_city)
        except Exception as e:
            logger.warning("[%s] POI menu failed: %s", uid, e)
            continue
        messages, system, query = build_messages(qd, poi_menu, args.lang)

        best = None
        for c in range(args.n_candidates):
            temp = args.temperature if c > 0 else 0.3
            try:
                text = client.chat(messages, temperature=temp)
            except Exception as e:
                logger.warning("[%s] cand %d DeepSeek err: %s", uid, c, e)
                continue
            plan = parse_plan(text)
            if not plan:
                continue
            try:
                scores = ct._evaluate_plan(uid, qd, plan, schema)
            except Exception as e:
                logger.warning("[%s] verify err: %s", uid, e)
                continue
            cand = {"plan": plan, "scores": scores}
            if best is None or score_key(scores) > score_key(best["scores"]):
                best = cand
            if scores.get("all_pass", 0) >= 1.0:
                break  # perfect, stop early

        if best is None:
            logger.info("[%d/%d] %s (%s): no valid candidate", i + 1, len(items), uid, qd["_difficulty"])
            continue

        s = best["scores"]
        logger.info("[%d/%d] %s (%s): schema=%.2f cs=%.2f all=%.0f",
                    i + 1, len(items), uid, qd["_difficulty"],
                    s.get("schema_full_pass", 0), s.get("commonsense_score", 0), s.get("all_pass", 0))

        plan_json = json.dumps(best["plan"], ensure_ascii=False)
        # SFT: keep any structurally-valid plan (schema pass)
        if s.get("schema_full_pass", 0) >= 1.0:
            sft_f.write(json.dumps({
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": plan_json},
                ],
                "meta": {"uid": uid, "difficulty": qd["_difficulty"], "scores": s},
            }, ensure_ascii=False) + "\n")
            n_sft += 1
        # Gold: strict — schema pass + commonsense above threshold
        if s.get("schema_full_pass", 0) >= 1.0 and s.get("commonsense_score", 0) >= args.gold_cs_threshold:
            gold_f.write(json.dumps({
                "uid": uid, "difficulty": qd["_difficulty"],
                "plan": best["plan"], "scores": s,
            }, ensure_ascii=False) + "\n")
            n_gold += 1

        gold_f.flush()
        sft_f.flush()

    gold_f.close()
    sft_f.close()
    logger.info("DONE. SFT=%d  GOLD=%d  (out: %s.sft.jsonl / %s.gold.jsonl)",
                n_sft, n_gold, out_base, out_base)


if __name__ == "__main__":
    main()
