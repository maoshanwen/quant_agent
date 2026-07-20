#!/usr/bin/env python
"""Convert SimuHome labeled episodes into chat-format SFT samples.

SimuHome already ships gold labels (eval.required_actions). We reuse the EXACT
prompt the evaluator builds (system + home layout + query) and use the required
actions as the assistant target — no LLM calls needed.

Usage:
  python scripts/build_simuhome_sft.py \
      --data-dir eval/edge_task/eval_stratified/simuhome \
      --out data/qlora/simuhome
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SYSTEM = (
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


def build_user(episode: dict) -> str:
    config = episode.get("initial_home_config", {})
    rooms = config.get("rooms", {})
    lines = ["Home layout:"]
    for room_id, room_data in rooms.items():
        types = [d.get("device_type", "?") for d in room_data.get("devices", [])]
        lines.append(f"  - {room_id}: {', '.join(types)}")
    home_desc = "\n".join(lines)
    location = episode.get("user_location", "unknown")
    query = episode.get("query", "")
    return f"{home_desc}\n\nUser location: {location}\nUser: {query}"


def difficulty_from_path(path: str) -> str:
    # eval_stratified/simuhome/L1_simple/qt1_... -> L1
    parent = os.path.basename(os.path.dirname(path))
    return parent.split("_")[0] if parent[:1] == "L" else "all"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="eval/edge_task/eval_stratified/simuhome")
    ap.add_argument("--out", default="data/qlora/simuhome")
    args = ap.parse_args()

    files = sorted(glob.glob(str(PROJECT_ROOT / args.data_dir / "**" / "*.json"), recursive=True))
    out_base = PROJECT_ROOT / args.out
    out_base.parent.mkdir(parents=True, exist_ok=True)

    n_sft = n_skip = 0
    with open(f"{out_base}.sft.jsonl", "w", encoding="utf-8") as sft_f:
        for fp in files:
            try:
                ep = json.load(open(fp, encoding="utf-8"))
            except Exception:
                continue
            required = ep.get("eval", {}).get("required_actions", [])
            if not required:
                n_skip += 1
                continue
            assistant = json.dumps(
                {"actions": required, "response": "Executing the required actions for your request."},
                ensure_ascii=False,
            )
            sft_f.write(json.dumps({
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": build_user(ep)},
                    {"role": "assistant", "content": assistant},
                ],
                "meta": {
                    "file": os.path.basename(fp),
                    "difficulty": difficulty_from_path(fp),
                    "query_type": ep.get("meta", {}).get("query_type", ""),
                    "case": ep.get("meta", {}).get("case", ""),
                },
            }, ensure_ascii=False) + "\n")
            n_sft += 1

    print(f"DONE. SimuHome SFT={n_sft} (skipped {n_skip} without required_actions) -> {out_base}.sft.jsonl")


if __name__ == "__main__":
    main()
