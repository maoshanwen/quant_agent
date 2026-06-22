#!/bin/bash
# 下载离线评测数据 (无需访问 huggingface.co)
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
OUT_DIR="$PROJECT_DIR/eval/general/wikitext2/raw"
mkdir -p "$OUT_DIR"

BASE_URL="https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2"

echo "Downloading WikiText-2 to $OUT_DIR ..."
for f in test.txt train.txt valid.txt; do
  curl -L --retry 3 --connect-timeout 30 \
    -o "$OUT_DIR/$f" "$BASE_URL/$f"
  echo "  $f: $(wc -c < "$OUT_DIR/$f") bytes"
done

echo "Done. PPL eval will use: $OUT_DIR/test.txt"
