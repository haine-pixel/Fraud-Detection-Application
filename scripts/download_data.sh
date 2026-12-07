#!/usr/bin/env bash
# Downloads the Sparkov simulated credit card transactions dataset (~500 MB)
# into data/raw/. Original source: https://www.kaggle.com/datasets/kartik2112/fraud-detection
# This script uses a public Hugging Face mirror so no Kaggle account is needed,
# and verifies the files against known SHA-256 checksums.
set -euo pipefail
cd "$(dirname "$0")/../data"
mkdir -p raw && cd raw

BASE="https://huggingface.co/datasets/SlimG/transactions/resolve/main"
while read -r sha f; do
  if [[ ! -f $f ]]; then
    echo "Downloading $f..."
    curl -fL --progress-bar -o "$f.part" "$BASE/$f" && mv "$f.part" "$f"
  fi
  echo "$sha  $f" | shasum -a 256 -c -
done <<'SUMS'
fd7139200dbfcbed0b6742bbe05a4f1abce532c4fef20918228a651647a3e75d fraudTrain.csv
12d553ab19440c752d2531ee1af44bb64f12cc3d3839f1649f19e81c230545f0 fraudTest.csv
SUMS
