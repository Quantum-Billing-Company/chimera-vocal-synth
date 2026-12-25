#!/usr/bin/env bash
# Fetch the cleaned Tashkeela split of Fadel et al. (2019, MIT; github.com/AliOsm/arabic-text-diacritization)
# into data/, checked against the sha256s in RECIPE.md, for train.py and export.py.
#   tools/arabic-diacritizer/fetch-data.sh
set -euo pipefail
cd "$(dirname "$0")/data"
base="https://raw.githubusercontent.com/AliOsm/arabic-text-diacritization/master/dataset"
while read -r name sha; do
  if ! echo "$sha  $name" | sha256sum -c --status 2>/dev/null; then
    curl -fL -o "$name" "$base/$name"
    echo "$sha  $name" | sha256sum -c
  fi
done <<'LIST'
train.txt f8ce279b6788f6a4fd756075a087616c36d7803de46e48938e81c7d79cfcfcb5
val.txt 0fde23882c51fa41248324ff9a5e1cc2a921714389d7c3cba419fd5eeae9c710
test.txt 4e851ff836f0a178abb15d9f4a8bcf92748b77cc0d67030d9fae2fbe698baa12
LIST
