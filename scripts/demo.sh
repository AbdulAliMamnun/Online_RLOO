#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT"

python3 "$ROOT/scripts/run_online_rloo.py"
python3 "$ROOT/scripts/generate_report.py"
python3 "$ROOT/scripts/generate_charts.py"
python3 "$ROOT/scripts/build_website.py"

echo "Demo artifacts generated in $ROOT/docs"
