#!/usr/bin/env bash
# Runs the tests and every experiment; the equity experiments need both API keys (.env).
set -euo pipefail
cd "$(dirname "$0")"

python -m pytest
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5
python -m exp.exp3 --coverage-check
