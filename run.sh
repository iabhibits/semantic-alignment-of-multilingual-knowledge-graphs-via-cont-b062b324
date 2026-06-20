#!/usr/bin/env bash
# Minimal end-to-end reproduction of arXiv:2601.00814 (CIDER-LM
# cross-lingual ontology alignment). Installs deps, runs the pipeline,
# and writes EVAL.md + artifacts.
set -euo pipefail

echo "== Installing dependencies =="
pip install --quiet --no-input -r requirements.txt

echo "== Running cross-lingual alignment pipeline =="
python align.py
