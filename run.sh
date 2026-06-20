#!/usr/bin/env bash
# End-to-end reproduction of arXiv:2601.00814 (CIDER-LM cross-lingual ontology
# alignment). Installs deps, (re)builds the dataset, runs the configured
# pipeline, and writes EVAL.md + artifacts. Component ablations are selected by
# config.json on each experiment branch (vary config, not this command).
set -euo pipefail

echo "== Installing dependencies =="
pip install --quiet --no-input -r requirements.txt

echo "== Building OAEI-MultiFarm-style ontology =="
python data/build_ontology.py

echo "== Running alignment pipeline =="
python align.py

echo "== Rendering charts =="
python make_charts.py
