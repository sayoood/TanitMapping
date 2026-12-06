#!/usr/bin/env bash
# Build the paper on the compute host: regenerate results from runs/eval, then compile into paper/build/.
set -euo pipefail
cd "$(dirname "$0")"
../../../venv/bin/python ../scripts/paper/make_results.py || echo "make_results failed; building with placeholders"
../../../venv/bin/python ../scripts/paper/make_figures.py || echo "make_figures failed"
mkdir -p build
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex > build/latexmk.log 2>&1 || { tail -n 40 build/latexmk.log; exit 1; }
echo "built $(pwd)/build/main.pdf"
