#!/bin/bash
# The zoom-generality experiment (design.md): correctness, backward compatibility, efficiency.
set -e
cd "$(dirname "$0")/../.."
export PYTHONPATH=$PWD
echo "commit $(git rev-parse HEAD)"
python -u research/zoom-generality/correctness.py
python -u research/zoom-generality/backward_compat.py
python -u research/zoom-generality/efficiency.py
