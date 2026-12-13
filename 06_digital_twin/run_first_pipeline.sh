#!/usr/bin/env bash
set -euo pipefail

python 06_digital_twin/generate_state_sequences.py
echo "Skipping microscopic XS surrogate training by default; use train_xs_surrogate.py --experimental for XSBench/GPU experiments."
