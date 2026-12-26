#!/bin/bash
# Upstream codes/replay.py, unmodified, on a virtual display (needs a GPU).
set -e
cd /opt/repo/codes
# Not exec: as process 1 xvfb-run never receives the signal of Xvfb and hangs
xvfb-run -a -s "-screen 0 1600x1000x24" python3 replay.py --dataset_name "${1:-rectangle/20220914115144}"
