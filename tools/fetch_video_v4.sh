#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Isolate PyTorch from rav25 and use CPU wheels to keep the optional install small.
python3 -m venv .venv-video-v4
py=.venv-video-v4/bin/python
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3'
"$py" -m pip install 'transformers>=4.46,<5' 'huggingface_hub<1' pillow scipy numpy opencv-python-headless
"$py" -m tools.video_offline.providers_v4 "$@"
