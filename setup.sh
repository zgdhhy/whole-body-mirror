#!/usr/bin/env bash
# One-shot environment setup for `arena show` (PolicyArena + x2motion side by side).
# Usage:  bash setup.sh            (run from anywhere; operates on the directory holding this script)
# Mirror: UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/ bash setup.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

command -v uv >/dev/null || { echo "!! uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
[ -x /usr/bin/python3.10 ] || echo "!! /usr/bin/python3.10 not found (Ubuntu 22.04 ships it); uv will try to download a 3.10"

echo "== [1/4] verifying x2motion assets (X2 model, PEAR, MediaPipe)"
(cd "$ROOT/x2motion/assets" && sha256sum -c --quiet --ignore-missing checksums.sha256) && echo "   ok"
echo "   (missing files are skipped; see README.md '大文件去哪了' if the models are not there yet)"

echo "== [2/4] PolicyArena env (.venv, Python 3.12, from uv.lock)"
(cd "$ROOT/PolicyArena" && uv sync --frozen --python 3.12)

echo "== [3/4] x2motion live env (.venv-live, Python 3.10, MediaPipe + onnxruntime-gpu, from uv.lock)"
(cd "$ROOT/x2motion" && UV_PROJECT_ENVIRONMENT=.venv-live uv sync --frozen --python 3.10 --group dev --extra retarget --extra live)

echo "== [4/4] checking the live env (PEAR must see CUDA)"
(cd "$ROOT/x2motion" && .venv-live/bin/python - <<'EOF'
import sys
sys.path.insert(0, "src/x2u/live/pear")
import cv2, mediapipe, onnxruntime as ort, x2u
from pear_anim.backends.onnx_backend import _providers
p = _providers()
print("   x2u:", x2u.__file__)
print("   onnxruntime", ort.__version__, "| opencv", cv2.__version__, "| mediapipe", mediapipe.__version__)
print("   PEAR providers:", p)
if not any("CUDA" in (x if isinstance(x, str) else x[0]) for x in p):
    print("!! CUDAExecutionProvider missing: PEAR requires CUDA unless --allow-cpu is set. Check nvidia-smi / driver.")
EOF
)
echo
echo "done. direct camera test:  cd \"$ROOT/PolicyArena\" && uv run arena show --source webcam:0 --perception mediapipe --trigger auto"
echo "open http://localhost:8080. For the default ROS2/PEAR setup, see README.md."
