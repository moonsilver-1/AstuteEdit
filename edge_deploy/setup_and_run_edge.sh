#!/usr/bin/env bash
# One-click real-hardware edge deployment & benchmark suite for:
#   - Raspberry Pi 5B (4GB RAM, ARM Cortex-A76 aarch64)
#   - NVIDIA Jetson Orin Nano (8GB RAM, ARM Cortex-A78AE + Ampere GPU, JetPack 5/6)
#
# Usage:
#   bash edge_deploy/setup_and_run_edge.sh [--mirror] [--quick] [--extra-args "..."]
#
# Options:
#   --mirror       Use Tsinghua PyPI mirror for faster pip installs in CN
#   --quick        Quick smoke run (runs=50, power-duration=2.0, hai23 only)
#   --no-venv      Use the currently active Python/conda environment directly

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

USE_MIRROR=0
QUICK_MODE=0
NO_VENV=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mirror) USE_MIRROR=1; shift ;;
    --quick) QUICK_MODE=1; shift ;;
    --no-venv) NO_VENV=1; shift ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

PIP_INDEX_ARGS=()
if [[ "${USE_MIRROR}" -eq 1 ]]; then
  PIP_INDEX_ARGS=(-i https://pypi.tuna.tsinghua.edu.cn/simple)
fi

echo "=================================================================="
echo " AstuteEdit-Mamba | Real-Hardware Edge Deployment & Benchmark"
echo "=================================================================="

BOARD_MODEL="Unknown"
if [[ -f /proc/device-tree/model ]]; then
  BOARD_MODEL="$(tr -d '\0' < /proc/device-tree/model)"
fi
IS_JETSON=0
IS_RPI=0
if [[ -f /etc/nv_tegra_release ]] || echo "${BOARD_MODEL}" | grep -iqE "jetson|orin"; then
  IS_JETSON=1
elif echo "${BOARD_MODEL}" | grep -iq "raspberry pi"; then
  IS_RPI=1
fi

echo "[Hardware] Model : ${BOARD_MODEL}"
echo "[Hardware] Arch  : $(uname -m) | Kernel: $(uname -r)"
echo "[Hardware] RAM   : $(free -h | awk '/Mem:/ {print $2}')"

if [[ "${IS_JETSON}" -eq 1 ]]; then
  echo "[Jetson] L4T     : $(head -n 1 /etc/nv_tegra_release 2>/dev/null || echo 'N/A')"
  if command -v nvpmodel >/dev/null 2>&1; then
    echo "[Jetson] Mode    : $(nvpmodel -q 2>/dev/null | tr '\n' ' ' || echo 'N/A')"
  fi
  echo "[Tip] For repeatable paper numbers on Jetson Orin Nano, consider running:"
  echo "      sudo nvpmodel -m 0 && sudo jetson_clocks   (before running this script)"
elif [[ "${IS_RPI}" -eq 1 ]]; then
  if command -v vcgencmd >/dev/null 2>&1; then
    echo "[RPi5] Throttled : $(vcgencmd get_throttled 2>/dev/null || echo 'N/A')"
    echo "[RPi5] Temp      : $(vcgencmd measure_temp 2>/dev/null || echo 'N/A')"
    echo "[RPi5] ARM Clock : $(vcgencmd measure_clock arm 2>/dev/null || echo 'N/A')"
  fi
  if [[ -f /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]]; then
    echo "[RPi5] Governor  : $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  fi
  echo "[Tip] For lowest P99 jitter on Raspberry Pi 5B, consider setting performance governor:"
  echo "      echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"
fi

# 1. Select / prepare Python runtime
PYTHON_BIN="python3"
if [[ "${NO_VENV}" -eq 0 ]]; then
  VENV_DIR="${REPO_ROOT}/.venv_edge"
  if [[ ! -d "${VENV_DIR}" ]]; then
    echo "[Setup] Creating virtual environment at ${VENV_DIR} (--system-site-packages)..."
    python3 -m venv --system-site-packages "${VENV_DIR}"
  fi
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
  PYTHON_BIN="${VENV_DIR}/bin/python"
fi

echo "[Python] Using: $(command -v "${PYTHON_BIN}") ($("${PYTHON_BIN}" --version))"

# 2. Verify / install lightweight edge dependencies without clobbering Jetson CUDA PyTorch
"${PYTHON_BIN}" -m pip install --upgrade pip >/dev/null 2>&1 || true
"${PYTHON_BIN}" -m pip install "${PIP_INDEX_ARGS[@]}" -r edge_deploy/requirements_edge.txt

if ! "${PYTHON_BIN}" -c "import torch" >/dev/null 2>&1; then
  if [[ "${IS_JETSON}" -eq 1 ]]; then
    echo ""
    echo "[ERROR] PyTorch is not installed in this Jetson Python environment."
    echo "        To avoid overwriting CUDA support with a CPU-only wheel, install the"
    echo "        NVIDIA JetPack PyTorch wheel matching your JetPack version, e.g.:"
    echo "        - JetPack 6.x (Python 3.10): https://pypi.jetson-ai-lab.dev/jp6/cu126"
    echo "        - JetPack 5.x (Python 3.8) : https://developer.download.nvidia.com/compute/redist/jp/"
    echo "        Or run inside your existing conda/venv with --no-venv."
    exit 1
  else
    echo "[Setup] Installing ARM64 CPU PyTorch for Raspberry Pi / Linux..."
    "${PYTHON_BIN}" -m pip install "${PIP_INDEX_ARGS[@]}" torch
  fi
fi

"${PYTHON_BIN}" -c "import torch, numpy, psutil; print(f'[Check] torch={torch.__version__} cuda={torch.cuda.is_available()} numpy={numpy.__version__} psutil={psutil.__version__}')"

# 3. Run verification tests (zero-self-leakage, Byzantine immunity, TorchScript parity)
echo ""
echo "[Step 1/2] Running verification tests (tests/test_models_and_edge.py)..."
"${PYTHON_BIN}" tests/test_models_and_edge.py

# 4. Run full real-hardware edge benchmark
echo ""
echo "[Step 2/2] Running real-hardware edge benchmark..."
if [[ "${QUICK_MODE}" -eq 1 ]]; then
  "${PYTHON_BIN}" edge_deploy/benchmark_edge_arm.py \
    --datasets hai23 \
    --runs 50 \
    --power-duration 2.0 \
    --retrace-local \
    --cuda-mode auto \
    --latex \
    --output auto \
    "${EXTRA_ARGS[@]}"
else
  "${PYTHON_BIN}" edge_deploy/benchmark_edge_arm.py \
    --datasets hai23,batadal,lead1,skab \
    --horizons 32,64,128,256,512 \
    --runs 200 \
    --power-duration 3.5 \
    --commissioning-steps 5000 \
    --retrace-local \
    --cuda-mode auto \
    --latex \
    --output auto \
    "${EXTRA_ARGS[@]}"
fi

echo ""
echo "=================================================================="
echo " Done! Result JSON saved under edge_deploy/results/."
echo " Commit & push (or scp) the JSON back to generate combined tables:"
echo "   python edge_deploy/generate_edge_report.py"
echo "=================================================================="
