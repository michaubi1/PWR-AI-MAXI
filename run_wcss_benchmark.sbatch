#!/bin/bash -l
#SBATCH --partition=lem-gpu-short
#SBATCH --gres=gpu:hopper:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/pd03/hpc-micbie-1792658546/experiments/maxi/logs/%x_%j.out
#SBATCH --error=/lustre/pd03/hpc-micbie-1792658546/experiments/maxi/logs/%x_%j.err

set -euo pipefail

export PAGER=cat MODULES_PAGER=cat LMOD_PAGER=none
module load Python/3.12.3-GCCcore-13.3.0

# Strict storage isolation: HF_HOME points to maxi cache; existing models read-only
export HF_HOME=/lustre/pd03/hpc-micbie-1792658546/model-cache/maxi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-7B-Instruct}"
MODEL_PATH="${MODEL_PATH:-}"
OUT_SUBDIR="${OUT_SUBDIR:-qwen25_7b}"
TRAIN_N="${TRAIN_N:-240}"
TEST_N="${TEST_N:-160}"
CAUSAL_N="${CAUSAL_N:-60}"

# Read-only reuse of existing verified H100 venv (never modify packages)
PYTHON_BIN=/home/micbie/venvs/tau2-qwen38/bin/python
if ! "${PYTHON_BIN}" -c "import torch, transformers" 2>/dev/null; then
  PYTHON_BIN=/home/micbie/venvs/torch-h100/bin/python
fi

echo "=== MAXI WCSS Benchmark Job ==="
echo "Host: $(hostname) | Date: $(date)"
echo "GPU:  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" -c "import torch, transformers; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'transformers:', transformers.__version__)"

cd /home/micbie/projects/maxi

EXTRA_ARGS=()
if [ -n "${MODEL_PATH}" ]; then
  EXTRA_ARGS+=(--model-path "${MODEL_PATH}")
fi

"${PYTHON_BIN}" wcss_squad2_benchmark.py \
  --model "${MODEL_NAME}" \
  "${EXTRA_ARGS[@]}" \
  --local-files-only \
  --squad-json /lustre/pd03/hpc-micbie-1792658546/experiments/maxi/data/dev-v2.0.json \
  --output-dir "/lustre/pd03/hpc-micbie-1792658546/experiments/maxi/${OUT_SUBDIR}" \
  --train-n "${TRAIN_N}" \
  --test-n "${TEST_N}" \
  --causal-n "${CAUSAL_N}" \
  --max-new-tokens 96 \
  --seed 42
