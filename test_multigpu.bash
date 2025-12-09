#!/usr/bin/env bash
set -euo pipefail

# Usage:
# ./launch_multi_gpu.sh \
#   --main_script run_tree_ring_watermark.py \
#   --global_start 0 --global_end 800 \
#   --num_procs 8 \
#   --stagger_secs 300 \
#   --extra_args "--run_name no_attack --w_channel 3 --w_pattern ring --with_tracking --reference_model ViT-g-14 --reference_model_pretrain laion2b_s12b_b42k --model_id=Manojb/stable-diffusion-2-1-base --dataset=datasets/Gustavosta/Stable-Diffusion-Prompts/eval.parquet"
#
# Example (matching你之前的例子，100 个/份):
# ./launch_multi_gpu.sh --global_start 0 --global_end 800 --num_procs 8 --stagger_secs 300 --extra_args "... --start 0 --end 100 ..." 
# (注意：脚本会替换每个进程的 --start/--end，所以不要在 extra_args 中再硬编码它们)

# ------------- 参数与默认值 -------------
MAIN_SCRIPT="run_tree_ring_watermark.py"
GLOBAL_START=0
GLOBAL_END=1024
STAGGER_SECS=150
RUN_NAME=1
RUN_GROUP=channels__3__alpha_1__jitter
PYTHON_BIN="python"
GPUS=(0 1 2 3 4 5 6 7)
NUM_PROCS=${#GPUS[@]}
EXTRA_ARGS="--brightness_factor 6 --w_channel 3 --w_alpha 1 --w_pattern ring --with_tracking --reference_model ViT-g-14 --reference_model_pretrain laion2b_s12b_b42k --model_id=Manojb/stable-diffusion-2-1-base --dataset=datasets/Gustavosta/Stable-Diffusion-Prompts/eval.parquet"

# ------------- parse args (simple) -------------
while [[ $# -gt 0 ]]; do
  key="$1"
  case $key in
    --main_script) MAIN_SCRIPT="$2"; shift; shift ;;
    --global_start) GLOBAL_START="$2"; shift; shift ;;
    --global_end) GLOBAL_END="$2"; shift; shift ;;
    --num_procs) NUM_PROCS="$2"; shift; shift ;;
    --stagger_secs) STAGGER_SECS="$2"; shift; shift ;;
    --log_dir) LOG_DIR="$2"; shift; shift ;;
    --python) PYTHON_BIN="$2"; shift; shift ;;
    --extra_args) EXTRA_ARGS="$2"; shift; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# ------------- sanity checks -------------
if ! [[ -f "$MAIN_SCRIPT" ]]; then
  echo "ERROR: main script not found at '$MAIN_SCRIPT'."
  exit 2
fi

if ! [[ "$GLOBAL_END" =~ ^[0-9]+$ ]] || ! [[ "$GLOBAL_START" =~ ^[0-9]+$ ]]; then
  echo "ERROR: global start/end must be integers."
  exit 3
fi

if (( GLOBAL_END <= GLOBAL_START )); then
  echo "ERROR: GLOBAL_END must be > GLOBAL_START"
  exit 4
fi

if ! [[ "$NUM_PROCS" =~ ^[0-9]+$ ]] || (( NUM_PROCS <= 0 )); then
  echo "ERROR: num_procs must be positive integer"
  exit 5
fi

# ------------- compute ranges -------------
TOTAL=$(( GLOBAL_END - GLOBAL_START ))
# chunk size (ceiling)
CHUNK=$(( (TOTAL + NUM_PROCS - 1) / NUM_PROCS ))

echo "Launching ${NUM_PROCS} processes"
echo "Global range: ${GLOBAL_START} .. ${GLOBAL_END}  (total ${TOTAL})"
echo "Chunk size per process: ${CHUNK}"
echo "Stagger interval: ${STAGGER_SECS} seconds"

# ------------- launch loop -------------
for (( i=0; i<NUM_PROCS; i++ )); do
  proc_start=$(( GLOBAL_START + i * CHUNK ))
  proc_end=$(( proc_start + CHUNK ))
  # clip to GLOBAL_END
  if (( proc_start >= GLOBAL_END )); then
    echo "Process $i would start >= GLOBAL_END; skipping."
    continue
  fi
  if (( proc_end > GLOBAL_END )); then
    proc_end=$GLOBAL_END
  fi

  # set GPU assignment (assume GPUs indexed 0..)
  # If you prefer to use CUDA_VISIBLE_DEVICES mapping to specific physical IDs, set CUDA_VISIBLE_DEVICES before calling.
  GPU_ID=${GPUS[$(( i % ${#GPUS[@]} ))]}
  export CUDA_VISIBLE_DEVICES="${GPU_ID}"

  # build per-process run_name to avoid conflicts (可根据需要调整)
  RUN_NAME_SUFFIX="_part${i}"
  # 构造命令：把 --start/--end 覆盖传入
  CMD="${PYTHON_BIN} ${MAIN_SCRIPT} ${EXTRA_ARGS} --start ${proc_start} --end ${proc_end} --run_group ${RUN_GROUP} --run_name ${RUN_NAME}${RUN_NAME_SUFFIX}"

  echo "Starting proc $i -> GPU ${GPU_ID}, range [${proc_start}, ${proc_end})"
  echo "CMD: ${CMD}"

  # 启动为后台进程。用 nohup 防止 session 断开 kill 掉进程。
  nohup bash -lc "${CMD}" > /dev/null 2>&1 &

  # stagger
  if (( i < NUM_PROCS - 1 )); then
    echo "sleeping ${STAGGER_SECS}s before launching next process..."
    sleep "${STAGGER_SECS}"
  fi
done

echo "All launches issued. Current background jobs:"
jobs -l || true