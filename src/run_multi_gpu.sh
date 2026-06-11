#!/usr/bin/env bash
# run_multi_gpu.sh — Run PatientSim simulation across multiple GPUs.
#
# Usage (from anywhere — script always cds into src/ automatically):
#   bash src/run_multi_gpu.sh [OPTIONS]
#
# Options:
#   --config        base | self_behavior          (default: self_behavior)
#   --exp_name      experiment name prefix        (default: multi_gpu_run)
#   --gpus          space-separated GPU IDs       (default: 4 5 6 7)
#   --base_port     first vLLM port               (default: 8001)
#   --model         vllm model alias              (default: vllm-qwen2.5-7b-instruct)
#   --data_file     patient JSON stem             (default: patient_profile_full)
#   --total_inf     total_inferences per patient  (default: 30)
#   --max_infs      doctor max_infs               (default: 30)
#   --no_vllm       skip starting vLLM servers
#   --keep_vllm     keep vLLM servers running after simulation
#   --eval          run evaluation after merge
#   --orig_path     baseline dialogue path for turn-reduction eval
#
# Example — full baseline run:
#   bash run_multi_gpu.sh --config base --exp_name baseline_full
#
# Example — self_behavior + eval vs baseline:
#   bash run_multi_gpu.sh --config self_behavior --exp_name behavior_full \
#     --eval --orig_path results/2026-06-11-..._baseline_full_merged/outputs/dialogue.jsonl

set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
CONFIG="self_behavior"
EXP_NAME="multi_gpu_run"
GPUS=(6 7)
BASE_PORT=8001
MODEL="vllm-qwen2.5-7b-instruct"
DATA_FILE="patient_profile_full"
TOTAL_INF=30
MAX_INFS=30
NO_VLLM=false
KEEP_VLLM=false
RUN_EVAL=false
ORIG_PATH=""

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)      CONFIG="$2";      shift 2 ;;
    --exp_name)    EXP_NAME="$2";    shift 2 ;;
    --gpus)
      GPUS=()
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do GPUS+=("$1"); shift; done
      ;;
    --base_port)   BASE_PORT="$2";   shift 2 ;;
    --model)       MODEL="$2";       shift 2 ;;
    --data_file)   DATA_FILE="$2";   shift 2 ;;
    --total_inf)   TOTAL_INF="$2";   shift 2 ;;
    --max_infs)    MAX_INFS="$2";    shift 2 ;;
    --no_vllm)     NO_VLLM=true;     shift   ;;
    --keep_vllm)   KEEP_VLLM=true;   shift   ;;
    --eval)        RUN_EVAL=true;    shift   ;;
    --orig_path)   ORIG_PATH="$2";   shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$SCRIPT_DIR/../conda_env/patientsim/bin/python"
HF_HOME="/mnt/nvme1n1/hf_cache"
DATA_DIR="$SCRIPT_DIR/data/final_data"
RESULTS_DIR="$SCRIPT_DIR/results"
N_GPUS="${#GPUS[@]}"

# Always run from src/ so relative paths (run_simulation.py, results/, etc.) resolve correctly
cd "$SCRIPT_DIR"

log() { echo "[$(date +%H:%M:%S)] $*"; }

log "Config:    $CONFIG"
log "Exp name:  $EXP_NAME"
log "GPUs:      ${GPUS[*]}  (${N_GPUS} workers)"
log "Model:     $MODEL"
log "Data file: $DATA_FILE"

# ---------------------------------------------------------------------------
# Model HF ID lookup
# ---------------------------------------------------------------------------
case "$MODEL" in
  vllm-qwen2.5-7b-instruct)   HF_MODEL="Qwen/Qwen2.5-7B-Instruct" ;;
  vllm-qwen2.5-72b-instruct)  HF_MODEL="Qwen/Qwen2.5-72B-Instruct" ;;
  vllm-llama3.3-70b-instruct) HF_MODEL="meta-llama/Llama-3.3-70B-Instruct" ;;
  vllm-llama3.1-8b-instruct)  HF_MODEL="meta-llama/Llama-3.1-8B-Instruct" ;;
  *) echo "Unknown model alias: $MODEL"; exit 1 ;;
esac

# ---------------------------------------------------------------------------
# Step 1: Split dataset into N chunks
# ---------------------------------------------------------------------------
log "Splitting $DATA_FILE into $N_GPUS chunks..."
CHUNK_FILES=()
$PYTHON - <<PYEOF
import json, math
with open("$DATA_DIR/$DATA_FILE.json") as f:
    patients = json.load(f)
n = $N_GPUS
chunk_size = math.ceil(len(patients) / n)
for i in range(n):
    chunk = patients[i*chunk_size:(i+1)*chunk_size]
    out = "$DATA_DIR/_chunk_${DATA_FILE}_{i}.json".replace("{i}", str(i))
    with open(out, "w") as f:
        json.dump(chunk, f)
    print(f"  Chunk {i}: {len(chunk)} patients")
PYEOF

for i in "${!GPUS[@]}"; do
  CHUNK_FILES+=("$DATA_DIR/_chunk_${DATA_FILE}_${i}.json")
done

# Cleanup chunks on exit
cleanup_chunks() {
  for f in "${CHUNK_FILES[@]}"; do
    rm -f "$f"
  done
}

# ---------------------------------------------------------------------------
# Step 2: Start vLLM servers
# ---------------------------------------------------------------------------
VLLM_PIDS=()

vllm_ready() {
  # Use a longer timeout (10s) so a busy-but-alive server still passes
  local port=$1
  $PYTHON -c "
import urllib.request, json, sys
try:
    r = urllib.request.urlopen('http://localhost:$port/v1/models', timeout=10)
    d = json.loads(r.read())
    sys.exit(0 if d.get('data') else 1)
except:
    sys.exit(1)
" 2>/dev/null
}

port_pid() {
  # Return PID of the process bound to a TCP port, or empty string
  ss -tlnp 2>/dev/null | grep ":${1} " | grep -oP 'pid=\K[0-9]+' | head -1
}

kill_port() {
  local port=$1
  local pid
  pid=$(port_pid "$port")
  if [[ -n "$pid" ]]; then
    log "  Killing existing process on port $port (pid=$pid)..."
    kill "$pid" 2>/dev/null || true
    # Wait until port is free
    local deadline=$(( $(date +%s) + 15 ))
    while [[ $(date +%s) -lt $deadline ]]; do
      [[ -z "$(port_pid "$port")" ]] && return 0
      sleep 1
    done
    log "  WARNING: port $port still occupied after kill."
  fi
}

wait_for_vllm() {
  local port=$1
  local deadline=$(( $(date +%s) + 600 ))
  log "  Waiting for vLLM on port $port..."
  while [[ $(date +%s) -lt $deadline ]]; do
    if vllm_ready "$port"; then
      log "  vLLM on port $port is ready."
      return 0
    fi
    sleep 5
  done
  log "  ERROR: vLLM on port $port did not start within 600s."
  return 1
}

kill_vllm() {
  for pid in "${VLLM_PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
}

# Trap to clean up on exit
trap 'cleanup_chunks; [[ "$KEEP_VLLM" == false ]] && kill_vllm' EXIT

if [[ "$NO_VLLM" == false ]]; then
  log "Starting vLLM servers..."
  for i in "${!GPUS[@]}"; do
    GPU="${GPUS[$i]}"
    PORT=$(( BASE_PORT + i ))

    if vllm_ready "$PORT"; then
      log "  GPU $GPU port $PORT: vLLM already running and responsive, reusing."
    else
      # Port is occupied but not responding — kill the occupant first
      kill_port "$PORT"

      log "  Starting vLLM on GPU $GPU, port $PORT..."
      CUDA_VISIBLE_DEVICES="$GPU" HF_HOME="$HF_HOME" \
        $PYTHON -m vllm.entrypoints.openai.api_server \
          --model "$HF_MODEL" \
          --port "$PORT" \
          --dtype auto \
          --max-model-len 8192 \
          > /tmp/vllm_gpu${GPU}_port${PORT}.log 2>&1 &
      VLLM_PIDS+=($!)

      # Stagger starts by 10s to avoid simultaneous NVMe reads
      [[ $i -lt $(( N_GPUS - 1 )) ]] && sleep 10
    fi
  done

  # Wait for all servers to be ready (sequentially — first ready, then next)
  for i in "${!GPUS[@]}"; do
    PORT=$(( BASE_PORT + i ))
    wait_for_vllm "$PORT"
  done
else
  log "  --no_vllm set: assuming vLLM servers already running on ports $BASE_PORT–$(( BASE_PORT + N_GPUS - 1 ))."
fi

# ---------------------------------------------------------------------------
# Step 3: Run simulations in parallel
# ---------------------------------------------------------------------------
log "Launching $N_GPUS simulation processes in parallel..."
SIM_PIDS=()
SIM_LOGS=()

for i in "${!GPUS[@]}"; do
  GPU="${GPUS[$i]}"
  PORT=$(( BASE_PORT + i ))
  CHUNK_STEM="_chunk_${DATA_FILE}_${i}"
  CHUNK_EXP="${EXP_NAME}_chunk${i}"
  LOG="/tmp/sim_gpu${GPU}_chunk${i}.log"
  SIM_LOGS+=("$LOG")

  VLLM_PORT="$PORT" \
    $PYTHON run_simulation.py \
      --config-name="$CONFIG" \
      "experiment.exp_name=$CHUNK_EXP" \
      "data.data_file_name=$CHUNK_STEM" \
      "patient_agent.api_type=vllm" \
      "patient_agent.backend=$MODEL" \
      "doctor_agent.api_type=vllm" \
      "doctor_agent.backend=$MODEL" \
      "experiment.total_inferences=$TOTAL_INF" \
      "doctor_agent.max_infs=$MAX_INFS" \
      > "$LOG" 2>&1 &
  SIM_PIDS+=($!)
  log "  Chunk $i → GPU $GPU port $PORT  pid=${SIM_PIDS[-1]}"
done

# Wait for all simulations and report
FAILED=false
for i in "${!SIM_PIDS[@]}"; do
  PID="${SIM_PIDS[$i]}"
  if wait "$PID"; then
    log "  Chunk $i finished OK."
  else
    log "  Chunk $i FAILED (pid=$PID). See ${SIM_LOGS[$i]}"
    FAILED=true
  fi
done

if [[ "$FAILED" == true ]]; then
  log "One or more simulations failed. Check logs in /tmp/sim_gpu*.log"
  exit 1
fi

# ---------------------------------------------------------------------------
# Step 4: Merge dialogue.jsonl files
# ---------------------------------------------------------------------------
log "Merging outputs..."
TS=$(date +%Y-%m-%d-%H-%M-%S)
MERGED_DIR="$RESULTS_DIR/${TS}_${EXP_NAME}_merged/outputs"
mkdir -p "$MERGED_DIR"
MERGED_FILE="$MERGED_DIR/dialogue.jsonl"

TOTAL_LINES=0
for i in "${!GPUS[@]}"; do
  CHUNK_EXP="${EXP_NAME}_chunk${i}"
  # Find the result directory for this chunk
  CHUNK_DIR=$(ls -d "$RESULTS_DIR"/*_"${CHUNK_EXP}"/outputs 2>/dev/null | tail -1)
  if [[ -z "$CHUNK_DIR" ]]; then
    log "  WARNING: no results dir found for chunk $i (exp: $CHUNK_EXP)"
    continue
  fi
  SRC="$CHUNK_DIR/dialogue.jsonl"
  if [[ -f "$SRC" ]]; then
    N_LINES=$(wc -l < "$SRC")
    cat "$SRC" >> "$MERGED_FILE"
    TOTAL_LINES=$(( TOTAL_LINES + N_LINES ))
    log "  Chunk $i: $N_LINES dialogues from $CHUNK_DIR"
  else
    log "  WARNING: $SRC not found"
  fi
done

log "Merged $TOTAL_LINES dialogues → $MERGED_FILE"

# ---------------------------------------------------------------------------
# Step 5: Evaluation (optional)
# ---------------------------------------------------------------------------
if [[ "$RUN_EVAL" == true ]]; then
  EVAL_PORT="$BASE_PORT"

  # Restart one vLLM if we killed them
  if [[ "$KEEP_VLLM" == false && "${#VLLM_PIDS[@]}" -gt 0 ]]; then
    log "Restarting vLLM on GPU ${GPUS[0]} port $EVAL_PORT for evaluation..."
    CUDA_VISIBLE_DEVICES="${GPUS[0]}" HF_HOME="$HF_HOME" \
      $PYTHON -m vllm.entrypoints.openai.api_server \
        --model "$HF_MODEL" \
        --port "$EVAL_PORT" \
        --dtype auto \
        --max-model-len 8192 \
        > /tmp/vllm_eval.log 2>&1 &
    VLLM_PIDS+=($!)
    wait_for_vllm "$EVAL_PORT"
  fi

  EVAL_CMD=(
    $PYTHON eval/llm_eval_self_behavior.py
    --dialogue_path "$MERGED_FILE"
    --model "$MODEL"
    --port "$EVAL_PORT"
  )
  [[ -n "$ORIG_PATH" ]] && EVAL_CMD+=(--original_dialogue_path "$ORIG_PATH")

  log "Running evaluation..."
  "${EVAL_CMD[@]}"
fi

log "All done. Results: $MERGED_FILE"
