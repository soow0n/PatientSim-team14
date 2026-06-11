#!/usr/bin/env python3
"""
run_multi_gpu.py  —  Run PatientSim simulation across multiple GPUs.

Splits the patient dataset into N chunks, starts one vLLM server per GPU,
runs simulation processes in parallel, then merges all dialogue.jsonl outputs.
Optionally runs evaluation on the merged result.

Usage (from src/):
    python run_multi_gpu.py \\
        --config self_behavior \\
        --exp_name self_behavior_full \\
        --gpus 4 5 6 7 \\
        --model vllm-qwen2.5-7b-instruct \\
        [--data_file patient_profile] \\
        [--total_inferences 30] \\
        [--eval] [--original_dialogue_path path/to/baseline/dialogue.jsonl]

    # Baseline + self_behavior in one call:
    python run_multi_gpu.py --config base      --exp_name baseline_full  --gpus 4 5 6 7
    python run_multi_gpu.py --config self_behavior --exp_name behavior_full --gpus 4 5 6 7 \\
        --eval --original_dialogue_path results/<timestamp>_baseline_full_merged/dialogue.jsonl
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR   = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent
PYTHON       = str(PROJECT_ROOT / "conda_env/patientsim/bin/python")
HF_HOME      = "/mnt/nvme1n1/hf_cache"
DATA_DIR     = SCRIPT_DIR / "data/final_data"
RESULTS_DIR  = SCRIPT_DIR / "results"

MODEL_HF_IDS = {
    "vllm-qwen2.5-7b-instruct":   "Qwen/Qwen2.5-7B-Instruct",
    "vllm-qwen2.5-72b-instruct":  "Qwen/Qwen2.5-72B-Instruct",
    "vllm-llama3.3-70b-instruct": "meta-llama/Llama-3.3-70B-Instruct",
    "vllm-llama3.1-8b-instruct":  "meta-llama/Llama-3.1-8B-Instruct",
}

BASE_PORT = 8001  # GPU index i → port BASE_PORT + i (relative to gpus[0])

_vllm_procs: list[subprocess.Popen] = []


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# vLLM helpers
# ---------------------------------------------------------------------------

def port_for(gpu_idx: int, gpus: list[int]) -> int:
    return BASE_PORT + gpus.index(gpu_idx)


def vllm_is_alive(port: int) -> bool:
    import urllib.request, urllib.error
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=3) as r:
            data = json.loads(r.read())
            return bool(data.get("data"))
    except Exception:
        return False


def start_vllm(gpu: int, port: int, model_alias: str) -> subprocess.Popen | None:
    """Start a vLLM server on the given GPU and port. Returns None if already running."""
    if vllm_is_alive(port):
        log(f"  GPU {gpu} port {port}: vLLM already running, reusing.")
        return None

    hf_model = MODEL_HF_IDS[model_alias]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["HF_HOME"] = HF_HOME

    cmd = [
        PYTHON, "-m", "vllm.entrypoints.openai.api_server",
        "--model", hf_model,
        "--port", str(port),
        "--dtype", "auto",
        "--max-model-len", "8192",
    ]
    log(f"  Starting vLLM on GPU {gpu}, port {port}: {hf_model}")
    proc = subprocess.Popen(
        cmd, env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _vllm_procs.append(proc)
    return proc


def wait_for_vllm(port: int, timeout: int = 180) -> None:
    log(f"  Waiting for vLLM on port {port}…")
    deadline = time.time() + timeout
    while time.time() < deadline:
        if vllm_is_alive(port):
            log(f"  vLLM on port {port} is ready.")
            return
        time.sleep(5)
    raise TimeoutError(f"vLLM on port {port} did not start within {timeout}s")


def kill_vllm_procs() -> None:
    for proc in _vllm_procs:
        try:
            proc.terminate()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Dataset splitting
# ---------------------------------------------------------------------------

def split_dataset(data_file: str, n: int) -> list[Path]:
    src = DATA_DIR / f"{data_file}.json"
    with open(src) as f:
        patients = json.load(f)

    chunk_size = (len(patients) + n - 1) // n
    chunks = [patients[i * chunk_size:(i + 1) * chunk_size] for i in range(n)]

    paths = []
    for i, chunk in enumerate(chunks):
        p = DATA_DIR / f"_chunk_{data_file}_{i}.json"
        with open(p, "w") as f:
            json.dump(chunk, f)
        paths.append(p)
        log(f"  Chunk {i}: {len(chunk)} patients → {p.name}")
    return paths


def cleanup_chunks(paths: list[Path]) -> None:
    for p in paths:
        try:
            p.unlink()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def run_simulation(
    config: str,
    exp_name: str,
    chunk_path: Path,
    port: int,
    model_alias: str,
    total_inferences: int,
    max_infs: int,
    extra_overrides: list[str],
) -> subprocess.Popen:
    chunk_stem = chunk_path.stem  # e.g. _chunk_patient_profile_0
    env = os.environ.copy()
    env["VLLM_PORT"] = str(port)

    cmd = [
        PYTHON, "run_simulation.py",
        f"--config-name={config}",
        f"experiment.exp_name={exp_name}_chunk{chunk_path.stem.rsplit('_', 1)[-1]}",
        f"data.data_file_name={chunk_stem}",
        f"patient_agent.api_type=vllm",
        f"patient_agent.backend={model_alias}",
        f"doctor_agent.api_type=vllm",
        f"doctor_agent.backend={model_alias}",
        f"experiment.total_inferences={total_inferences}",
        f"doctor_agent.max_infs={max_infs}",
    ] + extra_overrides

    log(f"  Launching simulation: port={port}  chunk={chunk_stem}  config={config}")
    return subprocess.Popen(cmd, cwd=str(SCRIPT_DIR), env=env)


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def find_latest_result(exp_name_fragment: str) -> Path | None:
    dirs = sorted(RESULTS_DIR.glob(f"*_{exp_name_fragment}*/outputs"))
    return dirs[-1] if dirs else None


def merge_dialogues(result_dirs: list[Path], merged_dir: Path) -> Path:
    merged_dir.mkdir(parents=True, exist_ok=True)
    out_path = merged_dir / "dialogue.jsonl"
    total = 0
    with open(out_path, "w") as fout:
        for d in result_dirs:
            src = d / "dialogue.jsonl"
            if not src.exists():
                log(f"  WARNING: {src} not found, skipping.")
                continue
            with open(src) as fin:
                for line in fin:
                    line = line.strip()
                    if line:
                        fout.write(line + "\n")
                        total += 1
    log(f"  Merged {total} dialogues → {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def run_evaluation(
    dialogue_path: Path,
    port: int,
    model_alias: str,
    original_dialogue_path: str | None,
) -> None:
    cmd = [
        PYTHON, "eval/llm_eval_self_behavior.py",
        "--dialogue_path", str(dialogue_path),
        "--model", model_alias,
        "--port", str(port),
    ]
    if original_dialogue_path:
        cmd += ["--original_dialogue_path", original_dialogue_path]

    log("Running evaluation…")
    subprocess.run(cmd, cwd=str(SCRIPT_DIR), check=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-GPU PatientSim runner")
    parser.add_argument("--config",  default="self_behavior",
                        help="Hydra config name (base | self_behavior | …)")
    parser.add_argument("--exp_name", default="multi_gpu_run",
                        help="Experiment name prefix")
    parser.add_argument("--gpus", nargs="+", type=int, default=[4, 5, 6, 7],
                        help="GPU IDs to use (must be sm_89+ compatible)")
    parser.add_argument("--model", default="vllm-qwen2.5-7b-instruct",
                        choices=list(MODEL_HF_IDS.keys()))
    parser.add_argument("--data_file", default="patient_profile",
                        help="Patient JSON stem in src/data/final_data/")
    parser.add_argument("--total_inferences", type=int, default=30)
    parser.add_argument("--max_infs", type=int, default=30)
    parser.add_argument("--no_vllm", action="store_true",
                        help="Skip starting vLLM (assume servers already running)")
    parser.add_argument("--keep_vllm", action="store_true",
                        help="Do not kill vLLM servers after simulation")
    parser.add_argument("--eval", action="store_true",
                        help="Run evaluation on merged output after simulation")
    parser.add_argument("--original_dialogue_path", default=None,
                        help="Baseline dialogue path for turn-reduction evaluation")
    parser.add_argument("--override", nargs="*", default=[],
                        help="Extra Hydra overrides passed to run_simulation.py")
    args = parser.parse_args()

    gpus = args.gpus
    n = len(gpus)
    log(f"Using {n} GPU(s): {gpus}")

    # --- Graceful shutdown on Ctrl-C ---
    def _shutdown(sig, frame):
        log("Interrupted — cleaning up…")
        if not args.keep_vllm:
            kill_vllm_procs()
        sys.exit(1)
    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # 1. Split dataset
    log(f"Splitting '{args.data_file}' into {n} chunks…")
    chunk_paths = split_dataset(args.data_file, n)

    # 2. Start vLLM servers
    if not args.no_vllm:
        log("Starting vLLM servers…")
        for gpu in gpus:
            port = port_for(gpu, gpus)
            start_vllm(gpu, port, args.model)
        for gpu in gpus:
            port = port_for(gpu, gpus)
            wait_for_vllm(port)
    else:
        log("--no_vllm set: assuming vLLM servers are already running.")

    # 3. Launch simulations in parallel
    log("Launching simulation processes…")
    sim_procs = []
    for gpu, chunk_path in zip(gpus, chunk_paths):
        port = port_for(gpu, gpus)
        proc = run_simulation(
            config=args.config,
            exp_name=args.exp_name,
            chunk_path=chunk_path,
            port=port,
            model_alias=args.model,
            total_inferences=args.total_inferences,
            max_infs=args.max_infs,
            extra_overrides=args.override or [],
        )
        sim_procs.append(proc)

    # 4. Wait for all simulations
    log(f"Waiting for {n} simulation processes…")
    failed = False
    for i, proc in enumerate(sim_procs):
        rc = proc.wait()
        if rc != 0:
            log(f"  WARNING: chunk {i} simulation exited with code {rc}")
            failed = True
        else:
            log(f"  Chunk {i} done.")

    # 5. Merge outputs
    log("Merging outputs…")
    result_dirs = []
    for chunk_path in chunk_paths:
        chunk_id = chunk_path.stem.rsplit("_", 1)[-1]
        pattern = f"*_{args.exp_name}_chunk{chunk_id}/outputs"
        matches = sorted(RESULTS_DIR.glob(pattern))
        if matches:
            result_dirs.append(matches[-1])
        else:
            log(f"  WARNING: no results found for chunk {chunk_id} (pattern: {pattern})")

    ts = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    merged_dir = RESULTS_DIR / f"{ts}_{args.exp_name}_merged" / "outputs"
    merged_path = merge_dialogues(result_dirs, merged_dir)

    # 6. Cleanup
    cleanup_chunks(chunk_paths)
    if not args.keep_vllm:
        log("Stopping vLLM servers started by this script…")
        kill_vllm_procs()

    log(f"Done. Merged dialogue: {merged_path}")

    # 7. Optional evaluation
    if args.eval and not failed:
        eval_port = port_for(gpus[0], gpus)
        if args.keep_vllm or args.no_vllm:
            if not vllm_is_alive(eval_port):
                log(f"WARNING: no vLLM on port {eval_port} for evaluation — skipping.")
                return
        else:
            # Restart one server for evaluation
            start_vllm(gpus[0], eval_port, args.model)
            wait_for_vllm(eval_port)

        run_evaluation(
            dialogue_path=merged_path,
            port=eval_port,
            model_alias=args.model,
            original_dialogue_path=args.original_dialogue_path,
        )
        kill_vllm_procs()


if __name__ == "__main__":
    main()
