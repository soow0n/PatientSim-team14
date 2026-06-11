"""
Combined evaluation script for the self-generated behavior condition.

Runs DDx accuracy evaluation (via local vLLM) and multi-turn reduction metrics
on a dialogue.jsonl produced by run_simulation.py with the self_behavior config.

Usage:
    cd src
    python eval/llm_eval_self_behavior.py \
        --dialogue_path results/<timestamp>_self_behavior/outputs/dialogue.jsonl \
        --model vllm-qwen2.5-7b-instruct \
        --port 8001 \
        [--original_dialogue_path results/<baseline>/outputs/dialogue.jsonl]
"""

import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.evaluate_behavior_turns import evaluate, load_dialogues_by_id, resolve_dialogue_path
from eval.evaluate_behavior_vllm import (
    MODEL_ALIASES,
    evaluate_ddx_with_vllm,
    resolve_base_url,
    resolve_model_name,
)
from utils import load_json, load_jsonl, save_to_json


def main(args):
    base_url = resolve_base_url(args)
    model = resolve_model_name(args.model)

    dialogue_path = resolve_dialogue_path(args)
    result_dir = os.path.dirname(dialogue_path)
    dialogues = load_jsonl(dialogue_path)

    if args.limit is not None:
        dialogues = dialogues[: args.limit]

    print(f"Evaluating {len(dialogues)} dialogues from: {dialogue_path}")

    # --- Step 1: DDx accuracy evaluation ---
    ddx_output_file = args.ddx_output_file or os.path.join(result_dir, f"{args.model}_vllm_ddx_Patient.json")
    existing_ddx_results = {}
    if os.path.isfile(ddx_output_file) and not args.overwrite:
        existing_ddx_results = load_json(ddx_output_file)
        existing_ddx_results.pop("summary", None)

    ddx_results = evaluate_ddx_with_vllm(
        dialogues=dialogues,
        base_url=base_url,
        model=model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        max_retries=args.max_retries,
        sleep_seconds=args.sleep_seconds,
        existing_ddx_results=existing_ddx_results,
        save_path=ddx_output_file,
    )
    save_to_json(ddx_results, ddx_output_file)
    print(f"DDx results saved: {ddx_output_file}")

    # --- Step 2: Multi-turn reduction evaluation ---
    correctness_by_id = {
        str(hadm_id): bool(value["correct"])
        for hadm_id, value in ddx_results.items()
        if hadm_id != "summary" and isinstance(value, dict) and "correct" in value
    }

    original_dialogues = {}
    if args.original_dialogue_path:
        original_dialogues = load_dialogues_by_id(args.original_dialogue_path)

    behavior_results = evaluate(
        dialogues=dialogues,
        original_dialogues=original_dialogues,
        correctness_by_id=correctness_by_id,
    )

    output_file = args.output_file or os.path.join(result_dir, "self_behavior_eval_results.json")
    save_to_json(behavior_results, output_file)

    summary = behavior_results["summary"]
    print("\n=== Self-Behavior Evaluation Summary ===")
    print(f"Num samples:           {summary['num_samples']}")
    print(f"Average accuracy:      {summary['average_accuracy']:.4f}" if summary["average_accuracy"] is not None else "Average accuracy: N/A")
    print(f"Average multi-turn:    {summary['average_multi_turn_num']:.2f}" if summary["average_multi_turn_num"] is not None else "Average multi-turn: N/A")
    if summary["average_1_minus_new_over_original"] is not None:
        print(f"Turn reduction ratio:  {summary['average_1_minus_new_over_original']:.4f}")
    print(f"Results saved:         {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate self-behavior condition: DDx accuracy + multi-turn reduction.")
    parser.add_argument("--result_dir", type=str, default="./results")
    parser.add_argument("--trg_exp_name", type=str, default=None)
    parser.add_argument("--dialogue_path", type=str, default=None)
    parser.add_argument("--original_dialogue_path", type=str, default=None, help="Baseline dialogue path for turn reduction comparison")
    parser.add_argument("--model", type=str, default="vllm-qwen2.5-7b-instruct", choices=list(MODEL_ALIASES.keys()))
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--port", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--sleep_seconds", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--ddx_output_file", type=str, default=None)
    parser.add_argument("--output_file", type=str, default=None)
    main(parser.parse_args())
