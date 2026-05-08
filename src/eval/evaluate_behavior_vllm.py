import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.evaluate_behavior_turns import evaluate, load_dialogues_by_id, resolve_dialogue_path
from utils import extract_doctor_prediction, load_json, load_jsonl, save_to_json


MODEL_ALIASES = {
    "vllm-llama3-70b-instruct": "meta-llama/Llama-3-70B-Instruct",
    "vllm-llama3-8b-instruct": "meta-llama/Llama-3-8B-Instruct",
    "vllm-llama3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "vllm-llama3.1-70b-instruct": "meta-llama/Llama-3.1-70B-Instruct",
    "vllm-llama3.3-70b-instruct": "meta-llama/Llama-3.3-70B-Instruct",
    "vllm-qwen2.5-72b-instruct": "Qwen/Qwen2.5-72B-Instruct",
    "vllm-qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "vllm-deepseek-llama-70b": "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
}


DDX_EVAL_PROMPT = """You are evaluating whether the ground-truth diagnosis is included in the predicted differential diagnoses.

Return only "Y" or "N".

Rules:
- Return "Y" if the predicted differential diagnoses include the exact diagnosis or a clinically equivalent diagnosis.
- Return "N" if the prediction is broader, only loosely related, absent, or unclear.
- A broader diagnosis is incorrect.

Predicted differential diagnoses:
{ddx}

Ground-truth diagnosis:
{ans}
"""


def resolve_model_name(model):
    return MODEL_ALIASES.get(model, model)


def resolve_base_url(args):
    if args.base_url:
        return args.base_url.rstrip("/")

    port = args.port or os.environ.get("VLLM_PORT")
    if not port:
        raise EnvironmentError("Set --port or export VLLM_PORT for the local vLLM server.")
    return f"http://localhost:{port}/v1"


def parse_yes_no(text):
    text = str(text).strip()
    match = re.search(r"\b([YN])\b", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    if text.lower().startswith("yes"):
        return "Y"
    if text.lower().startswith("no"):
        return "N"
    raise ValueError(f"Could not parse evaluator answer as Y/N: {text}")


def normalize_gt_diagnosis(diagnosis):
    if diagnosis == "Urinary tract infection":
        return "Urinary tract infection group (including UTI, pyelonephritis and cystitis)"
    return diagnosis


def request_vllm_chat(base_url, model, prompt, temperature, max_tokens, timeout):
    url = f"{base_url}/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer EMPTY",
        },
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        response_body = response.read().decode("utf-8")
    result = json.loads(response_body)
    return result["choices"][0]["message"]["content"]


def vllm_yes_no(base_url, model, doctor_prediction, gt_diagnosis, temperature, max_tokens, timeout, max_retries, sleep_seconds):
    prompt = DDX_EVAL_PROMPT.format(ddx=doctor_prediction, ans=gt_diagnosis)
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            raw_answer = request_vllm_chat(
                base_url=base_url,
                model=model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            return parse_yes_no(raw_answer), raw_answer
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            time.sleep(sleep_seconds)

    raise RuntimeError(f"vLLM DDx evaluation failed after {max_retries + 1} attempts: {last_error}")


def evaluate_ddx_with_vllm(dialogues, base_url, model, temperature, max_tokens, timeout, max_retries, sleep_seconds, existing_ddx_results=None, save_path=None):
    ddx_results = existing_ddx_results or {}

    for item in dialogues:
        hadm_id = str(item["hadm_id"])
        if hadm_id in ddx_results and "answer" in ddx_results[hadm_id]:
            continue

        gt_diagnosis = normalize_gt_diagnosis(item["diagnosis"])
        doctor_prediction = extract_doctor_prediction(item["dialog_history"])
        answer, raw_answer = vllm_yes_no(
            base_url=base_url,
            model=model,
            doctor_prediction=doctor_prediction,
            gt_diagnosis=gt_diagnosis,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
            sleep_seconds=sleep_seconds,
        )

        ddx_results[hadm_id] = {
            "gt": gt_diagnosis,
            "pred": doctor_prediction,
            "answer": answer,
            "raw_answer": raw_answer,
            "correct": answer == "Y",
        }

        if save_path:
            save_to_json(ddx_results, save_path)

    correct_count = sum(1 for value in ddx_results.values() if isinstance(value, dict) and value.get("correct"))
    evaluated_count = sum(1 for value in ddx_results.values() if isinstance(value, dict) and "correct" in value)
    ddx_results["summary"] = {
        "model": model,
        "base_url": base_url,
        "num_evaluated": evaluated_count,
        "accuracy": correct_count / evaluated_count if evaluated_count else None,
    }
    return ddx_results


def main(args):
    base_url = resolve_base_url(args)
    model = resolve_model_name(args.model)
    dialogue_path = resolve_dialogue_path(args)
    result_dir = os.path.dirname(dialogue_path)
    dialogues = load_jsonl(dialogue_path)
    if args.limit is not None:
        dialogues = dialogues[: args.limit]

    ddx_output_file = args.ddx_output_file or os.path.join(result_dir, f"{args.model}_vllm_ddx_Patient.json")
    existing_ddx_results = load_json(ddx_output_file) if os.path.isfile(ddx_output_file) and not args.overwrite else {}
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

    original_dialogues = load_dialogues_by_id(args.original_dialogue_path) if args.original_dialogue_path else {}
    correctness_by_id = {
        str(hadm_id): bool(value["correct"])
        for hadm_id, value in ddx_results.items()
        if hadm_id != "summary" and isinstance(value, dict) and "correct" in value
    }
    behavior_results = evaluate(dialogues, original_dialogues=original_dialogues, correctness_by_id=correctness_by_id)

    output_file = args.output_file or os.path.join(result_dir, "behavior_turn_results_vllm.json")
    save_to_json(behavior_results, output_file)

    summary = behavior_results["summary"]
    print(f"Saved vLLM DDx results: {ddx_output_file}")
    print(f"Saved behavior turn results: {output_file}")
    print(f"Average accuracy: {summary['average_accuracy']}")
    print(f"Average multi-turn number: {summary['average_multi_turn_num']}")
    print(f"Average (1 - new/original): {summary['average_1_minus_new_over_original']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate behavior-script DDx accuracy and turn reduction with local vLLM only.")
    parser.add_argument("--result_dir", type=str, default="./results")
    parser.add_argument("--trg_exp_name", type=str, default=None)
    parser.add_argument("--dialogue_path", type=str, default=None)
    parser.add_argument("--original_dialogue_path", type=str, default=None)
    parser.add_argument("--model", type=str, default="vllm-llama3.3-70b-instruct")
    parser.add_argument("--base_url", type=str, default=None, help="Example: http://localhost:8000/v1")
    parser.add_argument("--port", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--sleep_seconds", type=float, default=2.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--ddx_output_file", type=str, default=None)
    parser.add_argument("--output_file", type=str, default=None)
    main(parser.parse_args())
