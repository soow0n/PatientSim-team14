import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (
    extract_doctor_prediction,
    get_dialogue_turn_count,
    load_json,
    load_jsonl,
    save_to_json,
    simple_diagnosis_match,
)


def safe_mean(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return sum(values) / len(values)


def resolve_dialogue_path(args):
    if args.dialogue_path:
        return args.dialogue_path
    if not args.trg_exp_name:
        raise ValueError("Set either --dialogue_path or --trg_exp_name.")
    return os.path.join(args.result_dir, args.trg_exp_name, "outputs", "dialogue.jsonl")


def load_dialogues_by_id(dialogue_path):
    return {str(item["hadm_id"]): item for item in load_jsonl(dialogue_path)}


def get_turn_count(item):
    return item.get("dialogue_turn_count", get_dialogue_turn_count(item["dialog_history"]))


def load_correctness_by_id(ddx_eval_path):
    if not ddx_eval_path:
        return {}

    ddx_results = load_json(ddx_eval_path)
    correctness_by_id = {}
    for hadm_id, value in ddx_results.items():
        if hadm_id == "summary" or not isinstance(value, dict):
            continue
        if "correct" in value:
            correctness_by_id[str(hadm_id)] = bool(value["correct"])
        elif "answer" in value:
            correctness_by_id[str(hadm_id)] = str(value["answer"]).strip().lower() == "y"
    return correctness_by_id


def evaluate(dialogues, original_dialogues=None, correctness_by_id=None):
    original_dialogues = original_dialogues or {}
    correctness_by_id = correctness_by_id or {}

    per_sample = []
    for item in dialogues:
        hadm_id = str(item["hadm_id"])
        diagnosis = item["diagnosis"]
        doctor_prediction = extract_doctor_prediction(item["dialog_history"])
        new_turn_count = get_turn_count(item)

        original_item = original_dialogues.get(hadm_id)
        original_turn_count = get_turn_count(original_item) if original_item else item.get("original_multi_turn_num")
        turn_reduction_ratio = None
        if original_turn_count:
            turn_reduction_ratio = 1 - (new_turn_count / original_turn_count)

        if hadm_id in correctness_by_id:
            correct = correctness_by_id[hadm_id]
            accuracy_source = "ddx_eval"
        else:
            correct = simple_diagnosis_match(doctor_prediction, diagnosis)
            accuracy_source = "heuristic_string_match"

        per_sample.append(
            {
                "id": hadm_id,
                "hadm_id": hadm_id,
                "diagnosis": diagnosis,
                "doctor_prediction": doctor_prediction,
                "correct": correct,
                "accuracy_source": accuracy_source,
                "multi_turn_num": new_turn_count,
                "new_multi_turn_num": new_turn_count,
                "original_multi_turn_num": original_turn_count,
                "turn_reduction_ratio": turn_reduction_ratio,
                "one_minus_new_over_original": turn_reduction_ratio,
            }
        )

    summary = {
        "num_samples": len(per_sample),
        "num_samples_with_original_turns": sum(1 for item in per_sample if item["original_multi_turn_num"] is not None),
        "average_accuracy": safe_mean([1.0 if item["correct"] else 0.0 for item in per_sample]),
        "average_multi_turn_num": safe_mean([item["new_multi_turn_num"] for item in per_sample]),
        "average_new_multi_turn_num": safe_mean([item["new_multi_turn_num"] for item in per_sample]),
        "average_original_multi_turn_num": safe_mean([item["original_multi_turn_num"] for item in per_sample]),
        "average_1_minus_new_over_original": safe_mean([item["one_minus_new_over_original"] for item in per_sample]),
    }
    return {"summary": summary, "per_sample": per_sample}


def main(args):
    dialogue_path = resolve_dialogue_path(args)
    dialogues = load_jsonl(dialogue_path)

    original_dialogues = {}
    if args.original_dialogue_path:
        original_dialogues = load_dialogues_by_id(args.original_dialogue_path)

    correctness_by_id = load_correctness_by_id(args.ddx_eval_path)
    results = evaluate(dialogues, original_dialogues, correctness_by_id)

    output_file = args.output_file
    if output_file is None:
        output_file = os.path.join(os.path.dirname(dialogue_path), "behavior_turn_results.json")

    save_to_json(results, output_file)
    summary = results["summary"]
    print(f"Saved behavior turn results: {output_file}")
    print(f"Average accuracy: {summary['average_accuracy']}")
    print(f"Average multi-turn number: {summary['average_multi_turn_num']}")
    print(f"Average (1 - new/original): {summary['average_1_minus_new_over_original']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate behavior-script turn reduction and DDx correctness.")
    parser.add_argument("--result_dir", type=str, default="./results")
    parser.add_argument("--trg_exp_name", type=str, default=None)
    parser.add_argument("--dialogue_path", type=str, default=None)
    parser.add_argument("--original_dialogue_path", type=str, default=None)
    parser.add_argument("--ddx_eval_path", type=str, default=None)
    parser.add_argument("--output_file", type=str, default=None)
    main(parser.parse_args())
