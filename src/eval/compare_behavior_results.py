import argparse
import json
from pathlib import Path


def safe_mean(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return sum(values) / len(values)


def load_results(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sample_id(sample):
    return str(sample.get("hadm_id", sample.get("id")))


def turn_count(sample):
    return sample.get("new_multi_turn_num", sample.get("multi_turn_num"))


def by_id(results):
    return {sample_id(sample): sample for sample in results.get("per_sample", [])}


def compare(baseline_results, behavior_results):
    baseline_by_id = by_id(baseline_results)
    behavior_by_id = by_id(behavior_results)
    matched_ids = sorted(set(baseline_by_id) & set(behavior_by_id))

    per_sample = []
    for hadm_id in matched_ids:
        baseline_sample = baseline_by_id[hadm_id]
        behavior_sample = behavior_by_id[hadm_id]
        baseline_turns = turn_count(baseline_sample)
        behavior_turns = turn_count(behavior_sample)

        reduction = None
        if baseline_turns:
            reduction = 1 - (behavior_turns / baseline_turns)

        per_sample.append(
            {
                "id": hadm_id,
                "hadm_id": hadm_id,
                "diagnosis": behavior_sample.get("diagnosis", baseline_sample.get("diagnosis")),
                "baseline_correct": baseline_sample.get("correct"),
                "behavior_correct": behavior_sample.get("correct"),
                "baseline_multi_turn_num": baseline_turns,
                "behavior_multi_turn_num": behavior_turns,
                "turn_delta_behavior_minus_baseline": (
                    behavior_turns - baseline_turns
                    if behavior_turns is not None and baseline_turns is not None
                    else None
                ),
                "one_minus_behavior_over_baseline": reduction,
            }
        )

    summary = {
        "num_baseline_samples": len(baseline_by_id),
        "num_behavior_samples": len(behavior_by_id),
        "num_matched_samples": len(per_sample),
        "baseline_average_accuracy": safe_mean(
            [1.0 if sample["baseline_correct"] else 0.0 for sample in per_sample]
        ),
        "behavior_average_accuracy": safe_mean(
            [1.0 if sample["behavior_correct"] else 0.0 for sample in per_sample]
        ),
        "accuracy_delta_behavior_minus_baseline": None,
        "baseline_average_multi_turn_num": safe_mean(
            [sample["baseline_multi_turn_num"] for sample in per_sample]
        ),
        "behavior_average_multi_turn_num": safe_mean(
            [sample["behavior_multi_turn_num"] for sample in per_sample]
        ),
        "average_turn_delta_behavior_minus_baseline": safe_mean(
            [sample["turn_delta_behavior_minus_baseline"] for sample in per_sample]
        ),
        "average_1_minus_behavior_over_baseline": safe_mean(
            [sample["one_minus_behavior_over_baseline"] for sample in per_sample]
        ),
    }

    if (
        summary["baseline_average_accuracy"] is not None
        and summary["behavior_average_accuracy"] is not None
    ):
        summary["accuracy_delta_behavior_minus_baseline"] = (
            summary["behavior_average_accuracy"] - summary["baseline_average_accuracy"]
        )

    return {"summary": summary, "per_sample": per_sample}


def main(args):
    baseline_results = load_results(args.baseline_results)
    behavior_results = load_results(args.behavior_results)
    comparison = compare(baseline_results, behavior_results)

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(comparison, indent=4), encoding="utf-8")

    print(json.dumps(comparison["summary"], indent=4))
    print(f"Saved comparison: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare saved baseline and behavior-prefix result JSON files."
    )
    parser.add_argument("--baseline_results", required=True)
    parser.add_argument("--behavior_results", required=True)
    parser.add_argument("--output_file", required=True)
    main(parser.parse_args())
