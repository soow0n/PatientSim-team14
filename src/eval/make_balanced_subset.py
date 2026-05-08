import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_rows(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list of patient profiles: {path}")
    return rows


def value_counts(rows, column):
    return Counter(str(row[column]) for row in rows)


def capped_equal_targets(counts, target_size):
    remaining_values = sorted(counts)
    remaining_total = target_size
    targets = {}

    while remaining_values:
        base = remaining_total // len(remaining_values)
        remainder = remaining_total % len(remaining_values)
        proposed = {
            value: base + (1 if rank < remainder else 0)
            for rank, value in enumerate(remaining_values)
        }
        capped_values = [
            value for value in remaining_values if counts[value] <= proposed[value]
        ]

        if not capped_values:
            targets.update(proposed)
            break

        for value in capped_values:
            targets[value] = counts[value]
            remaining_total -= counts[value]
            remaining_values.remove(value)

    return targets


def add_row(counts, row, columns, delta):
    for column in columns:
        counts[column][str(row[column])] += delta


def objective(counts, targets, weights):
    total = 0.0
    for column, column_targets in targets.items():
        weight = weights.get(column, 1.0)
        for value, target in column_targets.items():
            diff = counts[column][value] - target
            total += weight * diff * diff
    return total


def objective_after_swap(counts, targets, weights, columns, remove_row, add_candidate):
    for column in columns:
        counts[column][str(remove_row[column])] -= 1
        counts[column][str(add_candidate[column])] += 1
    score = objective(counts, targets, weights)
    for column in columns:
        counts[column][str(remove_row[column])] += 1
        counts[column][str(add_candidate[column])] -= 1
    return score


def allocate_subset(rows, size, diagnosis_col, persona_cols, seed, max_swap_passes):
    if size > len(rows):
        raise ValueError(f"Requested {size} rows, but only {len(rows)} rows are available.")

    all_columns = [diagnosis_col] + list(persona_cols)
    targets = {
        diagnosis_col: capped_equal_targets(value_counts(rows, diagnosis_col), size),
    }
    for column in persona_cols:
        targets[column] = capped_equal_targets(value_counts(rows, column), size)

    weights = {diagnosis_col: 10.0}
    weights.update({column: 1.0 for column in persona_cols})

    rng = random.Random(seed)
    selected = []
    selected_set = set()
    counts = {column: defaultdict(int) for column in all_columns}
    current_score = objective(counts, targets, weights)

    while len(selected) < size:
        candidates = [
            (index, row)
            for index, row in enumerate(rows)
            if index not in selected_set
            and counts[diagnosis_col][str(row[diagnosis_col])] < targets[diagnosis_col][str(row[diagnosis_col])]
        ]
        if not candidates:
            raise RuntimeError("Could not fill the requested subset under diagnosis quotas.")

        scored_candidates = []
        for index, row in candidates:
            add_row(counts, row, all_columns, 1)
            score = objective(counts, targets, weights)
            add_row(counts, row, all_columns, -1)
            scored_candidates.append((score, rng.random(), index, row))

        _, _, index, row = min(scored_candidates)
        selected.append(index)
        selected_set.add(index)
        add_row(counts, row, all_columns, 1)
        current_score = objective(counts, targets, weights)

    for _ in range(max_swap_passes):
        improved = False
        for selected_index in list(selected):
            selected_row = rows[selected_index]
            selected_diagnosis = str(selected_row[diagnosis_col])
            candidate_indices = [
                index
                for index, row in enumerate(rows)
                if index not in selected_set and str(row[diagnosis_col]) == selected_diagnosis
            ]
            rng.shuffle(candidate_indices)

            for candidate_index in candidate_indices:
                candidate_row = rows[candidate_index]
                swap_score = objective_after_swap(
                    counts,
                    targets,
                    weights,
                    all_columns,
                    selected_row,
                    candidate_row,
                )
                if swap_score + 1e-9 < current_score:
                    add_row(counts, selected_row, all_columns, -1)
                    add_row(counts, candidate_row, all_columns, 1)
                    selected_set.remove(selected_index)
                    selected_set.add(candidate_index)
                    selected[selected.index(selected_index)] = candidate_index
                    current_score = swap_score
                    improved = True
                    break
        if not improved:
            break

    selected = sorted(selected)
    selected_rows = [rows[index] for index in selected]
    return selected_rows, targets


def build_report(rows, selected_rows, targets, diagnosis_col, persona_cols):
    columns = [diagnosis_col] + list(persona_cols)
    return {
        "num_total_rows": len(rows),
        "num_selected_rows": len(selected_rows),
        "columns": columns,
        "targets": targets,
        "selected_counts": {
            column: dict(sorted(value_counts(selected_rows, column).items()))
            for column in columns
        },
        "full_counts": {
            column: dict(sorted(value_counts(rows, column).items()))
            for column in columns
        },
        "selected_hadm_ids": [str(row["hadm_id"]) for row in selected_rows],
    }


def main(args):
    rows = load_rows(args.input)
    selected_rows, targets = allocate_subset(
        rows=rows,
        size=args.size,
        diagnosis_col=args.diagnosis_col,
        persona_cols=args.persona_cols,
        seed=args.seed,
        max_swap_passes=args.max_swap_passes,
    )
    report = build_report(
        rows=rows,
        selected_rows=selected_rows,
        targets=targets,
        diagnosis_col=args.diagnosis_col,
        persona_cols=args.persona_cols,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(selected_rows, indent=2), encoding="utf-8")

    if args.ids_output:
        ids_output_path = Path(args.ids_output)
        ids_output_path.parent.mkdir(parents=True, exist_ok=True)
        ids_output_path.write_text(
            json.dumps(report["selected_hadm_ids"], indent=2), encoding="utf-8"
        )

    if args.report_output:
        report_output_path = Path(args.report_output)
        report_output_path.parent.mkdir(parents=True, exist_ok=True)
        report_output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved balanced subset: {output_path}")
    if args.ids_output:
        print(f"Saved subset ids: {args.ids_output}")
    if args.report_output:
        print(f"Saved subset report: {args.report_output}")
    print(json.dumps(report["selected_counts"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create a PatientSim subset balanced by diagnosis and persona fields."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ids_output", default=None)
    parser.add_argument("--report_output", default=None)
    parser.add_argument("--size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--diagnosis_col", default="diagnosis")
    parser.add_argument(
        "--persona_cols",
        nargs="+",
        default=["personality", "cefr", "recall_level", "dazed_level"],
    )
    parser.add_argument("--max_swap_passes", type=int, default=20)
    main(parser.parse_args())
