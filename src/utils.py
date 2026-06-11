import os
import re
import yaml
import json
import torch
import random
import logging
import jsonlines
import numpy as np


def prompt_valid_check(prompt, data_dict):
    missing_keys = find_missing_keys(prompt, data_dict)
    assert missing_keys == [], f"Missing keys: {missing_keys}"


def find_missing_keys(format_string, data):
    # Extract all keys enclosed in curly braces from the format string
    keys = re.findall(r'\{(.*?)\}', format_string)
    # Return a list of keys that are not present in the data dictionary
    return [key for key in keys if key not in data]


def check_all_patterns_present(text):
    patterns = [r"1\..*", r"2\..*", r"3\..*", r"4\..*", r"5\..*"]
    return all(re.search(pattern, text) for pattern in patterns)


def detect_termination(response):
    end_flag = False
    ddx_key = ["ddx ready:", "my top 5", "here are my top", "[ddx]", "[ddx", "here are some potential concerns we need to consider", "ddx:", 
               "differential diagnoses", "top 5 likely diagnoses", "[pddx]", "most likely possibilities", "top 5 possibilities", "top 5 likely diagnoses", "top possibilities"]
    all_present = check_all_patterns_present(response)
    end_flag = any(key.lower() in response.lower() for key in ddx_key)
    return all_present or end_flag


def process_string(input_string):
    # Remove content inside parentheses and the parentheses themselves
    step1 = re.sub(r"\([^)]*\)", "", input_string)
    # Remove content inside asterisks and the asterisks themselves
    step2 = re.sub(r"\*\*[^*]*\*\*", "", step1)
    # Clean up extra spaces caused by the removal
    result = re.sub(r"\s+", " ", step2).strip()
    return result


def process_patient_response(input_string, preserve_parentheses=False):
    if preserve_parentheses:
        step1 = re.sub(r"\*\*[^*]*\*\*", "", input_string)
        return re.sub(r"\s+", " ", step1).strip()
    return process_string(input_string)


def normalize_behavior_script(behavior_script):
    if behavior_script is None:
        return None

    behavior_script = str(behavior_script).strip()
    if not behavior_script:
        return None

    if not behavior_script.startswith("("):
        behavior_script = f"({behavior_script}"
    if not behavior_script.endswith(")"):
        behavior_script = f"{behavior_script})"
    return behavior_script


def apply_behavior_prefix(response, behavior_script):
    behavior_script = normalize_behavior_script(behavior_script)
    response = str(response).strip()
    if behavior_script is None:
        return response
    if not response:
        return behavior_script
    return f"{behavior_script} {response}".strip()


def strip_leading_parenthetical(text):
    text = str(text)
    stripped = text.lstrip()
    if not stripped.startswith("("):
        return text

    depth = 0
    for index, char in enumerate(stripped):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return stripped[index + 1 :].lstrip()
    return text


def behavior_script_from_row(row, max_cues=None):
    if "cues" in row:
        cues = row["cues"]
        if not isinstance(cues, list):
            raise ValueError(f"Behavior cue field must be a list: {row}")
        if max_cues is not None:
            cues = cues[:max_cues]
        return "; ".join(str(cue).strip() for cue in cues if str(cue).strip())
    return row.get("behavior_script", row.get("behavior", row.get("script")))


def load_nonverbal_cues(cue_file):
    """Load pregenerated nonverbal cues from a JSON file.

    Expected format: list of dicts with 'hadm_id' and 'cues' (list of strings).
    Returns: {hadm_id_str: [cue1, cue2, ...]}
    """
    data = load_json(cue_file)
    if isinstance(data, list):
        return {str(item["hadm_id"]): item["cues"] for item in data if "cues" in item}
    # dict keyed by hadm_id
    return {str(k): v for k, v in data.items()}


def load_behavior_scripts(behavior_script_file, max_cues=None):
    if behavior_script_file is None:
        return {}

    if max_cues in ("null", "", 0):
        max_cues = None
    elif max_cues is not None:
        max_cues = int(max_cues)

    _, ext = os.path.splitext(behavior_script_file)
    if ext == ".jsonl":
        rows = load_jsonl(behavior_script_file)
    else:
        rows = load_json(behavior_script_file)

    if isinstance(rows, dict):
        return {str(key): normalize_behavior_script(value) for key, value in rows.items()}

    behavior_scripts = {}
    for row in rows:
        if isinstance(row, dict):
            row_id = row.get("id", row.get("hadm_id", row.get("sample_id")))
            behavior_script = behavior_script_from_row(row, max_cues=max_cues)
        elif isinstance(row, (list, tuple)) and len(row) == 2:
            row_id, behavior_script = row
        else:
            raise ValueError(f"Invalid behavior script row: {row}")

        if row_id is None:
            raise ValueError(f"Behavior script row is missing an id: {row}")
        behavior_scripts[str(row_id)] = normalize_behavior_script(behavior_script)

    return behavior_scripts


def get_dialogue_turn_count(dialog_history):
    patient_turn_count = 0
    for turn in dialog_history:
        if turn["role"] == "Patient":
            patient_turn_count += 1
        elif turn["role"] == "Doctor" and detect_termination(turn["content"]):
            return patient_turn_count
    return patient_turn_count


def extract_doctor_prediction(dialog_history):
    doctor_prediction = None
    for utter in dialog_history:
        if utter["role"] == "Doctor" and detect_termination(utter["content"]):
            doctor_prediction = utter["content"].lower().split("[ddx]", 1)[-1].strip()

    if doctor_prediction is None:
        for utter in reversed(dialog_history):
            if utter["role"] == "Doctor":
                doctor_prediction = utter["content"].lower()
                break

    return doctor_prediction or ""


def normalize_medical_text(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


DIAGNOSIS_ALIASES = {
    "cerebral infarction": ["cerebral infarction", "stroke", "cerebrovascular accident", "cva"],
    "intestinal obstruction": ["intestinal obstruction", "bowel obstruction", "small bowel obstruction", "large bowel obstruction"],
    "myocardial infarction": ["myocardial infarction", "heart attack", "acute coronary syndrome", "mi"],
    "pneumonia": ["pneumonia"],
    "urinary tract infection": ["urinary tract infection", "uti", "pyelonephritis", "cystitis"],
}


def simple_diagnosis_match(prediction, diagnosis):
    normalized_prediction = normalize_medical_text(prediction)
    normalized_diagnosis = normalize_medical_text(diagnosis)
    aliases = DIAGNOSIS_ALIASES.get(normalized_diagnosis, [normalized_diagnosis])
    padded_prediction = f" {normalized_prediction} "
    return any(f" {normalize_medical_text(alias)} " in padded_prediction for alias in aliases)


def load_config(yaml_file):
    with open(yaml_file, "r") as file:
        config = yaml.safe_load(file)
    return config


def file_to_string(filename):
    with open(filename, "r", errors="ignore") as file:
        return file.read()


def load_json(filename):
    with open(filename, "r") as file:
        data = json.load(file)
    return data


def load_jsonl(filename):
    with jsonlines.open(filename, "r") as file:
        data_list = [line for line in file]
    return data_list


def save_to_json(data, output_file):
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def save_to_jsonl(data_list, save_path):
    with open(save_path, "w", encoding="utf-8") as f:
        for req in data_list:
            f.write(json.dumps(req, ensure_ascii=False) + "\n")


def save_to_dialogue(data, output_file):
    with jsonlines.open(output_file, mode="a") as writer:
        writer.write(data)


def get_profile(scenario_dict, trg_id):
    for profile in scenario_dict:
        if str(int(profile["hadm_id"])) == str(int(trg_id)):
            return profile


def log_and_print(message):
    """Logs a message to both the console and a log file."""
    print(message)  # Print to console
    logging.info(message)  # Log to file


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
