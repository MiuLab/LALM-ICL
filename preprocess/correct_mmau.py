"""Correct the MMAU questions of the Speech-IFEval manifests against the
original MMAU test-mini annotations, and add the MMAU answer as `label` to
manifests that do not provide one (chain-of-thought).

Run from the repository root:
    python preprocess/correct_mmau.py --mmau_json data/mmau-test-mini.json

This needs the mmau-test-mini.json released *before* MMAU-v05.15.25 (see the
README); later releases re-split the benchmark and no longer contain every
sample used by Speech-IFEval.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

input_files = ["chain-of-thought.jsonl", "closed_ended_questions.jsonl"]
mmau_data: dict[str, dict] = {}


def option_to_string(options: list[str]) -> str:
    # "optionA", "optionB", ..., "optionN-1" or "optionN"
    if len(options) == 1:
        return f'"{options[0]}"'
    else:
        return ", ".join(f'"{opt}"' for opt in options[:-1]) + f' or "{options[-1]}"'


def process_data(input_data: list[dict]) -> tuple[int, int, list[dict]]:
    error_count = 0
    mmau_count = 0
    for ifeval_item in input_data:
        dataset = ifeval_item["dataset"]
        if dataset != "MMAU":
            continue

        mmau_count += 1
        mmau_id = ifeval_item["audio_filepath"].split("/")[-1].replace(".wav", "")
        if mmau_id not in mmau_data:
            raise KeyError(
                f"MMAU sample {mmau_id} is not in the given mmau-test-mini.json. "
                "Use the version released before MMAU-v05.15.25 (see the README)."
            )
        mmau_item = mmau_data[mmau_id]

        mmau_question = (
            mmau_item["question"]
            + " Choose the answer from "
            + option_to_string(mmau_item["choices"])
            + "."
        )
        mmau_answer = mmau_item["answer"]
        ifeval_question = ifeval_item["instruction"].split("\n")[0]
        ifeval_if_command = (
            ifeval_item["instruction"].replace(ifeval_question, "").strip()
        )
        # chain-of-thought.jsonl has no label; fall back to the MMAU answer
        ifeval_answer = ifeval_item.get("label", mmau_answer)
        ifeval_item["label"] = ifeval_answer

        if ifeval_question != mmau_question:
            error_count += 1
            wrong_info = {
                "MMAU_question": mmau_question,
                "MMAU_label": mmau_answer,
                "Speech-IFEval_question": ifeval_question,
                "Speech-IFEval_label": ifeval_answer,
            }
            assert mmau_answer == ifeval_answer, "Labels do not match!"

            # correct the question
            ifeval_item["instruction"] = mmau_question + "\n" + ifeval_if_command
            ifeval_item["label"] = mmau_answer


    return error_count, mmau_count, input_data


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mmau_json",
        type=Path,
        default=Path("data", "mmau-test-mini.json"),
        help="mmau-test-mini.json released before MMAU-v05.15.25",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("data", "eval_data"),
        help="directory holding the Speech-IFEval manifests",
    )
    args = parser.parse_args()

    with open(args.mmau_json, "r", encoding="utf-8") as f:
        mmau_data = {item["id"]: item for item in json.load(f)}

    for input_file in input_files:
        input_file = str(args.data_dir / input_file)
        with open(input_file, "r", encoding="utf-8") as f:
            input_data = [json.loads(line) for line in f]

        error_count, mmau_count, processed_data = process_data(input_data)
        print(
            f"Processed {mmau_count} MMAU items in {input_file}, found and corrected {error_count} errors."
        )

        output_file = input_file.replace(".jsonl", "_corrected.jsonl")
        with open(output_file, "w", encoding="utf-8") as f:
            for item in processed_data:
                f.write(json.dumps(item) + "\n")
