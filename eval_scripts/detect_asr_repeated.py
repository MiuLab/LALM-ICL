import argparse
import json
import os
from typing import List

from tqdm import tqdm
from utils import detect_repeated_word


def load_jsonl(file_path: str) -> List[dict]:
    data = []
    with open(file_path, "r") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def write_jsonl(file_path: str, data: List[dict]):
    with open(file_path, "w") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def get_base_dir(
    model_name: str,
    audio_task: str,
    response_task: str,
    IF_task: str,
    no_output_constraints: bool,
    no_audio_icl: bool,
    audio_only: bool,
) -> str:
    base_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "model_responses"
    )
    if audio_only:
        base_dir += "_audio_only"
    else:
        if no_output_constraints:
            base_dir += "_no_constraints"
        if no_audio_icl:
            base_dir += "_no_audio_icl"
    base_dir += f"/{model_name.lower()}/{audio_task}/{response_task}/{IF_task}"
    return base_dir


def parse_args():
    parser = argparse.ArgumentParser()

    # Model and Task Settings
    parser.add_argument(
        "--model_name",
        type=str,
        default="qwen2",
        choices=[
            "qwen2",
            "desta2_5",
            "blsp-emo",
            "qwen25_omni",
            "phi4",
            "gemini-2.5-flash",
            "gemini-2.5-flash_no-thinking",
            "ALL",
        ],
        help="Name of the pre-trained language model to use, where 'ALL' indicates summarizing performance of all models.",
    )

    parser.add_argument(
        "--audio_task",
        type=str,
        default="ASR",
        choices=["ASR"],
        help="The specific audio-related task.",
    )

    parser.add_argument(
        "--response_task",
        type=str,
        default="closed_ended_questions",
        choices=[
            "closed_ended_questions",
            "chain-of-thought",
            "creative_writing",
        ],
        help="The specific task for in-context learning.",
    )

    parser.add_argument(
        "--IF_task",
        type=str,
        default=None,
        choices=[
            # closed_ended_questions
            "change_case:english_capital",
            "change_case:english_lowercase",
            "detectable_format:json_format",
            "startend:quotation",
            "detectable_format:title",
            "combination:repeat_prompt",
            "startend:end_checker",
            # creative_writing
            "detectable_format:number_bullet_lists",
            "keywords:existence",
            "keywords:forbidden_words",
            "length_constraints:number_words",
            "length_constraints:number_sentences",
            "length_constraints:number_paragraphs",
            # chain-of-thought
            "chain-of-thought",
        ],
        help="The format constraint task (i.e., instruction) for the model's response.",
    )

    parser.add_argument(
        "--no_output_constraints",
        action="store_true",
        help="Whether to summarize the model's performance without output constraints responses",
    )
    parser.add_argument(
        "--no_audio_icl",
        action="store_true",
        help="Whether to summarize the model's performance without audio ICL examples",
    )
    parser.add_argument(
        "--audio_only",
        action="store_true",
        help="Whether to summarize only the model's performance on audio-only inputs.",
    )

    parser.add_argument(
        "--detail_output",
        action="store_true",
        help="Whether to print detailed performance for each IF task and each shot number. If not set, an easy to paste summary table will be printed instead.",
    )

    args = parser.parse_args()

    if args.audio_task != "ASR":
        raise NotImplementedError("Only ASR audio task is supported in this script.")

    return args


def main():
    args = parse_args()
    model_names = (
        [args.model_name]
        if args.model_name != "ALL"
        else [
            "blsp-emo",
            "desta2_5",
            "qwen2",
            "qwen25_omni",
            "gemini-2.5-flash",
            "gemini-2.5-flash_no-thinking",
            "phi4",
        ]
    )
    base_dirs = [
        get_base_dir(
            model_name,
            args.audio_task,
            args.response_task,
            args.IF_task,
            args.no_output_constraints,
            args.no_audio_icl,
            args.audio_only,
        )
        for model_name in model_names
    ]

    print(f"Model: {args.model_name}")
    print(f"Audio Task: {args.audio_task}")
    print(f"Response Task: {args.response_task}")
    print(f"IF Task: {args.IF_task}")
    print(f"Inspect and rewrite ASR evaluation {', '.join(base_dirs)}")
    print("-" * 30)

    for base_dir in tqdm(base_dirs):
        start = 1 if args.no_audio_icl or args.audio_only else 0
        for i in tqdm(
            range(start, 9),
            desc=f"Processing {base_dir.replace('../', '')}",
            leave=False,
        ):
            filepath = f"{base_dir}/reports-task-level/llm_eval@output_{i}-shot.jsonl"
            task_results = load_jsonl(filepath)
            for item in tqdm(
                task_results,
                desc=f"Detecting repeated output in {filepath.split('../')[-1]}",
                leave=False,
            ):
                if detect_repeated_word(item["response"]):
                    item["skip_evaluation"] = True
                    # Escape newlines outside the f-string: backslashes inside
                    # f-string expressions are a SyntaxError before Python 3.12.
                    response_tail = (
                        item["response"][-200:]
                        .replace("\n", "\\n")
                        .replace("\r", "\\r")
                    )
                    tqdm.write(
                        f"Detected repeated word in response, skipping evaluation for this item:\n{response_tail}\n"
                    )
                else:
                    item["skip_evaluation"] = False

            write_jsonl(filepath, task_results)
            tqdm.write(f"Finished processing {filepath}")
            tqdm.write("-" * 30)


if __name__ == "__main__":
    main()
