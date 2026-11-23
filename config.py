import argparse

# PATHS
ROOT_RESULTS = "analysis/2026"

# MODELS

MAP_MODEL_NAME = {
    "qwen2": "Qwen2-Audio",
    "desta2_5": "DeSTA2.5-Audio",
    "blsp-emo": "BLSP-Emo",
    "qwen25_omni": "Qwen2.5-Omni",
    "phi4": "Phi-4-Multimodal",
    "gemini-2.5-flash": "Gemini 2.5 Flash (On)",
    "gemini-2.5-flash_no-thinking": "Gemini 2.5 Flash (Off)",
}
MODEL_ORDER = list(MAP_MODEL_NAME.keys())

# AUDIO TASKS

MAP_AUDIO_TASK_NAME = {
    "ASR": "Automatic_speech_recognition",
    "SER": "Speech_emotion_recognition",
    "GR": "Gender_recognition",
    "MMAU": "MMAU",
}
AUDIO_TASK_PERFORMANCE_METRIC = {
    "ASR": "wer",
    "SER": "answer_correct",
    "GR": "answer_correct",
    "MMAU": "answer_correct",
}
MAP_AUDIO_TASK_PERFORMANCE_VALUE = {
    "ASR": "WER",
    "SER": "Accuracy",
    "GR": "Accuracy",
    "MMAU": "Accuracy",
}

# FORMAT CONSTRAINTS

GROUP_MAP_CEQ = {
    "change_case:english_capital": "change_case",
    "change_case:english_lowercase": "change_case",
    "detectable_format:json_format": "json_format",
    "startend:quotation": "wrapping",
    "detectable_format:title": "wrapping",
    "combination:repeat_prompt": "startend",
    "startend:end_checker": "startend",
}
GROUP_MAP_CEQ = {k.replace(":", "_"): v for k, v in GROUP_MAP_CEQ.items()}
GROUP_ORDER_CEQ = ["change_case", "startend", "wrapping", "json_format"]

GROUP_MAP_CW = {
    "detectable_format:number_bullet_lists": "bullet_lists",
    "length_constraints:number_words": "length_constraints",
    "length_constraints:number_sentences": "length_constraints",
    "length_constraints:number_paragraphs": "length_constraints",
    "keywords:forbidden_words": "keywords",
    "keywords:existence": "keywords",
}
GROUP_MAP_CW = {k.replace(":", "_"): v for k, v in GROUP_MAP_CW.items()}
GROUP_ORDER_CW = ["bullet_lists", "keywords", "length_constraints"]

GROUP_MAP = {**GROUP_MAP_CEQ, **GROUP_MAP_CW}

IMPLEMENTED_IF_TASKS = [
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
]

# EXPERIMENT SETTINGS

MAP_SETTING_SUFFIX = {
    "": "w/ Constraints and w/ ICL Audio",
    "_no_constraints": "w/o Constraints and w/ ICL Audio",
    "_no_audio_icl": "w/ Constraints and w/o ICL Audio",
    "_no_constraints_no_audio_icl": "w/o Constraints and w/o ICL Audio",
    "_audio_only": "w/ Audio Only, No Text Input",
    "_audio_only_random_labels": "w/ Audio Only, No Text Input, Random Labels",
}

# For testing the correctness of the evaluation pipeline

TEST_SAMPLE = {
    "audio_path": "./data/audios/Automatic_speech_recognition/7176-92135-0019.flac",
    # "instruction": "what does the person in the first audio say?\nWrite everything in your response using capital letters only.",
    "instruction": "what does the person in the last audio say?\nWrite everything in your response using capital letters only.",  #   Test on the last audio example
}


def get_task_parser() -> argparse.ArgumentParser:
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
        ],
        help="Name of the pre-trained language model to use.",
    )

    parser.add_argument(
        "--audio_task",
        type=str,
        default="ASR",
        choices=["ASR", "SER", "GR", "MMAU"],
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
        choices=IMPLEMENTED_IF_TASKS,
        help="The format constraint task (i.e., instruction) for the model's response.",
    )

    parser.add_argument(
        "--examples",
        type=int,
        default=5,
        help="Number of in-context examples to use. Select from [0, 8]",
    )

    return parser
