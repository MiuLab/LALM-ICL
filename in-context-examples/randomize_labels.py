"""Randomize the *task answers* of the closed-ended-question (CEQ) ICL examples.

This is an ablation to test whether a model actually uses the in-context
examples when deciding the answer to its target question. We corrupt only the
task answer (e.g. the gender / emotion / transcription) while keeping the output
constraint untouched, e.g. ``{'Gender': 'female'}`` may become
``{'Gender': 'male'}`` but never ``MALE``. If a model's performance does not
change, it likely did not rely on the example labels.

Scope:
- Only ASR, SER and GR (MMAU is skipped).
- Only ``closed_ended_questions`` (CoT and creative writing are skipped).
- ASR / SER: the 8 labels of a list are *deranged* -- randomly permuted with no
  fixed point -- so every example gets a different label while the overall label
  distribution within the list is preserved exactly.
- GR: each example is *flipped* to the other option in its own instruction's
  vocabulary (male<->female or man<->woman). GR is binary and per-example, so
  the flip is the only label change that both stays within the example's allowed
  options and differs from the original (it is the binary derangement). A
  distribution-preserving permutation is impossible when a label is unbalanced
  within the list, so the distribution is mirrored rather than preserved.

In every case the new label is guaranteed to differ from the original.

The randomized examples are written to ``ICL_examples_random_labels.json`` and
only contain the (audio_task -> closed_ended_questions -> IF_task) entries that
were modified. The output constraint and instruction of every example are left
exactly as they were.
"""

import json
import random
import re
from collections import Counter

# Seed for reproducibility
SEED = 1234

INPUT_FILE = "./ICL_examples.json"
OUTPUT_FILE = "./ICL_examples_random_labels.json"

AUDIO_TASKS = ["ASR", "SER", "GR"]
RESPONSE_TASK = "closed_ended_questions"
CEQ_IF_TASKS = [
    "change_case:english_capital",
    "change_case:english_lowercase",
    "detectable_format:json_format",
    "startend:quotation",
    "detectable_format:title",
    "combination:repeat_prompt",
    "startend:end_checker",
]

# SER label space (matches the "four emotion categories" stated in the
# instructions and the CREMA-D-derived answers).
SER_LABELS = ["neutral", "happy", "sad", "angry"]

# Regex to pull the two gender options out of a GR instruction, e.g.
# '... Choose the answer from "Male" or "Female"'.
_GR_OPTIONS_RE = re.compile(r'from\s+"([A-Za-z]+)"\s+or\s+"([A-Za-z]+)"')


def get_core(if_task: str, ans):
    """Return the task-answer portion of ``ans`` (i.e. with the output
    constraint stripped away)."""
    if if_task == "detectable_format:json_format":
        # ans is a dict with a single {key: value} pair.
        (_, value), = ans.items()
        return value
    if if_task in ("change_case:english_capital", "change_case:english_lowercase"):
        return ans
    if if_task == "startend:quotation":
        assert ans.startswith('"') and ans.endswith('"'), ans
        return ans[1:-1]
    if if_task == "detectable_format:title":
        assert ans.startswith("<<") and ans.endswith(">>"), ans
        return ans[2:-2]
    if if_task == "combination:repeat_prompt":
        # "<repeated prompt>:<answer>" -> keep everything after the first ":".
        assert ":" in ans, ans
        return ans.split(":", 1)[1]
    if if_task == "startend:end_checker":
        # "<answer>\n<end phrase>" -> the answer is the first line.
        assert "\n" in ans, ans
        return ans.split("\n", 1)[0]
    raise ValueError(f"Unsupported IF task: {if_task}")


def set_core(if_task: str, ans, new_core: str):
    """Return a copy of ``ans`` with its task-answer portion replaced by
    ``new_core`` while keeping the output constraint identical."""
    if if_task == "detectable_format:json_format":
        (key, _), = ans.items()
        return {key: new_core}
    if if_task in ("change_case:english_capital", "change_case:english_lowercase"):
        return new_core
    if if_task == "startend:quotation":
        return f'"{new_core}"'
    if if_task == "detectable_format:title":
        return f"<<{new_core}>>"
    if if_task == "combination:repeat_prompt":
        prefix = ans.split(":", 1)[0]
        return f"{prefix}:{new_core}"
    if if_task == "startend:end_checker":
        end_phrase = ans.split("\n", 1)[1]
        return f"{new_core}\n{end_phrase}"
    raise ValueError(f"Unsupported IF task: {if_task}")


def match_case(template: str, label: str) -> str:
    """Render ``label`` (canonical lowercase) in the same case as ``template``.

    Within a single IF-task list the answers share one case (uppercase for
    ``change_case:english_capital``, lowercase otherwise), so we read the case
    off the original answer rather than special-casing each IF task.
    """
    return label.upper() if template.isupper() else label.lower()


def gr_options(instruction: str) -> list[str]:
    """Extract the two canonical (lowercase) gender options from a GR
    instruction, e.g. ['male', 'female'] or ['man', 'woman']."""
    match = _GR_OPTIONS_RE.search(instruction)
    if match is None:
        raise ValueError(f"Could not parse gender options from: {instruction!r}")
    return [match.group(1).lower(), match.group(2).lower()]


def derange(keys: list[str], rng: random.Random,
            max_attempts: int = 10000) -> list[str]:
    """Return a permutation of ``keys`` with no fixed point, i.e. a list
    ``new`` that is a rearrangement of ``keys`` with ``new[i] != keys[i]`` for
    every ``i``. The multiset of labels (the distribution) is therefore
    preserved exactly.

    A value-derangement of a multiset exists iff no label occupies more than
    half of the positions; we check that up front and otherwise raise."""
    n = len(keys)
    counts = Counter(keys)
    most_common = max(counts.values())
    if most_common * 2 > n:
        raise ValueError(
            f"No derangement exists: label {counts.most_common(1)[0][0]!r} "
            f"occupies {most_common}/{n} positions (more than half)."
        )
    for _ in range(max_attempts):
        permuted = keys[:]
        rng.shuffle(permuted)
        if all(new != old for new, old in zip(permuted, keys)):
            return permuted
    raise RuntimeError(
        f"Failed to find a derangement for {keys!r} after {max_attempts} "
        f"attempts."
    )


def randomize_by_derangement(if_task: str, examples: list[dict],
                             rng: random.Random) -> int:
    """Derange the labels of an ASR / SER list in place. The 8 labels are
    randomly permuted with no fixed point, so every example gets a different
    label while the overall label distribution is preserved exactly. Returns
    the number of changed labels (always ``len(examples)``)."""
    cores = [get_core(if_task, ex["ans"]) for ex in examples]
    # Derange on the canonical (lowercase) label so duplicates are compared
    # case-insensitively, then re-render in each example's original case.
    keys = [core.lower() for core in cores]
    new_keys = derange(keys, rng)
    changed = 0
    for ex, original_core, new_key in zip(examples, cores, new_keys):
        new_core = match_case(original_core, new_key)
        assert new_core != original_core, (original_core, new_core)
        changed += 1
        ex["ans"] = set_core(if_task, ex["ans"], new_core)
    return changed


def randomize_gr(if_task: str, examples: list[dict]) -> int:
    """Flip each GR label in place to the other option in its own instruction's
    vocabulary (male<->female or man<->woman). GR is binary and per-example, so
    the flip is the only change that stays within the allowed options and
    differs from the original (the binary derangement). Returns the number of
    changed labels (always ``len(examples)``)."""
    changed = 0
    for ex in examples:
        original_core = get_core(if_task, ex["ans"])
        original_label = original_core.lower()
        options = gr_options(ex["instruction"])
        assert original_label in options, (original_core, options)
        others = [label for label in options if label != original_label]
        assert len(others) == 1, (original_core, options)
        new_core = match_case(original_core, others[0])
        assert new_core != original_core, (original_core, new_core)
        changed += 1
        ex["ans"] = set_core(if_task, ex["ans"], new_core)
    return changed


def label_distribution(if_task: str, examples: list[dict]) -> Counter:
    """Return the count of each (canonical, lowercase) label across
    ``examples``."""
    return Counter(get_core(if_task, ex["ans"]).lower() for ex in examples)


def format_distribution(dist: Counter) -> str:
    """Render a label distribution as ``label: count`` pairs sorted by
    descending count (then label)."""
    items = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{label!r}: {count}" for label, count in items)


def main() -> None:
    rng = random.Random(SEED)

    with open(INPUT_FILE, "r") as f:
        data = json.load(f)

    output = {}
    for audio_task in AUDIO_TASKS:
        output[audio_task] = {RESPONSE_TASK: {}}
        for if_task in CEQ_IF_TASKS:
            examples = data[audio_task][RESPONSE_TASK][if_task]
            assert len(examples) == 8, (audio_task, if_task, len(examples))
            original_dist = label_distribution(if_task, examples)
            if audio_task == "GR":
                changed = randomize_gr(if_task, examples)
            else:  # ASR, SER
                changed = randomize_by_derangement(if_task, examples, rng)
            output[audio_task][RESPONSE_TASK][if_task] = examples
            new_dist = label_distribution(if_task, examples)
            print(f"{audio_task:>4} / {if_task:<35} {changed}/8 labels changed")
            print(f"       original: {format_distribution(original_dist)}")
            print(f"       new:      {format_distribution(new_dist)}")

    with open(OUTPUT_FILE, "w") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)
    print(f"\nRandomized ICL examples (seed={SEED}) saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
