# Evaluation of ASR
Since ASR evaluation may suffer from infinite output issues, we have a separate script to detect repeated output and skip evaluation for those cases. The script is located at `eval_scripts/detect_asr_repeated.py`.

The new infinite output detection logic is implemented in `eval_scripts/eval_llm_judge.py`. However, for those already run evaluations:
1. First, run `detect_asr_repeated.py` with the model responses generated from `run.py` to detect repeated output. It will add a new field `skip_evaluation` for each item in the original jsonl file, which indicates whether the model response is repeated so the transcription is viewed as empty string.
2. Run `eval_scripts/summarize_acc.py` to summarize the evaluation results, which will take into account the `skip_evaluation` field to compute the final accuracy. If this field is not present in ASR evaluation results, the script will raise an error to avoid incorrect accuracy calculation.