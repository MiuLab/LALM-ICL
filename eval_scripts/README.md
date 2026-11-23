# Evaluation Scripts

Scripts that score saved model responses. See the [Evaluation section of the main README](../README.md#evaluation) for how to run them.

| File | Description |
| --- | --- |
| `scripts/` | Shell scripts that sweep one model over every audio task, output constraint and number of shots. |
| `evaluation_main.py` | Rule-based scoring of closed-ended questions: format compliance and task performance. |
| `evaluation_main_speech_ifeval.py` | Rule-based format-compliance scoring of creative-writing responses. |
| `eval_llm_judge.py` | LLM-judge scoring of chain-of-thought responses: format compliance, or task performance with `--task_level`. |
| `summarize_acc.py` | Summarizes chain-of-thought results into FCR and task performance. |
| `detect_asr_repeated.py` | Flags repeated ("infinite") ASR outputs; see `ASR_evaluation_README.md`. |
| `instructions.py`, `instructions_registry.py`, `instructions_util.py` | Format-constraint checkers. |
| `utils.py` | LLM-judge backends (OpenAI API or vLLM) and shared helpers. |
| `requirements.txt` | Dependencies of the evaluation environment. |
| `.env.example` | Template for the `OPENAI_API_KEY` used by the LLM judge. |

## Attribution

The format-constraint checkers (`instructions*.py`) and the rule-based evaluation entry points (`evaluation_main*.py`) are adapted from Google Research's [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) and from [Speech-IFEval](https://github.com/kehanlu/Speech-IFEval). The original Apache License 2.0 notices are kept at the top of those files.

```bibtex
@article{zhou2023instruction,
  title={Instruction-Following Evaluation for Large Language Models},
  author={Zhou, Jeffrey and Lu, Tianjian and Mishra, Swaroop and Brahma, Siddhartha and Basu, Sujoy and Luan, Yi and Zhou, Denny and Hou, Le},
  journal={arXiv preprint arXiv:2311.07911},
  year={2023}
}
```
