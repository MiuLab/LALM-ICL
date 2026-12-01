# When Demonstrations Fail: Diagnosing the Limits of In-Context Learning in Large Audio-Language Models with Progressive Cue Removal

[![arXiv](https://img.shields.io/badge/arXiv-2603.20433v2-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2603.20433v2)

Official implementation of the paper **"When Demonstrations Fail: Diagnosing the Limits of In-Context Learning in Large Audio-Language Models with Progressive Cue Removal"**, accepted to IEEE SLT 2026.

We study how well large audio-language models (LALMs) learn from in-context demonstrations by removing the cues available to the model step by step: full cues (Stage 1), no output constraints in the instruction (Stage 2), and audio-only demonstrations with no text instruction (Stage 3).

## Repository Structure

```
LALM-ICL/
├── run.py                # Main inference entry point
├── config.py             # Model / task / constraint definitions and CLI arguments
├── models/               # Model wrappers
├── requirements/         # One requirements file per model environment
├── scripts/              # Inference scripts, one per setting
├── in-context-examples/  # ICL demonstrations (JSON + audio)
├── audio_caption/        # Text descriptions of demonstration audio (--no_audio_icl)
├── preprocess/           # MMAU correction and filtering scripts
├── utils/                # Attention-knockout utilities
├── eval_scripts/         # Format-constraint checkers and LLM judge
└── collect.py            # Aggregate scores into summary spreadsheets
```

## Setup

### 1. Environment

Create one environment per model (`Qwen2`, `Qwen25_omni`, `DeSTA2_5`, `BLSP_Emo`, `phi4`, `Gemini`):

```bash
conda create --name <your_env_name> python=3.11.2 -y
conda activate <your_env_name>
pip install -r requirements/<model_name>.txt
conda install -c conda-forge ffmpeg
```

Model-specific steps:

```bash
# DeSTA2.5-Audio
git clone https://github.com/kehanlu/DeSTA2.5-Audio.git models/DeSTA2.5-Audio
pip install -e models/DeSTA2.5-Audio

# BLSP-Emo (weights are downloaded automatically; needs a Hugging Face token)
git clone https://github.com/cwang621/blsp-emo.git models/blsp_emo_package
hf auth login

# Gemini
export GEMINI_API_KEY='<your_gemini_api_key_here>'
```

### 2. Test data

The test set comes from [Speech-IFEval](https://github.com/kehanlu/Speech-IFEval). Run from the repository root:

```bash
mkdir -p data

# Test manifests
git clone --depth 1 https://github.com/kehanlu/Speech-IFEval.git /tmp/Speech-IFEval
cp -r /tmp/Speech-IFEval/data/eval_data data/

# Test audio
wget -P data https://huggingface.co/datasets/kehanlu/Speech-IFEval/resolve/main/audios.tar
tar -xf data/audios.tar -C data && rm data/audios.tar

# MMAU annotations (pinned to the version before MMAU-v05.15.25; later versions do not work)
wget -O data/mmau-test-mini.json \
    https://raw.githubusercontent.com/Sakshi113/MMAU/1f675a9ae84f84923a76a59b46adeccfec55c67e/mmau-test-mini.json
```

### 3. MMAU preprocessing

```bash
# Correct MMAU questions and add missing labels -> data/eval_data/*_corrected.jsonl
python preprocess/correct_mmau.py --mmau_json data/mmau-test-mini.json

# Remove MMAU samples without usable demonstrations -> data/eval_data/*_corrected_filtered.jsonl
python preprocess/filter_mmau.py
```

## Running Inference

`<MODELNAME>`: `qwen2`, `qwen25_omni`, `desta2_5`, `blsp-emo`, `phi4`, `gemini-2.5-flash`, `gemini-2.5-flash_no-thinking`

```bash
# Stage 1: full cues
bash scripts/ceq.sh <MODELNAME>
bash scripts/CoT.sh <MODELNAME>

# Stage 2: no output constraints
bash scripts/ceq_no_constraints.sh <MODELNAME>
bash scripts/CoT_no_constraints.sh <MODELNAME>

# Stage 3: audio only
bash scripts/ceq_audio_only.sh <MODELNAME>
bash scripts/CoT_audio_only.sh <MODELNAME>

# Demonstrations without audio
bash scripts/ceq_no_audio_icl.sh <MODELNAME>
bash scripts/CoT_no_audio_icl.sh <MODELNAME>
bash scripts/ceq_no_constraints_no_audio_icl.sh <MODELNAME>
bash scripts/CoT_no_constraints_no_audio_icl.sh <MODELNAME>

# Audio only: random labels / attention knockout
bash scripts/ceq_audio_only_random_labels.sh <MODELNAME>
bash scripts/ceq_audio_only_ablation.sh <MODELNAME>
```

A single configuration:

```bash
python run.py \
    --model_name <MODELNAME> \
    --audio_task <ASR|SER|GR|MMAU> \
    --response_task <closed_ended_questions|chain-of-thought|creative_writing> \
    --IF_task <IFTASK> \
    --examples <0-8> \
    --output_dir <DIR>
```

## Evaluation

```bash
pip install -r eval_scripts/requirements.txt
export OPENAI_API_KEY='<your_openai_api_key_here>'   # used by the LLM judge
```

```bash
# Closed-ended questions: format compliance and task performance
bash eval_scripts/scripts/eval_ceq.sh <MODELNAME>
bash eval_scripts/scripts/eval_ceq_no_constraints.sh <MODELNAME>
bash eval_scripts/scripts/eval_ceq_audio_only.sh <MODELNAME>
bash eval_scripts/scripts/eval_ceq_audio_only_random_labels.sh <MODELNAME>

# Chain-of-thought: format compliance
bash eval_scripts/scripts/eval_cot.sh <MODELNAME>
bash eval_scripts/scripts/eval_cot_no_constraints.sh <MODELNAME>
bash eval_scripts/scripts/eval_cot_audio_only.sh <MODELNAME>
bash eval_scripts/scripts/eval_cot_no_constraints_no_audio_icl.sh <MODELNAME>

# Chain-of-thought: task performance
bash eval_scripts/scripts/eval_cot_task_level.sh <MODELNAME>
bash eval_scripts/scripts/eval_cot_task_level_no_constraints.sh <MODELNAME>
bash eval_scripts/scripts/eval_cot_task_level_audio_only.sh <MODELNAME>
bash eval_scripts/scripts/eval_cot_task_level_no_constraints_no_audio_icl.sh <MODELNAME>
```

Aggregate the results:

```bash
# Closed-ended questions -> analysis/2026/summary_ceq<setting>.xlsx
python collect.py -ceq --responses_root model_responses --output_fn auto
python collect.py -ceq --responses_root model_responses_no_constraints --output_fn auto
python collect.py -ceq --responses_root model_responses_audio_only --audio_tasks ASR SER GR --output_fn auto
python collect.py -ceq --responses_root model_responses_audio_only_random_labels --audio_tasks ASR SER GR --output_fn auto

# Chain-of-thought (add --no_output_constraints or --audio_only for Stage 2 / 3)
cd eval_scripts
python summarize_acc.py --model_name <MODELNAME> --audio_task <AUDIOTASK> \
    --response_task chain-of-thought --IF_task chain-of-thought
```

## Citation
If you find it helpful for your research, please consider to cite our paper.
```
@misc{piao2026demonstrationsfaildiagnosinglimits,
      title={When Demonstrations Fail: Diagnosing the Limits of In-Context Learning in Large Audio-Language Models with Progressive Cue Removal}, 
      author={Yen-Ting Piao and Jay Chiehen Liao and Wei-Tang Chien and Toshiki Ogimoto and Shang-Tse Chen and Yun-Nung Chen and Chun-Yi Lee and Shao-Yuan Lo},
      year={2026},
      eprint={2603.20433},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2603.20433}, 
}
```
