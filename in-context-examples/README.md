# In-Context Examples

Demonstrations used for in-context learning. `run.py` reads everything in this directory by default.

| File | Description |
| --- | --- |
| `ICL_examples.json` | The demonstrations for every audio task and output constraint (default `--icl_json_path`). |
| `ICL_examples_random_labels.json` | Closed-ended-question demonstrations for ASR / SER / GR whose task answers are randomized while the output constraint is kept intact. Loaded when `--random_labels` is set. |
| `randomize_labels.py` | Script that produced `ICL_examples_random_labels.json` from `ICL_examples.json`; its docstring describes the randomization scheme. |
| `mmau-id2task.json`, `mmau-mini-id2task.json` | Task category of each MMAU audio clip, used to pick MMAU demonstrations that match the test question. |
| `audios/general/` | Demonstration audio for ASR / SER / GR, sampled from CREMA-D. |
| `audios/MMAU/` | Demonstration audio for MMAU. |
| `audios/CREMA-D_metadata.csv` | `filename`, `gender`, `emotion` and `transcription` of each clip in `audios/general/`. |

## Format of `ICL_examples.json`

For ASR, SER and GR:

```
{
  "<audio_task>": {                      # ASR | SER | GR
    "chain-of-thought": [ <example>, ... ],
    "closed_ended_questions": {
      "<IF_task>": [ <example>, ... ]    # e.g. "change_case:english_capital"
    },
    "creative_writing": {
      "<IF_task>": [ <example>, ... ]
    }
  }
}
```

MMAU demonstrations are additionally grouped by the MMAU task taxonomy, so that demonstrations come from the same sub-category as the test question. MMAU has no `creative_writing` entry.

```
{
  "MMAU": {
    "<response_task>": {                 # chain-of-thought | closed_ended_questions
      "<domain>": {                      # e.g. "speech"
        "<category>": {                  # e.g. "Reasoning"
          "<sub-category>": {            # e.g. "Counting"
            "<IF_task>": [ <example>, ... ]
          }
        }
      }
    }
  }
}
```

Each list holds 8 examples. Each `<example>` is a dictionary with:

- `audio_path`: path of the demonstration audio, relative to `audios/` (e.g. `general/0.wav`)
- `instruction`: the text instruction, including the output constraint
- `ans`: the reference answer shown to the model
