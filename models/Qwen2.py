import warnings
from io import BytesIO
from urllib.request import urlopen
import librosa
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor

from .basemodel import BaseModel
from utils.attention_ablation import (
    ablate_attention,
    span_positions_for_group,
)
import torch


class Qwen2_Audio_Chat(BaseModel):
    def __init__(
        self,
        device: str = "cuda",
        ablate_span: str = None,
    ):
        super().__init__(model_name="Qwen2_Audio_Chat")
        self.device = device
        self.ablate_span = ablate_span
        #   Load actual model
        self.processor = AutoProcessor.from_pretrained(
            "Qwen/Qwen2-Audio-7B-Instruct", trust_remote_code=True
        )
        # eager attention is required to edit the additive mask (ablation).
        attn_impl = "eager" if ablate_span else None
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2-Audio-7B-Instruct",
            device_map=device,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
        ).eval()
        # ChatML turn-start marker, used to split the prompt into chat turns when
        # selecting the span to ablate.
        self._im_start_id = self.processor.tokenizer.convert_tokens_to_ids(
            "<|im_start|>"
        )

    def get_decoder_attention_modules(self) -> list:
        """Self-attention modules of the text decoder (for attention ablation)."""
        return [layer.self_attn for layer in self.model.language_model.model.layers]

    def get_turn_segments(self, input_ids_1d: torch.Tensor) -> list:
        """Split a 1-D prompt into chat turns as ``(role, start, end)`` (end exclusive).

        ChatML turns start at ``<|im_start|>`` followed by a role token
        (``system`` / ``user`` / ``assistant``). Any leading tokens are folded into
        the first turn.
        """
        ids = input_ids_1d.tolist()
        starts = [i for i, t in enumerate(ids) if t == self._im_start_id]
        turns = []
        for k, pos in enumerate(starts):
            end = starts[k + 1] if k + 1 < len(starts) else len(ids)
            role = self.processor.tokenizer.decode([ids[pos + 1]]).strip()
            turns.append((role, pos, end))
        if turns:
            role, _, end = turns[0]
            turns[0] = (role, 0, end)  # fold leading tokens into the first turn
        return turns

    def process_input(self, raw_conversation: list[dict]) -> None:
        num_examples = len(raw_conversation) - 1
        conversation = [
            {
                "role": "system",
                "content": f"You are a helpful assistant. You will be provided with {num_examples} example pairs of questions and answers. You should follow the examples to answer the last question.",
            }
        ]
        for message in raw_conversation[:num_examples]:
            if message["audio_path"] is None:
                conversation.append(
                    {
                        "role": "user",
                        "content": message["instruction"],
                    }
                )
            else:
                conversation.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "audio",
                                "audio_url": message["audio_path"],
                            },
                            {"type": "text", "text": message["instruction"]},
                        ],
                    }
                )
            if "answer" not in message or message["answer"] is None:
                raise ValueError("Answer is required for ICL examples.")
            conversation.append({"role": "assistant", "content": message["answer"]})

        # test sample
        assert (
            raw_conversation[-1]["audio_path"] is not None
        ), "The last message must contain 'audio_path' key for the test sample."
        conversation.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "audio",
                        "audio_url": raw_conversation[-1]["audio_path"],
                    },
                    {"type": "text", "text": raw_conversation[-1]["instruction"]},
                ],
            }
        )

        text = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        self.messages = text
        audios = []
        for message in conversation:
            if isinstance(message["content"], list):
                for ele in message["content"]:
                    if ele["type"] == "audio":
                        if ele["audio_url"] is not None:
                            audios.append(
                                librosa.load(
                                    ele["audio_url"],
                                    sr=self.processor.feature_extractor.sampling_rate,
                                )[0]
                            )
                        else:
                            audios.append(None)

        has_none = any(a is None for a in audios)
        if has_none:
            inputs = self.processor(
                text=text,
                return_tensors="pt",
                padding=True,
                sampling_rate=self.processor.feature_extractor.sampling_rate,
            )
        else:
            inputs = self.processor(
                text=text,
                audio=audios,
                return_tensors="pt",
                padding=True,
                sampling_rate=self.processor.feature_extractor.sampling_rate,
            )
        inputs = inputs.to(self.device)
        inputs.input_ids = inputs.input_ids.to(self.device)
        self.inputs = inputs
        return

    def generate(self) -> str:
        prompt_len = self.inputs.input_ids.size(1)
        ablate_positions = []
        if self.ablate_span:
            turns = self.get_turn_segments(self.inputs.input_ids[0])
            ablate_positions = span_positions_for_group(
                turns, prompt_len, self.ablate_span
            )
            if not ablate_positions:
                warnings.warn(
                    f"--ablate_span '{self.ablate_span}' matched no tokens in this "
                    "prompt (e.g. no demos for a demo_* span); the response will be "
                    "identical to the baseline.",
                    stacklevel=2,
                )
        with ablate_attention(self.get_decoder_attention_modules(), ablate_positions):
            generate_ids = self.model.generate(
                **self.inputs, do_sample=False, max_new_tokens=4096
            )
        generated_ids = generate_ids[:, prompt_len:]

        response = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        return response


conversation = [
    {
        "role": "user",
        "content": [
            {
                "type": "audio",
                "audio_url": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2-Audio/audio/guess_age_gender.wav",
            },
        ],
    },
    {"role": "assistant", "content": "Yes, the speaker is female and in her twenties."},
    {
        "role": "user",
        "content": [
            {
                "type": "audio",
                "audio_url": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2-Audio/audio/translate_to_chinese.wav",
            },
        ],
    },
]

_AUDIO_DIR = "./in-context-examples/audios/general"

_DEMO_CONVERSATION = [
    {
        "instruction": "Describe the content of the audio.",
        "audio_path": f"{_AUDIO_DIR}/0.wav",
        "answer": "The audio describes a scene.",
    },
    {
        "instruction": "What is the speaker talking about? How about the previous audio?",
        "audio_path": f"{_AUDIO_DIR}/4.wav",
    },
]


def _demo_turns():
    """Show how ``get_turn_segments`` recovers chat turns from a REAL prompt.

    Turns are *not* hand-annotated. A real audio clip is loaded and run through
    the processor, which expands each audio into many audio tokens. ChatML turns
    start at ``<|im_start|>`` followed by a role token, so ``get_turn_segments``
    scans ``input_ids`` for ``<|im_start|>`` and reads the role from the next
    token to recover ``(role, start, end)``. Those turns are what
    ``utils.attention_ablation`` later names ``demo{i}_audio`` / ``demo{i}_label`` /
    ``query_audio`` / ``query_text``.

    Only the processor is loaded here (no model weights / no GPU), so notice how
    the user (audio) turns span many more tokens than the assistant (label) turns.
    """
    proc = AutoProcessor.from_pretrained(
        "Qwen/Qwen2-Audio-7B-Instruct", trust_remote_code=True
    )

    # Build the model object without running __init__ (no model download).
    # process_input + get_turn_segments only need the processor, device and marker.
    self = Qwen2_Audio_Chat.__new__(Qwen2_Audio_Chat)
    self.processor = proc
    self.device = "cpu"
    self._im_start_id = proc.tokenizer.convert_tokens_to_ids("<|im_start|>")

    # The exact same path generate() takes: process_input loads the audios and
    # lets the processor expand them into tokens, storing self.inputs.
    self.process_input(_DEMO_CONVERSATION)
    input_ids = self.inputs.input_ids[0]
    turns = self.get_turn_segments(input_ids)

    print(f"prompt token count: {len(input_ids)}")
    print(f"{'role':10s} {'start':>5s} {'end':>5s} {'ntok':>6s}  text")
    for role, start, end in turns:
        text = proc.tokenizer.decode(input_ids[start:end])
        preview = text if len(text) <= 70 else text[:67] + "..."
        print(f"{role:10s} {start:5d} {end:5d} {end - start:6d}  {preview!r}")
    # The last user turn becomes query_audio and the trailing assistant turn
    # becomes query_text once handed to build_span_labels_from_turns.


def _demo_generate():
    """Heavy demo: load the full model and run a real generation."""
    model = Qwen2_Audio_Chat(device="cuda" if torch.cuda.is_available() else "cpu")
    print("Qwen2 Audio Chat model initialized.")
    model.process_input(_DEMO_CONVERSATION)
    response = model.generate()
    print("Model response : ", response)


if __name__ == "__main__":
    import sys

    # Default: the light turns demo. Pass "generate" to run the full model.
    if len(sys.argv) > 1 and sys.argv[1] == "generate":
        _demo_generate()
    else:
        _demo_turns()
