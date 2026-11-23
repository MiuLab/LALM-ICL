import warnings

from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info
from .basemodel import BaseModel
from utils.attention_ablation import (
    ablate_attention,
    span_positions_for_group,
)
import torch
import logging


# Suppress the warning about modified system prompt
class SystemPromptWarningFilter(logging.Filter):
    def filter(self, record):
        return (
            "System prompt modified, audio output may not work as expected"
            not in record.getMessage()
        )


logging.getLogger().addFilter(SystemPromptWarningFilter())


class Qwen25_omni(BaseModel):

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Omni-7B",
        device: str = "cuda",
        ablate_span: str = None,
    ):
        super().__init__(model_name=model_name)
        self.device = device
        self.ablate_span = ablate_span
        # eager attention is required to edit the additive mask (ablation).
        attn_impl = "eager" if ablate_span else None
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype="bfloat16",
            device_map="auto" if device == "cuda" else device,
            attn_implementation=attn_impl,
        )
        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_name)
        # ChatML turn-start marker, used to split the prompt into chat turns when
        # selecting the span to ablate.
        self._im_start_id = self.processor.tokenizer.convert_tokens_to_ids(
            "<|im_start|>"
        )

    def get_decoder_attention_modules(self) -> list:
        """Self-attention modules of the text decoder (for attention ablation).

        Text is produced by the Omni "thinker"; its decoder layers live at
        ``model.thinker.model.layers``.
        """
        return [layer.self_attn for layer in self.model.thinker.model.layers]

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

    def process_input(self, raw_conversation: list[dict]):
        num_examples = len(raw_conversation) - 1
        conversation = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": f"You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech. You will be provided with {num_examples} example pairs of questions and answers. You should follow the examples to answer the last question.",
                    }
                ],
            }
        ]

        for i, message in enumerate(raw_conversation):
            if message["audio_path"] is None:
                assert (
                    i != len(raw_conversation) - 1
                ), "The test example must contain audio input."
                conversation.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": message["instruction"]},
                        ],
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

            if i != len(raw_conversation) - 1:
                if "answer" not in message or message["answer"] is None:
                    raise ValueError("Answer is required for ICL examples.")
                conversation.append({"role": "assistant", "content": message["answer"]})

        self.messages = conversation

    def generate(self) -> str:
        conversation = self.messages

        text = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        self.messages = text

        # set use audio in video flag as in example
        USE_AUDIO_IN_VIDEO = False

        audios, images, videos = process_mm_info(
            conversation, use_audio_in_video=USE_AUDIO_IN_VIDEO
        )

        inputs = self.processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=USE_AUDIO_IN_VIDEO,
        )

        # move inputs to model device & dtype
        inputs = inputs.to(self.model.device).to(self.model.dtype)

        prompt_len = inputs["input_ids"].size(1)
        ablate_positions = []
        if self.ablate_span:
            turns = self.get_turn_segments(inputs["input_ids"][0])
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

        with torch.inference_mode(), ablate_attention(
            self.get_decoder_attention_modules(), ablate_positions
        ):
            outputs = self.model.generate(
                **inputs,
                use_audio_in_video=USE_AUDIO_IN_VIDEO,
                return_audio=False,
                max_new_tokens=4096,
                do_sample=False,
                temperature=None,
                top_p=None,
            )

        # outputs is text_ids tensor; remove prompt part then decode
        generate_ids = outputs[:, prompt_len:]
        response = self.processor.batch_decode(
            generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return response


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
    the processor, which expands each audio into many ``<|AUDIO|>`` tokens. ChatML
    turns start at ``<|im_start|>`` followed by a role token, so
    ``get_turn_segments`` scans ``input_ids`` for ``<|im_start|>`` and reads the
    role from the next token to recover ``(role, start, end)``. Those turns are what
    ``utils.attention_ablation`` later names ``demo{i}_audio`` / ``demo{i}_label`` /
    ``query_audio`` / ``query_text``.

    Only the processor is loaded here (no model weights / no GPU), so notice how
    the user (audio) turns span many more tokens than the assistant (label) turns.
    """
    proc = Qwen2_5OmniProcessor.from_pretrained("Qwen/Qwen2.5-Omni-7B")

    # Build the model object without running __init__ (no model download).
    # process_input + get_turn_segments only need the processor and the marker.
    self = Qwen25_omni.__new__(Qwen25_omni)
    self.processor = proc
    self.device = "cpu"
    self._im_start_id = proc.tokenizer.convert_tokens_to_ids("<|im_start|>")

    # The exact same path generate() takes: process_input builds the conversation,
    # then the chat template + processor expand the audios into tokens.
    self.process_input(_DEMO_CONVERSATION)
    conversation = self.messages
    text = proc.apply_chat_template(
        conversation, add_generation_prompt=True, tokenize=False
    )
    audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
    inputs = proc(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False,
    )
    input_ids = inputs["input_ids"][0]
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
    model = Qwen25_omni(device="cuda" if torch.cuda.is_available() else "cpu")
    print("Qwen2.5-Omni model initialized.")
    model.process_input(_DEMO_CONVERSATION)
    response = model.generate()
    print("Model response:", response)


if __name__ == "__main__":
    import sys

    # Default: the light turns demo. Pass "generate" to run the full model.
    if len(sys.argv) > 1 and sys.argv[1] == "generate":
        _demo_generate()
    else:
        _demo_turns()
