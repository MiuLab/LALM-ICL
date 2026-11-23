import warnings

import soundfile
import torch
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig

from .basemodel import BaseModel
from utils.attention_ablation import (
    ablate_attention,
    span_positions_for_group,
)

MODEL_ID = "microsoft/Phi-4-multimodal-instruct"


class Phi4(BaseModel):
    def __init__(
        self,
        device: str = "cuda",
        ablate_span: str = None,
    ):
        super().__init__(model_name="Phi4-multimodal-instruct")
        self.device = device
        self.ablate_span = ablate_span
        self.processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
        # flash-attention does not accept the additive mask we edit for ablation;
        # fall back to eager when ablating.
        attn_impl = "eager" if ablate_span else "flash_attention_2"
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            _attn_implementation=attn_impl,
            device_map="auto" if device == "cuda" else None,
        ).eval()
        self.generation_config = GenerationConfig.from_pretrained(
            MODEL_ID, "generation_config.json"
        )

        self.model.generation_config.cache_implementation = "static"

        # Role-marker token ids used to split the prompt into chat turns when
        # selecting the span to ablate.
        tok = self.processor.tokenizer
        self._role_marker_ids = {
            tok.convert_tokens_to_ids("<|system|>"): "system",
            tok.convert_tokens_to_ids("<|user|>"): "user",
            tok.convert_tokens_to_ids("<|assistant|>"): "assistant",
        }

        # Stored between process_input and generate
        self._prompt: str = ""
        self._audios: list = []

    def get_turn_segments(self, input_ids_1d: torch.Tensor) -> list:
        """Split a 1-D prompt into chat turns as ``(role, start, end)`` (end exclusive).

        A new turn begins at each ``<|system|>`` / ``<|user|>`` / ``<|assistant|>``
        marker and runs until the next marker. Any leading tokens (e.g. BOS) are
        folded into the first turn.
        """
        ids = input_ids_1d.tolist()
        boundaries = [ # find role markers in the prompt and use them as turn boundaries
            (i, self._role_marker_ids[t])
            for i, t in enumerate(ids)
            if t in self._role_marker_ids
        ]
        turns = []
        for k, (pos, role) in enumerate(boundaries):
            end = boundaries[k + 1][0] if k + 1 < len(boundaries) else len(ids)
            turns.append((role, pos, end))
        if turns:
            role, _, end = turns[0]
            turns[0] = (role, 0, end)  # fold leading BOS into the first turn
        return turns

    def get_decoder_attention_modules(self) -> list:
        """Self-attention modules of the text decoder (for attention ablation)."""
        return [layer.self_attn for layer in self.model.model.layers]

    def process_input(self, raw_conversation: list[dict]) -> None:
        """Build the prompt and collect audio data from raw_conversation.

        Each entry in raw_conversation is a dict with keys:
            - "instruction": str
            - "audio_path": str | None
            - "answer": str  (required for all but the last entry)
        The last entry is the test sample (no "answer" required).
        """
        num_examples = len(raw_conversation) - 1

        # Build chat list for apply_chat_template
        chat = []
        if num_examples > 0:
            chat.append(
                {
                    "role": "system",
                    "content": (
                        f"You are a helpful assistant. You will be provided with {num_examples} example pairs of questions and answers. You should follow the examples to answer the last question."
                    ),
                }
            )

        audio_idx = 1  # Phi-4 uses <|audio_1|>, <|audio_2|>, ...
        audios = []

        for message in raw_conversation[:num_examples]:
            if message["audio_path"] is not None:
                content = f"<|audio_{audio_idx}|>{message['instruction']}"
                audios.append(soundfile.read(message["audio_path"]))
                audio_idx += 1
            else:
                content = message["instruction"]

            chat.append({"role": "user", "content": content})

            if "answer" not in message or message["answer"] is None:
                raise ValueError("Answer is required for ICL examples.")
            chat.append({"role": "assistant", "content": message["answer"]})

        # Test sample (last entry)
        test = raw_conversation[-1]
        assert (
            test["audio_path"] is not None
        ), "The last message must contain 'audio_path' for the test sample."
        content = f"<|audio_{audio_idx}|>{test['instruction']}"
        audios.append(soundfile.read(test["audio_path"]))

        chat.append({"role": "user", "content": content})

        prompt = self.processor.tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )
        # Strip trailing <|endoftext|> added for training; not needed at inference
        if prompt.endswith("<|endoftext|>"):
            prompt = prompt[: -len("<|endoftext|>")]

        self._prompt = prompt
        self._audios = audios
        self.messages = self._prompt

    def generate(self) -> str:
        inputs = self.processor(
            text=self._prompt,
            audios=self._audios if self._audios else None,
            return_tensors="pt",
        ).to(self.model.device)

        prompt_len = inputs["input_ids"].shape[1]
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
        with ablate_attention(self.get_decoder_attention_modules(), ablate_positions):
            generate_ids = self.model.generate(
                **inputs,
                max_new_tokens=4096,
                do_sample=False,
                generation_config=self.generation_config,
            )
        # Strip prompt tokens
        generated_ids = generate_ids[:, prompt_len:]
        response = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        return response


_AUDIO_DIR = "./in-context-examples/audios/general"

_DEMO_CONVERSATION = [
    {
        "instruction": "Describe the content of the audio.",
        "audio_path": f"{_AUDIO_DIR}/0.wav",
        "answer": "The audio...",
    },
    {
        "instruction": "What is the speaker talking about? How about the previous audio?",
        "audio_path": f"{_AUDIO_DIR}/4.wav",
    },
]


def _demo_turns():
    """Show how ``get_turn_segments`` recovers chat turns from a REAL prompt.

    Turns are *not* hand-annotated. A real audio clip is loaded and run through
    the processor, which expands each ``<|audio_N|>`` placeholder into many audio
    tokens. ``get_turn_segments`` then scans the resulting ``input_ids`` for the
    role markers ``<|system|>`` / ``<|user|>`` / ``<|assistant|>`` (each marker
    starts a new turn that runs until the next marker) to recover ``(role, start,
    end)``. Those turns are what ``utils.attention_ablation`` later names
    ``demo{i}_audio`` / ``demo{i}_label`` / ``query_audio`` / ``query_text``.

    Only the processor is loaded here (no model weights / no GPU), so notice how
    the user (audio) turns span many more tokens than the assistant (label) turns.
    """
    proc = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    tok = proc.tokenizer

    # Build a Phi4 without running __init__ (which would download model weights).
    # process_input + get_turn_segments only need the processor and role markers.
    self = Phi4.__new__(Phi4)
    self.processor = proc
    self._role_marker_ids = {
        tok.convert_tokens_to_ids("<|system|>"): "system",
        tok.convert_tokens_to_ids("<|user|>"): "user",
        tok.convert_tokens_to_ids("<|assistant|>"): "assistant",
    }

    # The exact same path generate() takes: build the prompt + load the audios,
    # then let the processor expand the audio placeholders into real tokens.
    self.process_input(_DEMO_CONVERSATION)
    inputs = self.processor(
        text=self._prompt, audios=self._audios, return_tensors="pt"
    )
    input_ids = inputs["input_ids"][0]
    turns = self.get_turn_segments(input_ids)

    print(f"prompt token count: {len(input_ids)}  (audios loaded: {len(self._audios)})")
    print(f"{'role':10s} {'start':>5s} {'end':>5s} {'ntok':>6s}  text")
    for role, start, end in turns:
        text = tok.decode(input_ids[start:end])
        preview = text
        print(f"{role:10s} {start:5d} {end:5d} {end - start:6d}  {preview!r}")
    # The last user turn becomes query_audio and the trailing assistant turn
    # becomes query_text once handed to build_span_labels_from_turns.


def _demo_generate():
    """Heavy demo: load the full model and run a real generation."""
    model = Phi4(device="cuda" if torch.cuda.is_available() else "cpu")
    print("Phi-4 multimodal model initialized.")
    model.process_input(_DEMO_CONVERSATION)
    response = model.generate()
    print("Model response:", response)
    print("Messages used for generation:", model.messages)


if __name__ == "__main__":
    import sys

    # Default: the light turns demo. Pass "generate" to run the full model.
    if len(sys.argv) > 1 and sys.argv[1] == "generate":
        _demo_generate()
    else:
        _demo_turns()
