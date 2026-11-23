"""Utilities to split the in-context (ICL) prompt into chat-turn spans and to
causally ablate (knock out) attention to a chosen span during decoding.

This is meant for the **audio_only** ICL config, where every user turn carries a
single audio clip (no text instruction) and every assistant turn carries that
demo's label. So we can split the prompt cleanly by chat turns:

    [system turn] [user turn = demo0 audio] [assistant turn = demo0 label]
                  [user turn = demo1 audio] [assistant turn = demo1 label] ...
                  [user turn = query audio] [assistant generation prompt]

Each model reports its turn segmentation via ``get_turn_segments`` (it knows its
own chat template / role-marker tokens); this module turns those segments into
named spans, maps a span group to its key positions, and blocks attention to
those positions via ``ablate_attention``.

Spans:
    system_prefix : the system turn (+ any leading BOS tokens)
    demo{i}_audio : the i-th demonstration's user turn (its audio + role markers)
    demo{i}_label : the i-th demonstration's assistant turn (its label + role markers)
    query_audio   : the last user turn (the query audio + role markers)
    query_text    : the trailing assistant generation prompt (after the query audio)
"""

import contextlib
from typing import Dict, List, Sequence, Tuple

import torch

# A turn is (role, start, end) with end exclusive; role in {"system","user","assistant"}.
Turn = Tuple[str, int, int]


def group_of(span_name: str) -> str:
    """Map a per-demo span name to its coarse group (the --ablate_span choices)."""
    if span_name.startswith("demo") and span_name.endswith("_audio"):
        return "demo_audio"
    if span_name.startswith("demo") and span_name.endswith("_label"):
        return "demo_label"
    return span_name  # system_prefix, query_audio, query_text


def build_span_labels_from_turns(
    turns: Sequence[Turn], prompt_len: int
) -> Tuple[List[int], List[str], Dict]:
    """Assign every prompt position to a per-turn span.

    ``turns`` must cover ``[0, prompt_len)`` in order. User turns become
    ``demo{i}_audio`` (the last one becomes ``query_audio``); assistant turns become
    ``demo{i}_label`` (the one after the query audio becomes ``query_text``).

    Returns ``(labels, span_names, meta)`` where ``labels[p]`` indexes ``span_names``.
    """
    span_names: List[str] = ["system_prefix"]
    name_index: Dict[str, int] = {"system_prefix": 0}

    def _span(name: str) -> int:
        if name not in name_index:
            name_index[name] = len(span_names)
            span_names.append(name)
        return name_index[name]

    user_turn_positions = [k for k, (r, _, _) in enumerate(turns) if r == "user"]
    last_user_pos = user_turn_positions[-1] if user_turn_positions else -1

    labels = [0] * prompt_len  # default: system_prefix
    demo_audio_i = 0
    demo_label_i = 0
    for k, (role, start, end) in enumerate(turns):
        if role == "user":
            name = "query_audio" if k == last_user_pos else f"demo{demo_audio_i}_audio"
            if k != last_user_pos:
                demo_audio_i += 1
        elif role == "assistant":
            if k > last_user_pos:
                name = "query_text"  # trailing generation prompt
            else:
                name = f"demo{demo_label_i}_label"
                demo_label_i += 1
        else:  # system (or anything else) -> system_prefix
            name = "system_prefix"
        idx = _span(name)
        for p in range(start, min(end, prompt_len)):
            labels[p] = idx

    counts = {name: 0 for name in span_names}
    for lab in labels:
        counts[span_names[lab]] += 1
    meta = {
        "num_demos": max(len(user_turn_positions) - 1, 0),
        "turns": [[r, s, e] for (r, s, e) in turns],
        "span_token_counts": counts,
    }
    return labels, span_names, meta


def span_positions_for_group(
    turns: Sequence[Turn], prompt_len: int, group: str
) -> List[int]:
    """Return the prompt key positions whose span belongs to ``group``.

    ``group`` is one of: demo_audio, demo_label, query_audio, query_text, system_prefix.
    Reuses :func:`build_span_labels_from_turns`.
    """
    labels, span_names, _ = build_span_labels_from_turns(turns, prompt_len)
    target = {i for i, n in enumerate(span_names) if group_of(n) == group}
    return [p for p in range(prompt_len) if labels[p] in target]


@contextlib.contextmanager
def ablate_attention(attn_modules: Sequence, key_positions: Sequence[int]):
    """Causal attention knockout: block all queries from attending to ``key_positions``.

    Registers a ``forward_pre_hook`` (with kwargs) on each attention module in
    ``attn_modules`` that sets the additive ``attention_mask`` to dtype-min at the given
    key columns, so those keys are masked out of every query's softmax at every layer
    and decode step. The ``position_ids`` are untouched (we only edit the additive bias),
    so RoPE positions stay correct. No-op if ``key_positions`` is empty.
    """
    if not key_positions:
        yield
        return

    pos = torch.tensor(sorted(set(key_positions)), dtype=torch.long)

    def hook(module, args, kwargs):
        am = kwargs.get("attention_mask", None)
        if am is None or not torch.is_floating_point(am):
            return None  # nothing to edit (e.g. boolean/None mask)
        kv = am.shape[-1]
        p = pos[pos < kv].to(am.device)
        if p.numel() == 0:
            return None
        am = am.clone()
        am[..., p] = torch.finfo(am.dtype).min
        new_kwargs = dict(kwargs)
        new_kwargs["attention_mask"] = am
        return args, new_kwargs

    handles = [
        m.register_forward_pre_hook(hook, with_kwargs=True) for m in attn_modules
    ]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------------------
# Self-contained demo / smoke test.
#
# Run with:  python -m utils.attention_ablation   (or  python utils/attention_ablation.py)
#
# It does NOT load any model. It builds a tiny fake prompt with 2 demos + a query,
# then shows (1) how chat turns are split into spans, (2) which key positions a
# given group covers, and (3) how ablate_attention edits the additive attention
# mask at those positions. This is the quickest way to understand the data flow:
#
#   turns (role, start, end)  --build_span_labels_from_turns-->  per-position spans
#   span group  --span_positions_for_group-->  key positions  --ablate_attention-->  mask=-inf
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # A toy prompt laid out as chat turns. Token indices are made up; the point
    # is only the (role, start, end) structure, end-exclusive, covering [0, prompt_len).
    #   system_prefix : [0, 2)
    #   demo0_audio   : [2, 6)    demo0_label : [6, 8)
    #   demo1_audio   : [8, 12)   demo1_label : [12, 14)
    #   query_audio   : [14, 18)  query_text  : [18, 20)  (trailing gen prompt)
    turns: List[Turn] = [
        ("system", 0, 2),
        ("user", 2, 6),
        ("assistant", 6, 8),
        ("user", 8, 12),
        ("assistant", 12, 14),
        ("user", 14, 18),     # query audio (last user turn)
        ("assistant", 18, 20),  # query text / generation prompt
    ]
    prompt_len = 20

    # 1) Split the prompt into per-turn spans.
    labels, span_names, meta = build_span_labels_from_turns(turns, prompt_len)
    print("== span names (in order) ==")
    for i, name in enumerate(span_names):
        print(f"  [{i}] {name:13s} group={group_of(name)}")
    print("\n== per-position span label ==")
    print(" pos: " + " ".join(f"{p:2d}" for p in range(prompt_len)))
    print(" lab: " + " ".join(f"{lab:2d}" for lab in labels))
    print("\n== meta ==")
    print(f"  num_demos = {meta['num_demos']}")
    print(f"  span_token_counts = {meta['span_token_counts']}")

    # 2) Which key positions does a coarse group cover?
    for group in ("demo_audio", "demo_label", "query_audio", "query_text"):
        positions = span_positions_for_group(turns, prompt_len, group)
        print(f"\n  group {group:11s} -> key positions {positions}")

    # 3) ablate_attention blocks attention to those positions. Drive the real
    #    forward_pre_hook with a fake attention module + a zero additive mask and
    #    show the query_audio columns get set to the dtype minimum (≈ -inf).
    query_audio_pos = span_positions_for_group(turns, prompt_len, "query_audio")

    class _FakeAttn(torch.nn.Module):
        def forward(self, attention_mask=None):
            self.seen = attention_mask
            return None

    attn = _FakeAttn()
    with ablate_attention([attn], query_audio_pos):
        am = torch.zeros(1, 1, prompt_len, prompt_len)  # additive float mask
        attn(attention_mask=am)
    MIN = torch.finfo(attn.seen.dtype).min
    blocked = (attn.seen[0, 0, -1] == MIN).nonzero().flatten().tolist()
    print("\n== ablate_attention(query_audio) ==")
    print(f"  requested key positions : {query_audio_pos}")
    print(f"  columns set to -inf     : {blocked}")
    assert blocked == query_audio_pos, "ablated columns must match the requested span"
    print("  OK: exactly the query_audio columns were knocked out.")
