"""Vocabulary-only preference for concise mathematical reasoning."""
import torch


NARRATION = frozenset((
    "we our i need needs problem question answer think thinking "
    "should must want asked asking first now solve step approach"
).split())


def prefer_equations(head, tokenizer, amount=-4.0):
    # No input tokens participate in this rule. Both projections decode
    # the same spelling with and without BPE word-boundary markers.
    out = torch.zeros(len(head.head), device=head.head.device, dtype=torch.float32)
    selected = [
        token - head.start
        for name, token in tokenizer.get_vocab().items()
        if head.start <= token < head.start + len(out)
        and name.strip("Ġ▁ ").lower() in NARRATION
    ]
    if selected:
        out[selected] = amount
    head.bias = out
