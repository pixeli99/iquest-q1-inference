"""Finite-state constrained decoding of a boxed integer.

Each step takes the model's logits for the original prompt and its sampled
continuation. The decoder only masks tokens. It does not edit text or fill
a missing bracket at the generation limit.
"""
import re
import torch


class IntegerFormat:
    def __init__(self, tokenizer, device):
        self.tokenizer = tokenizer
        def enc(s):
            return tokenizer.encode(s, add_special_tokens=False).ids

        def one(s):
            ids = enc(s)
            assert len(ids) == 1 and tokenizer.decode(ids) == s, s
            return ids[0]

        # Canonical BPE spellings for starts with and without TeX math mode.
        stems = [enc(s) for s in (r"\boxed{", r"$\boxed{", r" \boxed{")]
        assert all(len(s)==3 and s[1:]==stems[0][1:] for s in stems)
        nums = sorted(i for s,i in tokenizer.get_vocab().items() if re.fullmatch(r'[0-9]+',s))
        assert len(nums)==1110
        self.signed_open = one('{-')
        signs = [one('-'), one('+')]
        closing = [one(s) for s in ('}', '}.', '}$', '}\n', '}\n\n', '}$.')]
        self.close = set(closing)
        self.signs = set(signs)
        self.digit_width = {i:len(tokenizer.id_to_token(i)) for i in nums}
        self.groups = [
            [s[0] for s in stems],
            [stems[0][1]],
            [stems[0][2], self.signed_open],
            nums + signs,
            nums,
            nums + closing,
            closing,
        ]
        self.masks = [torch.tensor(v,device=device) for v in self.groups]

    def sample(self, logits, states):
        # One device-to-host transfer per step, including mixed states.
        picks = []
        for row, state in zip(logits,states):
            valid = self.masks[state]
            picks.append(valid[row.index_select(0,valid).argmax().view(1)])
        return torch.cat(picks).tolist()

    @staticmethod
    def within_budget(state, remaining):
        # In group 5 a complete three-digit token permits either another
        # group or a closing token. With only one prediction left, another
        # group cannot end the expression within the generation budget.
        if state == 5 and remaining == 1:
            return 6
        return state

    def advance(self, state, token):
        if state < 2:
            return state+1
        if state == 2:
            return 4 if token == self.signed_open else 3
        if token in self.close:
            return -1
        if token in self.signs:
            return 4
        return 5 if self.digit_width[token] == 3 else 6
