"""Distributed greedy vocabulary readout. Only the local winners are exchanged."""
import torch
import torch.distributed as dist
import torch.nn.functional as F


def local_winner(logits, start):
    value, idx = logits.max(dim=-1)
    # Every vocabulary index is representable exactly in float32.
    return torch.stack((value, (idx + start).float()), dim=-1)


def choose(winners):
    # [rank, token, (score, index)], tie-break by global vocabulary order.
    rank = winners[:, :, 0].argmax(0, keepdim=True)
    return winners[:, :, 1].gather(0, rank).flatten().long()


class GreedyHead:
    def __init__(self, m, bf16=False):
        self.bf16 = bf16
        self.head = m.head.bfloat16() if bf16 else m.head
        self.scale = m.config.get("logit_scale", 1.)
        self.world = m.world
        self.start = m.rank * len(self.head)
        self.bias = None

    def __call__(self, h):
        if self.bf16:
            z = torch.mm(h, self.head.t(), out_dtype=torch.float32)
        else:
            z = F.linear(h.float(), self.head)
        if self.scale != 1.:
            z = z * self.scale
        if self.bias is not None:
            z = z + self.bias
        local = local_winner(z, self.start)
        if self.world == 1:
            return local[:, 1].long()
        gathered = local.new_empty((self.world * h.shape[0], 2))
        dist.all_gather_into_tensor(gathered, local)
        return choose(gathered.view(self.world, h.shape[0], 2))
