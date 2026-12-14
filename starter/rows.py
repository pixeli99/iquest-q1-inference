"""Individually finish and refill the two live KV rows."""
from copy import copy
from dataclasses import dataclass

import torch

from starter.fast import Graph
from starter.specgraph import Speculator
from starter.prefix import FinalPrefix


@dataclass
class Row:
    length: int
    limit: int
    tokens: list
    prior: torch.Tensor
    blocks: int = 0
    terminal: bool = False
    proposal: list | None = None

    @property
    def pos(self):
        return self.length + len(self.tokens) - 1


class CacheRows:
    def __init__(self, decoder, max_prompt=2048):
        self.dec=decoder
        self.fmt=decoder.format
        self.dev=decoder.device
        self.spec=decoder.spec.spec
        self.k=decoder.spec.k
        self.max_blocks=decoder.spec.max_blocks
        self.max_prompt=max_prompt
        self.rows=[None,None]
        self.right_pre={}
        self.right_step={}

    def capture_right(self):
        # Slot zero already has all single-request graphs. Reuse exactly
        # the second request's contiguous region for single-row operations.
        target=copy(self.spec.target)
        draft=copy(self.spec.draft)
        target.kv=target.kv[:,:,1:2]
        draft.kv=draft.kv[:,:,1:2]
        other=Speculator(target,draft)
        for b,s in self.spec.prefills:
            if b==1 and s<=self.max_prompt:
                other.capture_prefill(b,s)
        self.right_pre=other.prefills
        self.left_end=FinalPrefix(self.spec.target,self.fmt)
        self.right_end=copy(self.left_end)
        self.right_end.target=target
        self.right_end.ops={}
        for b,cap in self.dec.step:
            self.left_end.capture(b,cap)
            if b==1:
                self.right_end.capture(1,cap)
        for b,capacity in self.dec.step:
            if b==1:
                self.right_step[b,capacity]=Graph(target,b,1,capacity)

    def live(self):
        return [i for i,row in enumerate(self.rows) if row is not None]

    def start(self, jobs):
        if not jobs:
            return
        slots=sorted(jobs)
        b=len(slots)
        table=self.right_pre if slots==[1] else self.spec.prefills
        seqs=[jobs[i][0] for i in slots]
        lengths=list(map(len,seqs))
        prepare,size=self.dec.pick(table,b,max(lengths))
        inputs=torch.tensor([s+[0]*(size-l) for s,l in zip(seqs,lengths)],device=self.dev)
        positions=torch.tensor(lengths,device=self.dev)-1
        logits,h=prepare(inputs,positions)
        initial=self.fmt.sample(logits,[self.fmt.OPEN]*b)
        for j,i in enumerate(slots):
            assert self.rows[i] is None
            self.rows[i]=Row(lengths[j],jobs[i][1],[initial[j]],h[j])

    def pending(self, slots):
        rows=[self.rows[i] for i in slots]
        return torch.tensor([[r.tokens[-1] for r in rows],
                             [r.pos for r in rows]],device=self.dev).unbind()

    def bucket(self, slots):
        # There is room for the final grammar and all verification positions.
        length=max(self.rows[i].length+self.rows[i].limit+self.k for i in slots)
        return self.dec.pick(self.dec.step,len(slots),length)[1]
