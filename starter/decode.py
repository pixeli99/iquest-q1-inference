# Replaces the official starter engine with captured graphs and independent KV slots.
"""Batch up to two intact prompts. Use fresh, disjoint KV rows for every batch."""
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from starter.fast import Graph
from starter.specmodel import Recursive
from starter.quantized import ByteTarget
from starter.specgraph import Speculator
from starter.specdecode import SpecDecode
from starter.solograph import capture_solo
from starter.mtp import DraftModel
from starter.link import SmallReduce
from starter.multicast import AlternatingReduce
from starter.readout import GreedyHead
from starter.policy import MathOutput, RELATIONS
from starter.model import Model


class Decoder:
    def __init__(self, fast, tokenizer):
        self.fast = fast
        self.tok = tokenizer
        self.device = fast.device
        self.format = MathOutput(tokenizer,self.device,steps=481,math=RELATIONS)
        self.pre = {}
        self.step = {}
        self.max_steps = self.format.steps+20
        self.spec = None

    def capture(self, b, prefill, decode):
        for n in decode:
            self.step[b,n] = Graph(self.fast,b,1,n)
        for n in prefill:
            self.pre[b,n] = Graph(self.fast,b,n)

    def pick(self, table, b, minimum):
        cap = min((n for bs,n in table if b == bs and n>=minimum),default=None)
        if cap is None:
            return None, minimum
        return table[b,cap], cap

    def batch(self, prompts, limits):
        inputs = [self.tok.encode(p,add_special_tokens=False).ids for p in prompts]
        lengths = [len(x) for x in inputs]
        caps = [min(n,self.max_steps,65536-l) for n,l in zip(limits,lengths)]
        if min(lengths)<1 or min(caps)<1:
            raise ValueError("Prompt size out of range")
        b = len(inputs)
        longest = max(lengths)
        # A full block must fit the static verification bucket. Short output
        # budgets and unusually long inputs retain the ordinary decode path.
        if self.spec and longest <= 2048 and min(caps)>=32:
            return self.spec.batch(inputs,caps,self.format)
        need = longest + max(caps)
        if need > self.fast.limit:
            return [self.long_one(ids,n) if len(ids)+n>self.fast.limit
                    else self.batch([p],[n])[0] for p,ids,n in zip(prompts,inputs,caps)]
        pre, size = self.pick(self.pre,b,longest)
        step, cap = self.pick(self.step,b,need)
        x = torch.tensor([ids+[0]*(size-l) for ids,l in zip(inputs,lengths)],device=self.device)
        pos = torch.tensor(lengths,device=self.device)-1
        logits = pre(x,pos) if pre else self.fast.forward(x,pos)
        def advance(tokens):
            pos.add_(1)
            next_x = torch.tensor(tokens,device=self.device).view(b,1)
            return step(next_x,pos) if step else self.fast.forward(next_x,pos,cap)
        return self.format.generate(logits,advance,caps)

    def long_one(self, ids, budget):
        # Bounded-memory path for prompts beyond the fast SWA bucket.
        m = self.fast.m
        m.mlp = self.fast.moe
        m.reset()
        try:
            for i in range(0,len(ids),512):
                z = m.forward_hidden(ids[i:i+512])
            logits = m.project(z[-1:])
            def advance(tokens):
                return m.forward(tokens)[None]
            return self.format.generate(logits,advance,[budget])[0]
        finally:
            m.reset()


class Engine:
    def __init__(self,model_path,rank,world_size,device,max_context):
        start = time.monotonic()
        self.stream = torch.cuda.Stream(device=device)
        self.tokenizer = Tokenizer.from_file(str(Path(model_path)/"tokenizer.json"))
        def note(name):
            if rank==0:
                print(f"{name} after {time.monotonic()-start:.1f}s",flush=True)
        with torch.inference_mode(),torch.cuda.stream(self.stream):
            m = Model(model_path,rank,world_size,device,max_context)
            note("Checkpoint loaded")
            reduce = None
            if hasattr(torch.ops.symm_mem,"one_shot_all_reduce_copy"):
                reduce = SmallReduce(device,batches=(1,2,3,4,5,6,8,10))
            target=ByteTarget(m,reduce=reduce)
            target.quantize()
            if getattr(reduce,"multicast",False):
                slots=AlternatingReduce(device)
                if slots.supported:
                    target.alternating=slots
            self.decoder=Decoder(target,self.tokenizer)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            draft_model=DraftModel(Path(model_path)/"mtp",m.config,rank,
                                   world_size,device,max_context)
            draft=Recursive(draft_model,reduce=reduce)
            target.greedy=GreedyHead(m,bf16=True)
            draft.greedy=GreedyHead(draft_model,bf16=True)
            from starter.narration import prefer_equations
            for head in (target.greedy, draft.greedy):
                prefer_equations(head, self.tokenizer, -4.00)
            spec=Speculator(target,draft)
            self.decoder.spec=SpecDecode(self.decoder,spec,k=3,blocks=120)
            torch.cuda.empty_cache()
            note("Weights packed")
            for b in (1,2):
                self.decoder.capture(b,(128,512),(512,1024,4096))
                for size in (64,128,256,512,1024,2048):
                    spec.capture_prefill(b,size)
                for cap in (512,1024,4096):
                    spec.capture_block(b,cap,3)
                    if b == 2:
                        capture_solo(spec,cap,3)
                note(f"Graphs for batch {b} ready")
            from starter.pipeline import Pipeline
            self.pipeline=Pipeline(self.decoder)
            self.pipeline.capture_right()
            note("Refill graphs ready")
        self.synchronize()

    def synchronize(self):
        self.stream.synchronize()

    def close(self):
        self.synchronize()
        self.pipeline=None
        if self.decoder is not None:
            self.decoder.spec=None
            self.decoder = None

    @torch.inference_mode()
    def advance(self, jobs):
        with torch.cuda.stream(self.stream):
            return self.pipeline.process(jobs)
