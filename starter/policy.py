"""Constrained autoregressive decoding with a bounded math scratch section."""
import re
import torch
from starter.format import IntegerFormat


RELATIONS = ("By", "Using", "Applying", "From", "According")


class MathOutput(IntegerFormat):
    OPEN, FREE, LINE = 7, 8, 9
    boxed = re.compile(r"\\boxed\{\s*[+-]?[0-9]+\s*\}")

    def __init__(self, tokenizer, device, steps=60, math="$", early=True):
        super().__init__(tokenizer,device)
        self.steps = steps
        self.early = early
        self.think_end = tokenizer.token_to_id("</think>")
        self.brace = {idx for s,idx in tokenizer.get_vocab().items() if "}" in s}
        opening = [math] if isinstance(math,str) else math
        for choices in (opening,None,["\n\n"]):
            if not choices:
                self.masks.append(None)
                continue
            ids = [tokenizer.encode(s,add_special_tokens=False).ids for s in choices]
            assert all(len(t)==1 for t in ids)
            assert all(tokenizer.decode(t,skip_special_tokens=False)==s
                       for s,t in zip(choices,ids))
            self.masks.append(torch.tensor(sorted({t[0] for t in ids}), device=device))

    def sample(self, logits, states):
        if all(s==self.FREE for s in states):
            return logits.argmax(-1).tolist()
        picks=[]
        for row,state in zip(logits,states):
            m=self.masks[state]
            if m is None:
                pick=row.argmax().view(1)
            else:
                pick=m[row.index_select(0,m).argmax().view(1)]
            picks.append(pick)
        return torch.cat(picks).tolist()

    def generate(self, logits, step, limits):
        b = len(limits)
        outputs = [[] for _ in range(b)]
        budget = [min(self.steps,max(0,n-10)) for n in limits]
        states = [self.OPEN if count else 0 for count in budget]
        done = [False]*b
        for _ in range(max(limits)):
            masks=[self.within_budget(st,n-len(row))
                   for st,n,row in zip(states,limits,outputs)]
            tokens = self.sample(logits,masks)
            for i,t in enumerate(tokens):
                if done[i]:
                    tokens[i]=0
                    continue
                if t==0:
                    done[i]=True
                    states[i]=0
                    continue
                row=outputs[i]
                row.append(t)
                state=states[i]
                if state in (self.OPEN,self.FREE):
                    if t in self.brace and self.boxed.search(
                            self.tokenizer.decode(row,skip_special_tokens=False)):
                        done[i]=True
                    if len(row)>=budget[i] or (self.early and t==self.think_end):
                        states[i]=self.LINE
                    else:
                        states[i]=self.FREE
                elif state==self.LINE:
                    states[i]=0
                else:
                    states[i]=self.advance(state,t)
                    if states[i]<0:
                        done[i]=True
                if len(row)==limits[i]:
                    done[i]=True
                if done[i]:
                    states[i]=0
            if all(done):
                break
            logits=step(tokens)
        return [self.tokenizer.decode(row,skip_special_tokens=False) for row in outputs]
