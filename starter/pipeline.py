"""Progress in-flight rows independently and hand completed texts to HTTP."""
import torch

from starter.rows import CacheRows
from starter.prefix import consume


class Pipeline(CacheRows):
    together=0

    # Keys count target verification blocks for this row only.
    checkpoints = {60: 960000}

    def predict_integer(self, slots):
        head = self.right_end if slots == [1] else self.left_end
        return head.choices(*self.pending(slots), self.bucket(slots))

    def attempt(self, slots):
        chosen = []
        for i, record in zip(slots, self.predict_integer(slots)):
            row = self.rows[i]
            minimum = self.checkpoints[row.blocks]
            if (record[0] == 5 and record[5] in self.fmt.digit_width
                    and record[6] >= minimum):
                row.proposal = record
                chosen.append(i)
            # A rejected check writes only at uncommitted positions.
            # The next causal target pass overwrites these, starting with
            # the last committed token. No draft features were modified.
        return chosen

    def complete_prefix(self, active):
        missing = [i for i in active if self.rows[i].proposal is None]
        if missing:
            for i, record in zip(missing, self.predict_integer(missing)):
                self.rows[i].proposal = record
        return [self.rows[i].proposal for i in active]

    def verify(self, slots):
        b=len(slots)
        cap=self.bucket(slots)
        if b==2:
            op=self.spec.blocks[2,cap,self.k]
        else:
            op=self.spec.single[slots[0],cap,self.k]
        cur,pos=self.pending(slots)
        # Materialize history before replay can overwrite the output buffer.
        prior=torch.stack([self.rows[i].prior for i in slots])
        picks,h=op(cur,pos,prior)
        policy=self.fmt
        ready=[]
        for ix,values in enumerate(picks.tolist()):
            i=slots[ix]
            row=self.rows[i]
            row.blocks+=1
            row.prior=h[ix]
            for t in values[1:1+values[0]]:
                if t==0:
                    row.terminal=True
                    break
                row.tokens.append(t)
                if t in policy.brace and policy.boxed.search(
                        policy.tokenizer.decode(row.tokens,skip_special_tokens=False)):
                    row.terminal=True
                if (row.terminal or t==policy.think_end or
                        len(row.tokens)>=min(row.limit-10,policy.steps)):
                    break
            if (row.terminal or row.tokens[-1]==policy.think_end
                or len(row.tokens)>=min(row.limit-10,policy.steps)
                or row.blocks>=self.max_blocks):
                ready.append(i)
        checking = [i for i in slots if i not in ready
                    and self.rows[i].blocks in self.checkpoints]
        if checking:
            ready.extend(self.attempt(checking))
            ready.sort()
        return ready

    def finish(self, slots):
        from starter.format import IntegerFormat
        if not slots:
            return {}
        policy=self.fmt
        active=[i for i in slots if not self.rows[i].terminal]
        if active:
            b=len(active)
            cap=self.bucket(active)
            table=self.right_step if active==[1] else self.dec.step
            step=table[b,cap]
            proposal=self.complete_prefix(active)
            rows=[self.rows[i].tokens for i in active]
            states=consume(policy,proposal,rows,[False]*b)
            done=[False]*b
            while not all(done):
                cur,pos=self.pending(active)
                logits=step(cur.view(b,1),pos)
                masks=[IntegerFormat.within_budget(st,self.rows[i].limit-len(self.rows[i].tokens))
                       for i,st in zip(active,states)]
                tokens=policy.sample(logits,masks)
                for j,t in enumerate(tokens):
                    if done[j]:
                        continue
                    r=self.rows[active[j]]
                    r.tokens.append(t)
                    st=states[j]
                    states[j]=0 if st==policy.LINE else policy.advance(st,t)
                    if states[j]<0 or len(r.tokens)>=r.limit:
                        done[j]=True
                        states[j]=0
        result={}
        for i in slots:
            result[i]=policy.tokenizer.decode(self.rows[i].tokens,skip_special_tokens=False)
            self.rows[i]=None
        return result

    def run(self, quantum=3, drain=False):
        results={}
        steps=0
        while slots:=self.live():
            ready=self.verify(slots)
            steps+=1
            if ready:
                if len(ready)==1 and len(slots)==2 and self.together:
                    j=1-ready[0]
                    if self.max_blocks-self.rows[j].blocks<=self.together:
                        while not self.verify([j]):
                            pass
                        ready=slots
                results.update(self.finish(ready))
            if not drain and (ready or (len(slots)==1 and steps>=quantum)):
                break
        return results

    def process(self, incoming):
        """Return a mapping from completed live slots to exact model text."""
        results={}
        eligible={}
        slow={}
        for slot,(prompt,n) in incoming.items():
            ids=self.dec.tok.encode(prompt,add_special_tokens=False).ids
            budget=min(n,self.dec.max_steps,65536-len(ids))
            if not ids or budget<1:
                results[slot]=ValueError("Prompt size out of range")
            elif len(ids)<=self.max_prompt and budget>=32:
                eligible[slot]=(ids,budget)
            else:
                slow[slot]=(prompt,n)
        if slow:
            # The ordinary decoder can use both rows, including the long-input
            # chunked path. Release live rows before that storage is reused.
            results.update(self.run(drain=True))
            slots=[i for i in incoming if i not in results]
            prompts=[incoming[i][0] for i in slots]
            limits=[incoming[i][1] for i in slots]
            responses=self.dec.batch(prompts,limits)
            results.update(zip(slots,responses))
            return results
        self.start(eligible)
        results.update(self.run())
        return results
