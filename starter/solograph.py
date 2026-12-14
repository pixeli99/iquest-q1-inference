"""Switch to one-row verification as soon as a row completes."""
from copy import copy
from starter.specgraph import Speculator


def capture_solo(spec,cap,k):
    if not hasattr(spec,"single"):
        spec.single={}
    for i in range(2):
        if i==0 and (1,cap,k) in spec.blocks:
            spec.single[i,cap,k]=spec.blocks[1,cap,k]
            continue
        target=copy(spec.target)
        draft=copy(spec.draft)
        # The KV row is a view. The same prefill and committed tokens remain
        # visible after the graph switch, and the other row stays untouched.
        target.kv=target.kv[:,:,i:i+1]
        draft.kv=draft.kv[:,:,i:i+1]
        solo=Speculator(target,draft)
        solo.capture_block(1,cap,k)
        spec.single[i,cap,k]=solo.blocks[1,cap,k]
