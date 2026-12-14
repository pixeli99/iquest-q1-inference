"""Publish each completion as soon as its KV slot becomes available."""
import queue

import torch.distributed as dist


def collect(pending, waiting, heartbeat, released):
    jobs={}
    for slot in range(2):
        if slot in waiting:
            continue
        # Give the second request one short coalescing window. If the peer
        # is absent, further single-row progress never sleeps for it.
        timeout=heartbeat if not waiting else (0.004 if released or jobs else 0)
        try:
            prompt,limit,reply=pending.get(timeout=timeout)
        except queue.Empty:
            break
        waiting[slot]=reply
        jobs[slot]=(prompt,limit)
    return jobs


def publish(waiting,done):
    for slot,text in done.items():
        future=waiting.pop(slot)
        if isinstance(text,ValueError):
            future.set_exception(text)
        else:
            future.set_result(text)


def serve_batches(rank,device,engine,server,heartbeat):
    waiting={}
    released=False
    while True:
        msg=[collect(server.pending,waiting,heartbeat,released) if rank==0 else None]
        dist.broadcast_object_list(msg,src=0,device=device)
        done=engine.advance(msg[0])
        del msg
        if rank==0:
            publish(waiting,done)
            released=bool(done)
        del done
