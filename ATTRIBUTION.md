# Source and modifications

This project uses the [Apache License 2.0](LICENSE). The [upstream notice](NOTICE) is reproduced in full. Original model weights, the tokenizer, and any evaluation data distributed by the organizers are outside the scope of this code release.

The starting point was the [IQuest challenge reference implementation](https://github.com/chenwenxiaolive/iquest-inference-challenge/tree/787987be5dc4574a933678248f1593da64085d33).

| Source | Distribution in this repo |
| --- | --- |
| `starter/model.py`, `starter/mtp.py`, `starter/__init__.py` | Unmodified checkpoint readers, model algebra, and package marker |
| `start.sh`, `starter/serve.py` | Modified launcher and [HTTP server](starter/server.py), with [independent refill](starter/scheduler.py) |
| `starter/engine.py`, `starter/mtp_engine.py` | Replaced by the [decoder](starter/decode.py), [batched verification](starter/specgraph.py), [recursive draft](starter/specmodel.py) and [budget handling](starter/specdecode.py). The feature/token pairing follows the reference implementation. |

The Triton kernels, scheduling logic, integer decoding policy, and synthetic benchmark are provided with this implementation. Source comments identify the adaptations to the reference code. The submit-time Python and shell behavior is preserved. Documentation, diagnostics, benchmark generators and tests are distributed separately from the runtime path.
