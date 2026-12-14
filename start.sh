#!/usr/bin/env bash
# Modified from the IQuest challenge launcher to use the preinstalled runtime and eight ranks.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false TRITON_DEFAULT_FP_FUSION=1
export OMP_NUM_THREADS=3
# From the official starter. Honor nohup when torchrun installs signal handlers.
exec python3 -B -c '
import signal, sys
from torch.distributed.run import main
if signal.getsignal(signal.SIGHUP) == signal.SIG_IGN:
    _sig = signal.signal
    signal.signal = lambda s, h: signal.SIG_IGN if s == signal.SIGHUP else _sig(s, h)
sys.exit(main())
' --standalone --nproc_per_node=8 -m starter.server "$@"
