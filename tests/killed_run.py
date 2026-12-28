"""Run by test_graph.py in its own process: a run that is killed when seed 1 starts."""

import os
import signal
import sys
from pathlib import Path

from fakes import FakeRunner, Lab

from makoto.schemas import PaperSpec
from makoto.store import RunStore


def die_on_seed_1(job):
    if job.mode == "full" and job.seed == 1:
        (job.out / "metrics.json").write_text("half a fi")
        os.kill(os.getpid(), signal.SIGKILL)


root, run_id, spec = sys.argv[1:]
store = RunStore.open(Path(root), run_id)
Lab(store, PaperSpec.model_validate_json(spec), runner=FakeRunner(before_run=die_on_seed_1)).run()
