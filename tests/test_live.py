"""Tests against real Docker containers, and the real GPU.

Left out by default. Run them with:
    pytest -m "docker and not gpu"
    pytest -m gpu
"""

import dataclasses
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fakes import PASS

from makoto import doctor, sandbox
from makoto.runner import DockerRunner, Job
from makoto.sandbox import run_sandbox
from makoto.schemas import ExperimentCode, MetricUnit, RunMode, RunStatus
from makoto.verdict import Verdict

pytestmark = pytest.mark.docker
gpu = pytest.mark.gpu

SCRIPTS = Path(__file__).with_name("live_scripts")
SLEEP = "import time; print('started', flush=True); time.sleep(300)"


def containers(run_id):
    command = ["docker", "ps", "-aq", "--filter", f"label=makoto.run={run_id}"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.split()


@pytest.fixture
def run_id(tmp_path):
    name = f"test-{os.getpid()}-{time.time_ns() % 10**9}"
    yield name
    sandbox.remove_containers(f"run={name}")


@pytest.fixture
def make_job(tmp_path):
    def make(code, timeout=60, budget=3.0, mode="full"):
        for name in ("work", "data", "out"):
            (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / "work/experiment.py").write_text(code)
        return Job(
            attempt=1,
            seed=0,
            mode=RunMode(mode),
            work=tmp_path / "work",
            data=tmp_path / "data",
            out=tmp_path / "out",
            timeout_seconds=timeout,
            vram_budget_gb=budget,
            metric_name="test_accuracy",
            metric_unit=MetricUnit.PERCENT,
        )

    return make


@pytest.fixture
def make_box(make_job, run_id):
    """An experiment's container, but without the GPU."""

    def make(code, timeout=60, memory_mb=2048):
        box = DockerRunner(run_id)._experiment(make_job(code, timeout), memory_mb)
        return dataclasses.replace(box, gpu=False)

    return make


def test_experiment_cannot_get_out(make_box, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-key")
    (tmp_path / "spec.hidden.json").write_text("98.4")
    result = run_sandbox(make_box((SCRIPTS / "escape.py").read_text()))
    assert result.exit_code == 0, result.log
    found = json.loads(result.log.splitlines()[-1])
    assert not found["internet"] and not found["host"]
    assert found["writable"] == ["/out", "/tmp"]
    assert found["user"] == os.getuid() != 0
    assert found["capabilities"].split()[1] == "0" * 16
    assert not found["docker_socket"]
    assert found["mounted"] == ["experiment.py"]
    assert "secret-key" not in result.log
    allowed = {"HOME", "HOSTNAME", "LANG", "PATH", "GPG_KEY"}
    assert all(name in allowed or name.startswith("PYTHON") for name in found["environment"])


def test_prepare_has_internet_and_can_only_write_data(tmp_path, run_id):
    work, data = tmp_path / "work", tmp_path / "data"
    work.mkdir()
    data.mkdir()
    code = (SCRIPTS / "escape.py").read_text() + "\nopen('/data/result', 'w').write('x')\n"
    (work / "prepare.py").write_text(code)
    result = DockerRunner(run_id).prepare(work, data, 60)
    assert result.status is RunStatus.OK, result.log
    found = json.loads(result.log.splitlines()[-1])
    assert found["internet"]
    assert found["writable"] == ["/data", "/tmp"]
    assert (data / "result").stat().st_uid == os.getuid()
    assert containers(run_id) == []


def test_every_package_can_be_imported(make_box):
    code = "import datasets, numpy, pandas, sklearn, torch, torchvision, transformers; print('ok')"
    result = run_sandbox(make_box(code, timeout=120))
    assert result.exit_code == 0, result.log
    assert result.log.splitlines()[-1] == "ok"


def test_timeout(make_box, run_id):
    result = run_sandbox(make_box(SLEEP, timeout=3))
    assert result.stopped.status is RunStatus.TIMEOUT
    assert result.seconds >= 3 and "started" in result.log
    assert containers(run_id) == []


def test_system_memory_limit(make_box):
    result = run_sandbox(make_box("x = b'1' * 10**10", memory_mb=256))
    assert result.out_of_system_memory and result.exit_code != 0


def test_too_much_output_on_disk(make_box, monkeypatch, run_id):
    monkeypatch.setattr(sandbox, "MAX_FOLDER_GB", 0.02)
    code = (
        "import time\n"
        "for i in range(10): open(f'/out/{i}', 'wb').write(b'1' * 5_000_000)\n"
        "time.sleep(60)\n"
    )
    result = run_sandbox(make_box(code))
    assert "writing more than" in result.stopped.message
    assert containers(run_id) == []


def test_endless_logging_is_cut(make_box):
    code = "for i in range(400_000): print('spam' * 10)\nprint('the end')"
    result = run_sandbox(make_box(code))
    assert result.exit_code == 0
    assert len(result.log) < 5_000_000 and result.log.rstrip().endswith("the end")


def start_elsewhere(box):
    """Run a container from another process, and wait until its script has started."""
    code = (
        f"import sys; from pathlib import Path\nfrom makoto.sandbox import *\nrun_sandbox({box!r})"
    ).replace("PosixPath", "Path")
    process = subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.DEVNULL)
    for _ in range(100):
        logs = subprocess.run(["docker", "logs", box.name], capture_output=True, text=True)
        if "started" in logs.stdout:
            return process
        time.sleep(0.2)
    raise AssertionError("the container did not start")


def test_ctrl_c_leaves_nothing_running(make_box, run_id):
    process = start_elsewhere(make_box(SLEEP))
    process.send_signal(signal.SIGINT)
    process.wait(timeout=30)
    assert containers(run_id) == []


def test_a_hard_kill_is_cleaned_up_later(make_box, run_id):
    process = start_elsewhere(make_box(SLEEP))
    process.kill()
    process.wait()
    assert len(containers(run_id)) == 1
    sandbox.remove_containers(f"run={run_id}")
    assert containers(run_id) == []


def test_an_abandoned_container_stops_itself(make_box, monkeypatch):
    monkeypatch.setattr(sandbox, "SELF_STOP_GRACE_SECONDS", 1)
    box = make_box(SLEEP, timeout=1)
    subprocess.run(sandbox.docker_command(box), check=True, capture_output=True)
    waited = subprocess.run(
        ["docker", "wait", box.name], capture_output=True, text=True, timeout=30
    )
    assert waited.stdout.strip() == "124"


@gpu
def test_doctor_is_satisfied():
    # The project folder, because /tmp is often a small disk held in memory.
    failed = [check for check in doctor.run_checks(Path(__file__).parent) if not check.passed]
    assert failed == []


@gpu
def test_running_out_of_gpu_memory(make_job, run_id):
    code = "import torch\nx = [torch.ones(2**28, device='cuda') for _ in range(16)]"
    result = DockerRunner(run_id).run(make_job(code))
    assert result.status is RunStatus.OUT_OF_MEMORY
    assert "Peak:" in result.log_tail and "Limit: 3.00 GB" in result.log_tail


@gpu
def test_going_over_the_budget_is_stopped(make_job, run_id):
    code = (
        "import time, torch\n"
        "x = torch.ones(2**28, device='cuda')\n"  # 1 GB, which fits on the GPU
        "print('allocated', flush=True); time.sleep(60)"
    )
    result = DockerRunner(run_id).run(make_job(code, budget=0.5))
    assert result.status is RunStatus.OUT_OF_MEMORY
    assert result.peak_vram_gb > 1 and "Limit: 0.50 GB" in result.log_tail
    assert result.duration_seconds < 40
    assert containers(run_id) == []


@gpu
def test_mnist_from_start_to_report(make_lab, make_spec):
    lab = make_lab(spec=make_spec(target=98.0, tolerance=1.0), audits=[PASS])
    lab.runner = DockerRunner(lab.store.run_id)
    code = ExperimentCode(
        prepare_script=(SCRIPTS / "mnist_prepare.py").read_text(),
        experiment_script=(SCRIPTS / "mnist_experiment.py").read_text(),
        notes="written by hand",
    )
    lab._engineer = lambda briefing: code
    lab.run()
    results = lab.report.record.attempts[0].results
    assert [result.status for result in results] == [RunStatus.OK] * 4, results[-1].log_tail
    assert all(0 < result.peak_vram_gb < 3.5 for result in results)
    assert lab.report.outcome.verdict is Verdict.REPRODUCED
    assert containers(lab.store.run_id) == []

    # The command in the report works as printed.
    (again,) = [line for line in lab.report.record.rerun_commands if line.startswith("docker")]
    (lab.store.path / "rerun").mkdir()
    subprocess.run(again, shell=True, check=True, cwd=lab.store.path, timeout=120)
    assert (lab.store.path / "rerun/metrics.json").exists()
