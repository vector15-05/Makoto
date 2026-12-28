"""The sandbox without Docker: what is asked of it, and how its answers are read."""

import dataclasses
import os
import shlex
from pathlib import Path

import pytest

from makoto import runner, sandbox
from makoto.gpu import GpuMemory
from makoto.runner import DockerRunner, Job, _explain, _over_budget, _write_log
from makoto.sandbox import Finished, Mount, Sandbox, SandboxError, Stop, docker_command
from makoto.schemas import MetricUnit, RunMode, RunStatus


@pytest.fixture
def job(tmp_path):
    folders = {name: tmp_path / name for name in ("work", "data", "out")}
    for folder in folders.values():
        folder.mkdir()
    return Job(
        attempt=2,
        seed=7,
        mode=RunMode.FULL,
        timeout_seconds=100,
        vram_budget_gb=3.0,
        metric_name="acc",
        metric_unit=MetricUnit.PERCENT,
        **folders,
    )


def options(command):
    """Map each option before the image name to its values."""
    found = {}
    before_image = command[2 : command.index(sandbox.image_tag())]
    for option, value in zip(before_image, [*before_image[1:], ""], strict=True):
        if option.startswith("--"):
            found.setdefault(option, []).append(value)
    return found


@pytest.fixture
def experiment(job):
    return DockerRunner("run-1")._experiment(job, 4096)


@pytest.fixture
def boxes(experiment, tmp_path):
    prepare = Sandbox(
        name="makoto-run-1-prepare",
        run_id="run-1",
        script="prepare.py",
        arguments=["--data", "/data"],
        mounts=[Mount(tmp_path / "work", "/work"), Mount(tmp_path / "data", "/data", True)],
        timeout_seconds=100,
        memory_mb=4096,
        network=sandbox.PREPARE_NETWORK,
    )
    return {"experiment": experiment, "prepare": prepare}


@pytest.mark.parametrize("phase", ["prepare", "experiment"])
def test_every_restriction_is_set(boxes, phase):
    found = options(docker_command(boxes[phase]))
    assert found["--user"] == [f"{os.getuid()}:{os.getgid()}"] and os.getuid() != 0
    assert found["--cap-drop"] == ["ALL"]
    assert found["--security-opt"] == ["no-new-privileges"]
    assert "--read-only" in found
    assert found["--tmpfs"][0].startswith("/tmp:")
    assert found["--memory"] == found["--memory-swap"] == ["4096m"]
    assert float(found["--cpus"][0]) >= 1
    assert found["--pids-limit"] == ["512"]
    assert found["--ulimit"][0].startswith("fsize=")
    assert "max-size=2m" in found["--log-opt"]
    # Nothing that would undo them, and nothing from this machine's environment.
    forbidden = {"--privileged", "--env", "-e", "--env-file", "--volume", "-v", "--cap-add"}
    assert not forbidden & set(found)
    assert "docker.sock" not in " ".join(docker_command(boxes[phase]))


def test_experiment_has_the_gpu_but_no_network(boxes, tmp_path):
    found = options(docker_command(boxes["experiment"]))
    assert found["--network"] == ["none"]
    assert found["--device"] == ["nvidia.com/gpu=0"]
    assert found["--mount"] == [
        f"type=bind,src={tmp_path}/work,dst=/work,readonly",
        f"type=bind,src={tmp_path}/data,dst=/data,readonly",
        f"type=bind,src={tmp_path}/out,dst=/out",
    ]


def test_prepare_has_the_network_but_no_gpu(boxes, tmp_path):
    found = options(docker_command(boxes["prepare"]))
    assert found["--network"] == ["makoto-prepare"]
    assert "--device" not in found
    assert found["--mount"] == [
        f"type=bind,src={tmp_path}/work,dst=/work,readonly",
        f"type=bind,src={tmp_path}/data,dst=/data",
    ]


def test_script_arguments_and_self_stop(experiment, job):
    command = docker_command(experiment)
    inside = command[command.index(sandbox.image_tag()) + 1 :]
    assert inside[:3] == ["timeout", "--kill-after=10", "160"]
    assert inside[3:] == shlex.split(
        "python -u /work/experiment.py --data /data --out /out --seed 7"
    )
    smoke = dataclasses.replace(job, mode=RunMode.SMOKE)
    assert docker_command(DockerRunner("r")._experiment(smoke, 4096))[-1] == "--smoke"


def test_root_and_folders_that_look_like_options_are_refused(experiment, monkeypatch):
    bad = dataclasses.replace(experiment, mounts=[Mount(Path("/a,dst=/etc"), "/work")])
    with pytest.raises(SandboxError, match="folder"):
        docker_command(bad)
    monkeypatch.setattr(os, "getuid", lambda: 0)
    with pytest.raises(SandboxError, match="root"):
        docker_command(experiment)


def test_rerun_command_works_from_the_run_folder(job, tmp_path):
    folder = tmp_path / "my runs"
    folder.mkdir()
    moved = dataclasses.replace(
        job, work=folder / "attempts/2/work", data=folder / "data/ab", out=folder / "rerun"
    )
    first, command = DockerRunner("run-1").rerun_commands(moved, folder)
    assert first == "mkdir -p rerun"
    assert '"type=bind,src=$PWD/rerun,dst=/out"' in command
    assert str(folder) not in command
    assert "--network none" in command and "--rm" in command and "--detach" not in command
    assert shlex.split(command)[0] == "docker"


def test_image_tag_follows_its_files(tmp_path, monkeypatch):
    before = sandbox.image_tag()
    for name in ("Dockerfile", "requirements.txt"):
        (tmp_path / name).write_text("changed")
    monkeypatch.setattr(sandbox, "IMAGE_FOLDER", tmp_path)
    assert sandbox.image_tag() != before


def test_base_image_and_packages_are_pinned():
    dockerfile = (sandbox.IMAGE_FOLDER / "Dockerfile").read_text()
    assert "@sha256:" in dockerfile and "--require-hashes" in dockerfile
    lines = (sandbox.IMAGE_FOLDER / "requirements.txt").read_text().splitlines()
    packages = [line for line in lines if line and line[0] not in " #-"]
    assert packages and all("==" in line for line in packages)


def finished(code=0, log="hello", stopped=None, oom=False):
    return Finished(exit_code=code, stopped=stopped, out_of_system_memory=oom, seconds=1, log=log)


@pytest.mark.parametrize(
    ("result", "status", "message"),
    [
        (finished(), RunStatus.OK, "hello"),
        (finished(3), RunStatus.ERROR, "Exited with code 3"),
        (finished(137, oom=True), RunStatus.OUT_OF_MEMORY, "system memory (RAM)"),
        (
            finished(1, "torch.OutOfMemoryError: CUDA out of memory. Tried"),
            RunStatus.OUT_OF_MEMORY,
            "Peak: 2.90 GB. Limit: 3.00 GB.",
        ),
        (
            finished(137, stopped=Stop(RunStatus.TIMEOUT, "Too slow.")),
            RunStatus.TIMEOUT,
            "Too slow.",
        ),
    ],
)
def test_how_a_container_ended_is_explained(result, status, message):
    got, log = _explain(result, 2.9, 3.0)
    assert got is status and message in log and result.log in log


def test_vram_budget_is_85_percent_of_what_is_free():
    assert GpuMemory("x", 4.0, 0.2, 3.7).budget_gb == pytest.approx(3.15, abs=0.01)
    assert _over_budget(3.0, 3.0) is None
    assert _over_budget(3.01, 3.0).status is RunStatus.OUT_OF_MEMORY


def test_a_busy_gpu_is_not_blamed_on_the_experiment(monkeypatch):
    monkeypatch.setattr(runner, "read_memory", lambda: GpuMemory("x", 4.0, 2.0, 2.0))
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: None)
    assert runner._wait_for_memory(1.5) == 2.0
    with pytest.raises(SandboxError, match="Close whatever else"):
        runner._wait_for_memory(3.0)


def test_log_is_not_written_through_a_link(tmp_path):
    precious = tmp_path / "precious"
    precious.write_text("keep me")
    log = tmp_path / "log.txt"
    log.symlink_to(precious)
    _write_log(log, "new")
    assert precious.read_text() == "keep me" and log.read_text() == "new"
    log.unlink()
    log.mkdir()
    _write_log(log, "again")
    assert log.read_text() == "again"


def test_folder_size_ignores_links(tmp_path):
    big = tmp_path / "big"
    big.write_bytes(b"0" * 5_000_000)
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "link").symlink_to(big)
    assert sandbox.folder_gb(folder) < 0.001
    assert sandbox.folder_gb(tmp_path) > 0.004
