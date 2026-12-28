"""Every problem `makoto doctor` finds must come with a way to fix it."""

import subprocess
from types import SimpleNamespace

import pytest

from makoto import doctor, sandbox
from makoto.gpu import GpuError
from makoto.sandbox import Finished, SandboxError


def fail_with(error):
    def fail(*_, **__):
        raise error

    return fail


def docker_says(message):
    return lambda *_, **__: subprocess.CompletedProcess([], 1, stdout="", stderr=message)


@pytest.mark.parametrize(
    ("message", "fix"),
    [
        ("permission denied while trying to connect", "docker group"),
        ("Cannot connect to the Docker daemon", "systemctl start docker"),
    ],
)
def test_docker_problems(monkeypatch, message, fix):
    monkeypatch.setattr(doctor.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(doctor.subprocess, "run", docker_says(message))
    check = doctor._docker()
    assert not check.passed and fix in check.fix


def test_docker_is_not_installed(monkeypatch):
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    assert "Install Docker" in doctor._docker().fix


def test_no_gpu(monkeypatch):
    monkeypatch.setattr(doctor, "read_memory", fail_with(GpuError("nvidia-smi was not found.")))
    check = doctor._gpu()
    assert not check.passed and "nvidia-smi" in check.fix


def test_too_little_memory_or_disk(monkeypatch, tmp_path):
    monkeypatch.setattr(sandbox, "memory_limit_mb", fail_with(SandboxError("Only 1 GB")))
    monkeypatch.setattr(doctor.shutil, "disk_usage", lambda _: SimpleNamespace(free=10**9))
    for check in (doctor._memory(), doctor._disk(tmp_path)):
        assert not check.passed and check.fix


def test_missing_image(monkeypatch):
    monkeypatch.setattr(sandbox, "image_exists", lambda: False)
    assert "makoto build-image" in doctor._image().fix


def test_missing_toolkit(monkeypatch):
    # Docker's own words when a GPU device is unknown to it.
    message = "CDI device injection failed: unresolvable CDI devices nvidia.com/gpu=0"
    monkeypatch.setattr(sandbox, "run_sandbox", fail_with(SandboxError(message)))
    check = doctor._gpu_in_container()
    assert not check.passed and "nvidia-ctk cdi generate" in check.fix


def test_gpu_that_fails_inside_the_container(monkeypatch):
    broken = Finished(
        exit_code=1, stopped=None, out_of_system_memory=False, seconds=1, log="No CUDA GPUs"
    )
    monkeypatch.setattr(sandbox, "run_sandbox", lambda box: broken)
    check = doctor._gpu_in_container()
    assert not check.passed and check.detail == "No CUDA GPUs" and check.fix


def test_checks_that_need_docker_are_left_out_without_it(monkeypatch, tmp_path):
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    monkeypatch.setattr(doctor, "_gpu", lambda: doctor.Check("GPU", True, ""))
    names = [check.name for check in doctor.run_checks(tmp_path)]
    assert "Sandbox image" not in names and "GPU in the sandbox" not in names
