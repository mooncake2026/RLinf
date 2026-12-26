# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU tests for managed vLLM-Omni URL and launch configuration."""

import json
import socket
import subprocess
import sys
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from rlinf.workers.rollout.vllm_omni import vllm_omni_rollout_worker as omni
from rlinf.workers.rollout.wte_http_client import (
    ManagedHttpServerLauncher,
    ManagedServerConfig,
)


def make_worker(url, rank, **config):
    worker = object.__new__(omni.VllmOmniRolloutWorker)
    worker._rank = rank
    worker._server_url = url
    worker._ipc_device_index = 0
    worker._omni_cfg = OmegaConf.create({"auto_launch": True, **config})
    worker.model_cfg = OmegaConf.create({"model_path": "/checkpoint"})
    worker.only_eval = False
    worker.acquire_free_port = Mock(side_effect=[43100, 43101])
    worker._connect_server = Mock()
    return worker


@pytest.mark.parametrize(
    ("url", "rank", "explicit_urls", "expected_port", "expected_host", "master_port"),
    [
        ("http://127.0.0.1:8200", 0, False, 8200, "127.0.0.1", 43100),
        ("http://127.0.0.1:8200", 3, False, 8203, "127.0.0.1", 43100),
        ("http://127.0.0.1:8202", 1, True, 8202, "127.0.0.1", 43100),
        ("http://[::]", 1, False, 43100, "[::1]", 43101),
        ("http://0.0.0.0", 1, False, 43100, "127.0.0.1", 43101),
    ],
)
def test_managed_server_and_rollout_client_use_the_same_endpoint(
    monkeypatch, url, rank, explicit_urls, expected_port, expected_host, master_port
):
    monkeypatch.setattr(ManagedHttpServerLauncher, "start", Mock())
    worker = make_worker(
        url,
        rank,
        server_urls=[url] if explicit_urls else None,
        weight_transfer_backend="nccl",
    )
    worker.init_worker()

    config = worker._launcher.cfg
    assert config.port == expected_port
    assert config.env["MASTER_PORT"] == str(master_port)
    assert worker._server_url == f"http://{expected_host}:{expected_port}"
    arg_index = config.command.index("--weight-transfer-config")
    assert json.loads(config.command[arg_index + 1]) == {"backend": "nccl"}
    worker._connect_server.assert_called_once_with("nccl")


@pytest.mark.parametrize(
    ("yaml", "backend", "cli_fallback"),
    [
        ("stages: [{stage_id: 0}]", "ipc", True),
        ("weight_transfer_config: {backend: ipc}", "ipc", False),
        (
            "weight_transfer_config: {backend: ipc}\n"
            "stages: [{stage_id: 0, weight_transfer_config: {backend: nccl}}]",
            "nccl",
            False,
        ),
        (
            "stages: [{stage_id: 0, engine_args: {weight_transfer_config: {backend: nccl}}}]",
            "nccl",
            False,
        ),
        ("base_config: base.yaml", "nccl", False),
    ],
)
def test_managed_deploy_preserves_explicit_or_inherited_wte_configuration(
    monkeypatch, tmp_path, yaml, backend, cli_fallback
):
    monkeypatch.setattr(ManagedHttpServerLauncher, "start", Mock())
    (tmp_path / "base.yaml").write_text("weight_transfer_config: {backend: nccl}")
    deploy = tmp_path / "omni.yaml"
    deploy.write_text(yaml)
    worker = make_worker(
        "http://127.0.0.1:8200",
        0,
        deploy_config=str(deploy),
        weight_transfer_backend=backend,
    )
    worker.init_worker()

    command = worker._launcher.cfg.command
    assert command[command.index("--deploy-config") + 1] == str(deploy)
    assert ("--weight-transfer-config" in command) is cli_fallback
    if cli_fallback:
        assert json.loads(command[command.index("--weight-transfer-config") + 1]) == {
            "backend": backend
        }


def test_managed_deploy_rejects_mismatched_stage_backend_before_launch(
    monkeypatch, tmp_path
):
    start = Mock()
    monkeypatch.setattr(ManagedHttpServerLauncher, "start", start)
    deploy = tmp_path / "omni.yaml"
    deploy.write_text("stages: [{stage_id: 0, weight_transfer_config: {backend: ipc}}]")
    worker = make_worker(
        "http://127.0.0.1:8200",
        0,
        deploy_config=str(deploy),
        weight_transfer_backend="nccl",
    )

    with pytest.raises(ValueError, match="expected 'nccl'"):
        worker.init_worker()

    start.assert_not_called()
    worker._connect_server.assert_not_called()


def test_managed_init_stops_launcher_if_capability_probe_fails(monkeypatch):
    monkeypatch.setattr(ManagedHttpServerLauncher, "start", Mock())
    stop = Mock()
    monkeypatch.setattr(ManagedHttpServerLauncher, "stop", stop)
    worker = make_worker("http://127.0.0.1:8200", 0)
    worker._connect_server.side_effect = RuntimeError("capability probe failed")

    with pytest.raises(RuntimeError, match="capability probe failed"):
        worker.init_worker()

    stop.assert_called_once()


def test_readiness_failure_reaps_process_and_closes_log(monkeypatch, tmp_path):
    launcher = ManagedHttpServerLauncher(
        ManagedServerConfig(
            command=[sys.executable, "-c", "import time; time.sleep(60)"],
            port=0,
            log_path=str(tmp_path / "server.log"),
        )
    )
    child = None
    log = None

    def fail_wait():
        nonlocal child, log
        child, log = launcher._proc, launcher._log_file
        raise TimeoutError("readiness timeout")

    monkeypatch.setattr(launcher, "wait_ready", fail_wait)
    try:
        with pytest.raises(TimeoutError, match="readiness timeout"):
            launcher.start()
        assert child is not None and child.poll() is not None
        assert log is not None and log.closed
        assert launcher._proc is None
        assert launcher._log_file is None
    finally:
        launcher.stop()
        if child is not None and child.poll() is None:
            child.kill()
            child.wait(timeout=5)


def test_spawn_failure_closes_open_log(monkeypatch, tmp_path):
    launcher = ManagedHttpServerLauncher(
        ManagedServerConfig(
            command=["missing-vllm"],
            port=0,
            log_path=str(tmp_path / "server.log"),
        )
    )
    opened_log = None

    def fail_spawn(*args, stdout, **kwargs):
        nonlocal opened_log
        opened_log = stdout
        raise FileNotFoundError("missing executable")

    monkeypatch.setattr(subprocess, "Popen", fail_spawn)
    with pytest.raises(FileNotFoundError, match="missing executable"):
        launcher.start()

    assert opened_log is not None and opened_log.closed
    assert launcher._proc is None
    assert launcher._log_file is None


def test_occupied_port_cannot_be_mistaken_for_the_new_server(monkeypatch):
    spawn = Mock()
    monkeypatch.setattr(subprocess, "Popen", spawn)
    with socket.create_server(("127.0.0.1", 0)) as existing:
        launcher = ManagedHttpServerLauncher(
            ManagedServerConfig(command=["vllm"], port=existing.getsockname()[1])
        )
        with pytest.raises(OSError, match="Cannot bind managed server"):
            launcher.start()

    spawn.assert_not_called()
