# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU tests for publishing RLinf actor weights as distinct Omni policy versions."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from rlinf.hybrid_engines.weight_syncer.bucket_syncer import BucketWeightSyncer
from rlinf.scheduler.hardware.accelerators.accelerator import AcceleratorType
from rlinf.workers.rollout.vllm_omni.vllm_omni_rollout_worker import (
    VllmOmniHTTPClient,
    VllmOmniRolloutWorker,
)


@pytest.fixture
def worker() -> VllmOmniRolloutWorker:
    worker = object.__new__(VllmOmniRolloutWorker)
    worker._client = MagicMock(spec=VllmOmniHTTPClient)
    worker._weight_target = MagicMock()
    worker.weight_syncer = BucketWeightSyncer(16, None, "cpu")
    worker._rank = 0
    worker._accelerator_type = AcceleratorType.NO_ACCEL
    worker.worker_timer = lambda *args, **kwargs: nullcontext()
    worker.actor_group_name = "actor"
    worker.actor_weight_src_rank = 0
    worker._group_name = "rollout"
    worker._weight_sync_rollout_ranks = [0]
    worker._sync_weight_comm_options = None
    worker._ipc_device_index = 0
    worker.torch_platform = None
    worker.log_info = MagicMock()
    worker.log_warning = MagicMock()
    worker.version = 0
    return worker


def test_actor_steps_can_repeat_without_reusing_publication_versions(
    worker: VllmOmniRolloutWorker,
) -> None:
    published = ["0"]

    def finish_weight_update(*, update_id: str, weight_version: str) -> dict[str, str]:
        if weight_version in published:
            raise RuntimeError(f"Weight version {weight_version} already published")
        published.append(weight_version)
        return {
            "update_id": update_id,
            "weight_version": weight_version,
            "outcome": "COMMITTED",
        }

    worker._client.finish_weight_update.side_effect = finish_weight_update

    async def sync_steps() -> list[int]:
        versions = []
        for actor_step in (0, 1, 1, 8):

            async def recv_bucket():
                return {
                    "total_buckets": torch.tensor(1),
                    "syncer_version": torch.tensor(actor_step),
                    "model.action_in_proj.weight": torch.ones(2, 2),
                }

            worker.broadcast = lambda *args, **kwargs: SimpleNamespace(
                async_wait=recv_bucket
            )
            versions.append(await worker.sync_model_from_actor())
        return versions

    assert asyncio.run(sync_steps()) == [1, 2, 3, 4]
    assert published == ["0", "1", "2", "3", "4"]
    assert worker.version == 4
    starts = worker._client.start_weight_update.call_args_list
    finishes = worker._client.finish_weight_update.call_args_list
    assert len({call.kwargs["update_id"] for call in starts}) == 4
    for start, finish in zip(starts, finishes, strict=True):
        assert start.kwargs["update_id"] == finish.kwargs["update_id"]
    worker._client.abort_weight_update.assert_not_called()


@pytest.mark.parametrize(
    "response",
    [
        {"outcome": "COMMITTED"},
        {"weight_version": "2", "outcome": "COMMITTED"},
        {"weight_version": "1", "outcome": "ABORTED"},
        {"weight_version": "1", "outcome": "COMMITTED", "update_id": "wrong"},
    ],
)
def test_invalid_finish_reply_does_not_advance_local_version(
    worker: VllmOmniRolloutWorker, response: dict[str, str]
) -> None:
    worker._client.finish_weight_update.return_value = response

    with pytest.raises(RuntimeError, match="did not confirm weight version 1"):
        worker.sync_model_from_actor_state_dict({"weight": torch.ones(1)})

    assert worker.version == 0
    update_id = worker._client.start_weight_update.call_args.kwargs["update_id"]
    worker._client.abort_weight_update.assert_called_once_with(update_id=update_id)


def test_abort_failure_does_not_mask_finish_failure(
    worker: VllmOmniRolloutWorker,
) -> None:
    failure = RuntimeError("finish failed")
    worker._client.finish_weight_update.side_effect = failure
    worker._client.abort_weight_update.side_effect = ConnectionError("abort failed")

    with pytest.raises(RuntimeError, match="finish failed") as caught:
        worker.sync_model_from_actor_state_dict({"weight": torch.ones(1)})

    assert caught.value is failure
    assert worker.version == 0
    worker.log_warning.assert_called_once()


def test_finish_can_echo_the_version_without_optional_metadata(
    worker: VllmOmniRolloutWorker,
) -> None:
    worker._client.finish_weight_update.return_value = {"weight_version": "1"}

    assert worker.sync_model_from_actor_state_dict({"weight": torch.ones(1)}) == "1"
    assert worker.version == 1
    worker._client.abort_weight_update.assert_not_called()
