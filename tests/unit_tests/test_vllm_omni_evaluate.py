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

"""CPU tests for the vLLM-Omni evaluation channel lifecycle."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from rlinf.scheduler.hardware.accelerators.accelerator import AcceleratorType
from rlinf.workers.rollout.vllm_omni.vllm_omni_rollout_worker import (
    VllmOmniRolloutWorker,
)


def test_omni_stops_an_eval_epoch_without_predicting_on_done_message() -> None:
    worker = object.__new__(VllmOmniRolloutWorker)
    worker._rank = 1
    worker._accelerator_type = AcceleratorType.NO_ACCEL
    worker.worker_timer = lambda *args, **kwargs: nullcontext()
    worker.eval_rollout_epoch = 2
    worker.n_eval_chunk_steps = 3
    worker.num_pipeline_stages = 2
    worker.eval_batch_size = 2
    worker.cfg = SimpleNamespace(env=SimpleNamespace(group_name="env"))
    worker.predict = Mock(return_value=(torch.zeros(2, 5, 7), {}))
    worker.send_to = Mock()
    received = [
        (0, False),
        (1, True),
        (0, False),
        (1, False),
        (0, True),
    ]
    input_messages = iter(received)

    def recv_from(*, route_key, merge_fn, **kwargs):
        stage, done = next(input_messages)
        assert route_key == stage

        async def receive():
            observations = [{"obs": {"states": torch.ones(1, 7)}} for _ in range(2)]
            if done:
                observations[1]["eval_epoch_done"] = True
            return merge_fn(observations)

        return SimpleNamespace(async_wait=receive)

    worker.recv_from = recv_from
    asyncio.run(worker.evaluate(object(), object()))

    assert next(input_messages, None) is None
    assert worker.predict.call_count == 3
    assert [call.kwargs["route_key"] for call in worker.send_to.call_args_list] == [
        0,
        0,
        1,
    ]
