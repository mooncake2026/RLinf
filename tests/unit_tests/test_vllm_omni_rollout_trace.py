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

"""CPU tests for model-space rollout trace validation."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.models.embodiment.openpi.modules.model import IMAGE_KEYS
from rlinf.scheduler.hardware.accelerators.accelerator import AcceleratorType
from rlinf.workers.rollout.vllm_omni.vllm_omni_rollout_worker import (
    VllmOmniHTTPClient,
    VllmOmniRolloutWorker,
)


@pytest.fixture
def omni_predict_worker() -> VllmOmniRolloutWorker:
    worker = object.__new__(VllmOmniRolloutWorker)
    worker._client = MagicMock(spec=VllmOmniHTTPClient)
    worker._model_action_horizon = 10
    worker._model_action_dim = 32
    worker._num_steps = 3
    worker._step_counter = 0
    worker.version = 0
    worker.model_cfg = OmegaConf.create({"num_action_chunks": 5, "action_dim": 7})
    worker._accelerator_type = AcceleratorType.NO_ACCEL
    worker.worker_timer = lambda *args, **kwargs: nullcontext()
    prompt = torch.ones(2, 8, dtype=torch.long)
    obs = SimpleNamespace(
        state=torch.zeros(2, 7),
        tokenized_prompt=prompt,
        tokenized_prompt_mask=torch.ones_like(prompt, dtype=torch.bool),
        images={key: torch.zeros(2, 2, 2, 3) for key in IMAGE_KEYS},
        image_masks={key: torch.ones(2, dtype=torch.bool) for key in IMAGE_KEYS},
    )
    worker._build_preprocessed = MagicMock(
        return_value=({"lang_tokens": prompt.numpy()}, obs)
    )
    worker._output_transform_fn = MagicMock(
        side_effect=lambda sample: {"actions": sample["actions"][:, :7]}
    )
    worker._client.batch_step.return_value = {
        "model_actions": np.arange(2 * 10 * 32, dtype=np.float32).reshape(2, 10, 32),
        "chains": np.arange(2 * 4 * 10 * 32, dtype=np.float32).reshape(2, 4, 10, 32),
        "transition_logprobs": np.arange(2 * 3 * 10 * 32, dtype=np.float32).reshape(
            2, 3, 10, 32
        ),
    }
    return worker


def test_omni_training_keeps_full_trace_and_crops_executed_actions(
    omni_predict_worker: VllmOmniRolloutWorker,
) -> None:
    actions, result = omni_predict_worker.predict({}, mode="train")

    response = omni_predict_worker._client.batch_step.return_value
    forward_inputs = result["forward_inputs"]
    expected_actions = torch.from_numpy(response["model_actions"][:, :5, :7])
    selected = forward_inputs["denoise_inds"][:, 0]
    expected_logprobs = torch.from_numpy(response["transition_logprobs"])[
        torch.arange(2), selected, :5, :7
    ]
    torch.testing.assert_close(actions, expected_actions)
    torch.testing.assert_close(
        forward_inputs["chains"], torch.from_numpy(response["chains"])
    )
    torch.testing.assert_close(result["prev_logprobs"], expected_logprobs)
    assert forward_inputs["model_action"].shape == (2, 10 * 32)


@pytest.mark.parametrize(
    ("field", "invalid_shape", "message"),
    [
        (
            "model_actions",
            (2, 50, 32),
            r"model_actions.*\(2, 50, 32\).*openpi\.action_horizon",
        ),
        ("model_actions", (1, 10, 32), r"model_actions.*expected \(2, 10, 32\)"),
        ("chains", (2, 3, 10, 32), r"chains.*expected \(2, 4, 10, 32\)"),
        ("chains", None, r"missing chains.*expected shape \(2, 4, 10, 32\)"),
        (
            "transition_logprobs",
            (2, 3, 10, 7),
            r"transition_logprobs.*expected \(2, 3, 10, 32\)",
        ),
    ],
)
def test_omni_training_rejects_invalid_trace_before_output_transform(
    omni_predict_worker: VllmOmniRolloutWorker,
    field: str,
    invalid_shape: tuple[int, ...] | None,
    message: str,
) -> None:
    response = omni_predict_worker._client.batch_step.return_value
    if invalid_shape is None:
        response.pop(field)
    else:
        response[field] = np.zeros(invalid_shape, dtype=np.float32)

    with pytest.raises(RuntimeError, match=message):
        omni_predict_worker.predict({}, mode="train")

    omni_predict_worker._output_transform_fn.assert_not_called()


def test_omni_eval_crops_actions_without_requiring_training_trace(
    omni_predict_worker: VllmOmniRolloutWorker,
) -> None:
    server_actions = np.arange(2 * 50 * 32, dtype=np.float32).reshape(2, 50, 32)
    omni_predict_worker._client.batch_step.return_value = {
        "model_actions": server_actions
    }

    actions, result = omni_predict_worker.predict({}, mode="eval")

    torch.testing.assert_close(actions, torch.from_numpy(server_actions[:, :5, :7]))
    assert result["prev_logprobs"] is None
