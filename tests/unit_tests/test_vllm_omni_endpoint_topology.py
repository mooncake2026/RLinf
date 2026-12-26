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

"""CPU tests for assigning external vLLM-Omni servers to rollout ranks."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from rlinf.workers.rollout.vllm_omni import vllm_omni_rollout_worker as omni


@pytest.fixture
def make_worker(monkeypatch):
    def make(*, rank, world_size, only_eval=False, **omni_config):
        def init_worker(worker):
            worker._rank = rank

        monkeypatch.setattr(omni.Worker, "__init__", init_worker)
        monkeypatch.setattr(omni, "Cluster", Mock(return_value=object()))
        monkeypatch.setattr(
            omni,
            "HybridComponentPlacement",
            Mock(return_value=SimpleNamespace(get_world_size=lambda _: world_size)),
        )
        monkeypatch.setattr(
            omni.WeightSyncer,
            "create",
            Mock(return_value=SimpleNamespace(comm_options=None)),
        )
        cfg = OmegaConf.create(
            {
                "runner": {"only_eval": only_eval},
                "actor": {"model": {}},
                "rollout": {
                    "model": {"num_action_chunks": 1},
                    "pipeline_stage_num": 1,
                    "vllm_omni": {"auto_launch": False, **omni_config},
                },
                "weight_syncer": {"type": "bucket"},
                "env": {
                    "eval": {
                        "rollout_epoch": 1,
                        "total_num_envs": 1,
                        "max_steps_per_rollout_epoch": 1,
                    }
                },
            }
        )
        return omni.VllmOmniRolloutWorker(cfg)

    return make


@pytest.mark.parametrize(
    "urls",
    [
        None,
        ["http://omni-a:8200"],
    ],
)
def test_external_training_requires_one_endpoint_per_rollout_rank(make_worker, urls):
    with pytest.raises(ValueError, match="training requires 2 rollout server URLs"):
        make_worker(rank=0, world_size=2, server_urls=urls)


@pytest.mark.parametrize(
    "urls",
    [
        ["http://omni-a:8200", "http://omni-a:8200/"],
        ["https://OMNI-A/train", "https://omni-a:443/train/"],
    ],
)
def test_external_training_rejects_aliases_of_an_assigned_endpoint(make_worker, urls):
    with pytest.raises(ValueError, match="rank 1 reuses an earlier rollout endpoint"):
        make_worker(rank=0, world_size=2, server_urls=urls)


def test_external_training_validates_only_assigned_endpoint_slots(make_worker):
    worker = make_worker(
        rank=1,
        world_size=2,
        server_urls=[
            "http://omni-a:8200",
            " http://omni-b:8200/ ",
            "invalid",
            "http://omni-b:8200",
        ],
    )

    assert worker._server_url == "http://omni-b:8200"


def test_external_single_rank_can_use_server_url(make_worker):
    worker = make_worker(rank=0, world_size=1, server_url="http://omni-a:8200")
    assert worker._server_url == "http://omni-a:8200"


def test_external_eval_can_share_a_server(make_worker):
    worker = make_worker(
        rank=1, world_size=2, only_eval=True, server_url="http://omni-a:8200"
    )
    assert worker._server_url == "http://omni-a:8200"
