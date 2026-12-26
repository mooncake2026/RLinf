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

import ctypes
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from rlinf.workers.rollout.nccl_wte_sender import NcclWteSender


@pytest.fixture
def nccl_sender(monkeypatch: pytest.MonkeyPatch) -> NcclWteSender:
    library = MagicMock()
    library.ncclBroadcast.return_value = 0
    monkeypatch.setattr(ctypes, "CDLL", lambda _: library)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, **_: self)
    monkeypatch.setattr(torch.cuda, "set_device", MagicMock())
    monkeypatch.setattr(torch.cuda, "synchronize", MagicMock())
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda _: SimpleNamespace(cuda_stream=512),
    )
    sender = NcclWteSender()
    sender._comm = ctypes.c_void_p(1)
    return sender


def test_nccl_rejects_unsupported_bucket_before_broadcast(
    nccl_sender: NcclWteSender,
) -> None:
    peer = MagicMock()
    weights = {
        "first.weight": torch.ones(2, dtype=torch.float32),
        "second.weight": torch.ones(2, dtype=torch.bool),
    }

    with pytest.raises(ValueError, match=r"torch\.bool.*'second\.weight'"):
        nccl_sender.broadcast_tensors(weights, [peer])

    peer._post.assert_not_called()
    nccl_sender._lib.ncclBroadcast.assert_not_called()
    torch.cuda.synchronize.assert_not_called()


def test_nccl_posts_descriptor_in_broadcast_order(nccl_sender: NcclWteSender) -> None:
    peer = MagicMock()
    peer._post.return_value = {"ok": True}
    weights = {
        "first.weight": torch.ones((2, 3), dtype=torch.float32),
        "second.weight": torch.ones(3, dtype=torch.int8),
    }

    responses = nccl_sender.broadcast_tensors(weights, [peer], update_id="session-1")

    assert responses == [{"ok": True}]
    peer._post.assert_called_once_with(
        "/update_weights",
        {
            "update_info": {
                "names": list(weights),
                "dtype_names": ["float32", "int8"],
                "shapes": [[2, 3], [3]],
                "src": 0,
                "update_id": "session-1",
            }
        },
    )
    calls = nccl_sender._lib.ncclBroadcast.call_args_list
    assert [call.args[0].value for call in calls] == [
        t.data_ptr() for t in weights.values()
    ]
    assert [call.args[2:5] for call in calls] == [(6, 7, 0), (3, 0, 0)]
    torch.cuda.synchronize.assert_called_once_with(0)
