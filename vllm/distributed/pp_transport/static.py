# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NCCL PP transport without per-step metadata (`VLLM_STATIC_PP=1`).

Stage specs are exchanged once at init and every rank derives a step's row
count from the same scheduler output, so each step is plain isend/irecv pairs
with no CPU metadata round trip. Requires TP=1 and no speculative decoding,
whose adaptive verification can run fewer tokens than were scheduled.
"""

from typing import TYPE_CHECKING

import torch

from vllm.distributed.pp_transport import (
    AsyncIntermediateTensors,
    IntermediateTensorSpec,
    NcclTransport,
    check_intermediate_tensors,
)
from vllm.sequence import IntermediateTensors

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.parallel_state import GroupCoordinator


class StaticNcclTransport(NcclTransport):
    def __init__(
        self,
        vllm_config: "VllmConfig",
        pp_group: "GroupCoordinator",
        recv_specs: dict[str, IntermediateTensorSpec],
    ):
        if vllm_config.parallel_config.tensor_parallel_size > 1:
            raise ValueError("VLLM_STATIC_PP requires tensor_parallel_size=1.")
        if vllm_config.speculative_config is not None:
            raise ValueError("VLLM_STATIC_PP does not support speculative decoding.")
        super().__init__(pp_group, recv_specs)
        self.recv_specs = recv_specs
        rank, size = pp_group.rank_in_group, pp_group.world_size
        self.dst = pp_group.ranks[(rank + 1) % size]
        self.src = pp_group.ranks[(rank - 1) % size]
        self.num_tokens = 0
        self.send_keep: list[torch.Tensor] = []

    def prepare_recv(self, num_tokens: int) -> None:
        self.num_tokens = num_tokens

    def wait_sends(self) -> None:
        super().wait_sends()
        self.send_keep = []

    def send(self, tensors: dict, pp_group: "GroupCoordinator") -> None:
        check_intermediate_tensors(tensors, self.send_specs)
        # Keyed in the receiver's spec order, which both sides share.
        self.send_keep = [tensors[k].contiguous() for k in self.send_specs]
        self.send_work = [
            torch.distributed.isend(t, dst=self.dst, group=pp_group.device_group)
            for t in self.send_keep
            if t.numel()
        ]

    def recv(self, pp_group: "GroupCoordinator") -> IntermediateTensors:
        tensors = {
            k: torch.empty(
                (self.num_tokens, *s.row_shape), dtype=s.dtype, device=pp_group.device
            )
            for k, s in self.recv_specs.items()
        }
        handles = [
            torch.distributed.irecv(t, src=self.src, group=pp_group.device_group)
            for t in tensors.values()
            if t.numel()
        ]
        return AsyncIntermediateTensors(tensors, comm_handles=handles)
