# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the Triton sparse MLA kernel.

Compares split-KV against the single-pass (`num_kv_splits=1`) path
produced by the same kernel — both paths must agree to within bf16 ULPs.
"""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.triton_mla_sparse_kernel import (
    _DIM_QK,
    triton_mla_sparse_attention,
)

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Triton sparse MLA kernel requires CUDA/ROCm",
)


@pytest.fixture(scope="module")
def kv_cache():
    torch.manual_seed(0)
    return torch.randn(32768, 1, _DIM_QK, dtype=torch.bfloat16, device="cuda")


def _assert_split_matches_single_pass(
    num_tokens: int,
    num_heads: int,
    topk: int,
    num_kv_splits: int | None,
    kv_cache: torch.Tensor,
) -> None:
    torch.manual_seed(0)
    q = torch.randn(num_tokens, num_heads, _DIM_QK, dtype=torch.bfloat16, device="cuda")
    indices = torch.randint(
        0, kv_cache.shape[0], (num_tokens, 1, topk), dtype=torch.int32, device="cuda"
    )
    out_ref = triton_mla_sparse_attention(
        q,
        kv_cache,
        indices,
        sm_scale=0.1,
        num_kv_splits=1,
    )
    out = triton_mla_sparse_attention(
        q,
        kv_cache,
        indices,
        sm_scale=0.1,
        num_kv_splits=num_kv_splits,
    )
    torch.testing.assert_close(
        out.float(),
        out_ref.float(),
        atol=5e-2,
        rtol=5e-3,
    )


@pytest.mark.parametrize(
    "num_tokens,num_heads",
    [(1, 16), (1, 128), (8, 32), (32, 128), (128, 16)],
)
@pytest.mark.parametrize("topk", [1024, 2048, 4096])
@pytest.mark.parametrize("num_kv_splits", [2, 4, 8])
def test_split_kv_matches_single_pass(
    num_tokens, num_heads, topk, num_kv_splits, kv_cache
):
    _assert_split_matches_single_pass(
        num_tokens,
        num_heads,
        topk,
        num_kv_splits,
        kv_cache,
    )


@pytest.mark.parametrize("num_tokens", [1, 8, 32, 128])
def test_auto_split_matches_single_pass(num_tokens, kv_cache):
    _assert_split_matches_single_pass(
        num_tokens,
        num_heads=128,
        topk=2048,
        num_kv_splits=None,
        kv_cache=kv_cache,
    )


@pytest.mark.parametrize("num_kv_splits", [1, 2, 4, 8])
def test_short_prefill_no_nan(num_kv_splits, kv_cache):
    """Regression: short prefill where most topk slots are -1 sentinels.

    The indexer fills 2048 topk positions with only a handful of valid
    indices; the rest are -1. Before the NEG_LARGE sentinel fix, the online
    softmax produced NaN via `max(-inf, -inf) = -inf` and
    `exp2(-inf − -inf) = NaN`, poisoning every split.
    """
    torch.manual_seed(0)
    num_tokens, num_heads, topk = 5, 16, 2048
    q = torch.randn(num_tokens, num_heads, _DIM_QK, dtype=torch.bfloat16, device="cuda")
    indices = torch.full((num_tokens, 1, topk), -1, dtype=torch.int32, device="cuda")
    # Only the first `t+1` slots of each query hold valid indices; the
    # remaining ~2045 slots are -1, producing many all-invalid BLOCK_N tiles.
    for t in range(num_tokens):
        indices[t, 0, : t + 1] = torch.arange(
            64, 64 + t + 1, dtype=torch.int32, device="cuda"
        )
    out = triton_mla_sparse_attention(
        q, kv_cache, indices, sm_scale=0.0417, num_kv_splits=num_kv_splits
    )
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


def _reference_lse(q, kv_cache, indices, sm_scale):
    lse = torch.empty(q.shape[0], q.shape[1], dtype=torch.float32, device=q.device)
    for t in range(q.shape[0]):
        idx = indices[t, 0]
        k = kv_cache[idx[idx >= 0].long(), 0].float()
        lse[t] = torch.logsumexp(q[t].float() @ k.T * sm_scale, dim=-1)
    return lse


@pytest.mark.parametrize("num_kv_splits", [1, 4])
def test_returned_lse_matches_reference(num_kv_splits, kv_cache):
    torch.manual_seed(0)
    num_tokens, num_heads, topk = 4, 64, 2048
    q = torch.randn(num_tokens, num_heads, _DIM_QK, dtype=torch.bfloat16, device="cuda")
    indices = torch.randint(
        0, kv_cache.shape[0], (num_tokens, 1, topk), dtype=torch.int32, device="cuda"
    )
    out, lse = triton_mla_sparse_attention(
        q,
        kv_cache,
        indices,
        sm_scale=0.0417,
        num_kv_splits=num_kv_splits,
        return_lse=True,
    )
    out_plain = triton_mla_sparse_attention(
        q, kv_cache, indices, sm_scale=0.0417, num_kv_splits=num_kv_splits
    )
    torch.testing.assert_close(out, out_plain, atol=0, rtol=0)
    torch.testing.assert_close(
        lse, _reference_lse(q, kv_cache, indices, 0.0417), atol=2e-2, rtol=1e-3
    )


@pytest.mark.parametrize("dcp_size", [2, 8])
@pytest.mark.parametrize("num_kv_splits", [1, 4])
def test_dcp_shard_merge_matches_unsharded(dcp_size, num_kv_splits, kv_cache):
    """Sharding the topk set across DCP ranks and LSE-merging the per-shard
    outputs must reproduce the unsharded attention, including rows where some
    ranks own none of the selected tokens (masked to the (0, -inf) identity,
    as the backend does)."""
    torch.manual_seed(0)
    num_tokens, num_heads, topk = 6, 64, 2048
    q = torch.randn(num_tokens, num_heads, _DIM_QK, dtype=torch.bfloat16, device="cuda")
    indices = torch.randint(
        0, kv_cache.shape[0], (num_tokens, 1, topk), dtype=torch.int32, device="cuda"
    )
    # Short rows: only a few valid slots, so most ranks get an empty shard.
    indices[0, 0, 3:] = -1
    indices[1, 0, 1:] = -1
    out_ref = triton_mla_sparse_attention(
        q, kv_cache, indices, sm_scale=0.0417, num_kv_splits=1
    )

    outs, lses = [], []
    for rank in range(dcp_size):
        owned = (indices >= 0) & (indices % dcp_size == rank)
        shard = torch.where(owned, indices, -1)
        out, lse = triton_mla_sparse_attention(
            q,
            kv_cache,
            shard,
            sm_scale=0.0417,
            num_kv_splits=num_kv_splits,
            return_lse=True,
        )
        empty = (shard == -1).all(dim=-1)
        out = out.float().masked_fill(empty.view(-1, 1, 1), 0.0)
        lse = lse.masked_fill(empty.view(-1, 1), float("-inf"))
        assert not torch.isnan(lse).any()
        outs.append(out)
        lses.append(lse)
    lse_all = torch.stack(lses)
    weights = torch.exp(lse_all - torch.logsumexp(lse_all, dim=0))
    merged = (weights.unsqueeze(-1) * torch.stack(outs)).sum(dim=0)
    torch.testing.assert_close(merged, out_ref.float(), atol=5e-2, rtol=5e-3)
