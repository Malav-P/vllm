# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-Triton sparse MLA backend for SM80 (A100) / SM121 (GB10)."""

from typing import ClassVar

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.config.cache import CacheDType
from vllm.platforms.interface import DeviceCapability
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, is_quantized_kv_cache
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionLayer,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
    triton_filter_and_convert_dcp_index,
)
from vllm.v1.attention.backends.mla.xpu_mla_sparse import (
    XPUMLASparseImpl,
    XPUMLASparseMetadata,
    XPUMLASparseMetadataBuilder,
)
from vllm.v1.attention.ops.mqa_logits_triton import (
    warmup_fp8_mqa_logits_triton,
    warmup_fp8_paged_mqa_logits_triton,
)
from vllm.v1.attention.ops.triton_mla_sparse_kernel import (
    KV_SPLITS_CANDIDATES,
    triton_mla_sparse_attention,
)

# V3.2 indexers don't expose `n_head`; GLM-5.1-NVFP4 sets index_n_heads=32.
# Autotune key includes (num_heads, head_dim), so a wrong warmup shape forces
# a re-tune on first real request.
_INDEXER_NUM_HEADS = 64
_INDEXER_HEAD_DIM = 128


class TritonMLASparseMetadataBuilder(XPUMLASparseMetadataBuilder):
    # XPU base keeps NEVER (not validated under cudagraph); this subclass
    # claims UNIFORM_BATCH for the CUDA/Triton path.
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH


class TritonMLASparseImpl(XPUMLASparseImpl):
    """Triton sparse-MLA impl with split-KV decode (3-7× faster than the
    single-pass XPU base for single-query decode on SM80 / SM121).

    Supports DCP: the kernel returns the natural-log LSE, and the indexer's
    global top-k ids are filtered to this rank's local KV shard."""

    can_return_lse_for_decode: bool = True

    def __init__(self, *args, **kwargs) -> None:
        # Optional per-head attention sink (ERNIE 5.5 DSA), an fp32 tensor of
        # num_heads additive logit biases; None keeps the sink-free kernels.
        sinks: torch.Tensor | None = kwargs.pop("sinks", None)
        super().__init__(*args, **kwargs)
        self.sinks = sinks
        cfg = get_current_vllm_config_or_none()
        self._cp_interleave = (
            cfg.parallel_config.cp_kv_cache_interleave_size if cfg is not None else 1
        )
        self._sm_count: int | None = None
        if self.topk_indices_buffer is not None:
            self._sm_count = num_compute_units(self.topk_indices_buffer.device.index)
        self._warmup_autotune(kwargs["indexer"])

    def _warmup_autotune(self, indexer) -> None:
        """Prime `@triton.autotune` caches at init so the first request
        doesn't pay the inline config-sweep cost."""
        if self.topk_indices_buffer is None:
            return
        device = self.topk_indices_buffer.device
        topk = self.topk_indices_buffer.shape[-1]
        dim_qk = self.head_size
        q = torch.empty(1, self.num_heads, dim_qk, dtype=torch.bfloat16, device=device)
        kv = torch.empty(64, 1, dim_qk, dtype=torch.bfloat16, device=device)
        indices = torch.zeros(1, 1, topk, dtype=torch.int32, device=device)
        # The real sinks parameter may still live on CPU at layer init; warm
        # the HAS_SINK kernel variants with a device dummy of the same shape.
        sink = (
            torch.zeros(self.num_heads, dtype=torch.float32, device=device)
            if self.sinks is not None
            else None
        )
        for splits in KV_SPLITS_CANDIDATES:
            triton_mla_sparse_attention(
                q,
                kv,
                indices,
                sm_scale=self.scale,
                num_kv_splits=splits,
                sm_count=self._sm_count,
                return_lse=self.need_to_return_lse_for_decode,
                sink=sink,
            )
        indexer_num_heads = getattr(indexer, "n_head", _INDEXER_NUM_HEADS)
        indexer_head_dim = getattr(indexer, "head_dim", _INDEXER_HEAD_DIM)
        warmup_fp8_mqa_logits_triton(
            num_heads=indexer_num_heads, head_dim=indexer_head_dim, device=device
        )
        cfg = get_current_vllm_config_or_none()
        if cfg is not None:
            warmup_fp8_paged_mqa_logits_triton(
                num_heads=indexer_num_heads,
                head_dim=indexer_head_dim,
                block_size=cfg.cache_config.block_size,
                device=device,
            )

    def _forward_mqa_kernel(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        valid_counts: torch.Tensor,
        *,
        layer: AttentionLayer,
        block_size: int,
        is_decode: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        num_tokens = q.shape[0]
        kv_rows, _ = flat_kv_row_view(kv_cache, block_size)
        output = triton_mla_sparse_attention(
            q,
            kv_rows.view(-1, 1, kv_rows.shape[-1]),
            topk_indices.view(num_tokens, 1, -1),
            sm_scale=self.scale,
            sm_count=self._sm_count,
            sink=self.sinks,
        )
        return output[:, : self.num_heads, :], None

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: XPUMLASparseMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.need_to_return_lse_for_decode:
            return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)

        if is_quantized_kv_cache(self.kv_cache_dtype):
            raise NotImplementedError("FP8 kv is not supported with Triton MLA Sparse")
        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        # q carries the DCP-gathered heads; the output keeps all of them for
        # the cross-rank LSE merge.
        num_tokens = q.shape[0]
        assert self.topk_indices_buffer is not None
        topk_indices = self.topk_indices_buffer[:num_tokens]

        kv_rows, block_stride_rows = flat_kv_row_view(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )
        # Indexer emits global token ids; keep this rank's shard as local slots.
        # compact_valid_to_front=False keeps scattered -1s, which the kernel masks.
        local_indices = triton_filter_and_convert_dcp_index(
            attn_metadata.req_id_per_token[:num_tokens],
            attn_metadata.block_table,
            topk_indices,
            dcp_size=self.dcp_world_size,
            dcp_rank=self.dcp_rank,
            cp_kv_cache_interleave_size=self._cp_interleave,
            BLOCK_SIZE=attn_metadata.block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            compact_valid_to_front=False,
        )
        assert isinstance(local_indices, torch.Tensor)

        out, lse = triton_mla_sparse_attention(
            q,
            kv_rows.view(-1, 1, kv_rows.shape[-1]),
            local_indices.view(num_tokens, 1, -1),
            sm_scale=self.scale,
            sm_count=self._sm_count,
            return_lse=True,
        )
        # (0, -inf) is the identity of the cross-rank merge: drops this rank
        # from rows where it owns none of the selected tokens.
        empty_rows = (local_indices == -1).all(dim=-1)
        out.masked_fill_(empty_rows.view(-1, 1, 1), 0.0)
        lse.masked_fill_(empty_rows.view(-1, 1), float("-inf"))
        return out, lse


class TritonMLASparseBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
    ]

    @staticmethod
    def get_name() -> str:
        return "TRITON_MLA_SPARSE"

    @classmethod
    def customize_spec(cls, spec: KVCacheSpec) -> KVCacheSpec:
        # The decode kernels read the cache through flat_kv_row_view, which
        # needs every block to start a whole state-content row away — same
        # constraint every other sparse MLA backend declares via
        # align_blocks_to_rows. Without it the allocator may pad blocks so
        # stride(0) % head_size != 0 and flat_kv_row_view's assert fires.
        if not isinstance(spec, AttentionSpec):
            return spec
        return align_blocks_to_rows(spec)

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        # Upstream's base class forwards the layer's kv_cache_spec here
        # (get_supported_kernel_block_sizes_for_layers); this backend's
        # supported sizes don't depend on it. The DSA indexer backend requires
        # block size 64 on CUDA and shares
        # the KV cache group with this backend; the base-class MultipleOf(1)
        # default lets auto-selection settle on 16, which then fails
        # select_common_block_size ("No common block size for 16").
        # MultipleOf(64) (rather than [64]) keeps larger user-specified
        # sizes like 128 usable, which measurably lowers profile-time peak
        # memory for very long contexts.
        return [MultipleOf(64)]

    @staticmethod
    def get_metadata_cls() -> type[XPUMLASparseMetadata]:
        return XPUMLASparseMetadata

    @staticmethod
    def get_builder_cls() -> type["TritonMLASparseMetadataBuilder"]:
        return TritonMLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["TritonMLASparseImpl"]:
        return TritonMLASparseImpl

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        # The kernels fold a per-head additive logit bias into the online
        # softmax (ERNIE 5.5 DSA attention sink).
        return True

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        return (num_blocks, block_size, head_size)

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [512, 576]

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return True
