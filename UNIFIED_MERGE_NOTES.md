# all-models-unified merge notes (Stage 0, 2026-12-11)

Branch: `all-models-unified` = ab18334a4f (upstream main 2026-11-21) + merge of trunk
`all-models-a100` @ df5b2fee84. Conflict policy: take upstream-new for churn, keep
trunk customs, port where upstream refactored the home away.

## Deferred verification items (post-merge, pre-GPU-gate)

1. **TRITON_MLA_SPARSE_DSV4 warmup**: sparse_mla_triton_warmup.py deleted by upstream
   (#50175 migration). Backend enum entry kept in registry.py (union). Check whether
   deepseek_v4/ampere path needs an explicit warmup registration somewhere in the new
   warmup tree (flashinfer_sparse_mla_warmup.py frozenset lacks the string).
2. **spec_decode_rejection_warmup + fa4_cutedsl_warmup calls** dropped from
   kernel_warmup.py sequence (upstream replaced region). spec_decode_rejection_warmup.py
   module still in tree, uncalled. Verify glm53flash MTP3 / spec-decode boots warm
   (rejection-sampling kernel compile). Re-add call if boot misses it.
3. **dsv4 nvidia finalize_mega_moe_weights hook dropped**: upstream fuses shared
   experts at construction (has_fused_shared_experts), no post-load hook on nvidia.
   Verify DeepSeek-V4-Flash A100 boots with sane outputs.
4. **offloading/scheduler.py SWA-reachability custom dropped** (upstream rewrote file;
   is_store_reachable_swa_chunk gone). Only matters if the offloading kv-connector is
   ever enabled. PD serves use nixl; k5r1n5 uses external LMCache.
5. **VLLM_MARLIN_INPUT_DTYPE removed upstream** (ff9b7d3ae3, "rely on Humming").
   Any A100 serve needing int8-activation Marlin must move to
   `--quantization humming` + VLLM_HUMMING_INPUT_QUANT_CONFIG. envs.py entry NOT
   re-added (upstream's removed-vars map errors informatively).
6. **mooncake store/coordinator.py participates_in_prefix_caching skip**: upstream
   split mooncake into sibling packages (d74e22b08e); port the group-skip hunk to the
   new coordinator location if mooncake store connector is used.
7. **chat_utils reasoning_content fallback**: file moved to renderers/ (c1692c85f1).
   Port the `reasoning = message.get("reasoning_content")` fallback to the new
   _parse_chat_message_content home.
8. **Glm5NextMTPModel in llm_base_proposer**: V1 spec-decode proposer deleted upstream
   (#63373). Upstream speculative.py now handles Glm5Next MTP config itself (we took
   upstream's version). Verify registry contains Glm5NextMTPModel arch.
9. **gpu_model_runner num_blocks kwarg**: V1 runner deleted (#63373). Find the v2
   runner's equivalent call site (vllm/v1/worker/gpu/) and port
   `num_blocks=self.kv_cache_config.num_blocks` if the kwarg still exists.
10. **V1 block_table.py jit_warmup import renames**: V1-only file, deleted. v2 runner
    has its own block table — check nothing imported the V1 one.

## Resolution decisions worth remembering

- platforms/interface.py: kept upstream's backend_block_alignment * then applied
  custom indexer_align on top (both alignments compose via successive cdiv).
- glm5next reorganized upstream into common/ (model+mtp shared); trunk's
  nvidia-only __init__ replaced wholesale (O).
- deepseek_v4/nvidia/model.py: dropped trunk's finalize_mega_moe_weights call (see 3).
- marlin.py: kept upstream body + is_bmm exemption from 716f3c1af9 (DSV4 wo_a BMM
  layers must not be repacked); input_dtype dance NOT kept (upstream removed feature).
- kda.py / fused_eh_norm / flashinfer docstrings: upstream switched to single-backtick
  ruff style — always take ours on pure quote-style hunks.

## dsv32/common/kernels.py — SM80 fp8 cast graft (resolved)
- All 10 hunks = O (upstream structure: po2 tile_scale, SKIP_MLA_SCALE,
  shuffled-layout cache views, uint8->fp8 typed stores).
- Trunk custom preserved via new `_to_fp8(x, USE_FNUZ)` jit helper:
  routes value casts through fp8_sm80 `_encode_fp8_u8` + bitcast back to
  the typed dtype. SM80 CUDA cannot emit fp8e4nv converts; encoder is
  byte-exact everywhere. Applied at 8 cast sites; removed 2 dead
  kernel-body `fp8_dtype` locals.
- Smoke item: dsv32 fused_norm_rope / fused_q on A100 (SM80) must compile.

## dsv4/common/ops/cache_utils.py — resolved (3 hunks)
- H1/H3 = O: upstream's kernel_launcher classes (DequantizeAndGatherKCache,
  CombineTopkSwaIndices) supersede trunk's raw-launch functions + static
  warmup-variant lists. _hf_config_int/_scheduler_config_int had no users.
- H2 composed: trunk's bf16-KV gather guard (k_cache.dtype != uint8 ->
  gather_k_cache_bf16) kept, retargeted to the upstream launcher.
- SM80 graft: class-kernel decode now `_decode_fp8_f32(x_uint8, use_fnuz)`
  (upstream bitcast+`.to(f32)` needs SM89+). Encode site already used
  `_encode_fp8_u8` (auto-merged).
- DEFERRED: upstream's config-derived combine-topk-swa warmup must cover
  ERNIE 5.5 Flash (compress_ratio=1, index_topk=2048) — trunk had an
  explicit variant after a mid-serve JIT spike on 4x A100 (job 5669194).
  Note upstream dispatch computes TOP_K=0 when compress_ratio==1; verify
  ERNIE's runtime compile keys are warmed. Smoke on A100 before slot.

## dsv4/common/ops/fused_compress_quant_cache.py — resolved (8 hunks, composed)
- Three cache modes reconciled on upstream's structure:
  fp8_ds_mla (UE8M0 quant path) / plain fp8 rows (upstream
  STORE_PLAIN_FP8) / plain bf16 rows (trunk STORE_FULL_KV, ERNIE bf16 KV).
- bf16 graft: dispatch elif on bfloat16 sets STORE_FULL_KV + byte
  token_stride; kernels keep STORE_FULL_KV param (default False); the
  plain-row early-return now fires for either flag with
  STORE_FP8=STORE_PLAIN_FP8 (rope_store_plain_kv_row already had the
  bf16 store branch). KV_BLOCK_STRIDE passed as bytes
  (stride * element_size) at the two byte-addressed launch sites; the
  mxfp4/class-launcher site (native-typed pointer) unchanged.
- Unwrapped trunk's auto-merged `if STORE_FULL_KV:` if/else wrappers in
  both kernel bodies (dead after the early-return); kept trunk's
  `_encode_e4m3fn_u8` in the quant path (SM80-safe, supersedes ours'
  `.to(tl.float8e4nv)`).
- Trunk's mxfp4 dispatch elif dropped (class launcher takes use_fp4_cache).
- Smoke item: ERNIE bf16-KV compressor store on A100 + fp8_ds_mla path
  unchanged vs trunk (regression check vs trunk numbers).

## vllm/transformers_utils/configs/__init__.py (4 hunks -> ours + graft)

Upstream ab18334a4f deleted a batch of local config modules (granite4_vision,
hy_v3, step3p5, qianfan_ocr, qwen3_5*, qwen4_exp*, vllm/models/inkling/configs.py)
because those classes moved into HF Transformers proper (registered via its own
_CONFIG_REGISTRY). Trunk's registry entries pointing at those modules were
dropped with the modules.

Grafted from theirs (modules survived the merge as trunk-only additions):
- Ernie5_5Config -> vllm.transformers_utils.configs.ernie5_5
- Glm5NextConfig / Glm5NextTextConfig / Glm5NextVisionConfig -> ...glm5_next

Dropped theirs entries for modules deleted upstream: Granite4VisionConfig,
HYV3Config, Step3p5Config, QianfanOCR*, Qwen3ASR/Next/4Exp/3_5*,
Inkling(1)Model/Audio/Vision/MMConfig.


## vllm/v1/attention/backends/mla/indexer.py (17 hunks)

The base (8600db5dff) already carried `split_indexer_prefill_chunks` (module
level) and `_build_varlen_decode_indices`; upstream ab18334a4f refactored both
away (method `_split_indexer_prefill_chunks`; fused
`_indexer_decode_metadata_kernel` in PrepareUniformDecodeKernel replaces the
repeat_interleave indices build). Trunk's copies were IDENTICAL to base
(diff-verified) -> no trunk customs lost.

Resolution: 1=U (import union: has_deep_gemm + get_paged_mqa_page_sizes +
is_deep_gemm_supported), 2-17=O.

Kept trunk custom via relocation: `_expand_varlen_rows_kernel` (SM80 flattened
varlen decode: replaces repeat_interleave+add+arange, kills a per-step D2H
sync). Trunk had it at module level between the uniform-decode jit kernel and
its launcher-class methods; upstream wrapped that kernel in
PrepareUniformDecodeKernel, so the def was re-inserted at module level AFTER
the class (before DeepseekV32IndexerBackend). Its call sites in
`_prepare_decode_tensors` (x2) and `_prepare_global_decode_seq_lens` (incl.
the tail-zeroing `buffer[actual_expanded:num_decode_tokens] = 0` CUDA-graph
stability fix) auto-merged cleanly.

KpoolTailBackend layout: ours BLHNC — upstream #57169 redesigned the GLM-5.3
kpool tail to the generic packed KV layout (CircularBufferSpec + speculative
ring slots); trunk's LBHNC predates it.

Dropped theirs' runtime `kernel_block_size` mismatch subsampling (prefill
`indexer_block_table = block_table[:, ::factor] // factor` + decode
`indexer_decode_block_table_buffer`): old-signature duplicate of ours'
restructured prefill block (which passes raw block_table to the new
get_compressed_slot_mapping with local_slot_mapping/dcp args). Upstream's
per-layer block-size selection (RFC #42449, worker/utils.py
get_kv_cache_layer_configs) should make kv_cache_spec.block_size always a
supported kernel size.

DEFERRED A100 smoke items:
- GLM-5.3-Flash kpool tail boots with upstream's packed layout + MTP3 ring
  slots (combo4k config) — layout changed LBHNC->BLHNC.
- Verify indexer-layer kv_cache_spec.block_size comes out as a supported
  kernel size for the kpool tail (no runtime mismatch like trunk guarded).
- SM80 decode path: supports_varlen=False -> `_prepare_global_decode_seq_lens`
  + `_prepare_decode_tensors` with `_expand_varlen_rows_kernel`; confirm
  `_indexer_decode_metadata_kernel` (supports_varlen path) is NOT taken on
  SM80 and the else-branch buffers behave under CUDA graph replay.


## DU files (upstream deleted + relocated, trunk modified) — all resolved

- vllm/entrypoints/chat_utils.py: PORTED trunk's 5-line `reasoning_content`
  fallback into vllm/renderers/chat_utils/chat_message.py (upstream's new
  home of _parse_chat_message_content). Old path git rm'd.
- vllm/v1/spec_decode/llm_base_proposer.py: trunk's Glm5NextMTPModel addition
  to the model_returns_tuple architecture set SUPERSEDED — upstream redesigned
  spec decode (vllm/v1/worker/gpu/spec_decode/, method-based) and
  "glm5_next_mtp" is a first-class MTPModelTypes method. Deletion accepted.
  DEFERRED smoke: GLM-5.3-Flash MTP3 (combo4k) via the new spec-decode path.
- vllm/v1/worker/gpu_model_runner.py: trunk's `num_blocks=` kwarg for
  KVBlockZeroer already present in vllm/v1/worker/gpu/model_runner.py:907.
  Deletion accepted.
- mooncake/store/coordinator.py: trunk's participates_in_prefix_caching skip
  SUPERSEDED — upstream's prefix_lookup_groups() (kv_cache_interface.py:817)
  already filters `if not g.prefix_cacheable: continue`, and the coordinator
  moved to mooncake_store/coordinator.py. Deletion accepted.
- vllm/v1/worker/block_table.py: trunk's 61+/42- delta vs base is exactly the
  intermediate jit_warmup modernization (VllmTritonJitKernel/kernel_launcher/
  warmup_inputs); upstream's vllm/v1/worker/gpu/block_table.py is the further
  evolution of the same refactor. No trunk customs. Deletion accepted.
- tests/kernels/test_mhc_kernels.py: trunk's 225-line ROCm aiter fallback test
  additions all present in upstream's tests/kernels/mhc/test_mhc_kernels.py
  under the renamed API (MHCPreDelayedOp, HAS_AITER_MHC_FUSED_POST_PRE_...).
  Deletion accepted.


## tests/v1/core/test_kv_cache_utils.py (4 hunks: O,O,U-minus-dead-imports,O)

BIG FINDING: trunk's GLM-5.3-Flash mamba-MLA hybrid slot-sharing suite
(_glm5_like_kv_cache_spec family, _glm5_next_tensor_layout,
_pool_bytes_per_block-per-MLA-page, PP projections) tests an implementation
that is GONE from the merged tree. Upstream split kv_cache_utils into
kv_cache_planning.py + kv_cache_config_builder.py and reimplemented GLM-5.3
via the generic packed KV layout (#57169: CircularBufferSpec tail +
speculative ring slots, page_size_padded promotion). Trunk's
_glm5_next_tensor_layout exists in NO merged module.

DEFERRED (top smoke priority for glm53-flash on A100):
- KV-cache capacity / num_blocks / max concurrency for the combo4k config
  under upstream's generic layout vs trunk's slot sharing — memory
  efficiency WILL differ (trunk aliased mamba states into MLA slot tensors).
- KpoolTailSpec semantics replaced by CircularBufferSpec: verify tail ring
  behavior with MTP3 rejected-draft redo (test coverage exists upstream in
  test_kpool_tail_slot_mapping.py under the new API).


## Remaining test files + Dockerfile

- tests/v1/core/test_contiguous_kv_packing.py: 4xO — pure
  participates_in_prefix_caching -> prefix_cacheable rename churn.
- tests/multimodal/test_video.py: 7xO — upstream inlined
  glm_sample_frame_indices as Glm5NextVideoBackend._sample_frame_indices,
  added GLMGASamplingCaps (GHSA-58v5-2m8f-94pr) regressions, dropped pyav
  codec param, added ClefOmni backend.
- tests/v1/attention/test_sparse_mla_backends.py: 7xO — upstream
  SparseMLAIndexGroup machinery replaces trunk's flashinfer-module
  monkeypatching; +ROCm gfx942 regression, +trtllm-gen grid-limit test.
- tests/v1/core/test_prefix_caching.py: PORTED trunk's
  test_estimate_cached_tokens_skips_non_participating_groups from
  KpoolTailSpec to CircularBufferManager.layer_config(AttentionSpec) with
  new_kv_cache_group/_swa_layer helpers. If this test FAILS at Stage-1 run
  time, trunk's estimate_cached_tokens cross-group-min fix was lost in the
  merge and must be re-ported to kv_cache_manager.
- docker/Dockerfile: 2xO — upstream's `flashinfer download-kernels` flow
  replaces trunk's pinned 0.6.18 release-wheel install (which had explicit
  TARGETARCH x86_64/aarch64 handling). DEFERRED to Stage 2 (multi-arch
  buildx): verify flashinfer kernels land for both platforms; re-add a pin
  only if smoke shows a version regression.



## nixl/PD block (final 8 files) — 2026-12-12

ALL resolved OURS, and all 8 files are byte-identical to upstream ab18334a4f
after cleanup. Key finding: trunk's entire PD/kv-connector custom surface was
upstreamed into vLLM proper and is present at ab18334a4f in evolved form:
- utils.py: clip_ssm_state_blocks + _failed_recving_pending auto-merge looked
  like trunk customs but exist in HEAD; an auto-merge had duplicated
  clip_ssm_state_blocks (two identical defs) — deduped. Hunk 3 docstring: code
  body implements ours' (req_id, block_id_groups, is_full_table) contract
  (yield_req_data yields True/False; base_scheduler.py:490 discards it).
- v1/base.py (6xO): ours = evolved API (sleep/wake hooks, may_load_async,
  tier accounting).
- base_scheduler.py (5xO): verified each: g.prefix_replay_tokens moved to
  group level (scheduler.py:335, mooncake same); num_reprefillable_tokens
  property whose docstring mandates consumers use it;
  request.skip_reading_external_kv exists (request.py:364).
- metadata.py (5xO): ours = NIXL_CONNECTOR_VERSION 17 (region pairing v16,
  registration generation, covered_sub_blocks); theirs = v14.
- stats.py (8xO): ours adds num_declined_expired_reads (consumer-side lease
  expiry view), pairs with metadata v17.
- push_worker.py (9xO): theirs' multi-producer notification counting
  (consumer_notification_counts_by_req, expected_notifs = pp_size *
  producers_per_consumer) is in ours at _get_new_notifs (push_ours.py:873) —
  same comments, refactored. Hunk 8 superseded.
- pull_worker.py (18xO): theirs' record_kv_expired_req path superseded by
  ours' _is_remote_read_expired + record_declined_expired_read; region
  mapping (_apply_prefix_caching_by_region, region_blocks_to_zero) all in
  ours under the per-PP-stage _remote_stages/_RegionPairs reimplementation.
  NOTE: resolve.py all-O left 3 duplicated lines at a hunk boundary (hunk 5/6
  overlap, unclosed paren) — fixed by hand; file then byte-identical to ours.
- base_worker.py (83xO): after resolution the file had 19 diff lines vs
  pristine ours — auto-merged trunk leftovers in common regions, all dead
  under upstream's redesign: (a) inline backend_name folding block (superseded
  by _compat_backend_name()), (b) 8 lines of dst_region_* dict bookkeeping
  (attributes no longer exist; the _remote_stages/pairs design replaced the
  flat dst_* maps). Replaced file with pristine ours. Trunk-only symbols
  absent from HEAD (_uses_dense_virtual_transfer_pages, _tensor_byte_span_end,
  _requires_layer_name_routing, _tracks_region_layers) are superseded:
  layer-name routing == upstream v16 region_members pairing (base_worker
  HEAD:594-650), dense-page check == check_compressed_kernel_split (HEAD:32).

## Post-conflict fixes (2026-12-12)

- tests/v1/kv_connector/unit/utils.py: union had duplicated
  failed_recving= kwarg in KVConnectorOutput ctor — removed the tail one.
- tests/v1/core/test_prefix_caching.py: stray graft
  `assert last_req_hit(retention=0, pin=True)` appended to upstream's
  test_estimate_cached_tokens_tracks_hashed_prefix_of_each_group (helper
  lives in trunk's mamba tests) — removed.
- tests/v1/core/test_prefix_caching.py port update: FullAttentionSpec does
  not exist upstream; plain AttentionSpec + bare new_kv_cache_group defaults
  to FullAttentionManager. Ported test PASSES (upstream
  prefix_lookup_groups filter confirmed live).
- vllm/v1/kv_cache_interface.py prefix_cacheable_group_ids: auto-merge let
  trunk's `kv_cache_spec.participates_in_prefix_caching` leak into a common
  region — KVCacheGroup has no kv_cache_spec attr; fixed to HEAD's
  `group.prefix_cacheable`. (Found via A/B test failure diff.)
- tests/v1/kv_connector/unit/test_kv_load_failure_recovery.py: Mock(spec=)
  needed upstream's new connector methods stubbed:
  get_loaded_kv_cache_group_ids -> (), get_external_cache_hit_sources ->
  None. 16/16 pass.
- tests/v1/core/test_kpool_align_chunk_split.py: PORTED from
  KpoolTailSpec/KVCacheGroupSpec/FullAttentionSpec to
  CircularBufferManager.layer_config(AttentionSpec ring) + new_kv_cache_group
  + MLAAttentionSpec(tokens_per_state=kpool). Behavior tests
  (_pool_aligned_split / _align_external_computed_tokens) needed no change —
  scheduler methods and signatures survived upstream intact. 16/16 pass.
  prefill_chunk_alignment now derives pool size from the compressed cache's
  tokens_per_state when a CircularBufferManager group marks the layout.

## Test-gate results (login node, inkling2-small/.venv, PYTHONPATH override)

- py_compile (python3.12): vllm/ and tests/ trees — clean.
- 4-file CPU suite: test_kv_load_failure_recovery 16/16,
  test_output_aggregator all pass, test_prefix_caching +
  test_kv_cache_utils: failures are IDENTICAL to pristine HEAD on this node
  (no GPU -> current_platform inference fails; hisparse/device-dependent
  tests) except two merge regressions, both fixed (see above).
- Full tests/v1/core + tests/v1/kv_connector/unit A/B vs HEAD: (results
  appended below when background runs finish)

## Environment notes

- /tmp/showconf.py + /tmp/resolve.py were scrubbed between sessions —
  recreated this session; resolve.py all-O can duplicate lines at hunk
  boundaries where ours' hunk context overlaps the next hunk — ALWAYS diff
  the resolved file against pristine ours (`git show HEAD:<file>`) when the
  resolution is all-O.
- Login node python3 is 3.6.8; python3.12 has no pip. Use
  /misc/nobackup10/halo/inference/compute/inkling2-small/.venv/bin/python
  (3.12.5, pytest 9.2.0, torch 2.13.0+cu130) with PYTHONPATH=<worktree>.
- Throwaway A/B worktree at /tmp/head-check (detached at ab18334a4f).
- k6-li2: arm login node available for Stage 2 aarch64-side checks (user
  provided 2026-12-12).

## Final A/B gate (2026-12-12) — PASSED

Full `tests/v1/core/` + `tests/v1/kv_connector/unit/` on the login node venv
(inkling2-small/.venv), unified tree vs pristine ab18334a4f at /tmp/head-check:

- Unified: 1073 failed / 3986 passed / 409 skipped / 185 errors (1:04:14)
- HEAD:    1052 failed / 3987 passed / 409 skipped / 185 errors (1:09:47)

The 21 unified-only failures were all "lookahead" tests, root-caused to a
**union-duplicated `num_prefill_lookahead_tokens` property in
vllm/config/vllm.py**: trunk's version (calling the deleted
`SpeculativeConfig.use_eagle()`) shadowed upstream's correct
speculator-config-delegating one at line 723 because Python takes the last
definition. Deleted the stale copy; region now byte-identical to HEAD. All 21
then passed; every remaining failure (test_scheduler 302, nixl_desc_geometry,
mooncake/nixl region registration, hisparse prefix caching) fails identically
on pristine HEAD — shared no-GPU environmental set. `comm -13` of the sorted
FAILED lists is empty.

## Stage 0 commits

- `659397dcb8` — merge of df5b2fee84 (trunk) into all-models-unified,
  130 files, +25155/−369.
- `43bb9e945c` — static-PP re-port (trunk 5282e7c890) onto the v2-only
  worker structure. parallel_state static irecv/isend pair unchanged;
  gpu_worker recv branch sits ahead of the PPTransport fork (static is
  NCCL-only — raises if copy-engine transport configured; TP=1 required;
  use_v2_model_runner guard dropped as moot); first send stays on the
  handshake path so the downstream first receive gets its metadata, later
  sends static with all handles waited next step; model_runner static block
  before the persistent intermediate-tensor copy, with
  check_intermediate_tensors validation of the cached metadata (upgrade vs
  the trunk original) and 1-D-shape rejection.
  test_gpu_worker mock Worker gained the new attrs. tests/v1/worker A/B vs
  HEAD: no new failures.

dots3_note: 15 files present in the committed tree. Full py_compile sweep
over vllm/ + tests/: 0 failures.

Stage 1 next: x86 GPU validation via PYTHONPATH-override A/B, glm53flash
first.

## Stage 1 (x86 / SM80 GPU validation) — submitted 2026-12-12

Three PYTHONPATH-override A/B jobs on K5-A100-80, candidate leg = this tree
served raw by compute/inkling2-mini/.venv (exact ab18334a4f nightly dep set;
the wheel's .so artifacts are in-tree, gitignored). Launcher:
glm53-flash/pbs/unified-serve-launch.py (toml → byte-parity argv; note the
venv python was repaired 12-12: symlink + pyvenv.cfg home →
/u/halo/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu).

- glm53flash combo4k TP8 (job 5702066, glm53-flash/pbs/unified-ab.pbs):
  opt_bench chat/rag/long-in + greedy + coherence2 + spec-decode metrics vs
  the production SIF leg. Covers the union-merged triton_mla_sparse_kernel
  and MTP3 under the new speculator config.
- ernie55-flash TP4 (5702100, ernie55-flash/pbs/unified-ab.pbs): ernie_bench
  + decay + needle vs the ernie55 source slot. Covers the ernie5_5 in-tree
  plugin path (registry/parsers/renderer via ernie5_5.register()).
- inkling2-small TP8 (5702101, inkling2-small/pbs/unified-ab.pbs):
  bench_stream_decode + @32 vs the inkling2small source slot. Covers the
  SWA/conv hybrid model code and the SM80 rel-attention / long-ctx kernels.
  (Inkling-2-Mini is the GH200 model; its leg is stage 3.)

Verdict tool: glm53-flash/bench/unified_ab_report.py <results-dir> — parses
all three jobs' artifacts, prints u-vs-c delta tables, red-flags
throughput < −8%, TTFT p50 > +25%, decode falloff >2x past 16k ctx, needle
gate, divergent greedy seqs, unhealthy legs. Smoked against the 20261130-opt
artifacts (nulls in all-error cells handled).

## Stage 2 (multi-arch release image) — plan

Builds happen off-cluster on the podman build machine (RUNBOOK "Build a
release image"); arm64 must be built natively — k6-li2 is the candidate arm
host. Prerequisites:
1. Tag the unified branch allmodels-<date> and push to the fork remote of
   vendor/vllm/repo.git (allmodels-2026.12.11 push was still pending as of
   12-12; needed because build hosts clone release tags from the fork).
2. k6-li2 needs: podman, docker.io egress, and SSH auth for this session
   (publickey/gssapi both rejected 12-12 — halo's id_rsa is not authorized
   and there is no kerberos ticket; the user must add the key or run the
   build themselves).
3. Arm build = the RUNBOOK proven template on k6-li2 with
   torch_cuda_arch_list='9.0 10.0' (GH200) — do NOT emulate arm64.
4. After both arch tags are pushed: resolve digests on the cluster
   (compute/tools/resolve_image_digest.sh), pin in backend tomls.

### Stage 1 incident log (12-12)

- **Wheel-vendored python packages missing** (both 40g leg-U boots, glm +
  ernie): `ModuleNotFoundError: vllm.third_party.flashmla.flash_mla_interface`
  — stage-0 prep copied only the wheel's `.so`s; the nightly wheel ships whole
  python packages the git tree lacks (third_party/{flashmla,deep_gemm,
  fmha_sm100,tml_fa4,triton_kernels}, vllm_flash_attn/cute, _version.py — all
  upstream-.gitignored). Fixed by rsync from worktrees/inkling2mini (~2154
  files); tree stays clean.
- **PYTHONPATH leak into leg C** (ernie job 5702184): the job script's
  `export PYTHONPATH=$UNIFIED_WT` leaked into `kronos serve`, whose source
  slots resolved the unified tree with the slot venv → `orjson`
  ModuleNotFoundError. All five job scripts now `unset PYTHONPATH
  TRITON_CACHE_DIR` before leg C; jobs cycled 5702066/5702100/5702180 →
  5702206/5702207/5702208.
- **mtp_validation.py merge drop** (ernie 5702209 leg U): upstream a34565bc77
  deleted the file; the merge applied the deletion although trunk's
  ernie5_5/nvidia/mtp.py:21 imports it. Restored verbatim from trunk
  df5b2fee84 in ca111fa6bc. Sweep of trunk-added-since-merge-base files
  missing from HEAD found only glm5next/nvidia/{attention,kda,model,mtp,
  multimodal}.py — trunk's own restructure, fully absorbed by upstream's
  common/ + specialized_decode/ layout (Glm5NextForConditionalGeneration
  resolves via glm5next/__init__.py; kpool_compress in nvidia/ops/). No
  other drops.
- Queued jobs read the worktree live at runtime (PYTHONPATH override), so
  5702206/5702207/5702208 need no resubmission post-fix. Fresh paired reruns
  on the 40g queue: 5702228 (ernie TP8/65536) and 5702229 (glm53 combo4k
  40g variant) — queue was empty, both started instantly on k5r1n1/k5r1n2.
- 40g feasibility: glm53 NVFP4 = 191 GB/TP8 = 24 GB/GPU (fits; max_model_len
  65536); ernie 166 GB/TP4 = 41.5 GB/GPU does NOT fit → TP8 variant
  (ernie55-flash-40g.toml; perf NOT comparable to TP4 production numbers —
  validation gate only); inkling2-small 367 GB/TP8 = 46 GB/GPU impossible on
  40 GB. Both 40g legs run the SAME variant toml for internal fairness.

### Stage 1 incident log, cont. (12-12/13, wave 2-3)

Wave 2 (jobs 5702228/5702229, after the mtp_validation restore):
- **glm53 leg U**: upstream's glm5next common model gates
  Glm5NextForConditionalGeneration multimodal preprocessing behind the
  Rust frontend → ValueError _RUST_FRONTEND_REQUIRED. Fix: leg U serves
  with --limit-mm-per-prompt {'image':0,'video':0} (text-only parity
  translation; trunk leg C has no gate). Jobs cycled.
- **ernie leg U**: upstream's v2 deepseek_v4 attention base derives
  compress_ratio from config.layer_types + compress_rates (type-keyed,
  an upstream-only addition) — Ernie5_5Config only had the legacy
  compress_ratios list → AttributeError at model build. Fix:
  _sync_layer_types() bridge in cc04cd3064 (upstream vocabulary:
  heavily_compressed_attention / compressed_sparse_attention).
- **ernie plugin seams** (dc923d0d1e): hf_config_override wrapper now
  accepts/forwards upstream's transformers_mtp_overrides kwarg (the ernie
  plugin patches SpeculativeConfig globally, so the trunk-era single-arg
  wrapper broke ALL spec-decode serves — glm53 died in config parse);
  renderer imports moved to vllm.renderers.chat_utils.
- **client-side** (inference repo 49ff3cefff): ernie_bench.py had NO auth
  (every cell 401'd) + ERNIE_BENCH_MAX_IN clamp; decay sweep lengths
  capped for the 65536-len 40g toml; inkling job aliases
  NUMEQ_API_KEY=VLLM_API_KEY (bench_stream_decode reads that name).

Live after wave 3 cycle: 5702236 glm53 80g + 5702232 inkling 80g +
5702207 ernie 80g queued; 5702237 glm53 40g + 5702238 ernie 40g fresh
paired reruns. 5702233/5702235 leg C baselines ran with fixed clients.

### Stage 1 incident log, cont. (12-13, wave 4-5)

Wave 4 (glm53 40g 5702237 / ernie 40g 5702238; both leg U failed, both jobs
read tree live so no cycling — resubmitted as 5702299/5702298 after wave 5):
- **glm53 leg U**: `ImportError: cannot import name 'is_quantized_kv_cache'`
  from vllm.utils.torch_utils — upstream moved it to kv_cache_interface.py;
  the union-merged triton_mla_sparse.py still imported the old home.
  Fixed in 4e8520040d (repoint to kv_cache_interface, matches
  flashmla_sparse.py).
- **ernie leg U**: STILL `AttributeError: 'Ernie5_5Config' object has no
  attribute 'layer_types'` despite starting after the cc04cd3064 bridge.
  Root cause: trunk duplicated Ernie5_5Config in TWO files
  (transformers_utils/configs/ernie5_5.py AND
  model_executor/models/ernie5_5/config.py, both from trunk f8ee57be7d).
  Serving resolves configs via _CONFIG_REGISTRY -> the
  transformers_utils copy, which never got the bridge. Fixed in
  a16895d658: registry file is now a re-export of the canonical model
  package class (verified against the real Flash-Preview checkpoint:
  layer_types/compress_rates bridge correct, compress_ratios len 43).
  Scanned all 62 registry config modules for the same diverged-duplicate
  pattern — ernie5_5 was the only one.

Wave 5 (tree-wide import-name sweep, proactive — one pass instead of one
job cycle per seam):
- name_sweep3.py: static AST scan of tracked files (205 candidates, skip
  __getattr__ targets) + dynamic verification with forced sys.path (the
  inkling2-small venv .pth-redirects `import vllm` to
  worktrees/inkling2small even under -I — MUST assert vllm.__file__) and
  real submodule-import fallback for `from pkg import sub` names.
- 29 confirmed missing; x86-relevant subset was exactly two inkling2
  seams, fixed in 2392661980:
  (a) attention.py imported trunk's deleted FullAttentionSpec /
      SlidingWindowSpec — any inkling2 import (incl. queued 5702232)
      would ImportError before model load. Migrated to upstream v2:
      get_kv_cache_config builds generic AttentionSpec + wraps via
      SlidingWindowManager/FullAttentionManager.layer_config
      (nvidia sibling idiom).
  (b) model.py imported _pad_cumulative_seqlens_buffer from qwen2_5_vl
      (upstream deleted it) — inlined into model.py.
- Remainder of the 29: AMD/ROCm-only modules (vllm.models.*.amd.*,
  flydsl, rocm_aiter) — irrelevant for x86 validation; flashinfer /
  flash_attn kernels — host-missing-dep false positives (kernels absent
  on the GPU-less login node; `vllm._C` likewise).
- TritonLanguagePlaceholder trap (NOT a bug): on the login node
  HAS_TRITON=False so vllm.triton_utils.gl is a fake module without
  .nvidia — `gl.nvidia.blackwell` (ops/attention.py:722, identical on
  trunk) fails on the login node in ANY venv but works on GPU nodes.
- Queued 80g legs (5702207 ernie / 5702232 inkling / 5702236 glm53)
  read the tree live — all three now clear the import/config stage
  without resubmission. Verify leg U gets past model load when they
  start.

### HF cache incident (12-13 ~01:15, resolved) — NOT a wipe

Ernie 40g rerun 5702298 failed BOTH legs at tokenizer init
("Couldn't instantiate the backend tokenizer"). Initially looked like
the prod HF cache snapshot had been gutted: snapshots/32b76b6 held
only config.json. Forensics (replay on a mock cache + hub 2.4 source)
showed what actually happened:

- The 12-07 migration cached revision ace1100 (full: 140 files, trees
  manifest) with refs/main -> ace1100. Upstream later moved main to a
  NEW commit 32b76b6 (config.json etag unchanged, +.eval_results/
  metadata only — verified via the tree API: zero content-differing
  files across all 142 cached files incl. all 128 safetensors).
- The 00:27 config-registry verification (AutoConfig.from_pretrained
  with the model ID, HF_HOME on the prod cache, HF_HUB_OFFLINE unset —
  huggingface.co IS reachable from the login node) resolved main
  online, rewrote refs/main ace1100 -> 32b76b6, and cached only
  config.json for the new commit. No deletion ever occurred.
- Serves (HF_HUB_OFFLINE=True -> vllm replaces model id by snapshot
  path via refs/main) then resolved the new, 1-file snapshot and died
  at tokenizer. Job 5702238 (23:58) had resolved ace1100 and worked —
  the flip happened between the two.

Fix: copied all 140 links from snapshots/ace1100 into snapshots/
32b76b6 (same relative blob targets; content verified identical
above) + added trees/32b76b6.json manifest copy. Offline check: no
broken links. ernie 40g resubmitted as 5702305.

**Rule going forward: any python probing against the production
HF_HOME MUST set HF_HUB_OFFLINE=1 (or pass the local snapshot path).
An online call silently repoints refs/main to the newest upstream
commit and future serves resolve a snapshot that only has whatever
that call fetched.** (5702238 log vs 5702298 log is the smoking gun:
same args, different snapshot.)

### Stage 1 incident log, cont. (12-13, wave 6)

- **glm53 40g 5702299 leg U**: TypeError at worker init —
  TritonMLASparseBackend.get_supported_kernel_block_sizes() takes 0
  positional arguments but 1 was given. Upstream's base
  get_supported_kernel_block_sizes_for_layers forwards the layer's
  kv_cache_spec; trunk-era 0-arg signature. Fixed in 38af6facdf
  (accept and ignore, matching flashmla_sparse). Swept all other
  backends — only triton_mla_sparse was stale.
- **ernie 40g 5702305 leg U**: ValueError "DeepseekV4 fp8_ds_mla
  layout only supports fp8 kv-cache, got bfloat16" at model build —
  trunk leg C serves the same config fine. Root cause: upstream's
  DeepseekV4ROCMAiterMLAAttention overrides _uses_fp8_ds_mla_layout()
  to decide by cache_dtype (everything but plain fp8_e4m3 = fp8_ds_mla
  on aiter); the trunk-only Ampere graft extends that ROCm class, so
  the override shadowed the use_fp8_ds_mla_layout=False ClassVar that
  Ernie5_5HCAAmpereAttention sets for bf16 KV. Fixed in a9cd4a1507:
  DeepseekV4AmpereMLAAttention overrides the hook to return the
  ClassVar (plain DSV4 inherits True, ernie sets False — both exactly
  trunk semantics). glm53 unaffected (glm5next uses
  TritonMLASparseBackend directly, not the DSV4 Ampere class).
- Both 40g jobs resubmitted: 5702307 glm53 (k5r1n2 free after 5702299
  leg C completed its battery), 5702308 ernie (queues behind 5702305's
  leg C baseline, which also live-validates the restored HF cache
  snapshot — leg C booted from snapshots/32b76b6 successfully).

### Stage 1 incident log, cont. (12-13, wave 7)

Both legs now get deep into profile_run — the seams are kernel/forward
wiring level:
- **glm53 40g 5702307 leg U**: Triton CompilationError
  NameError('H is not defined') in the KDA o_norm fused gated RMSNorm.
  Root cause: the merge took upstream a686c8e1b7's make_block_ptr->
  pointer body migration for fla/ops/kda.py (which introduced
  (o_t // H) * g_stride_n gate indexing) but kept trunk's kernel
  signature + wrappers (no H/g_stride_n params; g flattened 2D).
  Fixed in 0e75dd66db: ported upstream's plumbing verbatim (kernel0
  constexprs, layer_norm_gated_fwd kwargs, rms_norm_gated derives
  H from g.shape[-2] and passes g.stride(0); kernel1 stays plain).
  glm5next/common/kda.py already reshapes g2 3D for this contract.
- **ernie 40g 5702308 leg U**: AttributeError
  '_prepare_and_attn_fn' on Ernie5_5HCAAmpereAttention in profile_run —
  ernie's HCA forward dispatches through the alias; trunk wires it in
  DeepseekV4Attention.__init__ (with an MRV1 eager fallback), the merge
  dropped the wiring. Fixed in e7466af0cf (plain alias; v2-only tree).
- Both 40g jobs resubmitted post-fix. glm53 5702307 leg C ran its full
  battery clean (unified_ab_report verdict on results dir: no red flags
  vs the 5702235/5702183 baselines).

### Stage 1 incident log, cont. (12-13, wave 8)

- **glm53 40g 5702310 leg U**: KDA kernel now compiles (wave-7 fix
  confirmed); next failure is flat_kv_row_view's assert "block stride
  is not a whole number of rows" in profile_run — the allocator padded
  blocks so kv_cache.stride(0) % head_dim != 0. Every other sparse MLA
  backend declares the flat-row contract via customize_spec ->
  align_blocks_to_rows; the trunk-era TritonMLASparseBackend predates
  the hook so the merged tree never published it. Fixed in 4e0be8bdb9
  (customize_spec override). Both 40g jobs cycled: 5702316 glm53,
  5702317 ernie (ernie also picks up wave-7's _prepare_and_attn_fn
  wiring, untested on GPU yet).

### Stage 1 incident log, cont. (12-13, waves 9-10)

- **glm53 40g 5702316 leg U**: profile_run + KDA now pass; next failure
  in the kernel-warmup decode step — indexer.py:1962 build() unpacks
  None from _prepare_decode_tensors. Root cause: upstream keeps the
  variable-decode-lengths expansion under an explicit `else` of the
  uniform-decode `if`; trunk's copy had the varlen section as dead code
  *after* the uniform branch's return (latent trunk bug, never reached),
  and the union-merge kept trunk's shape. The unified tree hit the
  varlen case during the MTP warmup decode step (non-uniform decode
  lens, use_native False) and fell off the end of the function.
  Fixed in dac500cf90 (restore the `else`; keep trunk's fused
  _expand_varlen_rows_kernel body). AST dead-code scan of the file
  found no other unreachable blocks. Leg C full battery COHERENT.
- **ernie 40g 5702317 leg U**: wave-7 _prepare_and_attn_fn fix confirmed
  (model load done); next failure in generic JIT kernel warmup —
  ValueError "type fp8e4nv not supported in this architecture" from
  Triton make_ir. Upstream's VllmTritonJitKernel rewrite of
  fused_inv_rope_fp8_quant registers quantize=True warmup keys
  unconditionally on CUDA; fp8e4nv stores can't compile below sm89.
  Runtime is safe (wo_a fp8 + fp8_einsum are SM90+; A100 path keeps
  wo_a bf16), so fixed in 7b4f9b9ffb by gating get_warmup_keys on
  sm89+. Audited the other warmup-registered Triton kernels for fp8
  pointers / tl.float8e4nv: dequant-gather, compress-quant and
  indexer-q kernels all decode fp8 from uint8/bf16 (SM80-safe); the
  ernie-local vha_inv_rope_fp8_quant is a plain @triton.jit not in the
  warmup registry. Both 40g jobs resubmitted post-fix.

### Stage 1 incident log, cont. (12-13, waves 11-12)

- **glm53 40g 5702482 leg U**: JIT warmup now passes (59 keys); next
  failure during run_kv_cache_sizing_warmup -> run_mixed_prefill_decode
  _warmup — deep_gemm `fp8_fp4_mqa_logits` hits "Unsupported
  architecture" (csrc/apis/attention.hpp:147) on SM80. Root cause:
  upstream relocated the glm5next kpool indexer to
  vllm/models/glm5next/nvidia/sparse_indexer.py and dropped trunk's
  ROCm/deep_gemm/Triton 3-way arch dispatch (deep_gemm called
  unconditionally). Fixed in 9baffabddc by restoring the fallback:
  prefill uses fp8_mqa_logits_triton (full [M,N] logits — explicit
  row_starts through forward_prefill and _merge_dcp_topk_global, vs
  compressed deep_gemm logits with row_starts=None); decode uses
  fp8_paged_mqa_logits_triton with the active-batch max seq len and a
  5D->4D kv_cache squeeze, feeding the same get_indexer_topk
  dispatcher downstream. Pattern taken from the DSA layer's own
  kept-in-merge fallback in sparse_attn_indexer.py. Leg C full battery
  COHERENT (byte-identical to 5702316).
- **ernie 40g 5702483 leg U**: wave-10 gate confirmed (compile keys
  40->38) but a second kernel still died with fp8e4nv at make_ir.
  Culprit hunt: tqdm postfix misattributes under the parallel compile
  pool, so identified structurally + empirically. TritonWarmupTensor
  sweep of every warmup-registered kernel on ernie's import path left
  exactly one fp8-typed warmup tensor: PackSeqTritonKernel, registered
  by the DSA layer __init__ (sparse_attn_indexer.py:1480,
  pack_dtype=current_platform.fp8_dtype()). Proved via AOT compile for
  GPUTarget("cuda", 80, 32): fp8e4nv *pointer args* fail to compile
  below sm89 regardless of arithmetic (triton/language/core.py to_ir
  checks supported_fp8_dtypes on signature binding) — so this also
  breaks the RUNTIME fp8 pack on needs_padded_path (non-uniform decode:
  spec decode / ragged mixed batches), latent on trunk A100 configs
  without MTP. glm53 passes because the glm5next kpool file registers
  no PackSeq. fused_indexer_q was cleared (launcher views its fp8
  warmup tensor as uint8; TritonWarmupTensor supports .view). Fixed in
  3ddb625b63: the PackSeq launcher moves fp8 tensors through their
  uint8 view (same idiom as mqa_logits_triton / fused_indexer_q) and
  pads with the satfinite e4m3fn byte of the pad value
  (byte-identical to the fp8-typed kernel on sm89+: -inf -> -448 =
  0xFF, 0 -> 0x00); `out_ptr` is now explicit in the LaunchSpec so the
  uint8 view isn't overwritten by the launch binding plan. Validated by
  sm80 AOT compile of the exact kernel body (old variant fails, new
  passes) and launcher-spec checks on warmup + runtime tensor paths.
  This also fixes glm5next/kpool + dsv41 fp8 packs tree-wide. Leg C
  battery complete and stable (all needle HITs, timing-only jitter vs
  5702317). Both 40g jobs resubmitted post-fix.

## Stage 1 incident log, cont. (12-13, wave 13)

- **ernie 40g 5702549 leg U**: wave-12 confirmed good (PackSeq keys
  compiled; JIT warmup 38 keys finished) but the boot died one phase
  later, in deepseek_v4_sparse_mla_attention_warmup's mixed
  prefill/decode step: `AttributeError: 'DeepseekSparseSWAMetadata'
  object has no attribute 'decode_swa_ragged_indices'` at
  rocm.py `_forward_decode`. Root cause: trunk's
  DeepseekSparseSWABackend.get_builder_cls redirected CUDA SM8x
  ("ROCm and CUDA SM8x share the ragged Triton decode kernels") to
  DeepseekV4ROCMAiterSparseSWAMetadataBuilder; upstream restructured
  the dispatch into XPU/ROCm/CPU platform branches and the merge took
  upstream's body verbatim, dropping the SM8x condition. On A100 the
  plain DeepseekSparseSWAMetadataBuilder then built the SWA-layer
  metadata for Ernie's Ampere-grafted attention (which inherits
  forward_mqa/_forward_decode from the ROCm class wholesale), and the
  first decode step touched the ragged fields only the ROCm builder
  adds. Note the group table in the boot log is misleading at a
  glance: ernie's 37 `.attn` layers are TRITON_MLA_SPARSE_DSV4
  (Ampere backend, correct builder via inheritance) — the failing
  group is the DEEPSEEK_SPARSE_SWA group behind the DSV4 attention's
  swa_cache_layer, whose backend name never prints in the summary.
  Fixed in 2ea60dabb9: trunk's condition restored inside upstream's
  dispatch (is_cuda() and no capability 90 -> ROCm ragged builder;
  SM90+ keeps the plain builder). glm53 unaffected (GDN_ATTN +
  TRITON_MLA_SPARSE + KPOOL groups only) — its leg U booted fully on
  5702548 with the wave-11 kpool fix and served the battery with MTP3
  spec decode live (mean acceptance ~2.48). Ernie 40g needs one more
  resubmit; leg C stable.

## Stage 1 incident log, cont. (12-13, wave 14)

- **ernie 40g 5702565 leg U**: wave-13 confirmed good (ROCm ragged
  builder engaged) but boot died one phase later still in warmup:
  `KeyError: 'c1a'` at sparse_swa.py build() -> tile_sched
  [_LAYER_TYPE_C1A]. Root cause: trunk's ROCm
  build_tile_scheduler override returns a 3-key dict (swaonly, c4a,
  c128a — the only layer types that existed when it was written);
  upstream added c1a/c2a and its base build() now reads all five.
  Upstream's own ROCm builder has NO override (the base short-circuits
  is_rocm() in its platform guard), so only the Ampere path through
  the trunk override hit the missing key. Fixed in 83937bf83d: extend
  the stub to all five keys (None values; the override exists to skip
  FlashMLA planning for the ragged Triton decode, which never calls
  FlashMLA — deleting it would make Ampere plan FlashMLA metadata on
  SM80 where flashmla isn't available). dsv41 audited: no override,
  no latent bug.

## Stage 1 incident log, cont. (12-13, wave 15)

- **ernie 40g 5702567 leg U**: wave-14 confirmed good (all five
  tile_sched keys resolve) but boot died one phase later, first real
  ragged decode step: `TypeError: dynamic_func() missing 10 required
  positional arguments: 'pm_stride_s', 'pa_stride0', 'pa_stride_s',
  'pa_stride_h', 'cs_stride', 'num_heads', 'FUSE_INV_ROPE', 'NOPE',
  'HALF', 'QUANT_OUT'` at rocm_aiter_mla_sparse.py — the
  `_sparse_attn_decode_reduce_kernel` call inside
  `_rocm_sparse_attn_decode_ragged_triton`. Root cause: the merge kept
  upstream's extended kernel signature (pos/cos_sin/out_scale pointers
  + os/cs strides + FUSE_INV_ROPE/NOPE/HALF/QUANT_OUT constexprs for
  the fused inverse-RoPE + MXFP8-out reduce) but left that ONE call
  site at trunk's 13-positional shape — it sits in the
  non-GFX942 split-K fallback branch that only Ampere executes, so
  trunk never exercised it against the new signature. The other two
  call sites (single-pass path in the same function, and
  _rocm_sparse_attn_decode_triton) were already upstream-correct.
  Fixed in 5d1435d4cf: port upstream's call verbatim — fuse_inv_rope
  pre-checks, out_scale from out_mxfp8, 0 strides for optional
  tensors, ADAPTIVE_SPLITS forwarded from the function parameter.
  On Ampere (inv_rope_positions=None, out_mxfp8=None,
  adaptive_splits=False) the semantics are identical to trunk's
  pre-merge call. Ernie 40g needs one more resubmit; 5702567 leg C
  stable.

## Stage 1 incident log, cont. (12-13, wave 16 — SOLVED)

- **ernie 40g leg U numeric divergence (5702569 onward)**: boots and
  decodes but needles 6/15 vs C 15/15; greedy splits from the first
  generated token; prefill prompt logprobs drift at ALL prompt lengths
  (deterministic, token-content dependent). Long elimination campaign:
  prefix-cache/manager seams, chunk planner, topk/indexer kernels,
  Marlin csrc (KAB 5702667: dense + MoE marlin bit-identical
  pin-vs-trunk), venv (5702716: unified tree under the SLOT venv still
  diverges — the seam is in unified code), rms_norm/rotary/MarlinFP8/
  config bridges — all refuted.
- **Localization (layer-act probe 5702965)**: in-process LLM A/B with
  per-module forward hooks (probe_layeract_mod via
  model_class_overrides; warmup suppressed via pause file). FIRST
  DIVERGENCE: attn layer 0 occurrence 0 (the 29-token prefill); every
  token except position 0 diverges (rel up to 12%), error grows with
  position, per-token norm preserved pre-GEMM — the signature of a
  wrong rotation angle on the rope subspace.
- **Root cause**: upstream moved the attention-output inverse RoPE
  from the o_proj into forward_mqa (split-K decode reduce epilogue +
  rocm_inverse_rope_rows_ settle for prefill rows); the shared ROCm
  _o_proj and the dsv41 copy pass inverse_rope=False accordingly. The
  ernie5_5 HCA mixin has its own inline bf16 o_proj that still called
  rocm_inv_rope_einsum at the default (rotate) — Ernie5_5HCAAmpereAttention
  inherits the settling forward_mqa, so every HCA output row was
  inverse-rotated TWICE. (aiter disabled on CUDA → _wo_a_fp8_weight
  None → fuse_inv_rope True → the settle really runs.) DSA layers use
  a self-contained MLA path — unaffected. glm53 unaffected (glm5next
  classes, not the dsv4 ROCm chain).
- **Fix 1f6b22ebce**: `_attn_output_unrotated` ClassVar on the HCA
  mixin (default False) set True on Ernie5_5HCAAmpereAttention; the
  mixin's rocm_inv_rope_einsum call passes
  `inverse_rope=not self._attn_output_unrotated`.
- Probe artifacts: bench/results/20261212-unified-40g/5702965-layeract
  (b/u npz + gen.json + compare.txt). npz gotchas: np.savez appends
  .npz unless the tmp name already ends with it; engine warmup fires
  forward hooks (~500 records) that differ between trees — the pause
  file aligns occurrence counts.

## Stage 1 verdict: ernie 40g A/B 5702971 — PASS (12-13, post 1f6b22ebce)

- Needles 15/15 both legs (was 6/15 pre-fix). Coherency (fact/arith/
  reason/zh/code/longform) coherent on both legs. Prefill ceilings
  parity (14.2k/32.5k/88.6k vs 14.9k/33.4k/85.1k t/s). Decode conc1
  63 vs 61 t/s, conc32 921 vs 930 t/s. Engines clean, no tracebacks.
- Greedy 3/8 same-seq (C-vs-C floor 7-8/8): residual kernel-numerics
  drift, every diverging output coherent/fluent/on-task, lp dmax ~1.5
  on free-continuation prompts (temp-0 over 160 tok); same accepted
  class as glm53 leg-U drift, and the model serves temp 1.0 in prod.
- conc=8 in 5702971 leg U read ~30 t/s/stream (vs C 44-50): rerun job
  5703027 (same boot, 3 recorded passes) measured 44-50 every pass —
  single-sample noise from staggered temp-1.0 stream lengths. PASS.
- Ernie 40g stage-1 CLOSED. Remaining stage-1: glm53 5702236,
  inkling 5702232, ernie 80g 5702207 (queued).

## Wave 17: stage-3 GH200 boot fixes (12-13, jobs 5703118/29/30/33 → 5703141-44)

- **Launcher (not a seam)**: gh200-legu-launch.py set
  os.environ["PYTHONPATH"] after interpreter start — Python never
  re-reads it, so the in-script `import vllm` hit the venv
  site-packages wheel and the tree assert fired (all four 14:32-14:35
  runs). Fix: `sys.path.insert(0, UNIFIED_ARM)` in-process; the env
  var stays for the execvp'd vllm CLI + children. Post-fix inkling
  leg-U boots: KV 786k tok, 152.8 t/s single-stream decode.
- **Seam (fix 163c99bdf1)**: glm53-w4a8 PP=6 leg-U rank0 died in
  DeepseekV2MoE.__init__ —
  `AttributeError: 'DeepseekV2MoE' object has no attribute
  'is_fused_shared_expert_enabled'`. The SM80 glm53-flash branch
  (8b995e2e38) accidentally reverted upstream #51695's hunk to the
  AMD-only `is_fusion_moe_shared_experts_enabled` instance attr while
  the `fuse_shared_experts=` call site kept the new name; the unify
  merge carried the revert. GH200-only seam — glm53's 630GB weights
  never fit the x86 stage-1 A/B nodes. Fix restores the upstream
  attribute block + both conditionals in deepseek_v2.py.
- **Leg C (not a seam)**: kronos CLI at /misc/home3/.../bin/kronos is
  x86-64; GH200 is aarch64 → "cannot execute binary file". Use
  cli/kronos/target/aarch64-unknown-linux-musl/release/kronos
  (built 12-07 alongside the x86 one).
- qwen4/gh200 leg U blocked on Qwen4Moe naming seam — investigation
  in flight (checkpoint arch Qwen4MoeForConditionalGeneration /
  model_type qwen4_moe + transformers 5.26.0.dev0 vs our pin's
  Qwen4Exp* / transformers 5.23.0). Slot is status=staged (no
  production leg C yet); see qwen4 section when resolved.

## qwen4/gh200 leg U — DEFERRED to next pin bump (12-13)

- Released Qwen4-35B-A3B-FP8 declares arch `Qwen4MoeForConditionalGeneration`
  / model_type `qwen4_moe` (+`qwen4_moe_text`), transformers_version
  5.26.0.dev0. Our pin (ab18334a4, 11-21) and the whole unified tree
  register only `Qwen4Exp*`; fresh upstream main (#71308) adds the alias
  in **#71659 "[Model] Add Qwen4 MoE" (12-05, 95 files, +5437/−836)**:
  registry alias Qwen4MoeForConditionalGeneration → qwen4_exp
  Qwen4ExpForConditionalGeneration, a transformers compat shim in
  vllm/transformers_utils/config.py (rewrites qwen4_moe→qwen4_exp
  model_types in the config dict, so transformers 5.23.0 suffices), NEW
  qsa_nvfp4.py (561 lines — the slot's nvfp4 KV path) + qsa_hisparse.py,
  hc/qsa op rewrites WITH csrc kernel changes (fused_gdn_decode,
  hc_down_silu.cu, hc_up_gate_mix.cu), and new qwen4 parsers/renderers.
- The recipe itself says min_vllm_version 0.36.0, nightly_required: true.
  Our arm leg-U stack's 12 .so's are built from the 11-21 nightly; a
  python-only cherry-pick would call post-#71659 csrc ABIs against old
  .so's. Serving this checkpoint at the current pin = pin bump + arm
  wheel rebuild, not a merge seam. DEFER until the next pin
  consolidation (which the qwen4 recipe requires anyway).
- Slot status: staged — SIF vllm-qwen4-arm64.sif built 12-10 (10.4GB,
  digest-pinned) but smoke submit never passed; no production leg C
  exists to A/B against yet. When the slot is activated it will ride a
  ≥0.36 image and the A/B should happen at that pin's consolidation.
- Weights staged: /hpnobackup2/.../models--Qwen--Qwen4-35B-A3B-FP8
  (33 shards, ~57GB; config carries vision fields — multimodal arch).

## Wave 18: glm53 GH200 round-3 — fused_q fp8 store seam (12-13, 5703146 → 5703203)

- Round 2 (5703146) cleared the DeepseekV2MoE boot error but rank 0 died
  in profile_run: `_fused_q_kernel` Triton compile failure —
  `cannot cast fp8e4nv[constexpr[128]] to <['128'], uint8>` at the
  index_q fp8 store (vllm/models/deepseek_v32/common/kernels.py).
- Root cause is the 659397dcb8 merge itself, not either parent:
  - p1 (ab18334a4 pin): hardware `.to(fp8)` VALUES + TYPED fp8 pointer
    args (compiles on SM90 — production SIF runs this).
  - p2 (all-models-a100, 1323470807): software `_encode_e4m3fn_u8`
    u8 VALUES + uint8-view pointer args (compiles on SM80 — the
    glm53-a100-dcp branch's validated form).
  - merge: `_to_fp8` = encode→**bitcast to typed fp8** values, but kept
    p2's **uint8-view** pointers. Typed value into uint8 pointer needs
    an implicit fp8→uint8 store cast, which Triton's semantic layer
    rejects. Neither parent ever produced this combination, and glm53
    (only deepseek_v32-family model in the A/B set) fits no x86 A100-40g
  node and no earlier GH200 leg-U boot got past model init — so the seam
  compiled nowhere until 5703146.
- Fix (commit **9334ad2c79**, synced to unified-arm): bitcast the fp8
  value to the store pointer's element type at the three fused_q fp8
  store sites (pid2 ql_nope pack, pid0 q_pe pack ×2, pid1 index_q).
  Byte-identical output, legal on every arch incl. SM80, compiles under
  old and new Triton. The norm_rope / indexer cache-write kernels are
  type-matched already (launchers pass typed fp8 views, lines ~614/649).
- **unified-arm .so overlay near-miss**: syncing unified-arm with
  `rsync -a --delete` from worktrees/unified clobbers the 12 aarch64
  .so overlays with the x86 build artifacts (they're gitignored, so
  they live only in the trees). Done once by accident during this wave;
  restored by re-copying the 12 .so's from
  wheels-arm/venv-arm/.../site-packages/vllm (verified AArch64, set
  parity). Rule: after ANY full rsync into unified-arm, re-overlay the
  12 .so's (or rsync with `--exclude='*.so'`). RUNBOOK pitfall added.
- Round 3 submitted as **5703203** (K6n, 6 nodes, PP=6).

### Wave 18 addendum: round-3 follow-up (12-13, 5703203 → 5703204)

- 9334ad2c79 cleared the pid==1 index_q store, but round 3 (5703203)
  failed one step earlier in the same kernel's pid==2 branch:
  `ValueError: Cannot bitcast data-type of size 8 to ... 16` — the new
  fp8→element_ty bitcast against a **bf16** mqa_q_fp8_ptr.
- Mechanism (explains round 2 too): with QUANTIZE_MQA=False (FlashMLA
  sparse, bf16 query — glm53 GH200) the caller passes the bf16 q_pe
  placeholder as mqa_q_fp8_ptr, and Triton does NOT statically prune
  `if not QUANTIZE_MQA: return` (unlike the direct `if QUANTIZE_MQA:`
  in pid==0, which does prune) — the dead pack store still compiles
  against the placeholder. In round 2 it compiled as a numeric
  fp8→bf16 cast (harmless dead code); the bitcast made it an illegal
  8→16.
- Fix **67620344d8**: always pass a uint8 view for mqa_q_fp8_arg
  (byte view of the bf16 placeholder when not quantizing; never
  written, pid==2 returns at runtime) so every compiled path has an
  8-bit element type. Round 4 = 5703204.
- Triton pruning asymmetry is now a known trap for this file: negated
  constexpr guards (`if not X: return`) keep downstream code in the
  compile — any store in such a region must type-check against the
  placeholder actually passed, not just the live-path types.

### Wave 19: glm53 GH200 round-4/5 leg-U stall — first-launch module load (12-13, 5703204/5703290)

- Round 4 (5703204) booted fully healthy for the first time but died on
  the first probe request: `TimeoutError: RPC call to sample_tokens
  timed out` exactly 300 s in. Round 5 (5703290) reproduced it with a
  py-spy stall watchdog (dumps at +90/150/240 s, SIGABRT-faulthandler
  at +260 s) added to pbs/gh200-unified-ab.pbs.
- py-spy verdict: ranks 1–4 (all non-last PP ranks) blocked for 240+ s
  inside `CompiledKernel._init_handles` → Triton `loadBinary` → CUDA
  driver module load (`cuModuleLoadData`), on the FIRST launch of
  `_post_update_kernel` (v1/worker/gpu/input_batch.py) during the first
  real decode step. Rank 5 (last) had finished sample_tokens but its
  AsyncOutput copy-event never fired; the engine only waits on
  rank-5 responses (output_rank = last PP rank), so its 300 s dequeue
  timeout killed the engine.
- Why only non-last ranks: they first run post_update when consuming a
  received sampled-token slot pp_size steps after scheduling — no
  warmup step reaches it, so the first compile+module load lands mid-
  inference. The last rank fires the kernel during warmup (its own
  sampling path), loads the module at boot, and proceeds fine; single-
  GPU models (qwen38/inkling leg U) likewise pass. A standalone repro
  (glm53/debug/repro_post_update.py, 5703303) compiles + loads in 4 s,
  so the block is specific to loading during the first inference step,
  not the kernel or venv.
- Fix: `_warm_pp_post_update()` in v1/worker/gpu/warmup.py — warm the
  exact serving specialization at boot (all-(-1) idx_mapping keeps the
  launch side-effect-free; real req_states tensors pin dtypes/strides).
  Round 6 = next submit of pbs/gh200-unified-ab.pbs.
- Residual risk (open): the underlying cuModuleLoadData-during-first-
  inference block is not root-caused (GIL released inside loadBinary;
  could not split cuModuleLoadData from the attribute calls). ANY
  other kernel that first launches during inference on a non-last PP
  rank can hit the same block. Watch jit_monitor warnings on PP serves.

### Stage-3 verdicts so far (GH200, K6n)

- inkling2-mini gh200: **PASS** (C-vs-U tokens ALL SAME, worst
  |dlogprob| 0.0000).
- qwen38 gh200 + gh200swift: **PASS** (5703304/5703305; tokens ALL
  SAME, gen |dlogprob| ≤ 0.0014). Prefill echo-logprobs drift on the
  1701-token prompt (mean ~0.11, 41/1725 positions >1 nat, max ~16–19)
  — expected cross-version delta (leg C = production v0.31.0 image,
  leg U = 0.32.0rc1.dev3102); scattered, non-growing, greedy outputs
  identical, C-vs-C deterministic at 0.0000. chunk_cross (~1900 tok)
  skipped: the production image leaves ~1.6 GiB free and the echo-
  logprobs log_softmax needs 2.9 GiB → engine OOM death (baseline
  fragility, not a candidate regression; PP_PROBE_PROMPTS subset added
  to bench/pp_probe.py).
- glm53 PP=6: leg C stable across rounds (48.2–48.5 t/s decode, KV
  968,768 tok / 3.70x @262k, C-vs-C noise 0.0004–0.0007); leg U
  pending round 6 after the wave-19 warm fix. Leg-U KV is 441k tok /
  1.68x — half of leg C — worth investigating after the hang is fixed.
- qwen4 gh200: DEFERRED to next pin bump (upstream #71659).

## Wave 20: warm-fix specialization mismatch (12-13, 5703307)

Round 6 STILL stalled on leg U's first real request — but this time with
a smoking gun: `jit_monitor` warned "Triton kernel JIT compilation
during inference: _post_update_kernel" at the exact first-inference
timestamp, and py-spy again showed ranks 0–4 in
`CompiledKernel._init_handles` (rank 5 unblocked; my stall watchdog
SIGABRT'd rank 5 at +260 s, killing the engine before the ~300 s module
load completed). Diagnosis: the wave-19 warm launched a Triton
specialization serving never runs. Two cache-key mismatches vs the real
`postprocess_sampled` call:

1. `draft_tokens_out`: postprocess_sampled passes
   `self.req_states.draft_tokens` UNCONDITIONALLY (a real tensor even
   with no spec decode); the warm passed None. Triton keys pointer
   params on None-vs-tensor.
2. `num_rejected` alignment: serving builds num_sampled/num_rejected as
   `combined.unbind(dim=0)` of one [2, num_reqs] int32 buffer, so
   num_rejected's data_ptr sits at offset num_reqs*4 — its 16-byte
   divisibility (in the Triton key) varies with batch size. The warm's
   fresh torch.zeros was always aligned.

Fix 6bd494640a: warm the serving construction verbatim — torch.empty
combined + unbind at n=1 (num_rejected unaligned) and n=4 (aligned),
draft_tokens_out = req_states.draft_tokens. num_sampled=0 keeps every
store behind its guard; -1 idx rows filtered anyway. Round 7 validates.

Lesson (generalizes wave 18's pruning asymmetry): warming a Triton
kernel requires arg-for-arg fidelity — None-vs-tensor per pointer param,
slice offsets (alignment class), and int arg divisibility are all part
of the cache key. A warm that "runs the same kernel" can compile a
variant the serving path never launches, and jit_monitor (warn mode) is
the cheap detector: it fired within the first second of the first
request.

Round-6 side observations, carried forward:
- Leg-U KV 441,152 tok vs leg C 968,768 is NOT a memory-budget delta:
  both legs leave ~23 GiB for KV on rank 0 (weights+non-torch 61.4 vs
  61.6 GiB). Leg U (0.32.0rc1) uses the new extensible KV cache sizing
  ("Memory after warmup ... Torch may reserve up to 73.95 GiB" +
  "Extended KV cache to 6893 blocks") and commits less up front.
  Investigate whether it grows to parity under load; if it's a policy
  change, capacity parity needs a config knob (--kv-cache-memory hint
  is printed in the logs).
- expandable_segments OOM-mapping warnings during weight load on every
  rank (map 20 MiB, free 12 MiB) — benign (allocator retry) but noisy;
  comes with expandable_segments on the 95 GiB GH200 with 0.9 util.

## Wave 21 (12-13): static-PP static irecv row-count mismatch — root cause of the all-idle deadlock

Round 7 (job 5703319) validated the wave-20 fix — jit_monitor stayed
silent, the kernel warm held — but leg U STILL hung at the first real
request with a NEW signature: every CPU thread idle. Ranks 0-4 parked
in worker_busy_loop (MessageQueue.dequeue) / EngineCore in
collective_rpc.get_response; last rank's WorkerAsyncOutputCopy active
in AsyncOutput.get_output -> copy_event.synchronize. Pure GPU-side /
NCCL deadlock, no recompile, no module loading.

Root cause (static analysis, commit 3e3a8a9470): upstream #66465
(3f4fbd6fc9, "Support different CUDA graph padding across pipeline
stages") — merged in the new base AFTER the static-PP design was
written — slices the non-last-rank send to
`[: input_batch.num_tokens]` (unpadded rows; each stage pads for its
own CUDA graphs). The static-PP receiver still sized its irecvs by
`input_batch.num_tokens_after_padding` and its comment asserted the
sender's rows "equal it by symmetric dispatch (same captured graph
buckets on every rank)" — exactly the assumption #66465 deleted. On
any decode step whose graph bucket pads (batch_desc.num_tokens >
num_tokens), the sender isends N rows while the receiver irecvs N_pad
rows: mismatched NCCL counts, both sides wait forever, CPUs idle.

Why "first request": step 1 (prefill) uses the shape-adaptive
handshake send/receive (metadata carries actual shapes), so it
survives; the hang lands on the FIRST DECODE STEP. Leg C never hangs
because the overlay base predates #66465 — its sender still sends
padded rows, matching its padded irecvs.

Fix: size the static irecvs by `input_batch.num_tokens` (identical on
every rank — same scheduler output; the same property the
[:num_tokens] copy loop already relies on). Only the transport row
count changed; the model_inputs slice keeps the padded count.

Lesson: the static-PP design has an implicit CONTRACT — sender row
count == receiver irecv row count — documented only in a comment on
the receive side. Any upstream change to what the sender sends
(padding policy, slicing, positions relay) silently breaks it, and
the failure mode is a hang, not an error. When re-porting onto a new
base, grep the base for changes to the send-side return path
(`is not self.is_last_pp_rank` -> `return ... IntermediateTensors`)
before trusting receive-side sizing comments.

## Wave 22 / stage-3 glm53 PP=6 GH200 — VERDICT: PASS (12-13, round 9 = 5703448)

Round 9 validated the KV-parity fix (485656007d: LEGU_NO_GMU=1 strips
the explicit 0.9 utilization for leg U only — upstream 0.32's
extensible KV sizing measures free memory AFTER warmup, so an explicit
utilization < 1.0 caps the cache below what the measurement allows;
the ~3.6 GiB unreturnable torch reservation from the heavier 0.32
warmup counts as non-KV, halving rank 5's budget). Results:

- KV capacity parity: U 943,040 tok / 3.60x @262k vs C 968,768 /
  3.70x (−2.6%). Measured sizing gave rank 5 ~7.9 GiB as predicted.
  Config consequence for stage-4: the glm53 GH200 slots must DROP the
  explicit gpu-memory-utilization when moving to the unified base
  (trunk's 0.92 default and the toml's 0.90 are both estimate-era
  knobs; upstream logs its own guidance to leave it unset).
- Decode: U 46.92 vs C 48.18 t/s median (−2.6%; round 8 was 47.00 vs
  48.58, −3.3% — consistent). Leg C already carries static PP's +53%.
- Full battery clean, zero watchdog events, both legs tore down.

Greedy drift adjudication (corrects the round-8 note): the harness
runs ONE C-vs-U compare (pass1) + C-vs-C noise — round 8's "pass1
ALL SAME / pass2 diverged" was a misread of the block ordering (the
per-prompt DIFF table prints above its own summary line). Both rounds
8 and 9 show the SAME deterministic divergence, byte-identical stats:
short DIFF@19, code DIFF@16 (absolute positions; flips at gen tok 14
and 3), sw_cross/chunk_cross token-identical with prompt drift
≤0.017 over 4,555 positions. U-vs-U and C-vs-C same-boot: ALL SAME.
So it is a deterministic cross-version numerics delta, not MTP3
boot nondeterminism:
- code prompt (13 tok): isolated 1.05/1.21-nat spikes at prompt
  positions 1 and 12; middle positions ~0.01–0.16. Isolated,
  content-dependent spikes — NOT position-growing accumulation
  (ernie's rejected wave-16 bug drifted at ALL prompt lengths and
  grew with position; long prompts here are clean).
- Both legs' diverging outputs are coherent and on-task ("capital of
  France → Paris" then a free-continuation branch; two valid
  fibonacci implementations). Same accepted class as x86 stage-1
  glm53 (6/8 prompts diverged there — worse than 2/4 here) and
  qwen38 gh200 (prefill drift max 16–19 nats, greedy identical).
  Model serves temp 1.0 in prod; greedy near-ties are not a prod
  contract.

### Stage-3 final scorecard (GH200, K6n — goal complete)

- glm53 PP=6 (glm53-w4a8): **PASS** (this wave).
- inkling2-mini gh200: **PASS** (C-vs-U ALL SAME, worst |dlp| 0.0000).
- qwen38 gh200 + gh200swift: **PASS** (both slots, 5703304/5703305).
- qwen4 gh200: **DEFERRED** to next pin bump (upstream #71659; no
  production leg C exists yet — slot is staged, not a regression).

glm53 branch state at verdict: fixes 163c99bdf1 (fuse_shared_experts
attr), 38af6facdf (triton_mla_sparse signature), 0e75dd66db (KDA
gate plumbing), 4e0be8bdb9 (align_blocks_to_rows), dac500cf90
(indexer varlen else), 9baffabddc (kpool SM80 fallback),
3e3a8a9470 (static-PP irecv row count), 6bd494640a (post_update
warm fidelity), 485656007d (leg-U harness KV parity) — all
GPU-validated on GH200 PP=6.

## Wave 23: glm53 GH200 decode −2.6% — profiler attribution (12-13, job 5703492)

Torch-profiler A/B (eager + torch profiler both legs, 128-token greedy
decode window, traces in compute/glm53/profiles/20261213-gh200-prof/).
Per-rank ex-NCCL GPU compute per decode step: U 3.54–4.29 ms vs C
3.27–3.99; every rank +0.18..+0.31, critical rank 5 (LM head) +0.31.
Step time in serial PP is set by the slowest rank, so this accounts for
roughly the observed 0.56 ms/step graph-mode gap (46.92 vs 48.18 t/s).

Kernel-level (renamed kernels = same GEMM across versions):
- **Primary (root cause)**: the five dense fp8 projection GEMMs
  (6144x16384, 16384x2048, 4096x6144, 2624x6144, 6144x2048; 78 layer
  calls x 128 steps) run 10–35% slower per call in leg U:
  U = deep_gemm::sm90_fp8_gemm_1d2d_impl (newer deep_gemm vendored in
  the ab18334a4 nightly wheel) vs C = deep_gemm::fp8_gemm_kernel_swapAB
  (older deep_gemm in the v0.31 SIF). The swapAB kernel NO LONGER
  EXISTS in the new deep_gemm .so (SM90 has only 1d2d + 1d1d) —
  removed upstream, not mis-selected. Net +0.80 ms/step summed over
  ranks.
- **Secondary, coupled**: activation-quant kernel swap — U runs vllm's
  per_token_group_quant_8bit_register (2.5 µs/call, n=52,608; the
  layout the 1d2d GEMM consumes) where C runs tensorrt_llm
  fp8_blockscale_gemm::scale_1x128 (1.5 µs/call) → +0.40 ms/step
  summed; dynamic_per_token_scaled_fp8_quant +0.22 more.
- Parity: MLA sparse decode kernels (renamed legacy::sm90 vs sm90,
  within 1%), flash_fwd_mla_combine, cutlass MoE group GEMM (~1%),
  nvjet, norms. U better on get_mla_metadata (C calls it 12x more).
- Eager-mode inversion explained: U's window was 14 s vs C's 23 s —
  v0.31 eager CPU launch overhead is far higher and dominates eager
  steps; CUDA graphs hide it in production, exposing only the GPU
  compute delta. The regression is GPU-real, not CPU.
- Residual ~0.2 ms/step of the 0.56 unattributed (likely 0.32
  CPU-side per-step scheduler overhead; not measurable in this eager
  profile).

Options (not yet chosen): (a) next pin bump may fix for free — the
1d2d kernel is under active upstream development, same timing as the
qwen4 #71659 deferral; (b) cheap A/B: VLLM_USE_DEEP_GEMM=0 on this
slot (dense fp8 falls back to cutlass scaled_mm; effects on decode
AND prefill unknown); (c) port swapAB back into the vendored deep_gemm
(heavy: CUDA + aarch64 rebuild); (d) MTP1/MTP3 on the GH200 slot
(checkpoint ships num_nextn_predict_layers=1) — parked per user
decision 12-13. Prefill unaffected by this finding (1d2d is a
skinny-M decode issue; the x86 prefill regression is the un-ported
hctriton overlay, separate).

## Wave 24: VLLM_USE_DEEP_GEMM=0 cheap A/B — NO-GO (12-13, job 5703644)

The wave-23 follow-up A/B (harness variant gh200-unified-ab-nodg.pbs;
leg U boots with VLLM_USE_DEEP_GEMM=0, dense fp8 projections fall back
from deep_gemm 1d2d to cutlass scaled_mm; MoE flag untouched). Results
in bench/results/20261213-gh200-ab-nodg/:
- Decode: U-nodg 47.17 vs C 48.60 t/s = −2.9% (round-9 U-dg was
  46.92 vs 48.18 = −2.6%). The gap does NOT recover — the cutlass
  fallback costs about what 1d2d costs. The regression is only
  recoverable via the deep_gemm library itself (pin bump restoring a
  faster SM90 skinny-M fp8 path, or porting swapAB back).
- KV capacity: 943,040 tok / 3.60x — unchanged (LEGU_NO_GMU carried).
- Coherence: same divergence class as wave 22 (short/code DIFF, long
  prompts token-identical) but slightly wider prompt-side drift
  (code max|dlp| 1.64 vs 1.21; sw_cross/chunk_cross prompt drift
  0.54/0.39 vs 0.012/0.017 — the fallback changes quant layouts).
- Verdict: do NOT use VLLM_USE_DEEP_GEMM=0 on the glm53 GH200 slot.
  Stage 4 rides the wave-22 config (deep_gemm on, no explicit
  gpu-memory-utilization) with the −2.6% decode delta documented.

## Wave 25: VLLM_PP_LAYER_PARTITION=14,13,13,13,13,12 — ADOPT (12-13, 5703647)

User-proposed rebalance, tested on BOTH legs (deployment-level change,
not a branch change): one layer off rank 5 (head rank, KV-binding) onto
rank 0 (holds the 3-layer dense prefix, ~14 GiB slack; contiguity forces
rank 0 to absorb it). Results vs round 9, per pre-registered predictions:

- KV tokens: U 943,040 → 1,054,912 (+11.9%, 4.02x @262k) — PREDICTED
  (+10-12%, binding rank 5 → 1-4) ✓. C 968,768 → 1,177,024 (+21.5%,
  4.49x) — trunk's estimate-based sizing had more mid-rank slack than
  the extensible measured path, so leg C gains more.
- Conc-1 decode: U 46.90 vs 46.92, C 48.64 vs 48.18 — UNCHANGED,
  PREDICTED ✓. Serial PP is sum-bound (autoregressive feedback makes
  step N+1 wait on rank 5's exit at any concurrency); the proposal's
  +5-6% conc-32 mechanism (max-bound model) does not apply to this
  pipeline. Layer rebalance is KV-only.
- Conc-32 aggregate (new phase, bench/conc_speed.py): U 364 vs C 328
  tok/s (+11% U). First conc-32 datapoint for this shape; the U-vs-C
  gap at saturation is NEW information (candidates: extensible cache
  lazy commit/layout, 0.32 batch scheduler). Needs a same-partition
  repeat before leaning on it.
- Correctness: probes clean both legs; C-vs-U drift the SAME accepted
  deterministic class as round 9 (short/code near-ties, long prompts
  token-identical at ≤0.009 — slightly LOWER than round 9's ≤0.017).
- Boundary at 14 lands on a full indexer (layer 14 has one): rank 0
  table shows layers [0-13] MLA + indexers [0-2,6,10] — share-group
  straddle harmless, as with the old boundary at 13.

VERDICT: adopt for production glm53-w4a8 (both trunk today and unified
at cutover) — +12-22% KV capacity at 262k context for zero cost and no
t/s change. Config: add VLLM_PP_LAYER_PARTITION=14,13,13,13,13,12 to
the slot's [container].env (glm53-w4a8-lp.toml is the staged variant;
fold into glm53-w4a8.toml at next serve restart). Harness retained:
pbs/gh200-unified-ab-lp.pbs.

## Wave 26 (2026-12-14): MTP2/MTP3 A/B on glm53 GH200 PP=6 — latency NO / throughput YES

Job 5703794 (`compute/glm53/pbs/gh200-mtp-ab.pbs`), three legs on
unified-arm via gh200-legu-launch.py (LEGU_NO_GMU), all with static-PP +
VLLM_PP_LAYER_PARTITION=14,13,13,13,13,12 + fp8_ds_mla KV. The W4A8
checkpoint ships the nextn layer quantized (layer 78, 2337 entries;
glm_moe_dsa -> DeepseekV32MTPModel, n_predict=1, index_share honored).
Results in `compute/glm53/bench/results/20261213-gh200-mtp/`:

| leg | conc-1 decode | conc-32 agg | accept len | KV tokens |
|-----|---------------|------------|-----------|-----------|
| control | 46.90 t/s | 407 t/s (12.8/stream) | — | 1,054,912 (4.02x) |
| MTP2 | 34.37 t/s (−27%) | 592 t/s (+46%, 19.7/stream) | 2.48/3 | 600,960 (2.29x) |
| MTP3 | 31.11 t/s (−34%) | 588 t/s (+45%, 19.6/stream) | 2.93/4 | 585,024 (2.23x) |

- Greedy exactness gate PASS: tokens ALL SAME M-vs-P both depths
  (worst |dlogprob| 0.0004/0.0005 = P-vs-P noise). Static-PP x
  spec-decode forwards coexist correctly.
- Single-stream loss is structural: MTP2 step ~72 ms vs 21.3 plain (the
  k+1-token verify pass through 6 serial stages + draft scheduling),
  vs the 2.48x token multiplier — the inverse of the A100 TP8 result
  where no PP serialization exists. MTP on PP deployments is a
  throughput lever only.
- MTP3 adds nothing over MTP2 at saturation; depth 2 is the setting.
- KV cost severe: −43% (draft pre-allocation).
- Not productionized; `glm53-w4a8-mtp2.toml` kept as the validated
  profile if a saturation-routed slot is wanted later.

## Wave 27 (2026-12-14): overlay-hctriton ported in-tree — stage-4 prefill blocker CLEARED

Commit `026851035d` ("mhc: port the SM80 split-k Triton hc_prenorm GEMM
in-tree"): the glm53-flash production A100 overlay (never committed to
any branch, source of unified's −9% prefill / −9% rag deficits vs the
overlay-equipped SIF) is now first-class code in the unified tree.

- `kernels/mhc/tilelang.py`: verbatim `_hc_prenorm_triton_splitk`
  kernel (tf32x3 tl.dot, split-k partials) + `_hc_prenorm_triton_splits`
  heuristic (S=32 if T<4096 else 16; only T>=32, n_out<=32,
  hc_hidden_size % (S*64)==0; else 1) + cc>=8 gate, dispatched inside
  `_hc_prenorm_gemm_outputs` for the non-deep_gemm multi-stream path —
  the single graft point since glm5next routes only non-delayed ops.
- `kernels/mhc/tilelang_kernels.py`: `MhcPreBigFuseTileLangKernel.
  get_warmup_keys` gained `extra_n_splits` (WarmupChoices) so the
  epilogue compiles n_splits=16/32 keys at registration (mirrors
  upstream dsv41 `ampere_projection_splits`); glm5next warmup
  registration passes `hc_prenorm_triton_split_choices()` on SM80.
- Kernel gate (job 5703751, `compute/glm53-flash/bench/results/
  20261213-hctriton-port/probe.log`): gemm/sqrsum rel-err <=1.1e-06/
  1.8e-07 at T in {32,256,2048,4096,8192}; full mhc_pre post/comb
  <=5.4e-07, layer bf16 2-ULP class (1.56e-02); Triton-vs-TileLang
  1.78-1.81x on the full op at prefill sizes. TileLang fallback leg
  (upstream HcPrenormGemmTileLangKernel asserts) clean at all sizes.
- Full A/B (job 5703791, `compute/glm53-flash/bench/results/
  20261212-unified-40g/5703791`, unified @ 026851035d vs production
  SIF + overlay bind): prefill16k c16 U-vs-C 0% (was −9.4%), rag c64
  +0.6% (was −8.8%); decode unchanged (U's pre-existing +17-35% lead
  over the LMcache-laden leg C, same as 5702548); coherence 13/13
  both legs; zero errors.
- Synced per-file to unified-arm (no rsync --delete; .so files).

VERDICT: stage-4 A100 gate PASS. The unified tree now matches the
overlay-equipped production image on every bench axis; the SM80
prefill/rag regressions are closed by in-tree code. Next stage-4
steps: arm64 release image (blocked on k6-li2 SSH), rebuild SIFs,
flip slots (drop static-PP binds + explicit gpu-memory-utilization),
retire glm53-pp / park all-models-a100.

## Wave 28 (2026-12-14): qwen4 GH200 A/B — the last deferred slot, PASS with pin-bump debts

The qwen4 deferral was overturned: its premises were stale by 12-14
(leg C live as job 5703592 since 12-13, SIF built, toml active; the
pin ab18334a4f already carries the full Qwen4Exp implementation).
Upstream #71659's core delta for serving Qwen/Qwen4-35B-A3B-FP8 is a
naming shim, backported python-only as unified 247d31c05f:

- `transformers_utils/config.py`: qwen4_moe adapter rewriting
  text/vision sub-config model_types to qwen4_exp_* and loading via
  `Qwen4ExpConfig.from_dict`
- `registry.py`: Qwen4MoeForConditionalGeneration ->
  vllm.models.qwen4_exp.Qwen4ExpForConditionalGeneration alias

Two seams found at boot (both worked around, both real pin-bump
debts, neither a merge regression):

1. Parser names (`--tool-call-parser/--reasoning-parser qwen4`) are
   post-pin; skipped for leg U via LEGU_SKIP_PARSERS in the launcher
   (inference repo e99a39b559). pp_probe is completions-only, so no
   measured quantity is affected. Leg C keeps its parsers.
2. nvfp4 main KV cache for QSA is a multi-commit post-pin evolution
   (#71659 -> #70349 -> #72087 -> #73459, ops/qsa_nvfp4*.py) — heavy
   to port. Leg U runs fp8 KV via LEGU_KV_DTYPE (inference repo
   7efae8c670); checkpoint declares no kv_cache_scheme so both QSA
   guards pass.

A/B (job 5703872, K6n, results `compute/qwen4/bench/results/
20261213-gh200-unified/`): both legs healthy, full battery, zero
errors.

- Tokens: 3/4 families SAME; short DIFF@10 (near-tie flip; C-vs-C
  noise floor ALL SAME <=0.0023).
- Prompt logprob drift: means 0.0027 (sw_cross) / 0.0010
  (chunk_cross) — SMALLER than qwen38's accepted cross-version class
  (~0.11); isolated max spikes <=0.55 (short positions + the
  fp8-vs-nvfp4 KV-quant delta).
- Decode speed: U 170.6 vs C 176.8 tok/s (-3.5%) — NOT
  leg-comparable (fp8 vs nvfp4 KV bandwidth).
- KV capacity: U 3.19M tok (3.04x @1M) vs C 8.07M (7.70x) — NOT
  leg-comparable (4-bit vs 8-bit KV; expected 2.5x).

VERDICT: qwen4 GH200 A/B PASS. The model code path (config load,
layer build, prefill/decode, logprob parity at drift means well
under the accepted class) is sound on the unified branch. Debts for
the next pin bump (free with #71659+): qwen4 parser names, nvfp4
QSA KV. STAGE-3 GH200 SET COMPLETE: glm53 PP=6, inkling2-mini,
qwen38 both slots, qwen4 — every GH200-served model now has a
unified-branch A/B.

INCIDENT (same night): unified-arm's 12 aarch64 .so overlays were
clobbered by an x86 `cp -p` at 00:11:56 (actor unknown; mtime
preserved so it looked untouched — ctime exposed it; glm53 MTP legs
at 00:04 still booted, so the window was ~30 min). Detected via
5703867 leg-U ImportError on vllm._C_stable_libtorch. Fixed by
re-extracting the 12 .so's from the aarch64 wheel
(wheels-arm/vllm-0.34.0rc1.dev1125+gab18334a4-...aarch64.whl), all
verified `file` aarch64. Guard: never copy .so's between the unified
(x86) and unified-arm (aarch64) trees; on an ELF arch error check
`file` + ctime, not mtime.

## Wave 29: uv-based leg-U venvs (12-14, 5704138)

- Replaced the ad-hoc pip-built aarch64 leg-U interpreter with a
  reproducible uv venv: `wheels-arm/venv-arm-uv`, built ON a K6n node
  (PBS has the only aarch64 exec) by
  `compute/glm53/pbs/gh200-uvvenv-arm.pbs` (job 5704138, rc=0).
  - uv for the node: aarch64 uv 0.13.15 staged at `wheels-arm/bin/uv`
    — cross-fetched from PyPI on the login node with the x86 uv
    (`uv pip install --target ... --python-platform
    aarch64-unknown-linux-gnu --python-version 3.12 uv`; the login
    uv is x86-64 and cannot exec on K6n, which is why the 12-13
    venv build fell back to pip).
  - Pin set: `wheels-arm/requirements-arm.txt` — 198 name==version
    pairs frozen from the proven pip venv-arm's dist-infos; verified
    every pin matches a wheel in wheels-arm/deps or the pin wheel root
    BEFORE the job (full offline resolution, no egress needed on the
    node). vllm stays installed in site-packages (dist metadata +
    platform detection, 5703116 lesson) — requirements include it.
  - Validation: uv freeze vs requirements diff = only an extra
    setuptools (dependency pull, nothing missing); PYTHONPATH import
    assert against unified-arm passed (0.32.0rc1.dev3102+gab18334a4);
    .so ctime guard clean; inkling2-mini/gh200 serve smoke via
    `gh200-legu-launch.py` with the new LEGU_VENV env knob — healthy
    in 190 s, 786,183 tok KV (3.00x @262k, matches the wave-27 leg),
    coherent completion, clean shutdown.
- x86 counterpart (no change needed): `compute/inkling2-mini/.venv`
  was already a uv venv (stage 1); verified 12-14 that it still
  resolves the unified tree under PYTHONPATH. Frozen for
  documentation to `wheels-arm/requirements-x86.txt` (203 pins;
  CAVEAT in header: egress-built incl sdist llguidance, editable
  installs worktrees/inkling2mini — documentation, not an offline
  recipe).
- Compute-repo commit 2c200963fe (LEGU_VENV knob in
  gh200-legu-launch.py + the build/smoke job). Two venvs are required
  by arch (aarch64 vs x86-64 ELF); the arm one is the new artifact.
- Pin-bump payoff: wheel swap becomes
  `wheels-arm/bin/uv pip install --no-index --find-links ... -r
  requirements-arm.txt <new pin wheel>` — no pip-resolution
  archaeology.
