# Backward-Compatible OmniXPU Architecture and Evolution Plan

**Scope:** Intel LLM Scaler Omni, `omni_xpu_kernel`, ComfyUI integration, and Intel XPU GPUs.  
**Reference date:** November 25, 2026.  
**Development repository:** [`wildersa/llm-scaler`](https://github.com/wildersa/llm-scaler).  
**Initial investigation case:** MiniMax H3, Arc Pro B70, Windows, 243-frame video generation.

## 1. Executive conclusion

The current Intel LLM Scaler Omni architecture already provides appropriate separation between native kernels, generic operator dispatch, dynamic memory management, and ComfyUI integration. The evolution strategy should preserve these boundaries, leverage existing hardware policies and specialization mechanisms, and introduce new implementations only when evidence demonstrates a benefit or a need for a fix.

The objective is to improve the performance, stability, and memory efficiency of `omni_xpu_kernel` while maintaining compatibility with currently functional models, versions, and platforms. MiniMax H3 is a demanding initial workload, not the architectural limit of the solution. Improvements should benefit any consumers satisfying the same execution contracts.

The distribution currently in use was identified as a `0.2.0b3` wheel, Torch 2.13/XPU, targeting BMG, based on LLM Scaler revision `1101fd71e10757e90bb6aae0eddbe1aea6317bb3`. The reference upstream tree declares `0.2.0b4` and includes significant developments in the CUTE backend, sparse attention, and GPU policies. The first intervention should establish a reproducible baseline across these two revisions rather than modify the kernel. `main` is a moving target: record and pin the SHA actually selected.

The observed result of approximately **101.8 s per denoising iteration for 243 frames** motivates the investigation. It does not establish Sol-Attn as the main bottleneck. Dense attention, sparse preparation and routing, quantized GEMMs, layout conversions, allocation, residency, synchronization, and GPU queue gaps are candidates that must be measured separately.

The technical strategy is to:

1. Audit the fork, upstream, and available tests; preserve the functional environment.
2. Rebuild and validate revision b4 in the same environment, isolating the kernel variable.
3. Profile the actual workflow and identify the predominant operators, contracts, and bottlenecks.
4. Create a minimal replay and A/B comparison workbench, reusing upstream infrastructure.
5. Explore existing tuning parameters before modifying C++/SYCL.
6. Introduce internal kernel variants only when supported by evidence, preserving the reference implementations.
7. Validate end-to-end gains, numerical correctness, stability, and backward compatibility before promoting any variant.

There is no initial justification for creating an H3-exclusive executor, replacing Comfy Kitchen, abandoning PyTorch, completely rewriting Sol-Attn, or migrating the ABI. These initiatives would increase the maintenance surface without a demonstrated benefit.

## 2. Objectives, requirements, and limits

### 2.1 Objectives

- Reduce generation time and cost per iteration, prioritizing the components with the greatest actual impact.
- Reduce unnecessary materializations, transfers, and allocations where identified.
- Improve XMX/DPAS utilization, occupancy, and memory efficiency according to the profile of each operation.
- Keep existing paths available and enable rollback through configuration or artifacts.
- Preserve operators' numerical and semantic contracts, including sparse attention controls.
- Keep development close to upstream, with small, testable, potentially upstreamable patches.
- Incrementally build the ability to compare kernels and detect regressions across future releases.

### 2.2 Scope and evidence criteria

| Classification | Meaning | Use in implementation |
|---|---|---|
| Architectural fact | Behavior or interface identified in the reference code/documentation revision | Confirm in the revision actually compiled |
| External report | Measurement, failure, or fix observed in another environment | Reproduce locally before porting fixes |
| Performance hypothesis | Plausible explanation or analytical estimate | Validate through profiling and controlled experiments |
| Architectural decision | Implementation and governance guideline | Apply subject to acceptance gates |
| Experimental result | Reproducible measurement in the target environment | Use to promote, reject, or revise a change |

The 101.8 s/it baseline does not yet have a per-operator time breakdown in this plan. No percentage improvement target is defined a priori. Compatibility is a verifiable engineering requirement for the contracts covered by tests, not an absolute guarantee for every possible combination of hardware, drivers, and software.

## 3. Current OmniXPU ecosystem architecture

### 3.1 Responsibility boundaries

```mermaid
flowchart TD
    UI[Upstream ComfyUI: models and workflows]
    AD[ComfyUI-OmniXPU: residual adapters]
    CK[Comfy Kitchen: schemas, registry and dispatch]
    CX[comfy-kitchen-xpu: XPU provider]
    AM[comfy-aimdo-xpu: memory provider]
    K[omni_xpu_kernel: wrappers and native operators]
    N[CUTE / SYCL-TLA / ESIMD / oneDNN]
    T[PyTorch XPU: tensors, streams and allocator]
    R[SYCL / Unified Runtime / Level Zero]
    GPU[Intel XPU driver and GPU]
    UI --> CK --> CX --> K --> N --> R --> GPU
    T -.->|tensors, stream and allocator| K
    T --> R
    UI --> AD
    AD --> CK
    AD --> K
    UI --> AM
    AM --> T
    AM --> R
```

The diagram represents responsibilities and logical dependencies, not a mandatory call sequence. The kernel consumes PyTorch XPU tensors, allocator, and stream; native paths dispatch work through the SYCL/UR/Level Zero runtime without returning to PyTorch as a mandatory execution stage. AIMDO operates alongside kernel execution; it is not an attention or GEMM computation stage.

| Component | Responsibility | Intervention boundary |
|---|---|---|
| Upstream ComfyUI | Model architecture, workflow, input preparation, attention policy, and memory integration | Preserve a clean checkout; fix only application-level issues here |
| ComfyUI-OmniXPU | Adapt remaining integration points not covered by Kitchen and apply opt-in compatibility measures | Avoid duplicating generic operators or creating preventive patches |
| Comfy Kitchen | APIs, schemas, registry, constraints, and backend selection policy | Preserve the public contract |
| `comfy-kitchen-xpu` | Provider that advertises actually available capabilities, validates the companion wheel, and forwards operations to the kernel | Change only when adaptation or integration requires it |
| `comfy-aimdo-xpu` | DynamicVRAM, residency, virtualization, and interaction with the XPU allocator/runtime | Handle separately from kernel optimizations |
| `omni_xpu_kernel` | Native operators, hardware specializations, layouts, internal dispatch, and SYCL/C++ implementations | Primary development scope |
| SYCL-TLA / ESIMD / oneDNN | Matrix and vector primitives, and GEMMs | Reuse abstractions and keep revisions pinned |
| PyTorch XPU / UR / Level Zero | Tensors, queues, synchronization, allocation, and device execution | Respect ownership, streams, ABI, and asynchronous semantics |

Native kernels remain in [`intel/llm-scaler`](https://github.com/intel/llm-scaler), while [`xiangyuT/comfy-kitchen-xpu`](https://github.com/xiangyuT/comfy-kitchen-xpu) is the consuming provider. Its [companion wheels](https://github.com/xiangyuT/comfy-kitchen-xpu/blob/main/packaging/omni_xpu_kernel/README.md) documentation establishes the kernel revision, SYCL-TLA revision, AOT target, runtime requirements, and artifact validation. The development fork should preserve this distribution model.

### 3.2 Integration and observability

The ComfyUI-OmniXPU extension organizes adapters and patches in a component registry (`COMPONENTS`), with individual flags, classification, and application status. The provider bootstrap mechanism, including `OMNIXPU_PROVIDER_BOOTSTRAP`, enables compatibility checks before activation. The OmniXPU Status node and Kitchen dispatch diagnostics are existing observability surfaces that should be audited before introducing additional instrumentation.

Sparse attention should follow the native `BlockSparseAttention` path when available. The adapter extends eligibility and compatibility, while model-dependent controls, block selection, QKV preparation, and producer chunking belong to layers with model context. Do not introduce branches such as `if model == MiniMaxH3` inside a generic operator.

AIMDO may use Level Zero virtual address reservation mechanisms and integration with the XPU allocator. Actual residency and streaming behavior varies by operating system and version. Kernel allocation changes must respect the existing policy, avoiding duplication of a VRAM management mechanism.

### 3.3 Operator surface

The package provides attention, quantization, linear algebra, normalization, and layout transformation operators. The catalog below describes documented families and contracts of interest; it is not a list of symbols guaranteed to be present in every wheel. The reference is the [kernel README](https://github.com/intel/llm-scaler/blob/main/omni/omni_xpu_kernel/README.md), supplemented by the [OmniXPU integration](https://github.com/intel/llm-scaler/blob/main/omni/ComfyUI-OmniXPU/README.md).

| Family | Predominant engine | Relevant operators and contracts | Investigation points |
|---|---|---|---|
| `sdp` | ESIMD/SYCL | `sdp.sdp`, `lgrf_sdp` path | Accumulator precision, eligibility, and overflow in large-magnitude activations; do not broaden automatic dispatch without testing |
| `cute` | CUTLASS-SYCL / SYCL-TLA | `cute.sdp`, `sdp_bhld_d128`, `sdp_bhld_d120`, `sdp_bhld_fp32_d72` | D128 FP16/BF16, BHLD-packed, BLHD-backed, and H3 QKV-backed layouts; D72 uses TF32 high/low products for FP32 inputs, not bitwise-identical FP32 reduction |
| `cute` — specializations | CUTE | `sdp_minimax_h3_vae_d64`, `sdp_wan22_cross` | H3 FP16 VideoVAE `[1,32,S,64]` with specific strides; Wan 2.2 14B Turbo has an exact FP16 BMG contract with Q `[1,75600,40,128]`, K/V `[1,512,40,128]`; other cases remain on eligible paths |
| `cute.sol_attn` / `sol_attn_v2` | CUTE + SYCL | `prepare_with_controls`, `forward_cute_with_controls`, `prepare_carriers`, `centroid_scores`, `pooled_routes`, and the `token_aug` path | Public BMG BF16 BTHD D128 contract, contiguous last dimension, self-attention without masking, causality, GQA, or cross-attention; preserve policy and controls |
| `int8` | ESIMD + oneDNN | `quantize_int8_tensorwise`, `quantize_int8_rowwise`, `int8_linear`, `int8_linear_prequantized`, `w4a8_linear_prequantized`, ConvRot, GELU/SwiGLU | Quantization, rescaling, bias, weight format, reorder cost; W4A8 documented for 1–8-row decoding, reconstructing weights within the dot product without a full INT8 matrix |
| `linear` / `fp8` | oneDNN + ESIMD | `onednn_w8a16_fp8`, `quantize_per_tensor`, `dequantize_per_tensor`, `stochastic_rounding` | Weight-only FP8 does not imply FP8 computation on all paths; preserve rounding policy and oneDNN ABI |
| `norm` / layout | ESIMD/SYCL | RMSNorm, LayerNorm, GroupNorm, segmented modulation, and AdaLN | Audit symbols such as `rms_norm_segmented_modulation`, `group_norm_bmg`, `group_norm_seedvr_bmg`, and fusions when available; preserve dtype, strides, and tolerances |
| `rotary` | SYCL/ESIMD | RoPE, RMS-RoPE, `apply_kitchen_rope`, and D128 specializations | Verify RoPE variants, partial dimensions, and layouts; do not confuse NeoX and interleaved conventions |
| `gguf` / `svdq` | ESIMD + oneDNN | GGUF Q4_0/Q4_1/Q8_0/Q4_K/Q6_K, `dequantize_batch`, SVDQuant W4A4, and postprocessing | Validate packed formats, scales, alignment, and materialization; verify W4A8 coverage separately |
| `kitchen` | SYCL + oneDNN | `gemv_awq_w4a16`, `group_norm_silu_pad3d`, `group_norm_silu_pad3d_out`, `fp16_conv3d`, `fp16_conv3d_out` | Documented AWQ W4A16: GEMV up to 8 rows, dequantization + oneDNN GEMM above that; `_out` variants enable writes to compatible views. Inventory other decode/DeltaNet paths before declaring them supported |

**Operational inventory:** inspect `native_capabilities()`, the `supports_*` functions, `device.info(index)`, and wheel metadata; on Linux, verify `core_aot_target() == __xpu_target__`. Record the build manifest and symbol list together. Advertised capability does not imply eligibility for every shape or superior performance. Identify the operators actually invoked by the provider and their fallbacks, not merely those present in the code.

In particular, measure quantization, ConvRot, and projections separately. The upstream adapter documents an opt-in path for sharing ConvRot and rowwise INT8 quantization across Q/K/V in Qwen-Image 2.1 (`OMNIXPU_QWEN_IMAGE21_QKV`), requiring contiguous BF16 and compatible projections. This is an existing producer-consumer optimization to inventory, not a general rule for other models.

### 3.4 Packaging, ABI, and versions

In reference revision `0.2.0b4`, the kernel recognizes Torch XPU 2.10–2.14, with Torch 2.13 serving as the documented full-build reference. Recognition of a version does not imply functional validation across all combinations. Distribution must maintain artifacts specific to each compatible Torch version and AOT target, including Python, compiler, and native runtime requirements.

The Windows CUTE build is experimental and requires separate validation. Do not assume that a Linux BMG wheel is equivalent to a Windows BMG wheel, or that BMG, DG2, and PTL-H targets are interchangeable. Distinguish official coverage from community fork coverage.

The package contains hybrid integration: legacy `pybind11` bindings and modern operators registered through `TORCH_LIBRARY`/`torch.ops`. The existence of a legacy interface does not require replacing the entire binding layer. Operator migration to the dispatcher should be driven by reproduced integration issues, graph breaks, or the need for `torch.compile`.

For Torch 2.13, the kernel README documents oneDNN 3.11.2 (Linux 2026.0.0 packages and the corresponding oneAPI 2026.0 installation on Windows), including packaging `dnnl.dll` on Windows. Wheel identity follows the PEP 440 pattern `<version>+torch<minor>.<target>`; also record OS, Python, hash, compiler revision, and dependencies. Target nomenclature must come from the build, not be inferred from the SKU name.

Build against the target environment's headers (`--no-build-isolation --no-deps` as documented) and install the experimental wheel in a separate environment. `--force-reinstall --no-deps` may be used only after verifying that all dependencies are already compatible; do not use it to conceal incompatibility. Validate imports outside the source tree to prevent the checkout from shadowing the installed package. On Windows, the README distinguishes the experimental CUTE sidecar build (SYCL-TLA headers and `OMNI_XPU_REQUIRE_CUTE=1`) from runtime selection (`OMNI_ATTN_BACKEND=cute`); verify both according to the actual revision and provider.

The initial matrix should retain Torch 2.13 and the currently functional environment. Torch 2.15 APIs, such as additional `MemPool` options and XPU profiling/capture features, are future improvements contingent on availability and ABI validation; they are not architectural assumptions.

## 4. Intel XPU microarchitecture and execution constraints

### 4.1 BMG-G31, BMG-G21, DG2, and PTL-H

The Arc Pro B70 is the initial experimental target. Intel's specifications list 32 Xe2 cores, 256 XMX engines, 32 GB GDDR6, a 256-bit interface, nominal bandwidth of 608 GB/s, and peak INT8 performance of 367 TOPS. Actual performance depends on frequency, ECC configuration, residency, matrix engine utilization, memory access patterns, and runtime. Usable VRAM must be measured in the environment, not inferred solely from nominal capacity.

| Family | Relevant tuning considerations |
|---|---|
| BMG-G31 (B70) | Greater capacity and parallelism; tiles and policies may differ from G21 |
| BMG-G21 (B580/B60) | 20 Xe2 cores and 160 XMX engines; B580 with 12 GB and B60 with 24 GB, both with nominal 456 GB/s; validate occupancy policies and VRAM pressure |
| DG2 (A770 and related GPUs) | Different architecture and subgroups; confirm operation coverage in the official tree and artifacts |
| PTL-H (Xe3) | Another AOT target; distinct specializations and contracts; do not reuse BMG binaries as if compatible |

For conventional SYCL subgroups, Xe2 (BMG) and Xe3 (PTL-H) targets use sizes 16/32; DG2 also supports 8. Do not port `reqd_sub_group_size(8)` annotations to BMG/PTL-H. Distinguish SYCL subgroup size from ESIMD/ISA instruction width, which follows its own rules. Confirm the toolchain and actual target capabilities.

References: [Intel Arc Pro B70 — specifications](https://www.intel.com/content/www/us/en/products/sku/245797/intel-arc-pro-b70-graphics/specifications.html), [Arc Pro B-Series architecture](https://dgpu-docs.intel.com/overview/architecture/gpu-architecture.html), and [oneAPI Xe architecture guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/intel-xe-gpu-architecture.html). Collect ECC configuration, PCI ID, and available memory from the actual device. Do not recommend disabling ECC as a performance requirement: it is an integrity and capacity policy to evaluate separately.

### 4.2 DPAS, XMX, GRF, and SLM

The CUTE/SYCL-TLA and ESIMD paths already use Xe matrix infrastructure. The question is not how to add DPAS to attention that does not use it, but how effectively the matrix engines are fed.

For Xe2-HPG, the oneAPI guide uses the B580 as a reference: eight vector engines per Xe-core, eight hardware contexts per engine, 512-bit registers, 256 KB L1, and 128 KB SLM per core. The 128-register mode corresponds to 8 KiB per thread; 256 registers correspond to 16 KiB. Under a model with a 64 KiB register budget per engine, these modes permit up to eight and four resident threads, respectively. These are resource limits, not measured B70 occupancy figures. Actual occupancy also depends on SLM, workgroup, subgroup, compiler, and effective allocation.

A workgroup that consumes the entire 128 KB SLM prevents another workgroup requiring that memory from coexisting on the same core. This does not imply that maximum occupancy always provides the best performance: data reuse and reduced spilling can compensate for lower residency. See [Thread Mapping and GPU Occupancy](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/thread-mapping-and-gpu-occupancy.html).

The trade-off between 128 and 256 GRF per thread is important:

| Configuration | Potential benefit | Risk |
|---|---|---|
| 128 GRF | More resident threads and latency hiding | Register spilling in kernels with many accumulators and temporaries |
| 256 GRF | Greater register budget for matrix tiles and softmax states | Reduced occupancy and parallelism |
| Larger SLM | Data reuse and fewer external accesses | Fewer resident workgroups |
| Larger tiles | Better reuse and arithmetic intensity | Register pressure, SLM pressure, and execution tail |
| Prefetch and double buffering | Overlapping memory access and computation | More temporaries, dependencies, and resource pressure |

A predominantly memory-bound preparation stage may benefit from 128 GRF, and a DPAS mainloop may benefit from 256 GRF, but this must be treated as a tuning hypothesis. The optimal profile may vary by shape, SKU, IGC version, and tile configuration. Do not hard-code these values across the entire library without measurement.

Reuse the abstractions in [`intel/sycl-tla`](https://github.com/intel/sycl-tla), including its Xe atoms and cooperative policies, before creating an independent ESIMD implementation. The experimental [`sycl_ext_intel_grf_size`](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_intel_grf_size.asciidoc) extension should be used only with a pinned toolchain and corresponding validation.

### 4.3 Roofline as a diagnostic tool

The Roofline model is useful for guiding the investigation: an operation's performance may be limited by compute capacity or bandwidth, depending on arithmetic intensity and memory access costs. Isolated transposes, copies, and normalizations tend to exhibit low arithmetic intensity, whereas GEMMs and attention have greater potential to exploit matrix engines.

The analysis should use throughput and bandwidth actually measured in the environment, including observed traffic. Theoretical B70 peaks and estimates derived from INT8 TOPS are not CUTE FMHA or Sol-Attn benchmarks. Do not extrapolate routing density from other GPUs or shorter sequences as if it were constant.

#### Quantitative B70 reference

The theoretical Roofline limit is `min(P_peak, BW × I)`, where `I` is arithmetic intensity measured in operations per byte transferred to global memory. The crossover point `I* = P_peak / BW` helps guide experiments. For the B70, using nominal 608 GB/s and decimal units:

| Path | Peak used | Approximate crossover intensity | Nature of value |
|---|---:|---:|---|
| Vector FP32 | 22.94 TFLOP/s | 37.7 FLOP/B | Nominal estimate: 256 engines × 16 lanes × 2 operations/FMA × 2.8 GHz |
| BF16/FP16 XMX | 183.5 TFLOP/s | 301.8 FLOP/B | Estimate conditional on a 1:2 throughput ratio relative to INT8; not an official BF16 specification |
| INT8 XMX | 367 TOPS | 603.6 OP/B | Nominal peak published by Intel |

The FP32 formula is a capacity model, not a measurement. The INT8/BF16 ratio must be confirmed for the instruction, precision, and operation-counting convention used. The practical Roofline should replace peak values with measured sustained ceilings, distinguishing GDDR6 bandwidth, cache, SLM, and PCIe transfers. Use the amount of data actually moved; a zero-copy view does not imply zero traffic during processing. The INT8 OP/B metric cannot be compared directly with FLOP/B as if precision were identical.

An independent project, [`horvay/b70-minimax-h3`](https://github.com/horvay/b70-minimax-h3), reported approximately 95 TFLOP/s in a 16k-token BF16 SDPA case on Linux and around 18 TFLOP/s in its own Vulkan shaders. This is an external reference for a specific case, not evidence of sustained performance on Windows, CUTE, or Sol-Attn at 64k tokens.

### 4.4 The compiler as an independent source of regressions

An IGC compiler regression has been reported for an ESIMD/DPAS attention kernel on Xe2. In the case described in [`intel/llvm#22240`](https://github.com/intel/llvm/issues/22240), a change from IGC 2.28.4 to 2.34.4 altered the register allocation strategy and produced:

| Reported metric | Before | After |
|---|---:|---:|
| Spill | 0 bytes | 4,096 bytes |
| Latency | 13.266 ms | 17.620 ms |
| Latency change | — | +32.8% |

Incorrect outputs have also been reported in Triton FP8 fused-MoE workloads with IGC revisions 2.41.5/2.42.14 ([vLLM #61300](https://github.com/vllm-project/vllm/issues/61300)). These reports do not establish that OmniXPU kernels have the same defect, but justify recording the compiler version and testing both correctness and performance during upgrades.

CI should compare spill, instructions, occupancy, and latency against the baseline whenever the toolchain exposes these metrics. **Zero spill is not a universal requirement:** a small amount of spilling may coexist with higher throughput. Block unexplained material regressions and correctness failures, not every isolated change in the metric.

### 4.5 Windows WDDM and Linux xe

Differences in memory management, preemption, watchdog behavior, drivers, and residency require independent validation for each operating system. A kernel accepted on Linux must not be automatically promoted on Windows.

Windows TDR is not a universal hard limit on the duration of a SYCL function: it depends on the completion or preemption of device work. Long dispatches warrant investigation, but hangs and driver errors unrelated to duration also occur. A report of `DEVICE_LOST` in [IGCIT #1487](https://github.com/IGCIT/Intel-GPU-Community-Issue-Tracker-IGCIT/issues/1487) specifically concerns cooperative matrices through Vulkan; it does not establish a SYCL/Level Zero defect.

The [WDDM TDR documentation](https://learn.microsoft.com/windows-hardware/drivers/display/timeout-detection-and-recovery) specifies a default two-second timeout for work completion/preemption; `0x141` and `0x116` are event classes to record, not indicators exclusive to a single kernel. On Linux, [`xe`](https://docs.kernel.org/gpu/xe/xe_exec_queue.html) has queue parameters such as `job_timeout_ms`; collect the actual value, execution mode, and driver version. Do not impose an assumed value as a universal dispatch limit. Also record ReBAR, power policy, ECC, UR/Level Zero flags, and normal process termination to reproduce runtime incidents.

Query chunking should be evaluated when dispatch duration, latency distribution, route buffer pressure, or stability warrants it. Do not adopt fixed 200/500 ms limits per OS or assume that increasing TdrDelay addresses the root cause.

## 5. Dense attention, sparse attention, and the Sol-Attn pipeline

### 5.1 Baseline separation

| Path | Purpose |
|---|---|
| PyTorch SDPA XPU | Framework dense baseline, subject to PyTorch's own dispatch |
| Dense CUTE FMHA | Baseline for CUTE/SYCL matrix infrastructure on the same device |
| Sol-Attn XPU | Approximate sparse attention, with Intel's controls and implementation |
| Sol-Attn CUDA | Algorithm and integration reference, plus relative efficiency comparison |
| Sol-Attn eager | Correctness oracle for small shapes; unsuitable as a performance baseline for long sequences |

Sol-Attn is not simply dense attention that ignores blocks. It combines exact attention on selected blocks with a pooled approximation of the contributions from remaining blocks, preserving their participation in the numerator and denominator according to the algorithm. Sinks, threshold, tail, coarse routing, top-k, and token augmentation are part of the execution contract.

References: [Sol-Attn: Accelerating Video Generation Inference via On-the-Fly Sparsification](https://cspaper.org/openprint/20260728.0004v1.pdf) and the [Comfy Kitchen CUDA implementation](https://github.com/Comfy-Org/comfy-kitchen/blob/main/comfy_kitchen/backends/cuda/sage_attention/sol_attn.cu).

Do not use dense SDPA as a silent fallback for a call requiring Sol/VSA semantics. If the consumer allows a dense alternative, it must be an explicit consumer policy, not an implicit internal substitution.

### 5.2 Current Sol-Attn v2 pipeline

Compatibility interfaces based on `prepare_with_controls` and `forward_cute_with_controls` exist alongside the newer pipeline in `sol_attn_v2.py`. The reference XPU provider uses v2's `sol_attn` and `sol_attn_chunked`. Verify the path actually loaded by the installed wheel and provider.

```mermaid
flowchart TD
    Q[Q / K / V or chunked producer]
    P[prepare_carriers]
    S[centroid_scores]
    R[pooled_routes]
    T{token_aug != 0?}
    F[forward_cute_prepared]
    A[Token group centroids]
    H[Histogram and cutoff]
    I[Selection, sorting and merge]
    E[Forward selected]
    M[Forward prepared split]
    O[Output]
    Q --> P --> S --> R --> T
    T -->|No| F --> O
    T -->|Yes| A --> H --> I --> E --> M --> O
```

This decomposition enables separate measurement of carrier preparation, centroid scoring, routing, token augmentation, and mainloop costs. It also suggests opportunities to reduce intermediate materializations. However, the existence of multiple operators does not prove that they dominate latency; these stages may have relatively small costs compared with GEMM, the mainloop, or synchronization.

The documented public contract for BMG Sol-Attn is BF16, BTHD, D128, without causality, masks, GQA, or generic cross-attention. Any support present in internal interfaces must be tested and explicitly promoted, without expanding the API based on assumptions.

### 5.3 Online softmax invariants

For two partitions with maxima `m1`, `m2`, normalizers `l1`, `l2`, and unnormalized value accumulators `o1`, `o2`, the stable combination is:

$$
m = \max(m_1,m_2)
$$

$$
l = e^{m_1-m}l_1+e^{m_2-m}l_2
$$

$$
o = e^{m_1-m}o_1+e^{m_2-m}o_2,\qquad y=o/l
$$

This property enables combining KV partitions or exact/approximate phases without materializing the complete score matrix, provided the pooled contribution, global indices, and original selection rules are maintained. Changes to accumulation order may alter rounding; mathematical equivalence does not imply bitwise identity.

The oracle must use the same algorithm version and controls. The legacy pre-v2 path should not automatically be treated as an equivalent reference, especially with token augmentation and quantized carriers.

## 6. Catalog of optimization hypotheses

The interventions below constitute an evidence-dependent technical backlog. They are not mandatory patches and should not be executed in parallel before stabilizing the baseline.

### 6.1 Layout, strided views, and zero-copy

The attention pipeline may receive QKV from fused projections, views with specific strides, and BHLD/BHSD or BTHD formats. Some current CUTE D128 paths already accept MiniMax H3 layouts; v2 accepts certain views with a contiguous last dimension, and `sol_attn_chunked` already integrates with the chunked QKV producer. The investigation must therefore locate remaining materializations rather than reimplement existing support.

For B=1, H=56, D=128, and BF16 (2 bytes per element), three complete copies of Q, K, and V would theoretically occupy:

$$
M_{QKV} = 3\times B\times T\times H\times D\times 2\;\text{bytes}
$$

| Tokens (T) | Memory for three copies (approximate GiB) |
|---:|---:|
| 32,768 | 1.3125 |
| 64,277 | 2.5746 |
| 73,493 | 2.9437 |

These figures represent the size of hypothetical copies, not savings already achieved or VRAM observed in the workflow. The actual peak depends on which tensors are materialized, their lifetimes, and their coexistence with weights and buffers. [ComfyUI #15536](https://github.com/Comfy-Org/ComfyUI/issues/15536) documents sensitivity to an additional copy of V, but does not establish that it remains in the revision in use.

**Investigation:** identify `contiguous`, `clone`, copying `reshape` operations, `transpose` followed by repacking, quantization, and transfers; record bytes, shape, strides, storage offset, duration, and lifetime.

**Possible intervention:** extend an operator's input contract to accept a strided view, respecting the last dimension, base and stride alignment, limits, and actual 2D load/store instruction requirements. `stride(-1) == 1` alone is not a sufficient test. If ineligible, preserve the current layout path. Also consider eliminating a conversion in a producer that already traverses the data, when that is the correct responsibility boundary.

**Gate:** effective reduction in copies or peak memory, preserved correctness for supported layouts, no regression on the contiguous path, and end-to-end improvement where applicable.

### 6.2 Allocation, fragmentation, and workspace

The XPU caching allocator already recycles allocations and may avoid part of the cost of temporaries. The OOM case when requesting 2.33 GiB described in [LLM Scaler #730](https://github.com/intel/llm-scaler/issues/730) justifies studying memory pressure, but does not establish fragmentation, QKV copies, or the absence of a persistent workspace as the sole cause.

Measure allocated and reserved memory, the ability to satisfy large allocations, transient peaks, actual residency, WDDM shared memory, offload events, intermediate lifetimes, and concurrency. Consider allocator fragmentation, residency pressure, and driver limits separately.

If the data warrants it, evaluate a caller-controlled workspace represented by `at::Tensor` or Torch scratch tensors. The alternative must:

- preserve ownership and integration with the existing allocator;
- associate reuse with device, stream, type, size, and contract;
- prevent unsafe overlapping calls and reuse before asynchronous work completes;
- maintain retention limits, release/trim when necessary, and AIMDO compatibility;
- measure peak memory, fragmentation, and allocation latency before and after.

Do not use a static global pointer or impose a workspace sized for the largest case on every generation. A new auxiliary operator may accept a workspace without changing already published operator schemas.

[`torch.xpu.memory.MemPool(no_split=True)`](https://docs.pytorch.org/docs/stable/generated/torch.xpu.memory.MemPool.html), documented for newer Torch versions, prevents certain cached segments from being split to satisfy smaller allocations. It does not eliminate all fragmentation or guarantee the absence of OOM. Its use will be evaluated only in an environment with validated support (Torch 2.15+ in the release line under consideration), through feature detection and comparison with the default allocator. Separate pools may increase retention and peak memory.

### 6.3 Sol-Attn preparation and routing

If profiling confirms a significant cost between `centroid_scores` and `pooled_routes`, the preferred initial intervention is a limited fusion that eliminates global writes and subsequent reads of intermediate scores where possible. It must maintain the public API and preserve the existing mainloop.

```mermaid
flowchart LR
    C[prepare_carriers] --> F[prepare_route: candidate variant]
    F --> M[Current mainloop]
    C --> S[centroid_scores: reference]
    S --> R[pooled_routes: reference]
    R --> M
```

The candidate variant must produce the state consumed by the current forward path, maintaining controls, block selection, pooled contributions, and token augmentation. Fusion may require reductions, top-k, auxiliary storage, or recomputation; it is therefore not necessarily a trivial patch. If fusion increases GRF pressure, reduces occupancy, or duplicates enough work to lose performance, revise or discard it.

Before writing a new operator, investigate existing inline routing, shared routes, routed KV prefetch, mask double buffering, and cacheable load policies, where present in the compiled revision. Examples of symbols to locate in the Sol-Attn family include `SOL_ATTN_INLINE_ROUTE`, `SOL_ATTN_SHARED_INLINE_ROUTE`, `SOL_ATTN_PREFETCH_ROUTED_KV`, `SOL_ATTN_DOUBLE_BUFFER_ROUTE_MASKS`, and KV load policies. Verify the availability and effect of these controls in the selected code.

Broader fusion, on-the-fly routing, or elimination of a route matrix should be evaluated only if the actual pipeline still materializes structures that dominate cost or memory usage. Preserve unmodified v2 as the A/B reference; do not use the previous implementation as a fallback if it does not represent the same semantics.

### 6.4 Mainloop, tiling, GRF, and chunking

If the mainloop dominates execution time, prioritize evaluating:

- Q/K/V tile geometry by SKU and shape;
- prefetch, 2D load instructions, SLM reuse, and double buffering;
- 128 and 256 GRF modes, spill, and actual occupancy;
- workgroup load balancing according to the actual density of selected blocks;
- limits on the number of query blocks per dispatch and maximum observed duration.

Distinguish four types of chunking, as they are not interchangeable:

| Type | Purpose | Invariant |
|---|---|---|
| QKV producer chunking | Reduce QKV projection temporaries | Preserve the produced representation and token positions |
| Query chunking | Process subsets of queries | Use correct global indices, sinks, controls, and KV |
| KV chunking | Partition keys and values | Combine online softmax states correctly |
| Routing chunking | Limit auxiliary selection structures | Preserve routing policy and context-dependent decisions |

The fact that the producer is already chunked does not demonstrate that attention dispatches have appropriate durations. A bounded fusion strategy can reduce preparation costs without producing a single excessively long dispatch.

Chunk size must be derived from measurements and tile and workspace constraints, not from an assumed universal TDR limit. Test effects on total latency, memory, throughput, and p95/maximum launch duration. Record whether driver failures were eliminated, reduced, or remain; chunking is not a stability guarantee.

### 6.5 INT8 GEMMs, ConvRot, FP8, and N-D dispatch

A checkpoint stored in INT8 does not guarantee that every multiplication is executed in INT8. Layout conversions, dtypes, scales, quantization formats, and shape constraints may route operations to float or eager paths.

The community project [`igerry/comfyui-b70-xpu`](https://github.com/igerry/comfyui-b70-xpu) reported improvements from normalizing N-D activations into 2D matrices eligible for INT8 GEMM. This finding makes it a priority to identify the actual backend and operators invoked, especially in DiT FFNs, before concluding that attention is the sole optimization target.

**Investigation:** count native calls and fallbacks, original shape, quantized format, quantization/reorder bytes, GEMM, and epilogue separately. Verify whether the b4 provider already handles the N-D inputs in question.

**Possible intervention:** normalize batch and sequence dimensions into a 2D view while preserving the last dimension K; invoke the quantized operator and restore the output shape. This transformation is valid only if scales, bias, quantization groups, strides, and broadcasting retain their semantics. If reshaping materializes an expensive copy or changes semantics, use another validated path. Do not remove the existing fallback.

If GEMM is the dominant bucket, compare oneDNN and CUTE where available, measure reorders, quantization/dequantization, epilogue fusion, primitive caching, and W4A8/ConvRot formats according to actual contracts. The modification must occur in the layer responsible for the issue: provider for eligibility, kernel for native execution, model for architecture-dependent quantization policy.

### 6.6 Host-device copies, residency, and pinned memory

Separate H2D/D2H costs from internal kernel costs. Linux reports of pinned memory on B70 indicate significant bandwidth gains in community environments (1.9 to 26.8 GB/s in one test). Do not automatically transfer these results to Windows WDDM or workflows with already resident weights.

Evaluate pinned memory and transfer overlap only when profiling identifies significant CPU–GPU streaming or movement. Consider RAM limits, pinned pages, driver behavior, the AIMDO allocator, and memory pressure. A 64 GB RAM threshold, for example, should not become a universal rule without validation.

### 6.7 Auxiliary operator fusion and determinism

RMSNorm, RoPE, modulation, AdaLN, and epilogues may offer opportunities to reduce launches and memory traffic. The reference code already contains several fusions. Evaluate uncovered operations and existing fusions before introducing new ones.

Community reports describe changes in frame-by-frame reproducibility with `OMNIXPU_ADALN_FUSED` and `OMNIXPU_BLOCK_FUSED`. Measure determinism, quality, and latency with isolated flags, retaining current defaults until evidence establishes a need for change. If the contract requires strict determinism, respect it; if it accepts rounding differences, apply appropriate tolerances and perceptual tests rather than indiscriminately requiring byte-for-byte equality.

### 6.8 Future investigations outside the initial scope

| Topic | Entry condition |
|---|---|
| Residual `int8_qk` and `int8_pv` | Stabilized BF16 path; measurable benefit, numerical and perceptual validation, known GRF/spill impact |
| XPUGraph / partial capture | Demonstrated launch/host overhead and established compatibility of operators, pools, addresses, and streams |
| Binding modernization | Reproduced graph breaks, SymInt issues, or custom operator incompatibility |
| LibTorch Stable ABI | Confirmed XPU coverage and queue/stream access; validated integration matrix |
| Separation of SYCL library and Torch wrapper | Demonstrated maintenance/packaging benefit without compromising ABI, ownership, or performance |

Attention quantization results obtained on NVIDIA SM89/SM120 GPUs are transfer hypotheses, not Xe2 targets. Quantizing residuals or P/V increases mainloop complexity and may worsen register pressure. Keep it opt-in and treat it as a precision change whenever it modifies the algorithm's numerical envelope.

XPUGraph capture requires attention to stable buffers, allocations during replay, synchronization, and support for each operator. Partial/PIECEWISE capture strategies should be considered experimentally, not assumed to be a ready-to-use feature of the current stack. A C boundary with a `sycl::queue*` does not by itself eliminate binary dependencies on the C++/SYCL ecosystem.

## 7. Known incidents and correction criteria

Reported ecosystem issues must be included in the risk inventory, but do not authorize preventive patches. For each report, record the affected version, hardware, OS, driver, reproduction conditions, and any upstream fix.

| Report | Evidence and limitations | Conditional action |
|---|---|---|
| OOM on a 2.33 GiB allocation in H3 — [LLM Scaler #730](https://github.com/intel/llm-scaler/issues/730) | Evidence of memory pressure in another environment; exact cause may involve allocations, residency, or layout | Reproduce against baseline b4 and break down memory usage before modifying the allocator |
| Asynchronous race after `make_prefetch_queue()` — [LLM Scaler #730](https://github.com/intel/llm-scaler/issues/730) | Historically reproduced in ComfyUI 0.31; prefetch changes starting with 0.34 and subsequent tests in 0.43 did not reproduce the original condition | Do not add `torch.xpu.synchronize()` preventively; if reproduced, investigate stream and event dependencies |
| WDDM Shared Memory retention by prefix cache — [ComfyUI #16463](https://github.com/Comfy-Org/ComfyUI/issues/16463) | Report on A770/Qwen-Image related to host cache and `MAX_PINNED_MEMORY`; not a demonstrated kernel defect | Check retention after cache release in the actual configuration; fix in the responsible ComfyUI/provider layer if necessary |
| V copy — [ComfyUI #15536](https://github.com/Comfy-Org/ComfyUI/issues/15536) | Historical memory regression associated with `v.clone()` | Verify whether the copy remains and is required for aliasing or lifetime |
| N-D INT8 fallback — [comfyui-b70-xpu](https://github.com/igerry/comfyui-b70-xpu) | Community improvement on specific models; b4 provider may already cover the reported cases | Instrument dispatch, reproduce, and fix only contracts still rejected |
| AdaLN/block fusions and determinism — [comfyui-b70-xpu](https://github.com/igerry/comfyui-b70-xpu) | Numerical differences reported with a fixed seed | Test flags in isolation without changing defaults preventively |
| TDR, hangs, and `DEVICE_LOST` — [LLM Scaler #730](https://github.com/intel/llm-scaler/issues/730) | Failures may arise from multiple mechanisms, including without OOM | Correlate launch duration, driver events, and dependencies; isolate reproduction |
| Compiler spilling and correctness — [Intel LLVM #22240](https://github.com/intel/llvm/issues/22240), [vLLM #61300](https://github.com/vllm-project/vllm/issues/61300) | Regressions specific to other workloads and revisions | Record toolchain; test ISA and numerical output of operators affected by upgrades |

Global synchronization after prefetch may conceal a race but also eliminate overlap and reduce throughput. If a race is reproduced, prefer explicit event/stream dependencies or fix lifetime when that is the cause. Retain the global barrier only as a diagnostic instrument or a validated, isolated workaround.

A prefix cache workaround may reject CPU storage when pinned memory capacity is inadequate, but that decision belongs to the component owning the cache and requires evaluation of recomputation, latency, and semantics. Do not introduce this handling into a generic kernel.

## 8. Proposed architecture: implementation variants and contracts

### 8.1 Evolutionary design

```mermaid
flowchart TD
    API[Existing public API: Kitchen / Torch ops]
    VAL[Contract normalization and validation]
    SEL[Internal implementation selector]
    POL[Upstream static policies: kernel-policy-v1.json / codegen]
    CAP[Capabilities available in the artifact]
    ACC[Acceptance evidence by contract and platform]
    OLD[Current reference implementation]
    OPT[Accepted optimized implementation]
    EXP[Opt-in experimental implementation]
    PRIM[Shared primitives: CUTE / SYCL-TLA / ESIMD / oneDNN]
    GPU[Torch XPU stream / UR / Level Zero / GPU]
    API --> VAL --> SEL
    POL --> SEL
    CAP --> SEL
    ACC --> SEL
    SEL --> OLD
    SEL --> OPT
    SEL --> EXP
    OLD --> PRIM
    OPT --> PRIM
    EXP --> PRIM
    PRIM --> GPU
```

The architecture preserves Kitchen APIs and existing Torch schemas. Variant selection occurs internally, per operator. There will be no H3-specific API or second external dispatcher competing with Kitchen.

### 8.2 Static policy: single source of configuration

Reuse `policies/kernel-policy-v1.json` and `policy_codegen.py` from the reference upstream revision. The manifest and its codegen govern static hardware/build policies, including AOT targets, defaults, support status, and tuning controls. The revision inventory must confirm the availability of the approximately 23 identified build controls and their association with their respective operators and SKUs.

Audit the header generated by codegen (for example, `kernel_tuning_overrides.h`, if present in the revision), PCI ID to SKU mapping, and each control's connection to the operator actually compiled. Catalog each parameter: default value, allowed domain, target, resolution phase (build/runtime), operator, constraints, and recompilation cost. Inline routes, tile geometry, prefetch, and 2D loads are inventory candidates, not necessarily available controls for every variant.

Do not create a parallel manifest replicating tiles, GRF, subgroups, or hardware defaults. If a new variant must be registered, integrate its parameters into the existing policy at the appropriate point and keep other targets' values intact. Distinguish AOT compilation values from runtime-selectable parameters.

Changing a build-time parameter requires recompiling the affected artifact. The tuning search space should be reduced through profiling; do not perform indiscriminate combinatorial sweeps of compilation controls.

### 8.3 Dynamic execution contract

The contract must complement, not duplicate, the manifest. It comprises the metadata of a concrete call and the identity/capability of the artifact being executed.

| Dimension | Examples |
|---|---|
| Operator identity | Sol-Attn v2, CUTE FMHA, INT8 linear, RMSNorm |
| Device | AOT target, family/SKU, actual selected device |
| Precision | Input/output dtype, accumulator, quantization, scales |
| Geometry | B, H, Tq, Tk, D; M/K/N in GEMMs |
| Layout | Strides, storage offset, alignment, packed format, allowed aliasing |
| Controls | `tau`, sinks, top-k, tail, coarse gate, `token_aug`, block lengths |
| Platform | OS, artifact, and runtime/driver versions relevant to acceptance |
| Capabilities | Exported symbols, compiled implementation, `can_implement`, and existing constraints |
| Policy | Accepted, experimental, or disabled variant; explicit authorization when necessary |

Not every dimension requires a new Python object: reuse existing validation and structures, adding only missing elements. Metadata checks must be inexpensive and must not synchronize the GPU to select a path.

The variant selector must not include model name as a requirement. Model names belong to telemetry and integration tests. A future DiT architecture may reuse the variant if it satisfies the validated contract.

### 8.4 Selection, fallback, and recovery

| State | Behavior |
|---|---|
| Accepted and eligible optimized variant | Execute the optimized variant |
| Explicitly enabled and eligible experimental variant | Execute the candidate and record its identity |
| Missing, disabled, or incompatible variant | Use the semantically equivalent reference implementation before any candidate launch |
| Contract unsupported by any equivalent variant | Return a capability rejection or appropriate error; the consumer decides the permitted alternative |
| Fatal failure during/after launch | Propagate the error, record diagnostics, and delegate recovery to the process/application |

Do not automatically attempt the legacy kernel after `DEVICE_LOST`, TDR, or a fatal context failure. In asynchronous execution, an error may surface only in a later operation; recording the last executed contract and variant helps diagnosis but does not establish the source in isolation.

Variant fallback must not silently change algorithm, controls, or precision. Record named rejection and selection reasons (shape, layout, dtype, target, missing symbol, disabled policy, or unaccepted variant), using available observability mechanisms and avoiding detailed logging overhead in production.

### 8.5 API and binary compatibility

| Change | Treatment |
|---|---|
| Internal optimization with the same semantics and signature | Selectable, reversible variant |
| New auxiliary operator | Add a symbol without removing previous symbols |
| Different workspace/return/schema | New versioned internal operator |
| Change to Kitchen public API | Only in coordination with Kitchen and provider |
| Native ABI change | New artifact and validation in the corresponding matrix |
| New GPU target | Separate AOT build and acceptance |

Do not use the name `bmg_v2` without distinguishing algorithm version from execution variant. A candidate name should identify the operator and specialization, for example `sol_attn_v2` with an internal prepare/route variant or G31 profile. Final naming must follow conventions found in upstream code.

The provider must continue negotiating capabilities based on available symbols. An older wheel may advertise fewer capabilities and remain functional. The existence of a symbol indicates availability, but does not certify performance or safety for every shape.

### 8.6 Map of possible intervention points

| Area / reference file | Possible change | Condition |
|---|---|---|
| `policies/kernel-policy-v1.json` / `policy_codegen.py` | Reuse or extend static policy and build controls | Demonstrated tuning or variant |
| `omni_xpu_kernel/cute/sol_attn_v2.py` | Internal variant selection and validation without duplicating checks | Sol-Attn candidate needed |
| `omni_xpu_kernel/cute/__init__.py` | Preserve exports, capability, and compatibility | New symbol/variant |
| `cute/sol_attn_prepare.cpp` | Fused auxiliary preparation/routing operation | Prepare/route dominant |
| `cute/sol_attn_routes.hpp` | Reuse routing primitives | Verified dependencies and semantics |
| `cute/sol_attn_mainloop.hpp` | Tiling, GRF, prefetch, chunk policies | Mainloop dominant or stability |
| `cute/sol_attn_torch.cpp` | Launcher, native validation, and workspace | Variant or auxiliary operator needed |
| `cute/cute_fmha_torch.cpp` | Dense baseline; change only with specific evidence | Dense FMHA/layout bottleneck |
| INT8/oneDNN/ESIMD wrappers | Eligibility, quantized execution, epilogue, and reorder | Fallback or GEMM dominant |
| `setup.py` / AOT scripts | Minimal build and packaging adaptation | New translation unit or demonstrated requirement |
| `comfy-kitchen-xpu` provider | Eligibility/adaptation adjustment | Issue localized at provider boundary |
| ComfyUI / AIMDO / adapters | Prefetch, cache, or residency fix | Reproduction in the responsible layer |

These paths are navigation and investigation references, not a list of files that must be modified. Confirm locations and names in the pinned revision during inventory.

## 9. Baseline and experimental methodology

### 9.1 Initial inventory: upstream and fork

Before developing new infrastructure:

- Identify the upstream SHA, fork SHA, and local divergences by component.
- Identify the origin of wheel b3 and modifications applied to the local distribution, including AIMDO and runtime changes.
- Audit existing correctness, dispatch, packaging, SKU tests, microbenchmarks, and profiling tools.
- Map configuration flags, the policy manifest, build-time parameters, and the `OMNI_XPU_FORCE_SKU` override mechanism, if available.
- Identify contracts actually exercised by H3 and currently functional workflows.
- Preserve original artifacts and environment for rollback; do not overwrite the functional installation during experimentation.

Examples of tests to locate and reuse: `test_packaging.py`, `test_torch_compile_api.py`, `test_cute_sol_attn_correctness.py`, `test_cute_sol_attn_api.py`, `test_cute_sol_disabled_tail_xpu.py`, `test_cute_sol_v_storage_dispatch_xpu.py`, and `test_cute_vsa_coarse_dispatch_xpu.py`. Confirm their existence, coverage, and names in the actual tree.

`OMNI_XPU_FORCE_SKU` may be useful for exercising selection and some execution paths; it does not replace tests on the corresponding silicon or authorize loading an incompatible AOT binary.

### 9.2 Reproducible baseline manifest

| Group | Minimum data |
|---|---|
| Source | SHAs for `llm-scaler`, fork, `sycl-tla`, and local changes |
| Binaries | Wheel name/version/hash, Python/ABI, Torch XPU, target, symbols, and DLLs/libraries |
| Toolchain | oneAPI, `icpx`, IGC/`ocloc`, AOT options, oneDNN, SYCL/UR/Level Zero runtime |
| Integration | ComfyUI, Comfy Kitchen, Kitchen/AIMDO providers, and OmniXPU extension |
| Device | GPU/SKU, driver, OS, usable VRAM, ECC/ReBAR configuration where applicable |
| Execution | Model/checkpoint and hash, quantization, workflow and hash, resolution, frames, seed, sampler, steps, attention controls |
| Policy | Flags, tuning, memory modes, VRAM reservation, offload, and caches |
| Results | Latency, memory, stability, reference output, and dispatch logs |

Comparison order:

1. Run the functional b3 distribution as a reference, preserving its artifacts.
2. Compile b4 at a pinned revision, with Torch 2.13 and the same toolchain/driver whenever compatible.
3. Verify imports, ABI, symbols, BF16 smoke test, and correctness before the long workflow.
4. Repeat the actual workflow with equivalent configurations and compare the b3 reference with b4.
5. Adopt b4 as the evolution baseline only after acceptance, or explicitly record any regression/blocker.

If the provider requires an update to consume b4, record the dependency and perform separate tests or intermediate comparisons when possible; do not automatically attribute every difference to the kernel. A driver, Torch, or compiler change should constitute a separate experiment whenever feasible.

### 9.3 ROI-gated end-to-end profiling

The first detailed diagnosis should capture an actual denoising iteration of the 243-frame workload, after warmup where applicable. Also measure execution time without a profiler to estimate collection overhead. One detailed iteration is the starting point; use repetitions and additional ROIs if variability, segment-dependent behavior, or accumulated memory effects occur.

Instrumentation must be selective, without inserting `torch.xpu.synchronize()` between all operators. Controlled external synchronizations may be used to delimit the benchmark; XPU events and timelines must measure asynchronous execution without unnecessarily altering the queue.

| Level | Tool | Expected evidence |
|---|---|---|
| Framework | `torch.profiler`, XPU events, Kitchen/OmniXPU diagnostics | Operator calls, shapes, dispatch, CPU overhead, and transfers |
| Runtime | [Intel PTI `unitrace`](https://github.com/intel/pti-gpu/blob/master/tools/unitrace/README.md), Level Zero/SYCL/oneDNN timeline | Kernel duration, submissions, gaps, dependencies, and host/device correlation |
| Hardware | Intel VTune GPU Offload/Hotspots in a BMG-compatible version (prefer 2026+) | Occupancy, matrix utilization, stalls, bandwidth, and resource pressure when available |
| Compilation | ISA/IGC/ocloc reports, subject to toolchain support | GRF, spill, instructions, and differences between artifacts |

Run collections separately if combining tools causes high overhead or incompatibility. [PTI #81](https://github.com/intel/pti-gpu/issues/81) reports a Windows/BMG hang associated with logging options; avoid combining `--chrome-kernel-logging` and `--chrome-device-logging` in affected versions. Also check [PTI #77](https://github.com/intel/pti-gpu/issues/77) and compatibility of the chosen version. Hardware counter availability may depend on the driver, permissions, and VTune version; record unavailable metrics rather than reporting estimates as measurements.

**Operational collection procedure:**

| Stage | Reference configuration | Verification |
|---|---|---|
| Framework | Denoising ROI with CPU/XPU `torch.profiler`, selective metadata, and `torch.xpu.Event` for bounded measurement | Export trace; identify fallbacks, graph breaks, and operator-to-kernel correlation; avoid capturing shapes/tensors when this distorts memory usage |
| Runtime | `unitrace`: check support for `--start-paused`, `--device-timing`, `--chrome-kernel-logging`, `--chrome-sycl-logging`, and `--chrome-dnn-logging` in the installed version | Enable only necessary and compatible flags; use an independent collection; record version and overhead; preserve the Windows/BMG logging restriction |
| Hardware | VTune 2026+ as a starting point, using [GPU Offload](https://www.intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2026-0/gpu-offload-analysis.html) and GPU Compute/Media Hotspots as supported | Confirm BMG, driver, permissions, and metric availability; on Linux, check the applicable metrics runtime; do not assume all counters are accessible |
| Compiler | `icpx`/`ocloc`/IGC build reports; optionally a diagnostic build with line information for VTune correlation | Associate ISA and spill with the exact binary; if diagnostic flags change code generation, do not confuse this build with the performance build |

VTune 2026+ is the recommended reference, not proof that every earlier installation fails. Consult the [release notes and requirements](https://www.intel.com/content/www/us/en/developer/articles/release-notes/vtune-profiler/current.html) and perform a short collection test before the campaign. If a tool is unavailable, retain data from the others and explicitly identify missing metrics; do not block the initial investigation because a specific counter is unavailable.

### 9.4 Iteration time breakdown

| Bucket | Metrics and questions |
|---|---|
| Dense attention | Time, calls, backend, and duration per launch |
| Sol prepare/route | Carriers, centroid scores, pooled routes, buffers, bytes, and dispatch |
| Sol token augmentation | Grouping, histograms, top-k/cutoff, sort/merge, and selected phases |
| Sol mainloop | Time, utilization, tiles, occupancy, maximum duration, and actual density |
| Layout/QKV producer | Projection, transpose, contiguous, repack, clone, and quantization |
| BF16/FP16 GEMMs | M/K/N shape, backend, efficiency, and frequency |
| INT8/FP8/W4A GEMMs | Quantization, reorder, computation, epilogue, and fallbacks |
| Norm/modulation/RoPE | Fusions, calls, memory intensity, and cost |
| Allocator/residency | Allocated and reserved memory, temporaries, large allocations, evictions, and host shared memory |
| H2D/D2H/offload | Bytes, latency, pinned memory, and overlap |
| Queue/host/sync | GPU gaps, Python, submissions, dependency waits, and barriers |
| Driver | UR errors, resets, TDR, hangs, and context loss |
| VAE/text encoder | Measure in separate phases when relevant to total generation time |

Inclusive operator times, kernel times, and concurrent activities must not be added indiscriminately. Reconstruct the critical path and overlap from the timeline. Distinguish denoising latency, full workflow latency, throughput, and peak VRAM.

### 9.5 Capture of actual contracts

During diagnosis, record the metadata necessary to reproduce the relevant operators:

- shape, dtype, strides, storage offset, alignment, and view structure;
- precision parameters, scales, bias, quantization formats, and group metadata;
- sparse attention parameters and routed block density;
- operator, variant, backend, frequency, and model layer;
- baseline identity, device, and execution policy.

The initial capture should prioritize low-overhead metadata. Full tensor capture may require additional memory, disk space, and synchronization; perform it in a separate diagnostic run or for a few representative operators. Do not capture every QKV tensor from every layer by default.

Synthetic shapes can be useful for scale tests and edge cases, but do not necessarily reproduce the activation distribution, sparsity, strides, or dependencies of actual inputs. Sol-Attn replays must preserve, when relevant, the data itself or a representation faithful to the observed distribution and routing characteristics.

## 10. Incremental Kernel Workbench

### 10.1 Purpose and scope restriction

The Workbench is an experimentation capability, not a new product, executor, or replacement for ComfyUI. Its first version must emerge **after end-to-end diagnosis**, focusing on operators in the predominant bucket. Reuse existing tests and benchmarks before creating new runners, record formats, or abstractions.

```mermaid
flowchart TD
    A[ComfyUI: actual workload and profiling] --> B[Representative contracts and inputs]
    B --> C[Workbench v0: focused replay]
    C --> D[Unmodified baseline]
    C --> E[Candidate: tuning or variant]
    D --> F[Latency, memory and correctness]
    E --> F
    F --> G{Isolated gain validated?}
    G -->|No| H[Reject or revise candidate]
    G -->|Yes| I[Reintegrate into ComfyUI]
    I --> J{Actual gain and acceptance?}
    J -->|No| H
    J -->|Yes| K[Record accepted policy / expand coverage]
```

### 10.2 Workbench v0

| Minimum component | Responsibility |
|---|---|
| Replay fixture | Reproduce inputs, metadata, and controls of the selected operator |
| Baseline runner | Execute the b4 reference implementation with pinned configuration |
| Candidate runner | Execute alternative parameters or an isolated internal variant |
| A/B comparison | Measure latency, distribution, throughput, and memory under equivalent conditions |
| Numerical validation | Compare against an appropriate oracle and verify contract invariants |
| Experiment record | Associate the result with input, artifact, configuration, device, and versions |

The v0 can be a simple extension of upstream scripts/tests. It does not require a portal, database, service, orchestrator, multi-model automation, or generic tuning framework. Its expansion should be guided by the first demonstrated gain.

### 10.3 Replay methodology

- Perform warmup and separate initialization/compilation time from steady-state time.
- Execute sufficient repetitions to assess variability; record median, percentiles, dispersion, and sample count.
- Measure latency using XPU events or controlled synchronization at benchmark boundaries; record wall-clock time separately.
- Compare identical inputs and controls; alternate baseline/candidate or control warmup, cache, frequency, and external load effects.
- Isolate the modified variable, including memory policy, driver, and toolchain.
- Include high-memory-pressure cases when representative; record differences between isolated replay and actual workload.
- Store output or error metrics, status, logs, and build duration. Do not promote a candidate merely because its best isolated result is favorable.

### 10.4 Attention comparison on XPU and CUDA

If attention is the bottleneck, use the same contract in applicable comparisons, including actual shapes and a synthetic curve at 8k, 16k, 32k, and 64k tokens, subject to memory and support.

| Variant | What it investigates |
|---|---|
| PyTorch SDPA XPU | Framework dense performance |
| CUTE FMHA XPU | Dense performance on CUTE infrastructure |
| Sol-Attn XPU with `token_aug=0` | Sparse path without augmentation cost |
| Sol-Attn XPU with actual controls | Full production path |
| Candidate Sol-Attn XPU | Impact of the execution variant |
| CUDA SDPA and Sol-Attn, if available | Relative reference on another backend, respecting algorithm and memory |

Use relative ratios within each device:

$$
R_{XPU}(T)=\frac{t_{Sol,XPU}(T)}{t_{dense,XPU}(T)},\qquad R_{CUDA}(T)=\frac{t_{Sol,CUDA}(T)}{t_{dense,CUDA}(T)}
$$

These ratios help analyze the relative efficiency of the sparse path without entirely conflating differences in raw computing power between B70 and RTX 4070. They do not eliminate differences in backend, version, precision, layout, and memory capacity. Record the respective dense baselines and controls. Comparisons that are infeasible due to memory or support must be marked as not executed.

The Sol-Attn eager reference may form FP32 scores of shape `B × H × T × T`, requiring impractical amounts of memory for long sequences. Use it only for correctness at small sizes. For actual shapes, compare against a validated reference implementation and invariant tests, not an artificially infeasible eager execution.

### 10.5 Tuning search with controlled AOT cost

1. Identify the limiting resource through profiling: memory, computation, occupancy, register spill, load imbalance, or launch duration.
2. Select a small subset of existing controls directly related to that resource.
3. Fix the remaining configuration and evaluate a few representative combinations.
4. Reuse artifacts and results by build identity (SHA, toolchain, target, and parameters), without mixing incompatible binaries.
5. Proceed to a second round only when the first identifies a promising region.
6. Introduce new C++/SYCL only if available tuning is insufficient or does not address the identified cause.

AOT build time and cost are experimental process metrics. An extensive search across 23 simultaneous controls is not an efficient strategy.

### 10.6 Expansion after the first validated cycle

After demonstrating a gain that translates to ComfyUI, gradually expand the contract catalog to Wan, LTX, Qwen-Image, and other models, add automated regression tests, and reuse the workbench for future upstream revisions. Generalization must follow contracts, not a rigid model list.

The Workbench will remain a screening instrument. Actual VRAM pressure, AIMDO, WDDM, streaming, Python overhead, queue dependencies, and sustained-load stability require independent end-to-end acceptance.

## 11. Decision criteria and intervention selection

| Dominant evidence | Next experiment | Do not do initially |
|---|---|---|
| Sol prepare/route and materializations | Adjust existing policies; evaluate fusion of `centroid_scores` + `pooled_routes` | Rewrite the mainloop |
| Sol mainloop | Tiling, GRF, loads, prefetch, and G31 policies | Hard-code 256 GRF universally |
| Extreme launch duration or route buffers | Query/routing chunking with global indices and measured limits | Assume chunking eliminates all TDR |
| Layout/repack | Eliminate remaining copies and extend valid strides | Reimplement existing zero-copy paths |
| Quantized GEMM or float fallback | Investigate dispatch, N-D, reorder, and epilogue | Modify Sol-Attn based on assumptions |
| Allocator/fragmentation | Measure allocations, test scratch/workspace under pressure | Create a mandatory persistent pool |
| H2D/D2H or offload | Investigate residency, pinned memory, and overlap | Automatically apply Linux policy to Windows |
| Gaps, sync, or CPU overhead | Identify dependencies and launch cost | Add preventive global synchronization |
| Application/driver bug | Minimal reproduction and fix in the responsible component | Incorporate a workaround into a generic kernel |
| VAE | Profile D64 operators and other specific paths | Generalize DiT diagnosis to VAE |

If attention does not represent a material portion of the critical path and has no stability or correctness issue, do not prioritize changes to it. If revision b4 already resolves the problem, preserve the upstream gain and direct the next investigation toward the new bottleneck.

### 11.1 Potential gains: Amdahl's law

For a fraction `p` of the total time that can actually be accelerated and a local speedup `s`, keeping other activities unchanged:

$$
T_{new}=T_{base}\left[(1-p)+\frac{p}{s}\right]
$$

With an illustrative baseline of 101.8 s/it:

| Accelerated fraction | Local speedup | Theoretical time (s/it) | Theoretical reduction |
|---:|---:|---:|---:|
| 20% | 2× | 91.6 | 10% |
| 50% | 2× | 76.4 | 25% |
| 70% | 2× | 66.2 | 35% |
| 70% | 3× | 54.3 | 46.7% |

These are sensitivity scenarios, not H3 predictions. The model assumes a fraction of the critical path and unchanged remaining costs; overlap, memory, dependencies, and algorithm changes may alter the result. Use the measured fraction, not sums of inclusive times.

## 12. Validation, testing, and backward compatibility

### 12.1 Contract matrix

| Axis | Proposed coverage |
|---|---|
| GPU | B70/G31 initially; other BMG with available hardware; DG2 and PTL-H according to revision support and hardware access |
| OS | Windows and Linux, accepted separately |
| Torch | 2.13 baseline; other recognized versions according to build and test matrix; 2.15+ on a future track |
| Dtype | BF16 in the public Sol contract; FP16/BF16 in dense attention and other types according to the operator |
| Head dimension | D128 Sol/dense; D64 H3 VAE; D72/D120 and other specializations in their own suites |
| Sequence | Small; 63/64/65 and equivalent boundaries for the actual tile; nonmultiples; 8k/16k/32k/64k when feasible |
| Batch/heads | B1, B>1 where supported, H56 and generic heads |
| Layout | Contiguous, BTHD, BHLD, packed, permitted strides, and invalid cases |
| Sol controls | `token_aug=0` and accepted values, `tau`, sinks, top-k, tail on/off, block lengths, and coarse gate |
| Quantization | INT8, ConvRot, FP8, W4A4/W4A8, GGUF/SVDQ as available |
| Toolchain | Pinned SYCL-TLA SHA, oneAPI/IGC, and AOT options |
| Integration | Eager, `torch.compile` and SymInts when supported, Kitchen provider, and actual workflow |
| Concurrency/memory | Concurrent streams, overlapping calls, workspace reuse, VRAM pressure, and resource release |

Do not expand an operator's declared compatibility merely because an internal case works. Include negative contract tests and preservation of old paths. Untested platforms must remain without automatic promotion or with validation pending.

### 12.2 Multi-model acceptance workflows

The matrix below is a catalog of candidate regression contracts, not a certification of models or checkpoints. Exact geometry, effective dtype, controls, backend, and operator availability must be extracted from each workflow's configuration and trace. The [Omni documentation](https://github.com/intel/llm-scaler/blob/main/omni/README.md) and [kernel README](https://github.com/intel/llm-scaler/blob/main/omni/omni_xpu_kernel/README.md) provide inventory starting points.

| Family | Geometry / path to verify | Precision / format to verify | Compatibility sensitivity |
|---|---|---|---|
| MiniMax H3 FL2VA / Ref2VA | D128 DiT, H56 in the specialized layout, sequences of tens of thousands of tokens; D64 VideoVAE with H32 in the specialization | BF16, INT8 ConvRot, VAE and audio precision according to checkpoint | Sinks/prefix, token augmentation, partial RoPE, chunked QKV producer, and multiple segments; preserve audio and VAE separately |
| Wan 2.2 / Wan Animate | D128; distinct self-attention and cross-attention; exact FP16 14B Turbo specialization with specific contract | FP16/BF16, FP8, or INT8 according to workflow | Never replace exact cross-attention with Sol-Attn; validate 3D RoPE and conditioning |
| Qwen-Image / Edit | D128 and RMS-RoPE where used; prefix KV cache | BF16 and INT8; sensitive accumulator precision and LoRAs | Overflow, N-D linear fallback, WDDM cache, conditioning quality; share QKV quantization only under a compatible contract |
| HunyuanVideo / 1.5 | Attention and masks according to variant; specific layout and sequence | BF16/FP8 when used | Unsupported masking or causality requires a semantically valid path; do not discard masks to fit the kernel |
| LTX-2 and variants | Audio/video branches and possible symbolic dimensions | BF16/GGUF according to artifact | FakeTensor, SymInts, graph breaks, and actual `torch.compile` support; preserve both branches |
| FLUX.1/2, Krea-2, Z-Image, SD3.5 | Dense attention, linear layers, normalization, VAE; D64/D128 where applicable | BF16/FP8/INT8/GGUF/SVDQ according to checkpoint | LoRAs, stochastic rounding, N-D dispatch, and packed weight fidelity; do not generalize precision across architectures |
| SeedVR2 / FlashVSR | Temporal video, super-resolution, GroupNorm, and padding | FP16/BF16 according to checkpoint | Temporal layout, boundaries, causal padding, and normalization contracts |
| MiniMax Music 3 | Long audio and N-D shapes; batching and RoPE to inventory | INT8 DiT and text encoder precision according to checkpoint | Dispatch integrity, audio continuity and quality; do not force encoder quantization |
| Text encoders and decode (Qwen3-VL/Qwen3.x and other consumers) | GQA where applicable, small M in decode, D72 vision contracts when present | AWQ W4A16, W4A8, and BF16 according to artifact | GQA ineligible for public Sol-Attn; preserve GEMV/dequant/GEMM paths, scales, packed formats, and vision semantics |

Precisions and requirements vary by checkpoint and version. Do not establish layer count, hidden size, token count for a generation, or mandatory FP32 in audio components as universal facts without evidence of the actual configuration. Validation must prioritize already functional workflows and contracts affected by the patch. The first cycle may validate H3 and relevant canaries; general promotion requires representative coverage of actual consumers. Families without an available environment remain pending acceptance.

### 12.3 Quality gates

**Gate 1 — Build, packaging, and ABI**

- Compile the affected target and verify that builds for other supported targets are not broken, where infrastructure permits.
- Validate the companion wheel's name, hash, ABI, dependencies, symbols, and capability.
- Preserve imports and calls to old APIs. Test the old provider with the new kernel for compatible contracts.
- Verify that the experimental installation does not inadvertently replace PyTorch or runtimes in the functional environment.
- Record compilation reports and ISA/spill differences for modified kernels.

**Gate 2 — Contract and implementation correctness**

- Reuse upstream API and correctness tests; verify schemas, rejected shapes, and supported paths.
- For relevant custom ops, run `torch.library.opcheck` and `torch.compile`/fake tensor/SymInts tests when they form part of the supported contract. `opcheck` does not replace mathematical output testing.
- Compare the variant with the original v2 under identical controls, using an eager oracle for small shapes and other reference tests for larger shapes.
- Measure relative L2 error, absolute error, NaN/Inf, and routing, sink, tail, and token augmentation invariants. Define tolerances per operator/dtype and according to criteria already adopted upstream; do not copy tolerances from another algorithm or hardware as universal values.
- Compare all-exact variants with dense SDPA when that configuration is demonstrably equivalent. Verify the actual all-exact mode of the revision; do not assume a fixed `tau` value is sufficient on every path.

**Gate 3 — Performance, memory, and stability**

- Measure against baseline b4 and subsequently against the best accepted configuration of the same revision.
- Require reproducible improvement for the target contract and absence of material regressions for non-target contracts, accounting for measurement noise.
- Compare peak memory, retention, traffic, allocation latency, dispatch duration, stability, and driver events.
- Investigate relevant changes in ISA/spill and performance; do not universally require zero spill.
- Do not promote a variant with a reproduced new hang, `DEVICE_LOST`, numerical corruption, or memory leak.

**Gate 4 — Perceptual quality, determinism, and end-to-end acceptance**

- Repeat workflows with pinned checkpoint, seed, resolution, sampler, and controls.
- Separate implementation error (same algorithm) from quality inherent in sparse approximation or quantization.
- Evaluate perceptual outputs, temporal coherence, and conditioning; use metrics such as PSNR when appropriate and calibrated for the model, without arbitrary universal thresholds.
- Require bitwise identity only when specified by the determinism contract. Otherwise, evaluate numerical tolerance, variability, and actual quality.
- Test short and long sequences, including H3 at 124/243 frames when available, multiple segments, repeated generations, and cache release.
- Confirm that replay improvements translate to the time or memory/stability objective of the actual workflow, not merely isolated operator time.

### 12.4 CI structure

| Level | Frequency | Content |
|---|---|---|
| Static and build | PR, subject to available runners | AOT compilation, imports, symbols, schemas, metadata, and policy codegen |
| CPU/oracle | PR | Contract validation, rejections, numerical reference for small cases |
| XPU correctness and canaries | Hardware runner | A/B, dispatch, quantization, shape boundaries, concurrency, and selected regressions |
| Workflow acceptance | Relevant PR and release | Actual ComfyUI, stress, memory, driver, perceptual quality, and wall-clock time |

Gates must use available evidence; missing results must not be reported as passes. Cross-builds, forced SKU, or absence of failure in a single test do not replace actual hardware acceptance.

## 13. Phased implementation plan

| Phase | Deliverable | Completion gate |
|---|---|---|
| 0 — Inventory | Code map, fork/upstream differences, tests, existing capabilities and controls | Identify reusable components; avoid duplication |
| 1 — Baseline | Pinned b3 and b4 artifacts, manifest, smoke tests, and functional comparison | Reproducible baseline and documented regressions/blockers |
| 2 — Diagnosis | Actual 243-frame profiling, time breakdown, and contract capture | Predominant bottlenecks identified with quantitative evidence |
| 3 — Workbench v0 | Minimal replay of operators in the predominant bucket, A/B, and correctness | Reproduce relevant behavior in isolation |
| 4 — Tuning | Focused experiments on existing Intel manifest controls | Measurable gain or documented control limitations |
| 5 — Engineering | Internal variant patch or specific fix, if needed | Exceed tuned reference or resolve reproduced problem; preserve rollback |
| 6 — Acceptance | ComfyUI reintegration, stress testing, and affected contract matrix | Actual end-to-end gain, correctness, stability, and compatibility within coverage |
| 7 — Evolution | Expand Workbench coverage, canaries, and cross-version regression testing | Reuse infrastructure with controlled maintenance cost |

Phases 0, 1, and 2 constitute a single initial operational cycle: inventory, reproduce baselines, and collect the first actual profile. The deliverables and gates below are items in a technical checklist and do not require separate documents or approvals. Maintain only records necessary for reproduction and traceability; the v0 workbench begins after this diagnosis.

### Phases 0 and 1 — Initial deliverables

- Inventory of existing fork changes and distribution dependencies.
- Record of upstream tests/benchmarks to be used.
- Manifest of both revisions, hashes, and reproducible isolated build/installation procedure. Install the experimental b4 wheel with `--no-deps` (and `--force-reinstall` only if necessary), after verifying dependencies, to preserve the functional PyTorch XPU installation; keep the b3 environment and artifact available for rollback.
- Functional acceptance result and b3/b4 comparison.

There will be no algorithm changes, fusion, persistent cache, prefetch barrier, or default adjustments before establishing the baseline. A build or correctness issue blocking the phase may require a minimal, isolated, explicitly documented intervention; this intervention must not be mixed with optimizations.

### Phase 2 — Decision on the dominant bucket

Produce a profiling report including the critical path, times by category, dispatch, allocations, variability, and input contracts. If the data is insufficient to attribute the bottleneck, perform additional targeted collection rather than selecting an optimization for convenience.

### Phases 3 and 4 — Reuse and tuning

Create only the missing fixtures, runners, and metrics required to reproduce the selected bucket. Apply available upstream policy controls and compare candidates against the immutable baseline. Record builds and discarded results to avoid repeating experiments.

### Phase 5 — Conditional first patch

If the dominant bucket is prepare/route and fusion is technically feasible, the first candidate intervention is the auxiliary `prepare_route` operation combining `centroid_scores` and `pooled_routes`, retaining the original operators and current forward path. Its exact implementation, name, GRF mode, and workspace requirements must result from profiling and examination of the pinned code.

If the mainloop dominates, the first patch should address tiling/chunking/prefetch or another demonstrated cause. If the greatest opportunity is in GEMMs, layouts, memory, or another layer, follow the decision matrix. Prepare/route fusion is not a project requirement.

### Phases 6 and 7 — Promotion and evolution

```mermaid
flowchart LR
    A[Experimental opt-in] --> B[Replay and correctness]
    B --> C[Actual hardware and workflow]
    C --> D[Contract-specific regressions]
    D --> E[Auto only for accepted contracts]
    E --> F[Reference remains available]
```

On Windows, keep new variants opt-in until accepted in the corresponding WDDM matrix. Linux must have independent evidence. Rollback must allow disabling the variant through configuration and reinstalling the previous artifact when necessary.

Future upstream revisions must be introduced as new pinned baselines. When Intel incorporates an equivalent improvement, prefer removing local divergence after revalidation rather than maintaining two redundant implementations.

## 14. Deliverables and definition of done

| Deliverable | Minimum content |
|---|---|
| Technical inventory | Map of differences, responsible components, capabilities, tests, and reuse opportunities |
| Baseline manifest | SHAs, hashes, environment, policy, workflow, and b3/b4 results |
| Profiling report | Timeline, buckets, critical path, memory metrics, and go/no-go decision |
| Fixtures and replay | Actual contracts of the target bucket and controlled reproduction |
| A/B record | Configurations, build, inputs, metrics, error, repeatability, and decision |
| Candidate patch | Localized change, rationale, variant/flag, tests, and rollback |
| Acceptance report | Covered workflows and contracts, tested platforms, limitations, and end-to-end gain |
| Promoted policy | Static/dynamic selection conditions and acceptance evidence |

An intervention will be considered done when it:

- has a reproduced cause or opportunity and a justification tied to profiling;
- preserves applicable public APIs, contracts, and reference implementations;
- demonstrates improvement in the measured objective, accounting for memory cost, stability, and integration;
- passes applicable correctness and regression gates;
- has tested operational rollback and explicit status for unvalidated platforms;
- avoids unnecessary upstream divergence and has sufficient documentation for reproduction.

Experimental results are still required to establish the potential gains, identify the first patch, and select hardware parameters. Success will not be measured by the number of kernels modified, but by reproducible improvements delivered to workloads without compromising already functional contracts.

## 15. Technical references

References point to relevant code, documentation, papers, and field reports. Pages on `main` are moving targets; record the SHAs used during the inventory phase. External reports do not constitute validation of the target environment.

### Architecture, code, and packaging

- [Intel LLM Scaler — official repository](https://github.com/intel/llm-scaler)
- [Intel LLM Scaler — kernel README: operators, contracts, and build](https://github.com/intel/llm-scaler/blob/main/omni/omni_xpu_kernel/README.md)
- [Intel LLM Scaler — thin ComfyUI-OmniXPU integration](https://github.com/intel/llm-scaler/blob/main/omni/ComfyUI-OmniXPU/README.md)
- [Intel LLM Scaler — setup and compilation controls](https://github.com/intel/llm-scaler/blob/main/omni/omni_xpu_kernel/setup.py)
- [Intel LLM Scaler — Omni README](https://github.com/intel/llm-scaler/blob/main/omni/README.md)
- [Intel LLM Scaler — ComfyUI integration](https://github.com/intel/llm-scaler/blob/main/omni/docs/COMFYUI.md)
- [Xiangyu — comfy-kitchen-xpu](https://github.com/xiangyuT/comfy-kitchen-xpu)
- [Xiangyu — omni_xpu_kernel companion wheel packaging](https://github.com/xiangyuT/comfy-kitchen-xpu/blob/main/packaging/omni_xpu_kernel/README.md)
- [Xiangyu — comfy-aimdo-xpu](https://github.com/xiangyuT/comfy-aimdo-xpu)
- [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen)
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI)
- [Intel SYCL-TLA](https://github.com/intel/sycl-tla)
- [SYCL-TLA — building with SYCL support](https://github.com/intel/sycl-tla/blob/main/media/docs/cpp/build/building_with_sycl_support.md)
- [Intel OmniXPU — pull request index](https://github.com/intel/llm-scaler/pulls)

### Attention, hardware, and precision

- [Sol-Attn: Accelerating Video Generation Inference via On-the-Fly Sparsification](https://cspaper.org/openprint/20260728.0004v1.pdf)
- [Comfy Kitchen — Sol-Attn CUDA implementation](https://github.com/Comfy-Org/comfy-kitchen/blob/main/comfy_kitchen/backends/cuda/sage_attention/sol_attn.cu)
- [Intel Arc Pro B70 — official specifications](https://www.intel.com/content/www/us/en/products/sku/245797/intel-arc-pro-b70-graphics/specifications.html)
- [Intel — Arc Pro B-Series architecture](https://dgpu-docs.intel.com/overview/architecture/gpu-architecture.html)
- [Intel oneAPI — Xe GPU architecture](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/intel-xe-gpu-architecture.html)
- [Intel oneAPI — thread mapping and occupancy](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/thread-mapping-and-gpu-occupancy.html)
- [Intel LLVM — experimental GRF size extension](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_intel_grf_size.asciidoc)
- [MiniMax H3 — Transformer configuration](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/ce18b0e8462a05d7dbf960e3e3a3517570f20b07/transformer/config.json)

### PyTorch, compilation, and profiling

- [PyTorch — XPU MemPool](https://docs.pytorch.org/docs/stable/generated/torch.xpu.memory.MemPool.html)
- [PyTorch — LibTorch Stable ABI](https://docs.pytorch.org/docs/stable/notes/libtorch_stable_abi.html)
- [PyTorch — custom C++ operators and opcheck](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html)
- [PyTorch — torch.library](https://docs.pytorch.org/docs/stable/library.html)
- [PyTorch — XPU graph](https://docs.pytorch.org/docs/stable/generated/torch.xpu.graph.html)
- [PyTorch 2.15 — release blog](https://pytorch.org/blog/pytorch-2-15-release-blog/)
- [Intel — Ahead-of-Time Compilation](https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2026-2/ahead-of-time-compilation.html)
- [Intel VTune — GPU Offload](https://www.intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2026-0/gpu-offload-analysis.html)
- [Intel VTune — release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/vtune-profiler/current.html)
- [Microsoft — WDDM Timeout Detection and Recovery](https://learn.microsoft.com/windows-hardware/drivers/display/timeout-detection-and-recovery)
- [Linux kernel — Xe Execution Queue](https://docs.kernel.org/gpu/xe/xe_exec_queue.html)
- [Intel PTI — unitrace](https://github.com/intel/pti-gpu/blob/master/tools/unitrace/README.md)
- [Intel PTI #77 — logging](https://github.com/intel/pti-gpu/issues/77)
- [Intel PTI #81 — Windows/BMG hang](https://github.com/intel/pti-gpu/issues/81)

### Incidents and external experiments

- [Intel LLM Scaler #730 — B70, memory, prefetch, and driver](https://github.com/intel/llm-scaler/issues/730)
- [Intel LLVM #22240 — register spilling regression](https://github.com/intel/llvm/issues/22240)
- [vLLM #61300 — correctness and runtime/compiler reports](https://github.com/vllm-project/vllm/issues/61300)
- [IGCIT #1487 — B70, Vulkan cooperative matrix, and TDR](https://github.com/IGCIT/Intel-GPU-Community-Issue-Tracker-IGCIT/issues/1487)
- [ComfyUI #15536 — V copy and memory](https://github.com/Comfy-Org/ComfyUI/issues/15536)
- [ComfyUI #16463 — prefix cache and WDDM Shared Memory](https://github.com/Comfy-Org/ComfyUI/issues/16463)
- [igerry/comfyui-b70-xpu — community optimization experiments](https://github.com/igerry/comfyui-b70-xpu)
- [horvay/b70-minimax-h3 — independent implementation and Linux measurements](https://github.com/horvay/b70-minimax-h3)
- [Blackwood416/omni-xpu-kernel — community releases and additional targets](https://github.com/Blackwood416/omni-xpu-kernel/releases)
- [Blackwood416/ComfyUI-OmniXPU — community integration](https://github.com/Blackwood416/ComfyUI-OmniXPU)
- [quzopl/ComfyUI-SolAttn-H3 — CUDA sparse attention experiments](https://github.com/quzopl/ComfyUI-SolAttn-H3)
- [r-vage/ComfyUI-sol-attn — alternative implementations](https://github.com/r-vage/ComfyUI-sol-attn)
- [Saganaki22/ComfyUI-sol-attn — attention quantization experiments](https://github.com/Saganaki22/ComfyUI-sol-attn)
