# lw.PPOCR.Java

[中文说明](README.zh-CN.md)

A lightweight pure-Java PP-OCRv6 inference runtime with no native
dependencies. 轻量级纯 Java PP-OCRv6 推理运行时，无原生依赖。

<p align="center">
  <a href="https://github.com/lxw112190/lw.PPOCR.Java/releases/latest">📦 Download Release</a>
  ·
  <a href="docs/installation.md">🚀 Quick Start</a>
  ·
  <a href="docs/models.md">🤖 Models</a>
</p>

## Core features

- No Python
- No Paddle Inference
- No ONNX Runtime
- No OpenCV native library
- No JNI
- Shared LWM v0.1 model format with `lw.PPOCR.C`
- Pure-Java ONNX import for reviewed PP-OCRv6 Tiny/Small/Medium FP32 graphs
- Scalar correctness path plus an optional JDK 25 Vector API backend

## What's new in 0.3.1

- Faster wide/depthwise Vector convolutions, parallel ConvTranspose and prepared-convolution post-ops.
- Fixed hot Vector shuffle allocations; added fixed-species, shard and allocation regressions.
- Expanded opt-in pointwise FMA and reproducible Java/C# comparison diagnostics; FMA remains off by default.
- Fixed macOS ONNX CI argument handling. Public OCR APIs and the 0.3.0 model/bundle layout are unchanged.

## What's new in 0.3.0

- Pure-Java, bounded ONNX loading for Tiny/Small/Medium, with no native dependencies.
- Correct bounded Slice, broadcast-batched MatMul, and multi-axis Unsqueeze.
- Independent ORT numerical/text validation and three-platform ONNX CI coverage.
- Fixed the low-CPU Vector boundary-convolution allocation regression; the
  existing 1 MB/OCR gate remains unchanged, with two fresh two-CPU checks.
- The Release ZIP includes a pinned ONNX model manifest and optional downloader;
  Tiny LWM stays bundled, while larger ONNX assets are downloaded separately.

Retained from 0.2.1:

- End-to-end AUTO operator parallelism, prepared Conv fusion, and shared
  spatial convolution panels with bounded weight packing and reusable scratch.
- REC projection panel reuse and a smaller Vector MatMul hot loop.
- Reproducible same-machine OCR latency, allocation, and process-memory records.
- Lower steady-state heap and allocation through zero-copy execution, reusable
  OCR staging storage, workspace aliasing, and lazy/shared model data.
- Fused REC projection, winning Softmax probability, ArgMax, and compact CTC
  decoding for the supported PP-OCRv6 Tiny terminal graph.
- Shared prepared REC projection weights across dynamic-width recognition
  sessions.
- AUTO CPU budgeting for CLS/REC workers.
- More stable Vector API microkernels, including a specialized REC stride-two
  convolution path.
- Allocation/JFR diagnostics and conservative performance regression checks in
  CI.

## 🚀 Quick start

### 1. Download a Release

The official PP-OCRv6 Tiny FP32 models are included in every tagged Release.
You do not need to download PaddleOCR models separately or run a converter.

➡️ [Download the latest Release](https://github.com/lxw112190/lw.PPOCR.Java/releases/latest)

Download and extract `lw.PPOCR.Java-vX.Y.Z.zip`. Its layout is:

```text
lw.PPOCR.Java-vX.Y.Z/
├── QUICKSTART.md
├── lib/
│   ├── lw-ppocr-core-*.jar
│   ├── lw-ppocr-imageio-*.jar
│   └── lw-ppocr-vector-*.jar
├── models/
│   └── ppocrv6-tiny/
│       ├── det.lwm
│       ├── cls.lwm
│       ├── rec.lwm
│       ├── ppocr_keys.txt
│       ├── sample.jpg
│       └── manifest.json
├── docs/
└── licenses/
```

### 2. Run the minimal Java example

```java
Path modelRoot = Paths.get("models", "ppocrv6-tiny");

try (PaddleOcr ocr = PaddleOcr.load(
        modelRoot.resolve("det.lwm"),
        modelRoot.resolve("cls.lwm"),
        modelRoot.resolve("rec.lwm"),
        modelRoot.resolve("ppocr_keys.txt"))) {
    OcrResult result = PaddleOcrImageIo.recognize(
            ocr, modelRoot.resolve("sample.jpg"));
    System.out.println(result.getText());
}
```

The extracted package contains a complete copy-and-run example in
[`QUICKSTART.md`](QUICKSTART.md). More installation and lifecycle guidance is
available in [`docs/installation.md`](docs/installation.md).

## 📦 Model download

The officially verified model set is **PP-OCRv6 Tiny / FP32 / LWM v0.1**. It is
already present in the [GitHub Release ZIP](https://github.com/lxw112190/lw.PPOCR.Java/releases/latest)
under `models/ppocrv6-tiny/`; there is no separate model download.

Version 0.3.0 additionally supports direct ONNX loading for reviewed Tiny, Small and
Medium graphs, with no ONNX Runtime dependency. See the
[ONNX guide](docs/onnx-models.md) for model acquisition, matching dictionaries,
examples, validation and explicit subset boundaries. The ZIP contains
`release/ppocrv6-onnx-manifest.json` and `scripts/prepare-onnx-models.py`; the
larger ONNX models are not bundled. See the
[model guide](docs/models.md) for provenance, checksums, licensing, and the
compatibility policy.

## ⚡ Vector API acceleration

Start with the Scalar example above to verify the installation. For faster CPU
inference on JDK 25, add `lw-ppocr-vector` to the class path, create a
`VectorBackend`, and launch Java with:

```text
java --add-modules jdk.incubator.vector ...
```

The Vector module is optional; unsupported shapes retain the Scalar fallback.

## Current milestone

The repository now runs the complete PP-OCRv6 Tiny DET/CLS/REC pipeline. A
defensive LWM v0.1 loader validates the full untrusted model stream, dynamic
shapes are resolved before execution, and a lifetime-based workspace planner
reuses aligned tensor storage without native memory.

The Scalar correctness backend covers the operators used by the committed Tiny
models, including standard binary broadcasting, BatchNormalization,
Conv/ConvTranspose, pooling, Resize, layout operators, Softmax, and rank-3 by
rank-2 MatMul. Golden tests compare Java graph outputs and the 16-line full OCR
result against the pinned `lw.PPOCR.C` baseline.

The PP-OCR layer now includes C-compatible DET/CLS/REC preprocessing,
DB postprocess, perspective crop, UTF-8 dictionary loading, greedy CTC
decoding, orientation correction, reading-order sorting, and the public
`PaddleOcr` pipeline. Thresholds and reading policies are supplied through
immutable `PaddleOcrOptions`; concurrent callers can use `OcrWorkerPool` with
independent sessions.

CLS and REC expose independent optional parallelism while preserving input and
reading order. Applications opt in through
`PaddleOcrOptions.setClassificationParallelism` and `setRecognitionParallelism`;
both default to one. CLS distributes fixed-shape line evaluations over sessions
that share decoded model constants. REC schedules width groups by estimated work.
When one group dominates, two workers can share its lines using independent
workspaces. The recognizer keeps at most one spare group for splitting. With two
operator threads per group, the Vector backend can process pairs of same-width
Small/Medium lines and project both together. Each participating group lazily
allocates a second prefix workspace. Set `-Dlwppocr.disableRecPair=true` to save memory.
Results stay in input order. See the [three-model benchmark](docs/vector-performance.md).

For CPU-budgeted scheduling, use
`setParallelismMode(ParallelismPolicy.AUTO)` (or `setParallelism(0)`). AUTO
derives one plan from the processors visible to the JVM, caps line workers at
four and DET intra-op parallelism at eight. It limits line workers to the
detected line count and prevents the planned REC
worker/intra-op product from exceeding that CPU budget. MANUAL remains the
default for compatibility; either individual worker setter selects it.

AUTO now applies that budget to large DET/REC convolutions and MatMul, using
disjoint channel/row shards on a bounded shared daemon pool. Small operators,
unsupported grouped/batched convolutions, and MANUAL sessions stay serial.
For large vocabularies the vector REC projection reads compact 16-class
weight panels shared across widths. Each panel serves up to 32 rows. The
benchmark reports retained scratch separately as `projection_scratch_bytes`.
Conv parameters and tensor bindings are also prepared before execution. Eligible
Conv + constant BN/channel bias/residual Add + ReLU/GELU/HardSwish sequences become
one physical instruction, with intermediate allocations removed by the same fusion
plan used by the executor. Post-ops finish the final allocation in place; this is not
yet an NHWC or register-store epilogue implementation. `fused_conv_plans` reports
the prepared-plan counts for DET, CLS, and REC. Use `-Dlwppocr.disableConvFusion=true`
to compare against the unfused graph without changing thresholds or models.
On the 256-bit Vector API path, eligible spatial and pointwise convolutions
compute two output channels over 32 pixels using the original weights.
The spatial fallback packs four pixels and groups weights by output channel. Supported single-batch,
ungrouped 2x2/3x3/5x5 convolutions use row shards and session-reused scratch across
DET, CLS, and REC; other shapes retain the existing kernels. The graph remains
NCHW: panels are local to each instruction, not a graph-wide NHWC layout.
Additional spatial weight packing is bounded to 80 KiB per backend, shared across
width/worker sessions; over-budget weights are repacked into session-reused scratch
without per-call allocation, retaining the same spatial arithmetic kernel.
`packed_weight_bytes` includes projection and spatial packing together;
`spatial_packed_weight_bytes` counts the unique spatial subset and
`spatial_scratch_bytes` counts live session scratch, separately from graph workspace.
Use `-Dlwppocr.disableSpatialPanel=true` for a controlled A/B comparison.
For controlled A/B measurements, `-Dlwppocr.disableIntraOp=true` and
`-Dlwppocr.disableProjectionPanel=true` disable the two paths independently.
Local environment, baseline, and end-to-end results are documented in
[the x64 baseline](docs/local-x64-ocr-baseline-20260927.md).

Large single-batch 1x1 convolutions now reuse bounded 32-pixel input panels,
targeting Small/Medium channel expansions without copying model weights or
changing reduction order. Use `-Dlwppocr.disableLargePointwise=true` to compare
the original path. See [the Medium optimization record](docs/medium-optimization-20261007.md)
for same-machine end-to-end results, memory accounting, and reproduction commands.

An experimental `-Dlwppocr.vectorFma=true` enables fused FP32 arithmetic only in
eligible pointwise kernels (including 64–255 channels in FMA mode). It is off by default and changes rounding;
validate your models/dataset before using it. The independent Windows
[Java/C# comparison](docs/java-csharp-comparison-20261007.md) shares hash-locked
models and decoded pixels, records crop/text differences, and does not change CI gates.

The latest end-to-end work parallelizes prepared-convolution post-ops and 2x2
transpose convolutions within the existing CPU budget. Opt-in FMA uses a six-output
microkernel without extra packed weights. `-Dlwppocr.disableExtendedFmaPointwise=true`
restores the earlier FMA eligibility. Reversible switches and validation are
documented in [the OCR throughput record](docs/ocr-throughput-optimization-20261007.md).
`-Dlwppocr.smallFmaPointwise=true` additionally enables experimental >=32-channel
FMA panels; it is off by default and not faster for every model. Transpose writes
use cached shuffle masks to avoid per-vector allocations, with a hot-allocation test.
Earlier two-process repetitions put Tiny near C# parity, while Small/Medium
remain slower; this is not a claim of a universal speed or memory advantage.

Wide dense and eligible 3×3, 5×5, 7×7 and 9×9 depthwise convolutions keep spatial sums
in registers. Simple ReLU and HardSwish activations can run before the depthwise output
is stored. The kernels preserve Scalar accumulation order without extra weight copies. See the
[spatial-convolution record](docs/spatial-convolution-optimization-20261007.md)
for controlled measurements and fallback switches; focused gains are not full-OCR speedups.
The latest two-process sample comparison measures Medium about 9% lower latency
than the pinned C# reference, with Tiny/Small still slower. This uses opt-in FMA,
and different crops prevent an identical-kernel-workload or dataset-wide claim.

The optional JDK 25 Vector API backend accelerates all Conv configurations used
by the Tiny models, the DET 2x upsampling ConvTranspose path, MatMul, reductions,
activations, and binary broadcasting. It also fuses the exact five-node
`DIV -> ERF -> ADD -> MUL -> MUL` GELU expression used by the Tiny models after
validating tensor connections, shapes, constants, and exclusive intermediate
uses. Unsupported generic shapes continue to fall back to Scalar correctness.

Version 0.3.0 imports the reviewed PP-OCR ONNX subset directly into the
existing execution IR. Tiny LWM remains ready to use in the Release ZIP.
Unsupported custom graphs still require conversion and separate validation.

## Build

The design baseline is JDK 25. Core sources target Java 8 bytecode and standard
APIs, while `lw-ppocr-vector` targets JDK 25 and requires the incubating Vector
API at compile time and launch time. The optional module is deliberately
separate and has no role in Scalar correctness.

```text
mvn verify
```

## Release

`0.3.1` is the current pre-1.0 release target. It improves convolution throughput,
fixes hot Vector allocations and macOS ONNX CI, and retains the public OCR APIs,
reviewed Tiny/Small/Medium model support and bundle layout introduced in `0.3.0`.

Compared with `0.1.0`, the runtime now reuses more inference and PP-OCR working
storage, shares prepared REC projection weights across dynamic-width sessions,
avoids the dense REC `[T,C]` probability output on supported terminal graphs,
and applies conservative CI regression gates to latency, allocation, GC,
workspace efficiency, and retained prepared weights.

Tagged builds produce a release-candidate bundle containing the three runtime
JARs, PP-OCRv6 Tiny LWM models, dictionary, sample image, root-level
`QUICKSTART.md`, documentation, license notices, and the ONNX acquisition tools.
Small/Medium ONNX binaries are separate hash-locked downloads. Each ZIP has a SHA-256
sidecar, and CI runs full OCR from the extracted bundle before publishing it
to GitHub Releases and retaining the same files as an Actions artifact.

The artifacts are not published to Maven Central yet. Install them into the
local Maven repository with `mvn clean install`, or use the JARs from the
tagged GitHub Release. See [docs/releasing.md](docs/releasing.md) for the
maintainer checklist and [CHANGELOG.md](CHANGELOG.md) for release notes.

## Project layout

```text
lw-ppocr-core/    LWM model layer and scalar-safe foundation
lw-ppocr-imageio/ Optional standard-Java BufferedImage/ImageIO adapter
lw-ppocr-vector/  Optional JDK 25 Vector API backend
lw-ppocr-benchmark/  Dependency-free loader benchmark harness
```

GitHub Actions is the build authority for this repository. It compiles and
tests on JDK 25 across Linux, Windows, and macOS. The Linux performance job
reports loading, DB postprocess, preprocessing, model workload, and complete
OCR results for Scalar, Vector, Vector with four CLS and REC workers, and AUTO
plans under constrained processor counts. Full OCR
JSON separates stage timing, allocated bytes per OCR and per line, GC activity,
model memory, retained heap, and transient heap. Schema 4 measures wall time without the operator profiler and
runs one separate warmed diagnostic invocation. Aggregate `operators` remain
available, while `stage_operators` separates DET, CLS, and REC; parallel operator
time is the sum across participating threads. `stage_hot_nodes` reports the
slowest resolved graph nodes and their tensor shapes for targeted tuning.
The allocation run reports both Scalar and Vector backends, uploads the complete
Vector JFR recording, and publishes its top allocation classes, so object churn
can be traced separately from retained heap. Allocation counters start after ten
unmeasured OCR warmups; the whole-process JFR intentionally also captures JIT
startup behavior.
Focused benchmarks track the `60 x 80` by `80 x 6906` REC projection MatMul and
the fused REC terminal path (`MatMul + bias + Softmax + ArgMax`). Supported REC
graphs use the fused path by default, retaining one class row plus compact CTC
ids/scores instead of the dense `[T,C]` output. Set
`-Dlwppocr.disableProjectionFusion=true` to force the compatibility path.
Focused benchmarks also track
the `[1,24,24,480]` to `[1,48,12,240]` REC stride-two Conv without
full-pipeline scheduling noise. `[1,64,80,80]` and `[1,64,128,128]` to
16-channel benchmarks track the hot DET stride-one Conv at detector limits 320
and 960. A `[1,16,160,160]` same-size benchmark tracks its 2x2 stride-one
MaxPool under the same policy. The DET
stride-two benchmark covers both the `[1,3,320,320]` stem and the
`[1,32,160,160]` and `[1,32,256,256]` downsample layers, each with 16 output
channels, including detector limits 320 and 960. Two additional
benchmarks cover the same-size 2x2 DET layers with `16 -> 8` and `8 -> 16`
channels. A same-run Scalar and Vector benchmark also covers the repeated 5x5
depthwise CLS layer (`[1,64,5,80]`), so runner-wide load changes can be
separated from backend speedups.
Performance output remains a development signal, and Linux CI now applies a conservative
regression gate to the focused Vector kernels and steady-state Full OCR. The gate is
intended to catch catastrophic regressions in latency, allocation, GC, and retained
prepared weights; it is not a promise of a fixed runtime across different machines.

For a local comparison against the metadata-backed corpus from `lw.PPOCR.C`,
build the benchmark module and run `DatasetOcrPerformanceMain` with the three
LWM model paths and dictionary path. It writes one JSON record per image;
`scripts/evaluate-java-dataset.py` then reports the same greedy IoU matching
and matched-line CER metrics as the C evaluator. The corpus and generated
reports stay outside the repository.

The final summary emitted by `DatasetOcrPerformanceMain` also includes
`heap_before_bytes`, `heap_after_bytes`, and `peak_used_heap_bytes`, plus a
`runtime` object with DET/CLS/REC workspace sizes, REC 192/320/480/640/960
bucket sizes, its live lower-bound estimate, `workspace_efficiency`,
`db_scratch_bytes`, and `crop_arena_bytes`.
It also reports `decoded_constant_bytes` and `packed_weight_bytes`, so model
constant materialization can be separated from execution workspace. These
fields make model workspace, DB geometry scratch, crop-cache, and model-weight
changes comparable across runs without changing the per-image prediction
records.

```text
java -cp "lw-ppocr-core/target/classes;lw-ppocr-imageio/target/classes;lw-ppocr-benchmark/target/classes" \
  io.github.lxw112190.ppocr.benchmark.DatasetOcrPerformanceMain \
  <dataset> <det.lwm> <cls.lwm> <rec.lwm> <ppocr_keys.txt> <predictions.jsonl>
python scripts/evaluate-java-dataset.py \
  --dataset <dataset> --predictions <predictions.jsonl> --output <report.json>
```

Prepared inference sessions, preprocessing arrays, DB geometry scratch space,
per-line perspective-crop pixel buffers, width groups, and task staging arrays
are reused across synchronous OCR calls. A `PaddleOcr` instance is therefore intended for one caller at a time;
use separate instances or `OcrWorkerPool` for concurrent requests.

For applications using AWT/ImageIO, `lw-ppocr-imageio` also provides
`PaddleOcrImageIo` convenience methods for `Path`, `InputStream`, and
`BufferedImage`. The core module remains independent of AWT and ImageIO.

See [docs/installation.md](docs/installation.md) for Maven dependencies,
model layout, BGR/ImageIO usage, lifecycle, and concurrency guidance.

## Scope boundaries

Version `0.3.0` supports the committed Tiny LWM set and the reviewed
Tiny/Small/Medium ONNX set. The runtime does not claim arbitrary ONNX topology
compatibility, automatic model discovery, GPU, or Android support. The Vector
API backend is optional and keeps Scalar fallbacks for shapes outside its
optimized paths. Image decoding is available separately through the optional
`lw-ppocr-imageio` module.

## License

The Java source is available under the [MIT License](LICENSE). The committed
PP-OCRv6 Tiny model assets and derived Golden fixtures are redistributed under
Apache License 2.0; see [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

## 联系与支持

- 作者：天天代码码天天
- QQ：819069052
- QQ Group: 天天代码码天天 | 群号: 264292622
- 项目地址：<https://github.com/lxw112190/lw.PPOCR.Java>

如果项目对你有帮助，可以扫码支持维护：

<img src="docs/assets/sponsor.jpg" alt="捐赠二维码" width="240">
