# lw.PPOCR.Java

[English](README.md)

A lightweight pure-Java PP-OCRv6 inference runtime with no native
dependencies. 轻量级纯 Java PP-OCRv6 推理运行时，无原生依赖。

<p align="center">
  <a href="https://github.com/lxw112190/lw.PPOCR.Java/releases/latest">📦 下载 Release</a>
  ·
  <a href="docs/installation.md">🚀 快速开始</a>
  ·
  <a href="docs/models.md">🤖 模型说明</a>
</p>

## 核心特点

- 不依赖 Python
- 不依赖 Paddle Inference
- 不依赖 ONNX Runtime
- 不依赖 OpenCV 原生库
- 不使用 JNI
- 与 `lw.PPOCR.C` 共用 LWM v0.1 模型格式
- 纯 Java ONNX 解析，接入锁定的 PP-OCRv6 Tiny/Small/Medium FP32 模型
- 提供 Scalar 正确性路径，以及可选的 JDK 25 Vector API 后端

## 0.3.1 新增内容

- 大核/depthwise Vector 卷积、并行转置卷积与 prepared 卷积后处理优化。
- 修复热机 Vector shuffle 分配，增加固定 species、分片及分配回归测试。
- 扩展可选 pointwise FMA 和可复现 Java/C# 对照工具；FMA 仍默认关闭。
- 修复 macOS ONNX CI 参数处理，公开 OCR API、0.3.0 模型及发布包布局保持兼容。

## 0.3.0 新增内容

- 纯 Java 有界 ONNX 解析，支持经过验证的 Tiny/Small/Medium，无原生运行时依赖。
- 修复 Slice 输出边界、批次广播 MatMul 和多轴 Unsqueeze。
- 新增独立 ORT 数值/文本验证，以及三平台 ONNX CI 验收。
- 修复低 CPU 下 Vector 边界卷积的大分配问题；1 MB/OCR 门槛不变，增加两次独立 2-CPU 验证。
- Release ZIP 附带固定哈希的 ONNX 清单和可选下载助手；Tiny LWM 仍内置，大型 ONNX 模型另行下载。

保留 0.2.1 的端到端优化：

- 端到端 AUTO 算子并行、预编译 Conv 融合，以及带权重预算和复用 scratch 的空间卷积打包。
- REC 投影权重复用与更小的 Vector MatMul 热循环。
- 可复现的同机 OCR 耗时、分配和进程内存记录。
- 通过零拷贝执行、OCR 临时空间复用、Workspace alias、Lazy constants 等机制进一步
  降低稳态堆内存和对象分配；
- 支持 REC 投影、winning Softmax probability、ArgMax 与紧凑 CTC 解码融合；
- 多个动态宽度 REC Session 共享同一份准备后的投影权重；
- 新增面向 CLS/REC Worker 的 AUTO CPU 预算策略；
- 提升 Vector API microkernel 稳定性，并加入 REC stride-two 专用 Vector 路径；
- CI 新增 allocation/JFR 诊断及延迟、GC、Workspace、prepared weights 性能回归门禁。

## 🚀 快速开始

### 1. 下载 Release

官方验证的 PP-OCRv6 Tiny FP32 模型已经包含在每个正式 Release 中。普通用户
不需要另外下载 PaddleOCR 模型，也不需要自行运行转换工具。

➡️ [下载最新版本](https://github.com/lxw112190/lw.PPOCR.Java/releases/latest)

下载并解压 `lw.PPOCR.Java-vX.Y.Z.zip`，实际目录结构如下：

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

### 2. 运行最小 Java 示例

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

Release 解压目录中的 [`QUICKSTART.md`](QUICKSTART.md) 提供了包含 import 和启动
命令的完整单文件示例。依赖配置、生命周期及并发说明参阅
[`docs/installation.md`](docs/installation.md)。

## 📦 模型下载

当前官方验证模型是 **PP-OCRv6 Tiny / FP32 / LWM v0.1**，已直接包含在
[GitHub Release ZIP](https://github.com/lxw112190/lw.PPOCR.Java/releases/latest)
的 `models/ppocrv6-tiny/` 中，不需要单独下载模型包。

0.3.0 可直接加载经过验证的 Tiny/Small/Medium ONNX，不需要 ONNX Runtime
或转换为 LWM。模型获取、字典匹配、调用和支持边界参阅
[ONNX 接入说明](docs/onnx-models.md)。ZIP 内附 `release/ppocrv6-onnx-manifest.json`
和 `scripts/prepare-onnx-models.py`，大型 ONNX 模型不内置。
模型来源、校验和、许可证和兼容策略参阅
[模型说明](docs/models.md)。

## ⚡ Vector API 加速

建议先使用上面的 Scalar 示例确认安装正确。需要更快的 CPU 推理时，可以在 JDK 25
下加入 `lw-ppocr-vector`，创建 `VectorBackend`，并使用以下参数启动：

```text
java --add-modules jdk.incubator.vector ...
```

Vector 模块完全可选；未专门优化的形状仍会回退到 Scalar 正确性路径。

## 当前里程碑

本仓库目前已经能够运行完整的 PP-OCRv6 Tiny DET/CLS/REC 流程。防御式
LWM v0.1 加载器会校验完整的不可信模型数据流；运行前会解析动态形状；
基于张量生命周期的工作区规划器会复用对齐后的张量存储，全程不依赖原生内存。

Scalar 正确性后端覆盖仓库内 Tiny 模型使用的全部算子，包括标准二元广播、
BatchNormalization、Conv/ConvTranspose、池化、Resize、布局变换、Softmax，
以及 rank-3 × rank-2 MatMul。Golden 测试会将 Java 图输出和 16 行完整 OCR
结果与锁定版本的 `lw.PPOCR.C` 基线进行对比。

PP-OCR 层目前包含与 C 版本兼容的 DET/CLS/REC 预处理、DB 后处理、透视裁剪、
UTF-8 字典加载、贪心 CTC 解码、方向校正、阅读顺序排序，以及公开的
`PaddleOcr` 流水线。阈值和阅读策略通过不可变的 `PaddleOcrOptions` 提供；
并发调用方可以使用带独立 Session 的 `OcrWorkerPool`。

CLS 和 REC 支持相互独立的可选并行度，同时保持输入顺序和阅读顺序。
应用程序可通过 `PaddleOcrOptions.setClassificationParallelism` 和
`setRecognitionParallelism` 主动启用，二者默认值均为 1。CLS 会把固定形状的
文本行分发到共享已解码模型常量的多个 Session。REC 按预估工作量调度宽度组。
当一个组承担的工作过多时，可以由两个 Worker 分摊，结果仍按输入顺序返回。
所有宽度共用一个备用拆分组。每组分配到两个算子线程时，Vector 后端可将 Small 和
Medium 的同宽文字行两两配对，合并计算词典投影。参与配对的各组会按需保留第二份
前段网络工作区。内存受限时可设置 `-Dlwppocr.disableRecPair=true`。详见[三模型实测](docs/vector-performance.md)。

需要统一 CPU 预算时，可使用
`setParallelismMode(ParallelismPolicy.AUTO)`（或 `setParallelism(0)`）。AUTO
根据 JVM 可见处理器分配预算。DET 算子并行度最多为 8，行级 Worker 最多为 4，并受实际检测行数限制，
同时保证计划中的 REC Worker 与 intra-op 乘积不超过 CPU 预算。为保持兼容，默认仍为
MANUAL；调用任一独立 Worker 设置方法也会切回 MANUAL。

AUTO 现已把预算实际应用到大型 DET/REC 卷积与 MatMul：共享有界守护线程池，
分别按输出通道或矩阵行进行不重叠分片。小算子、不支持的分组／批量卷积及
MANUAL Session 保留串行路径。大词典的 Vector REC 投影按 16 个类别连续存储权重，
各宽度共享同一份权重，每块最多处理 32 行。额外缓冲单独记录为 `projection_scratch_bytes`。
Conv 参数、形状和张量绑定也在运行前完成预编译。可融合的 Conv + 常量 BN／
通道偏置／残差 Add + ReLU／GELU／HardSwish 会合成一个物理指令，执行器和
内存规划器使用同一份融合计划，删除中间张量分配并原地完成后处理。
目前仍为 NCHW，尚未实现 NHWC 或寄存器落盘前的 epilogue。JSON 中的
`fused_conv_plans` 记录 DET、CLS、REC 已准备计划数量；可使用
`-Dlwppocr.disableConvFusion=true` 在相同模型、阈值下关闭融合进行对比。
在 256 位 Vector API 路径上，符合条件的空间卷积和 1×1 卷积直接使用原权重，
每次计算两个输出通道、32 个像素。空间卷积回退路径按四像素打包输入，权重按输出通道连续存储。
支持的单 batch、非分组 2×2／3×3／5×5 卷积在 DET、CLS、REC 中共用该路径，
按输出行分片，Session 复用 scratch；其他形状保留现有内核。图仍为 NCHW，
这是指令内部打包，并不是整图 NHWC 布局。
额外空间卷积权重打包按后端总计最多 80 KiB，宽度／worker Session 共用缓存，
超出预算的权重在复用的 Session scratch 中重新打包，不按调用分配内存，
仍使用相同空间卷积算术内核。`packed_weight_bytes` 合计投影和空间卷积权重，
`spatial_packed_weight_bytes` 记录空间卷积子集，`spatial_scratch_bytes`
记录已创建 Session 的额外 scratch，均不混入图 workspace。
可用 `-Dlwppocr.disableSpatialPanel=true` 独立关闭此路径进行 A/B 对比。
可使用 `-Dlwppocr.disableIntraOp=true`、`-Dlwppocr.disableProjectionPanel=true`
分别关闭两条优化路径进行 A/B 对比。本机环境、优化前基线及完整 OCR 实测见
[x64 基线记录](docs/local-x64-ocr-baseline-20260927.md)。

大通道单 batch 1×1 卷积新增可复用的 32 像素输入面板，减少 Small/Medium
通道扩展层反复扫描大特征图；不复制模型权重，也不改变浮点累加顺序。
可用 `-Dlwppocr.disableLargePointwise=true` 关闭新路径进行同条件对照。
实测、内存口径和复现命令见 [Medium 优化记录](docs/medium-optimization-20261007.md)。

实验开关 `-Dlwppocr.vectorFma=true` 对符合条件的 1×1 卷积使用融合
FP32 运算；默认关闭，舍入方式会变化，启用前请验证实际模型和数据集。
独立的 Windows [Java/C# 对照工具](docs/java-csharp-comparison-20261007.md)
共享固定哈希模型和解码像素，记录框、文本及工作量差异，不改变 CI 性能门禁。

本轮端到端优化在现有 CPU 预算内并行执行 prepared 卷积后处理和 2×2 转置卷积；
可选 FMA 改用六输出通道微内核，并扩展至 64～255 通道层；不增加打包权重。
`-Dlwppocr.disableExtendedFmaPointwise=true` 可恢复原 FMA 命中范围，默认非 FMA 范围不变。
回退开关、正确性验证及实测见 [OCR 吞吐优化记录](docs/ocr-throughput-optimization-20261007.md)。
`-Dlwppocr.smallFmaPointwise=true` 可额外启用 >=32 通道的 FMA 面板，默认关闭，
不是每个模型都会更快。转置卷积改用固定重排掩码，避免逐向量分配，已补热机分配回归测试。
上一轮实测 Tiny 基本与 C# 持平，Small/Medium 仍有差距；不声明普遍的速度或进程内存优势。

大核普通卷积及符合条件的 3×3、5×5、7×7、9×9 逐通道卷积在寄存器内累加，
保持 Scalar 累加顺序，无需复制权重。逐通道卷积可在写回前直接完成 ReLU 或 HardSwish。
受控实测和回退开关见[空间卷积优化记录](docs/spatial-convolution-optimization-20261007.md)；
单算子收益不等于完整 OCR 加速倍数。
最新两轮样图对照中，Medium 耗时比固定 C# 参考少约9%，Tiny/Small仍较慢。
此成绩使用可选 FMA，且两端裁剪有差异，不作相同算子负载或多图性能声明。

可选的 JDK 25 Vector API 后端会加速 Tiny 模型使用的全部 Conv 配置、DET 2×
上采样 ConvTranspose、MatMul、归约、激活函数和二元广播。它还会在校验张量连接、
形状、常量和中间结果独占关系后，融合 Tiny 模型使用的精确五节点
`DIV -> ERF -> ADD -> MUL -> MUL` GELU 表达式。通用但未专门优化的形状会继续
回退到 Scalar 正确性实现。

0.3.0 新增有界 ONNX 解析，将经过验证的 PP-OCR 图转换到已有执行 IR。
Release 内置 Tiny LWM 仍可直接使用；超出支持范围的自定义图需另行转换和验证。

## 构建

项目以 JDK 25 为设计基线。Core 源码生成 Java 8 字节码，并且只使用标准 API；
`lw-ppocr-vector` 面向 JDK 25，编译和运行时均需要启用孵化阶段的 Vector API。
这个可选模块与 Scalar 正确性路径完全分离。

```text
mvn verify
```

## 发布版本

`0.3.1` 是本次 1.0 之前的发布目标，优化卷积吞吐、修复热机 Vector 分配和 macOS ONNX CI；
公开 OCR API、0.3.0 引入的 Tiny/Small/Medium 模型支持与发布包布局保持兼容。

相比 `0.1.0`，运行时会复用更多推理和 PP-OCR 工作缓存；动态宽度 REC Session
共享同一份已准备的投影权重；受支持的 REC 末端图不再保留完整 `[T,C]` 概率矩阵；
CI 还加入了针对延迟、对象分配、GC、工作区效率和已准备权重占用的保守性能回归门禁。

Tag 构建会生成发布候选包，其中包含三个运行时 JAR、PP-OCRv6 Tiny LWM 模型、
字典、示例图片、根目录 `QUICKSTART.md`、文档、许可证声明和 ONNX 获取工具。
Small/Medium ONNX 文件通过固定 SHA-256 下载，不包含在 ZIP 中。每个 ZIP 都附带
SHA-256 文件；CI 会先解压候选包并运行一次完整 OCR，再发布到 GitHub Releases，
同时保留相同文件作为 Actions Artifact。

当前产物尚未发布到 Maven Central。可以执行 `mvn clean install` 安装到本机 Maven
仓库，或使用 Tag 对应的 GitHub Release 中的 JAR。维护者发布步骤参阅
[发布清单](docs/releasing.md)，版本变化参阅 [CHANGELOG.md](CHANGELOG.md)。

## 项目结构

```text
lw-ppocr-core/       LWM 模型层与 Scalar 安全基础实现
lw-ppocr-imageio/    可选的标准 Java BufferedImage/ImageIO 适配器
lw-ppocr-vector/     可选的 JDK 25 Vector API 后端
lw-ppocr-benchmark/  无额外依赖的加载和性能基准工具
```

GitHub Actions 是本仓库的权威构建环境，会在 Linux、Windows 和 macOS 上使用
JDK 25 编译和测试。Linux 性能任务会输出模型加载、DB 后处理、预处理、模型工作量，
以及 Scalar、Vector、Vector 四个 CLS/REC Worker 和受限 CPU 下 AUTO 模式的完整 OCR 结果。
完整 OCR JSON 会分别记录阶段耗时、单次 OCR/单行分配字节数、GC 活动、模型内存、
保留堆和瞬时堆。Schema 4 的墙钟时间测量不启用算子分析器，之后再单独运行一次
已预热的诊断调用。
汇总字段 `operators` 仍然保留，`stage_operators` 会拆分 DET、CLS 和 REC；并行模式下
的算子时间是所有参与线程耗时之和。`stage_hot_nodes` 会报告最慢的已解析图节点及其
张量形状，便于定向优化。
分配专项任务会同时报告 Scalar 和 Vector 后端，上传完整的 Vector JFR 记录，并在
CI 摘要中列出主要分配类型，便于把对象抖动与保留堆占用分开定位。分配计数会在
10 次不计入结果的 OCR 预热后开始；完整进程 JFR 则有意保留 JIT 启动阶段的数据。

专项性能基准覆盖以下关键工作负载：

- REC 投影 MatMul：`60 × 80` 乘以 `80 × 6906`；
- REC 末端融合：`MatMul + bias + Softmax + ArgMax`。受支持的 REC 图默认只保留
  一行类别临时数据及紧凑 CTC 类别/分数，不再保留完整 `[T,C]` 输出；可通过
  `-Dlwppocr.disableProjectionFusion=true` 强制回退兼容路径；
- REC stride-2 Conv：`[1,24,24,480]` 到 `[1,48,12,240]`；
- DET stride-1 Conv：检测边长限制 320 和 960 下的 `[1,64,80,80]`、
  `[1,64,128,128]` 到 16 通道；
- DET 2×2 stride-1 MaxPool：`[1,16,160,160]` 同尺寸输出；
- DET stride-2 Conv：`[1,3,320,320]` Stem，以及检测边长限制 320 和 960 下的
  `[1,32,160,160]`、`[1,32,256,256]` 到 16 通道；
- DET 2×2 同尺寸层：`16 -> 8` 和 `8 -> 16` 通道；
- CLS 重复 5×5 depthwise 层：`[1,64,5,80]`，同一次运行内对比 Scalar 和 Vector。

专项基准可以把内核加速与完整流水线的调度噪声分开。性能输出仅作为开发信号；
v0.x 阶段不会将其作为发布门禁。

如果要与 `lw.PPOCR.C` 的带元数据数据集做本地对比，可以先构建 benchmark 模块，
再使用 `DatasetOcrPerformanceMain` 传入数据集目录、三个 LWM 模型和字典路径。
程序会为每张图片写出一条 JSON 记录；随后使用
`scripts/evaluate-java-dataset.py`，按照 C 评测器相同的贪心 IoU 匹配和已匹配行 CER
算法生成报告。数据集和生成的报告不会提交到仓库。

```text
java -cp "lw-ppocr-core/target/classes;lw-ppocr-imageio/target/classes;lw-ppocr-benchmark/target/classes" \
  io.github.lxw112190.ppocr.benchmark.DatasetOcrPerformanceMain \
  <dataset> <det.lwm> <cls.lwm> <rec.lwm> <ppocr_keys.txt> <predictions.jsonl>
python scripts/evaluate-java-dataset.py \
  --dataset <dataset> --predictions <predictions.jsonl> --output <report.json>
```

同步 OCR 调用之间会复用已准备好的推理 Session、预处理数组、DB 几何临时空间、
逐行透视裁剪像素缓冲区、REC 宽度分组和任务编排数组。因此一个 `PaddleOcr` 实例设计为同一时刻只由一个
调用方使用；需要并发时，请使用独立实例或 `OcrWorkerPool`。

对于使用 AWT/ImageIO 的应用，`lw-ppocr-imageio` 还提供面向 `Path`、
`InputStream` 和 `BufferedImage` 的 `PaddleOcrImageIo` 便捷方法。
Core 模块本身仍然不依赖 AWT 和 ImageIO。

Maven 依赖、模型目录、BGR/ImageIO 用法、生命周期和并发指导请参阅
[安装文档](docs/installation.md)。

## 使用边界

`0.3.0` 支持内置 Tiny LWM，以及经过锁定和验证的 Tiny/Small/Medium ONNX。
运行时不承诺兼容任意 ONNX 拓扑，也不提供自动模型发现、GPU 或 Android 支持。
Vector API 后端是可选组件，对于专门优化范围之外的形状仍会保留 Scalar 正确性
回退路径。图像解码由可选的 `lw-ppocr-imageio` 模块单独提供。

## 许可证

Java 源码采用 [MIT License](LICENSE)，版权所有 © 2026 天天代码码天天。
仓库内 PP-OCRv6 Tiny 模型资产及其 Golden 派生数据按 Apache License 2.0
重新分发，详情见 [第三方声明](THIRD-PARTY-NOTICES.md)。

## 联系与支持

- 作者：天天代码码天天
- QQ：819069052
- QQ Group: 天天代码码天天 | 群号: 264292622
- 项目地址：<https://github.com/lxw112190/lw.PPOCR.Java>

如果项目对你有帮助，可以扫码支持维护：

<img src="docs/assets/sponsor.jpg" alt="捐赠二维码" width="240">
