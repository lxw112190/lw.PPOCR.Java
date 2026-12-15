# Java Vector API 与 AUTO 调度实测

## 逐通道卷积、激活融合与同宽双行投影

以 Java `0ac0b33` 为基线。在 Ryzen 7 7735H、Windows x64、JDK 25.0.4.1 上使用
Vector 256 位和 AUTO，JVM 可见 8 个处理器。DET 最长边上限和 REC 自适应宽度上限均为
960，CLS 开启。样例为 500×500、16 行，三套 ONNX 权重与字典取自同一份 C 仓库。

每个进程预热 6 次，测量 7 次。首轮先测基线，次轮先测新版，每次均启动新 JVM。
单轮为完整 OCR 中位数，汇总取两轮中位数的算术平均。计时从已解码像素开始，包含
检测、裁剪、方向分类、旋转、识别和排序。下表每格按基线 → 新版排列。

| 模型 | 首轮 ms | 次轮 ms | 汇总 ms | 耗时下降 | GC 后堆 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | 149.52 → 143.46 | 114.29 → 104.79 | 131.91 → 124.13 | 5.9% | 59.8 → 59.9 |
| Small | 498.61 → 456.97 | 382.43 → 351.04 | 440.52 → 404.00 | 8.3% | 165.3 → 198.9 |
| Medium | 1910.36 → 1867.83 | 2299.61 → 2192.74 | 2104.98 → 2030.29 | 3.5% | 470.8 → 515.0 |

Medium 反向轮第一次运行时，基线中位数达到 19,704 ms，监测到每次 OCR 累计分配
约 342 GB。该轮两版均剔除，表中使用相同参数重新测得的一对结果。累计分配量与
GC 后保留堆、进程峰值内存是三种不同指标。样图轮间波动明显，不能据此推断其他
文档的加速幅度。逐行对照两版的 48 行结果，文字、顺序、坐标、方向和旋转标记一致，
各分数最大绝对差约 1.3 × 10⁻⁷。

- 逐通道卷积对称填充、横向步长 1、纵向步长 1 或 2、无空洞时，3×3 和 5×5
  与 7×7、9×9 共用寄存器累加路径。简单 ReLU、HardSwish 在写回前执行。
  带残差、缩放或额外偏置时沿用通用后处理。
- REC 在每组预算恰好为两个算子线程、投影至少 8192 类且单行投影输入最多 262144
  个浮点数时，可将同宽的两行分别执行前段网络，再合并为一次词典投影，分开做 CTC
  去重和打分。奇数尾行单独执行。Tiny、默认 MANUAL/1 和不支持配对的后端保留单行路径。
- 额外工作区按组延迟分配，权重仍共享。可用 `-Dlwppocr.disableRecPair=true`
  关闭配对。贪心解码跳过空白帧的概率归一化，仍检查所有 logit 是否有限。
  请求完整概率的投影接口保留空白帧分数。

### 同机 C 参考

将 Java 解码的像素转成 PPM，同机使用现有 `lw-ocr-benchmark` AVX2 构建、
4 workers、相同 ONNX、字典、预热及测量次数。按 Tiny、Small、Medium 排列，
C 的 OCR 均值分别为 52.09、264.39、1293.40 ms，Java 新版两轮均值的平均值分别为
124.01、404.04、2040.95 ms。Java AUTO 为 DET 分配 8 个线程，REC 使用 4 组、
每组 2 个线程。两端的调度和计时实现不同，C 只作性能参照，逐行一致性验证针对 Java 新旧版。

## 历史基线对照

在 AMD Ryzen 7 7735H、Windows x64、JDK 25.0.4.1 上，用同一张 500×500 样例图比较
Java `a9a3f16` 和 `0ac0b33`。两版使用相同的 ONNX、词典、Vector 后端与 AUTO 策略。
JVM 可见 8 个处理器，首选向量宽度为 256 位。DET 最长边上限 960，REC 使用默认自适应宽度，
开启 CLS。每个模型每版各启动一个新 JVM，先运行基线，再运行优化版。

| 模型 | 基线中位数 ms | 优化后中位数 ms | 加速比 | 基线 GC 后堆 MiB | 优化后 GC 后堆 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | 184.15 | 140.47 | 1.31× | 56.3 | 59.8 |
| Small | 688.88 | 484.50 | 1.42× | 155.2 | 165.3 |
| Medium | 3568.93 | 2261.14 | 1.58× | 455.2 | 470.8 |

计时从已解码图像开始，覆盖检测、裁剪、方向分类、旋转和识别。模型加载、图片解码和
单独的算子分析调用均在计时区间之外。预热 6 次（含首次推理），测量 7 次。
表中为 `median_ms` 和 `heap_after_gc_bytes`。GC 后 Java 堆与进程峰值工作集口径不同。
这组数据只反映一个样本的稳态表现。首次推理还受 JIT 编译影响，Tiny 本轮从 2097 ms
增加至 2180 ms。批量文档、冷启动或其他 CPU 需要分别测试。

另用公开的 `PaddleOcrImageIo.recognize` 接口逐行比较。三个模型各返回 16 行，
文本、顺序、框坐标、方向标签和旋转标记逐行一致。检测和识别分数的最大绝对差约为
1.4 × 10⁻⁷。该检查比较两版输出，不能用来推断真实语料的识别准确率。

### 当时的实现与取舍

- DET 在 AUTO 下最多使用 8 个算子线程。REC 将文字行按宽度分组，优先处理预计工作量
  大的组。最重的组达到平均负载的 1.25 倍且至少有两行时，可拆成两份。额外的
  Session 独占工作区，所有宽度合计最多保留一个。更换已有备用宽度前需要连续两次
  符合拆分条件的请求选中相同的新宽度，减少重复建图。低内存场景可将行并行度设为 1。
- 256 位卷积使用 32 个像素和两个输出通道的计算块。16 像素尾块复用同一条热路径，
  只写回有效范围。空间卷积沿用 IC、KH、KW 累加顺序。非有限权重与负零偏置使用
  跳过无效采样点的计算路径。
- REC 词典投影从模型字节直接生成连续的 16 类权重块。末块按真实类数存储，各宽度共享。
  概率归一化使用固定的分道求和顺序，减少不同 JIT 编译阶段的舍入差异。
- 实现借鉴了 lw.PPOCR.C 的卷积分块、SimdPaddleOCR 的并行预算和 SimdOnnx 的
  GEMM 调度与 ArgMax 投影。Java 端仍使用 NCHW 和 JDK Vector API，无需加载原生库。

## 在 Windows 上复测

将 `lw.PPOCR.C`（本次使用 `3715c0e`）与 Java 仓库放在同一父目录。
在两版 Java 仓库根目录分别使用 JDK 25 和 Maven 运行以下 PowerShell 命令。

```powershell
mvn -B clean verify
if ($LASTEXITCODE) { throw 'Build failed' }
$cp = 'lw-ppocr-core/target/classes;lw-ppocr-imageio/target/classes;lw-ppocr-vector/target/classes;lw-ppocr-benchmark/target/classes;lw-ppocr-core/src/test/resources'
foreach ($model in 'tiny', 'small', 'medium') {
    java -XX:ActiveProcessorCount=8 -Xms64m -Xmx3g --add-modules jdk.incubator.vector `
        "-Dlwppocr.benchmark.modelsRoot=../lw.PPOCR.C/models" `
        "-Dlwppocr.benchmark.variant=$model" -cp $cp `
        io.github.lxw112190.ppocr.benchmark.FullOcrPerformanceMain 6 7 960 vector auto
    if ($LASTEXITCODE) { throw "Benchmark failed for $model" }
}
```

应用程序使用 `new VectorBackend()` 并通过 `PaddleOcrOptions.builder().setParallelism(0).build()`
启用 AUTO。启动 JVM 时加上 `--add-modules jdk.incubator.vector`。默认 MANUAL 策略保持不变。
