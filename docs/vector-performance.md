# Java Vector API 与 AUTO 调度实测

在 AMD Ryzen 7 7735H、Windows x64、JDK 25.0.4.1 上，用同一张 500×500 样例图比较
Java `a9a3f16` 和本次优化。两版使用相同的 ONNX、词典、Vector 后端与 AUTO 策略。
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

## 实现与取舍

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
