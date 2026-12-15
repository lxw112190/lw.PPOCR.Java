package io.github.lxw112190.ppocr.runtime;

import io.github.lxw112190.ppocr.kernels.KernelBackend;
import io.github.lxw112190.ppocr.kernels.PanelProjectionBackend;
import io.github.lxw112190.ppocr.kernels.ProjectionArgMaxBackend;
import io.github.lxw112190.ppocr.model.LwmModel;
import io.github.lxw112190.ppocr.model.NodeInfo;
import io.github.lxw112190.ppocr.model.OcrErrorCode;
import io.github.lxw112190.ppocr.model.OcrException;
import io.github.lxw112190.ppocr.model.OperatorType;
import io.github.lxw112190.ppocr.model.TensorInfo;
import java.nio.ByteBuffer;
import java.util.Collections;
import java.util.List;

/** Specialized REC session which avoids materializing the terminal class matrix. */
public final class CtcProjectionSession implements AutoCloseable {
    public static final String DISABLE_PROPERTY = "lwppocr.disableProjectionFusion";

    private final InferenceSession prefix;
    private final ProjectionArgMaxBackend backend;
    private final PreparedMatMulWeights weights;
    private final float[] bias;
    private final float[] rowScratch;
    private final int rows;
    private float[] compatibilityOutput;
    private boolean closed;
    private int intraOp = 1;
    private final Tail tail;
    private final TensorShape inputShape;
    private LinePair pair;
    // Small vocabularies do not amortize the second workspace on short lines.
    private final boolean pairEnabled = !Boolean.getBoolean("lwppocr.disableRecPair");
    private final int pairMinimumClasses = Integer.getInteger("lwppocr.recPairMinimumClasses", 8192);

    private CtcProjectionSession(InferenceSession prefix, ProjectionArgMaxBackend backend,
                                 PreparedMatMulWeights weights, float[] bias,
                                 Tail tail, TensorShape inputShape) {
        this.rows = tail.rows;
        this.tail = tail;
        this.inputShape = inputShape;
        this.prefix = prefix;
        this.backend = backend;
        this.weights = weights;
        this.bias = bias;
        this.rowScratch = new float[backend.projectionScratchRows(rows, weights.getInner(),
                weights.getColumns()) * weights.getColumns()];
    }

    /** Returns null when the graph/backend does not safely support this specialization. */
    public static CtcProjectionSession tryCreate(LwmModel model, List<TensorShape> inputShapes,
                                                 KernelBackend kernelBackend, int classCount) {
        if (Boolean.getBoolean(DISABLE_PROPERTY) ||
                !(kernelBackend instanceof ProjectionArgMaxBackend)) return null;
        Tail tail = Tail.detect(model, inputShapes, classCount);
        if (tail == null) return null;
        ProjectionArgMaxBackend projection = (ProjectionArgMaxBackend) kernelBackend;
        if (!projection.supportsProjectionArgMax(tail.rows, tail.inner, tail.columns)) return null;

        InferenceSession prefix = new InferenceSession(model, inputShapes, kernelBackend,
                tail.projectionNodeIndex, tail.activationTensor);
        try {
            PreparedExecution execution = prefix.execution();
            float[] bias = execution.constant(tail.biasTensor);
            PreparedMatMulWeights prepared = execution.preparedMatMulWeights(
                    tail.weightTensor, tail.inner, tail.columns,
                    projection instanceof PanelProjectionBackend && tail.columns >= 1024
                            && !Boolean.getBoolean("lwppocr.disableProjectionPanel"));
            // Another backend may already own the shared representation.
            if (prepared == null || bias == null ||
                    (prepared.isPanelMajor() && !(projection instanceof PanelProjectionBackend))) {
                prefix.close();
                return null;
            }
            return new CtcProjectionSession(prefix, projection, prepared, bias,
                    tail, prefix.execution().shapes().get(model.getGraphInputs().get(0)));
        } catch (RuntimeException e) {
            prefix.close();
            throw e;
        }
    }

    public void run(float[] input, int[] bestIndices, float[] bestLogits,
                    float[] bestProbabilities) {
        ensureOpen();
        validateOutputs(bestIndices, bestLogits, bestProbabilities);
        if (compatibilityOutput == null) {
            compatibilityOutput = new float[prefix.outputView().length()];
        }
        prefix.run(input, compatibilityOutput);
        project(compatibilityOutput, 0, bestIndices, bestLogits, bestProbabilities);
    }

    /** Returns the input view of the prefix execution without allocating a copy. */
    public FloatTensorView inputView() {
        ensureOpen();
        return prefix.inputView();
    }

    /** Executes the prefix and projects its bound output without materializing activations. */
    public void runBound(int[] bestIndices, float[] bestLogits,
                         float[] bestProbabilities) {
        ensureOpen();
        validateOutputs(bestIndices, bestLogits, bestProbabilities);
        prefix.runBound();
        FloatTensorView activation = prefix.outputView();
        project(activation.array(), activation.offset(), bestIndices, bestLogits,
                bestProbabilities);
    }

    /** Run for greedy decoding only. Scores at blank positions can be zero. */
    public void runGreedy(int[] ids, float[] logits, float[] probabilities) {
        if (!weights.isPanelMajor()) {
            runBound(ids, logits, probabilities);
            return;
        }
        ensureOpen();
        validateOutputs(ids, logits, probabilities);
        prefix.runBound();
        FloatTensorView activation = prefix.outputView();
        ((PanelProjectionBackend) backend).projectGreedyPanels(activation.array(), activation.offset(),
                weights.data(), bias, rows, weights.getInner(), weights.getColumns(),
                ids, logits, probabilities, rowScratch);
    }

    /**
     * Lazily reserve the second input of a same-width pair. A null result
     * requests the ordinary single-line path. The views belong to this session.
     */
    public FloatTensorView tryPairInput() {
        ensureOpen();
        if (!pairEnabled || weights.getColumns() < pairMinimumClasses
                || !weights.isPanelMajor() || intraOp != 2
                || Runtime.getRuntime().availableProcessors() < 2
                || Boolean.getBoolean("lwppocr.disableIntraOp")
                || (long) rows * weights.getInner() > 262144
                || !((PanelProjectionBackend) backend).supportsPairedPanels(
                        rows, weights.getInner(), weights.getColumns())) return null;
        if (pair == null) pair = new LinePair();
        return pair.other.inputView();
    }

    /** Project two bound input lines as consecutive, independent time sequences. */
    public void runGreedyPair(int[] ids, float[] logits, float[] probabilities) {
        ensureOpen();
        if (pair == null || intraOp != 2) throw new IllegalStateException("REC pair not prepared");
        if (ids == null || logits == null || probabilities == null || ids.length < 2 * rows
                || logits.length < 2 * rows || probabilities.length < 2 * rows)
            throw new IllegalArgumentException("two compact CTC outputs required");
        // Spend the two-CPU budget on independent prefixes instead of submitting
        // every convolution to the same pool. Pool jobs must never submit jobs.
        prefix.setIntraOpParallelism(1);
        try {
            pair.executor.run(2, pair);
        } finally {
            prefix.setIntraOpParallelism(intraOp);
        }
        ((PanelProjectionBackend) backend).projectGreedyPanels(pair.activations, 0, weights.data(),
                bias, 2 * rows, weights.getInner(), weights.getColumns(),
                ids, logits, probabilities, rowScratch);
    }

    private final class LinePair implements OperatorParallelExecutor.Action {
        final OperatorParallelExecutor executor = new OperatorParallelExecutor();
        final float[] activations = new float[2 * rows * weights.getInner()];
        final InferenceSession other = new InferenceSession(prefix.execution().model(),
                Collections.singletonList(inputShape), (KernelBackend) backend,
                tail.projectionNodeIndex, tail.activationTensor);

        public void run(int shard, int shards) {
            InferenceSession lane = shard == 0 ? prefix : other;
            lane.runBound();
            FloatTensorView result = lane.outputView();
            System.arraycopy(result.array(), result.offset(), activations,
                    shard * result.length(), result.length());
        }
    }

    private void project(float[] activation, int activationOffset, int[] bestIndices,
                         float[] bestLogits, float[] bestProbabilities) {
        if (weights.isPanelMajor()) {
            ((PanelProjectionBackend) backend).projectPanels(activation, activationOffset, weights.data(),
                    bias, rows, weights.getInner(), weights.getColumns(), bestIndices, bestLogits,
                    bestProbabilities, rowScratch);
            return;
        }
        backend.projectionArgMax(activation, activationOffset, weights.data(), weights.offset(),
                bias, 0, rows, weights.getInner(), weights.getColumns(), bestIndices,
                bestLogits, bestProbabilities, rowScratch);
    }

    private void validateOutputs(int[] bestIndices, float[] bestLogits,
                                 float[] bestProbabilities) {
        if (bestIndices == null || bestLogits == null || bestProbabilities == null ||
                bestIndices.length < rows || bestLogits.length < rows ||
                bestProbabilities.length < rows) {
            throw new OcrException(OcrErrorCode.INVALID_ARGUMENT,
                    "compact CTC output is too small");
        }
    }

    public int getTimeSteps() { return rows; }

    public void setIntraOpParallelism(int count) {
        ensureOpen();
        prefix.setIntraOpParallelism(count);
        intraOp = count;
    }
    public int getClassCount() { return weights.getColumns(); }
    public int fusedConvCount() {
        ensureOpen();
        return prefix.fusedConvCount() + (pair == null ? 0 : pair.other.fusedConvCount());
    }

    public int preparedSessionCount() { ensureOpen(); return pair == null ? 1 : 2; }
    public long spatialScratchBytes() {
        ensureOpen();
        return prefix.spatialScratchBytes() + (pair == null ? 0 : pair.other.spatialScratchBytes());
    }
    /** Additional retained scratch, separate from the prefix graph workspace. */
    public long getProjectionScratchBytes() {
        return ((long) rowScratch.length + (pair == null ? 0 : pair.activations.length)) * Float.BYTES;
    }
    public long getDenseOutputBytesAvoided() { return (long) rows * weights.getColumns() * 4L; }
    public long getWorkspaceBytes() { ensureOpen(); return workspaceDiagnostics().getWorkspaceBytes(); }
    /** Returns the model-wide retained prepared projection matrix bytes. */
    public long getPackedWeightBytes() {
        ensureOpen();
        return prefix.execution().preparedMatMulWeightBytes();
    }
    /** Returns canonical FP32 constants materialized by the prefix graph. */
    public long getDecodedConstantBytes() { ensureOpen(); return prefix.decodedConstantBytes(); }
    public WorkspaceDiagnostics workspaceDiagnostics() {
        ensureOpen();
        return pair == null ? prefix.workspaceDiagnostics()
                : WorkspaceDiagnostics.aggregate(prefix.workspaceDiagnostics(), pair.other.workspaceDiagnostics());
    }

    @Override
    public void close() {
        if (!closed) {
            closed = true;
            if (pair != null) pair.other.close();
            prefix.close();
        }
    }

    private void ensureOpen() {
        if (closed) throw new OcrException(OcrErrorCode.INVALID_ARGUMENT,
                "CTC projection session is closed");
    }

    private static final class Tail {
        final int projectionNodeIndex;
        final int activationTensor;
        final int weightTensor;
        final int biasTensor;
        final int rows;
        final int inner;
        final int columns;

        Tail(int projectionNodeIndex, int activationTensor, int weightTensor, int biasTensor,
             int rows, int inner, int columns) {
            this.projectionNodeIndex = projectionNodeIndex;
            this.activationTensor = activationTensor;
            this.weightTensor = weightTensor;
            this.biasTensor = biasTensor;
            this.rows = rows;
            this.inner = inner;
            this.columns = columns;
        }

        static Tail detect(LwmModel model, List<TensorShape> inputShapes, int classCount) {
            if (model == null || inputShapes == null || classCount <= 0 ||
                    model.getGraphInputs().size() != 1 || model.getGraphOutputs().size() != 1) return null;
            CompiledModel compiled = CompiledModel.acquire(model);
            if (compiled.nodeCount() < 3) return null;
            int projectionIndex = compiled.nodeCount() - 3;
            int addIndex = compiled.nodeCount() - 2;
            int softmaxIndex = compiled.nodeCount() - 1;
            NodeInfo projection = compiled.node(projectionIndex);
            NodeInfo add = compiled.node(addIndex);
            NodeInfo softmax = compiled.node(softmaxIndex);
            if (projection.getOperator() != OperatorType.MAT_MUL ||
                    add.getOperator() != OperatorType.ADD ||
                    softmax.getOperator() != OperatorType.SOFTMAX) return null;
            int[] projectionInputs = compiled.nodeInputs(projectionIndex);
            int[] projectionOutputs = compiled.nodeOutputs(projectionIndex);
            int[] addInputs = compiled.nodeInputs(addIndex);
            int[] addOutputs = compiled.nodeOutputs(addIndex);
            int[] softmaxInputs = compiled.nodeInputs(softmaxIndex);
            int[] softmaxOutputs = compiled.nodeOutputs(softmaxIndex);
            if (projectionInputs.length != 2 || projectionOutputs.length != 1 ||
                    addInputs.length != 2 || addOutputs.length != 1 ||
                    softmaxInputs.length != 1 || softmaxOutputs.length != 1 ||
                    softmaxInputs[0] != addOutputs[0] ||
                    model.getGraphOutputs().get(0) != softmaxOutputs[0]) return null;
            int projectionOutput = projectionOutputs[0];
            int biasTensor;
            if (addInputs[0] == projectionOutput) biasTensor = addInputs[1];
            else if (addInputs[1] == projectionOutput) biasTensor = addInputs[0];
            else return null;

            List<TensorInfo> tensors = model.getTensors();
            int activationTensor = projectionInputs[0];
            int weightTensor = projectionInputs[1];
            if (!tensors.get(weightTensor).isConstant() || !tensors.get(biasTensor).isConstant()) return null;
            // The raw-to-prepared path is useful only when the projection owns
            // the matrix.  A shared constant must remain available through the
            // normal canonical accessor for the other consumer.
            if (compiled.tensorConsumerCount(weightTensor) != 1
                    || compiled.tensorLastUse(weightTensor) != projectionIndex) return null;
            if (compiled.tensorConsumerCount(projectionOutput) != 1 ||
                    compiled.tensorLastUse(projectionOutput) != addIndex ||
                    compiled.tensorConsumerCount(addOutputs[0]) != 1 ||
                    compiled.tensorLastUse(addOutputs[0]) != softmaxIndex ||
                    compiled.tensorConsumerCount(softmaxOutputs[0]) != 0 ||
                    compiled.tensorLastUse(softmaxOutputs[0]) != compiled.nodeCount()) return null;

            List<TensorShape> shapes = ShapeResolver.resolve(model, inputShapes);
            TensorShape activation = shapes.get(activationTensor);
            TensorShape weights = shapes.get(weightTensor);
            TensorShape bias = shapes.get(biasTensor);
            TensorShape projected = shapes.get(projectionOutput);
            TensorShape probabilities = shapes.get(softmaxOutputs[0]);
            if ((activation.getRank() != 2 && activation.getRank() != 3) ||
                    (activation.getRank() == 3 && activation.get(0) != 1) ||
                    weights.getRank() != 2 || bias.getRank() != 1 ||
                    !projected.equals(shapes.get(addOutputs[0])) ||
                    !projected.equals(probabilities)) return null;
            int inner = activation.get(activation.getRank() - 1);
            int rows = activation.get(activation.getRank() - 2);
            int columns = weights.get(1);
            if (weights.get(0) != inner || bias.get(0) != columns ||
                    columns != classCount || projected.get(projected.getRank() - 2) != rows ||
                    projected.get(projected.getRank() - 1) != columns) return null;
            ByteBuffer parameters = compiled.parameterData(softmaxIndex);
            int axis = parameters.getInt(4);
            if (axis < 0) axis += projected.getRank();
            if (axis != projected.getRank() - 1) return null;
            return new Tail(projectionIndex, activationTensor, weightTensor, biasTensor,
                    rows, inner, columns);
        }
    }
}
