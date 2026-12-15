package io.github.lxw112190.ppocr.vector;

import io.github.lxw112190.ppocr.kernels.BinaryOp;
import io.github.lxw112190.ppocr.kernels.FusedGeluBackend;
import io.github.lxw112190.ppocr.kernels.ConvEpilogue;
import io.github.lxw112190.ppocr.kernels.ConvEpilogueBackend;
import io.github.lxw112190.ppocr.kernels.PreparedConvBackend;
import io.github.lxw112190.ppocr.kernels.PreparedConvEpilogueRowsBackend;
import io.github.lxw112190.ppocr.kernels.ConvTransposeRowsBackend;
import io.github.lxw112190.ppocr.kernels.InPlaceElementwiseBackend;
import io.github.lxw112190.ppocr.kernels.KernelBackend;
import io.github.lxw112190.ppocr.kernels.PanelProjectionBackend;
import io.github.lxw112190.ppocr.kernels.ScalarBackend;
import io.github.lxw112190.ppocr.runtime.BinaryPlan;
import io.github.lxw112190.ppocr.runtime.BinaryVariant;
import java.util.Arrays;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorShuffle;
import jdk.incubator.vector.VectorSpecies;

/** Optional JDK 25 Vector API backend with scalar fallback for unsupported kernels. */
public final class VectorBackend implements KernelBackend, FusedGeluBackend,
        PanelProjectionBackend, InPlaceElementwiseBackend, ConvEpilogueBackend, PreparedConvBackend,
        ConvTransposeRowsBackend, PreparedConvEpilogueRowsBackend {
    private static final VectorSpecies<Float> SPECIES = VectorSupport.F32;
    private static final VectorShuffle<Float> ZIP_LOW = VectorShuffle.fromOp(SPECIES, i -> i / 2);
    private static final VectorShuffle<Float> ZIP_HIGH = VectorShuffle.fromOp(SPECIES, i -> SPECIES.length() / 2 + i / 2);
    private static final VectorMask<Float> ZIP_ODD = VectorMask.fromLong(SPECIES, 0xAAAAAAAAAAAAAAAAL);
    private final ScalarBackend scalar = new ScalarBackend();
    private final VectorPreparedConv.Weights spatialWeights = new VectorPreparedConv.Weights();

    public PreparedConvBackend.Kernel prepareConv(float[] weights, int offset, int[] parameters) {
        if (!Boolean.getBoolean("lwppocr.disableLargePointwise")) {
            PreparedConvBackend.Kernel large = VectorLargePointwise.prepare(weights, offset, parameters);
            if (large != null) return large;
        }
        return Boolean.getBoolean("lwppocr.disableSpatialPanel") ? null
                : VectorPreparedConv.prepare(spatialWeights, weights, offset, parameters);
    }

    public long preparedConvWeightBytes() { return spatialWeights.bytes(); }

    public void finishPreparedConv(float[] output, int offset, int batch, int channels, int plane,
                                    ConvEpilogue epilogue, float[] residual, int residualOffset) {
        if (epilogue != null) VectorConvEpilogue.finish(output, offset, batch, channels, plane,
                epilogue, 0, residual, residualOffset, this);
    }

    public int preparedEpilogueChannelAlignment() { return SPECIES.length(); }
    public void finishPreparedConvChannels(float[] output,int offset,int channels,int plane,
            ConvEpilogue epilogue,float[] residual,int residualOffset,int firstChannel,int endChannel) {
        VectorConvEpilogue.finish(output,offset+firstChannel*plane,1,endChannel-firstChannel,plane,
                epilogue,firstChannel,residual,residualOffset+firstChannel*plane,this);
    }

    @Override
    public void add(float[] left, int leftOffset, float[] right, int rightOffset,
                    float[] output, int outputOffset, int length) {
        int bound = SPECIES.loopBound(length);
        int i = 0;
        for (; i < bound; i += SPECIES.length()) {
            FloatVector.fromArray(SPECIES, left, leftOffset + i)
                    .add(FloatVector.fromArray(SPECIES, right, rightOffset + i))
                    .intoArray(output, outputOffset + i);
        }
        for (; i < length; i++) output[outputOffset + i] = left[leftOffset + i] + right[rightOffset + i];
    }

    @Override
    public void mul(float[] left, int leftOffset, float[] right, int rightOffset,
                    float[] output, int outputOffset, int length) {
        int bound = SPECIES.loopBound(length);
        int i = 0;
        for (; i < bound; i += SPECIES.length()) {
            FloatVector.fromArray(SPECIES, left, leftOffset + i)
                    .mul(FloatVector.fromArray(SPECIES, right, rightOffset + i))
                    .intoArray(output, outputOffset + i);
        }
        for (; i < length; i++) output[outputOffset + i] = left[leftOffset + i] * right[rightOffset + i];
    }

    @Override
    public void div(float[] left, int leftOffset, float[] right, int rightOffset,
                    float[] output, int outputOffset, int length) {
        int bound = SPECIES.loopBound(length);
        int i = 0;
        for (; i < bound; i += SPECIES.length()) {
            FloatVector.fromArray(SPECIES, left, leftOffset + i)
                    .div(FloatVector.fromArray(SPECIES, right, rightOffset + i))
                    .intoArray(output, outputOffset + i);
        }
        for (; i < length; i++) output[outputOffset + i] = left[leftOffset + i] / right[rightOffset + i];
    }

    @Override
    public void sub(float[] left, int leftOffset, float[] right, int rightOffset,
                    float[] output, int outputOffset, int length) {
        int bound = SPECIES.loopBound(length);
        int i = 0;
        for (; i < bound; i += SPECIES.length()) {
            FloatVector.fromArray(SPECIES, left, leftOffset + i)
                    .sub(FloatVector.fromArray(SPECIES, right, rightOffset + i))
                    .intoArray(output, outputOffset + i);
        }
        for (; i < length; i++) output[outputOffset + i] = left[leftOffset + i] - right[rightOffset + i];
    }

    @Override
    public void binary(BinaryOp operation, float[] left, int leftOffset, float[] right,
                       int rightOffset, float[] output, int outputOffset, BinaryPlan plan) {
        if (operation == BinaryOp.POW) {
            scalar.binary(operation, left, leftOffset, right, rightOffset, output, outputOffset, plan);
            return;
        }
        if (plan.getVariant() == BinaryVariant.SAME_SHAPE) {
            binaryContiguous(operation, left, leftOffset, 1, right, rightOffset, 1,
                    output, outputOffset, plan.getOutputLength());
            return;
        }
        if (plan.getVariant() == BinaryVariant.RIGHT_SCALAR) {
            binaryContiguous(operation, left, leftOffset, 1, right, rightOffset, 0,
                    output, outputOffset, plan.getOutputLength());
            return;
        }
        if (plan.getVariant() == BinaryVariant.LEFT_SCALAR) {
            binaryContiguous(operation, left, leftOffset, 0, right, rightOffset, 1,
                    output, outputOffset, plan.getOutputLength());
            return;
        }
        binaryBroadcast(operation, left, leftOffset, right, rightOffset, output, outputOffset, plan);
    }

    private static void binaryBroadcast(BinaryOp operation, float[] left, int leftOffset,
                                        float[] right, int rightOffset, float[] output,
                                        int outputOffset, BinaryPlan plan) {
        int lastAxis = plan.getRank() - 1;
        int inner = plan.getOutputDimension(lastAxis);
        int rows = plan.getOutputLength() / inner;
        int leftInnerStride = plan.getLeftStride(lastAxis);
        int rightInnerStride = plan.getRightStride(lastAxis);
        for (int row = 0; row < rows; row++) {
            int remainder = row;
            int leftIndex = 0;
            int rightIndex = 0;
            for (int axis = lastAxis - 1; axis >= 0; axis--) {
                int coordinate = remainder % plan.getOutputDimension(axis);
                remainder /= plan.getOutputDimension(axis);
                leftIndex += coordinate * plan.getLeftStride(axis);
                rightIndex += coordinate * plan.getRightStride(axis);
            }
            binaryContiguous(operation, left, leftOffset + leftIndex, leftInnerStride,
                    right, rightOffset + rightIndex, rightInnerStride,
                    output, outputOffset + row * inner, inner);
        }
    }

    private static void binaryContiguous(BinaryOp operation, float[] left, int leftOffset,
                                         int leftStride, float[] right, int rightOffset,
                                         int rightStride, float[] output, int outputOffset,
                                         int length) {
        int bound = SPECIES.loopBound(length);
        int i = 0;
        if (leftStride == 0 && rightStride == 0) {
            Arrays.fill(output, outputOffset, outputOffset + length,
                    apply(operation, left[leftOffset], right[rightOffset]));
            return;
        } else if (leftStride == 0) {
            float scalarValue = left[leftOffset];
            for (; i < bound; i += SPECIES.length()) {
                applyLeftScalar(operation, scalarValue,
                        FloatVector.fromArray(SPECIES, right, rightOffset + i))
                        .intoArray(output, outputOffset + i);
            }
        } else if (rightStride == 0) {
            float scalarValue = right[rightOffset];
            for (; i < bound; i += SPECIES.length()) {
                applyRightScalar(operation,
                        FloatVector.fromArray(SPECIES, left, leftOffset + i), scalarValue)
                        .intoArray(output, outputOffset + i);
            }
        } else {
            for (; i < bound; i += SPECIES.length()) {
                apply(operation, FloatVector.fromArray(SPECIES, left, leftOffset + i),
                        FloatVector.fromArray(SPECIES, right, rightOffset + i))
                        .intoArray(output, outputOffset + i);
            }
        }
        for (; i < length; i++) {
            float a = left[leftOffset + i * leftStride];
            float b = right[rightOffset + i * rightStride];
            output[outputOffset + i] = apply(operation, a, b);
        }
    }

    private static FloatVector applyRightScalar(BinaryOp operation, FloatVector left, float right) {
        switch (operation) {
            case ADD: return left.add(right);
            case MUL: return left.mul(right);
            case DIV: return left.div(right);
            case SUB: return left.sub(right);
            default: throw new AssertionError("unsupported vector binary operation: " + operation);
        }
    }

    private static FloatVector applyLeftScalar(BinaryOp operation, float left, FloatVector right) {
        switch (operation) {
            case ADD: return right.add(left);
            case MUL: return right.mul(left);
            case DIV: return FloatVector.broadcast(SPECIES, left).div(right);
            case SUB: return right.neg().add(left);
            default: throw new AssertionError("unsupported vector binary operation: " + operation);
        }
    }

    private static FloatVector apply(BinaryOp operation, FloatVector left, FloatVector right) {
        switch (operation) {
            case ADD: return left.add(right);
            case MUL: return left.mul(right);
            case DIV: return left.div(right);
            case SUB: return left.sub(right);
            default: throw new AssertionError("unsupported vector binary operation: " + operation);
        }
    }

    private static float apply(BinaryOp operation, float left, float right) {
        switch (operation) {
            case ADD: return left + right;
            case MUL: return left * right;
            case DIV: return left / right;
            case SUB: return left - right;
            default: throw new AssertionError("unsupported vector binary operation: " + operation);
        }
    }

    @Override
    public void relu(float[] input, int inputOffset, float[] output, int outputOffset, int length) {
        int bound = SPECIES.loopBound(length);
        int i = 0;
        for (; i < bound; i += SPECIES.length()) {
            FloatVector.fromArray(SPECIES, input, inputOffset + i).max(0.0f)
                    .intoArray(output, outputOffset + i);
        }
        for (; i < length; i++) output[outputOffset + i] = Math.max(0.0f, input[inputOffset + i]);
    }

    @Override public void sigmoid(float[] input, int inputOffset, float[] output, int outputOffset, int length) {
        scalar.sigmoid(input, inputOffset, output, outputOffset, length);
    }
    @Override
    public void erf(float[] input, int inputOffset, float[] output, int outputOffset, int length) {
        int bound = SPECIES.loopBound(length);
        int i = 0;
        for (; i < bound; i += SPECIES.length()) {
            FloatVector value = FloatVector.fromArray(SPECIES, input, inputOffset + i);
            erf(value).intoArray(output, outputOffset + i);
        }
        if (i < length) scalar.erf(input, inputOffset + i, output, outputOffset + i, length - i);
    }

    @Override
    public void gelu(float[] input, int inputOffset, float[] output, int outputOffset,
                     int length, float divisor, float addend, float multiplier) {
        int bound = SPECIES.loopBound(length);
        int i = 0;
        for (; i < bound; i += SPECIES.length()) {
            FloatVector value = FloatVector.fromArray(SPECIES, input, inputOffset + i);
            erf(value.div(divisor)).add(addend).mul(value).mul(multiplier)
                    .intoArray(output, outputOffset + i);
        }
        for (; i < length; i++) {
            float value = input[inputOffset + i];
            output[outputOffset + i] = ((erfScalar(value / divisor) + addend) * value)
                    * multiplier;
        }
    }

    private static FloatVector erf(FloatVector value) {
        VectorMask<Float> negative = value.compare(VectorOperators.LT, 0.0f);
        FloatVector magnitude = value.abs();
        FloatVector t = FloatVector.broadcast(SPECIES, 1.0f)
                .div(magnitude.mul(0.3275911f).add(1.0f));
        FloatVector polynomial = t.mul(1.061405429f).sub(1.453152027f)
                .mul(t).add(1.421413741f)
                .mul(t).sub(0.284496736f)
                .mul(t).add(0.254829592f)
                .mul(t);
        FloatVector result = polynomial.mul(magnitude.mul(magnitude).neg()
                .lanewise(VectorOperators.EXP)).neg().add(1.0f);
        return result.blend(result.neg(), negative);
    }

    private static float erfScalar(float input) {
        double value = input;
        double sign = value < 0 ? -1.0 : 1.0;
        value = Math.abs(value);
        double t = 1.0 / (1.0 + 0.3275911 * value);
        double polynomial = (((((1.061405429 * t - 1.453152027) * t)
                + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        return (float) (sign * (1.0 - polynomial * Math.exp(-value * value)));
    }
    @Override public void hardSigmoid(float[] input, int inputOffset, float[] output, int outputOffset,
                                      int length, float alpha, float beta) {
        int bound = SPECIES.loopBound(length);
        int i = 0;
        for (; i < bound; i += SPECIES.length()) {
            FloatVector.fromArray(SPECIES, input, inputOffset + i).mul(alpha).add(beta)
                    .max(0.0f).min(1.0f).intoArray(output, outputOffset + i);
        }
        for (; i < length; i++) {
            output[outputOffset + i] = Math.max(0.0f,
                    Math.min(1.0f, alpha * input[inputOffset + i] + beta));
        }
    }
    @Override public void sqrt(float[] input, int inputOffset, float[] output, int outputOffset, int length) {
        scalar.sqrt(input, inputOffset, output, outputOffset, length);
    }
    @Override public void pow(float[] left, int leftOffset, float[] right, int rightOffset,
                              float[] output, int outputOffset, int length) {
        scalar.pow(left, leftOffset, right, rightOffset, output, outputOffset, length);
    }
    @Override
    public void reduceMean(float[] input, int inputOffset, float[] output, int outputOffset,
                           int[] dimensions, int[] axes, boolean keepDimensions) {
        int firstReduced = contiguousReducedSuffix(dimensions.length, axes);
        if (firstReduced < 0) {
            scalar.reduceMean(input, inputOffset, output, outputOffset, dimensions, axes, keepDimensions);
            return;
        }
        int reducedElements = 1;
        for (int axis = firstReduced; axis < dimensions.length; axis++) {
            reducedElements = Math.multiplyExact(reducedElements, dimensions[axis]);
        }
        int outer = 1;
        for (int axis = 0; axis < firstReduced; axis++) {
            outer = Math.multiplyExact(outer, dimensions[axis]);
        }
        int bound = SPECIES.loopBound(reducedElements);
        for (int index = 0; index < outer; index++) {
            int base = inputOffset + index * reducedElements;
            FloatVector vectorSum = FloatVector.zero(SPECIES);
            int element = 0;
            for (; element < bound; element += SPECIES.length()) {
                vectorSum = vectorSum.add(FloatVector.fromArray(SPECIES, input, base + element));
            }
            float sum = vectorSum.reduceLanes(VectorOperators.ADD);
            for (; element < reducedElements; element++) sum += input[base + element];
            output[outputOffset + index] = sum / reducedElements;
        }
    }

    private static int contiguousReducedSuffix(int rank, int[] axes) {
        if (axes.length == 0) return -1;
        int first = rank;
        for (int i = 0; i < axes.length; i++) {
            int axisValue = axes[i];
            int axis = axisValue < 0 ? axisValue + rank : axisValue;
            if (axis < 0 || axis >= rank) return -1;
            for (int previous = 0; previous < i; previous++) {
                int previousAxis = axes[previous] < 0 ? axes[previous] + rank : axes[previous];
                if (previousAxis == axis) return -1;
            }
            first = Math.min(first, axis);
        }
        if (rank - first != axes.length) return -1;
        for (int axis = first; axis < rank; axis++) {
            boolean present = false;
            for (int axisValue : axes) {
                int normalized = axisValue < 0 ? axisValue + rank : axisValue;
                if (normalized == axis) {
                    present = true;
                    break;
                }
            }
            if (!present) return -1;
        }
        return first;
    }
    @Override public void concat(float[][] inputs, int[] inputOffsets, float[] output, int outputOffset,
                                 int[] dimensions, int axis, int[] axisSizes) {
        scalar.concat(inputs, inputOffsets, output, outputOffset, dimensions, axis, axisSizes);
    }
    @Override public void slice(float[] input, int inputOffset, float[] output, int outputOffset,
                                int[] dimensions, int[] starts, int[] axes, int[] steps) {
        scalar.slice(input, inputOffset, output, outputOffset, dimensions, starts, axes, steps);
    }

    @Override
    public void matMul(float[] left, int leftOffset, float[] right, int rightOffset,
                       float[] output, int outputOffset, int rows, int inner, int columns) {
        VectorMatMulKernel.multiply(left, leftOffset, right, rightOffset,
                output, outputOffset, rows, inner, columns);
    }

    @Override
    public boolean supportsProjectionArgMax(int rows, int inner, int columns) {
        return rows > 0 && inner > 0 && columns > 0;
    }

    @Override
    public int convEpilogueAlignment() { return SPECIES.length(); }

    @Override
    public void convEpilogue(float[] input, int inputOffset, float[] weights, int weightOffset,
                             float[] bias, int biasOffset, float[] output, int outputOffset,
                             int batch, int channels, int height, int width, int outputChannels,
                             int kh, int kw, int sh, int sw, int dh, int dw,
                             int pt, int pl, int pb, int pr, int groups, int oh, int ow,
                             ConvEpilogue epilogue, int channelBase, float[] residual, int residualOffset) {
        if (VectorDepthwiseRegister.supports(channels, outputChannels, groups, height, width,
                kh, kw, sh, sw, dh, dw, pt, pl, pb, pr, oh, ow)
                && epilogue.factor == null && epilogue.postBias == null && residual == null
                && (epilogue.activation == ConvEpilogue.RELU || epilogue.activation == ConvEpilogue.HARD_SWISH)) {
            VectorDepthwiseRegister.apply(input, inputOffset, weights, weightOffset, bias, biasOffset,
                    output, outputOffset, batch, channels, height, width, kh, sh, oh, epilogue);
            return;
        }
        conv(input, inputOffset, weights, weightOffset, bias, biasOffset, output, outputOffset,
                batch, channels, height, width, outputChannels, kh, kw, sh, sw, dh, dw,
                pt, pl, pb, pr, groups, oh, ow);
        int plane = oh * ow;
        if (epilogue.activation == ConvEpilogue.GELU && epilogue.factor == null
                && epilogue.postBias == null && residual == null) {
            gelu(output, outputOffset, output, outputOffset, batch * outputChannels * plane,
                    epilogue.divisor, epilogue.addend, epilogue.multiplier);
        } else {
            VectorConvEpilogue.finish(output, outputOffset, batch, outputChannels, plane,
                    epilogue, channelBase, residual, residualOffset, this);
        }
    }

    @Override
    public int projectionScratchRows(int rows, int inner, int columns) {
        return Math.min(rows, Boolean.getBoolean("lwppocr.disableProjectionPanel") ? 4 : 32);
    }

    @Override
    public void projectPanels(float[] activations, int activationOffset, float[] panels,
                              float[] bias, int rows, int inner, int columns,
                              int[] indices, float[] logits, float[] probabilities, float[] scratch) {
        project(activations, activationOffset, panels, bias, rows, inner, columns,
                indices, logits, probabilities, scratch, false);
    }

    @Override
    public boolean supportsPairedPanels(int rowsPerLine, int inner, int columns) {
        return supportsProjectionArgMax(2 * rowsPerLine, inner, columns);
    }

    @Override
    public void projectGreedyPanels(float[] activations, int activationOffset, float[] panels,
                              float[] bias, int rows, int inner, int columns,
                              int[] indices, float[] logits, float[] probabilities, float[] scratch) {
        project(activations, activationOffset, panels, bias, rows, inner, columns,
                indices, logits, probabilities, scratch, true);
    }

    private static void project(float[] activations, int activationOffset, float[] panels,
                              float[] bias, int rows, int inner, int columns,
                              int[] indices, float[] logits, float[] probabilities, float[] scratch, boolean greedy) {
        if (activations == null || panels == null || bias == null || indices == null
                || logits == null || probabilities == null || scratch == null
                || rows <= 0 || inner <= 0 || columns <= 0 || activationOffset < 0
                || (long) rows * inner > activations.length - activationOffset
                || (long) inner * columns > panels.length || bias.length < columns
                || indices.length < rows || logits.length < rows || probabilities.length < rows
                || scratch.length < columns) {
            throw new IllegalArgumentException("invalid panel projection dimensions");
        }
        int tile = Math.min(32, scratch.length / columns);
        for (int base = 0; base < rows; base += tile) {
            int n = Math.min(tile, rows - base);
            VectorMatMulKernel.multiplyPanels(activations, activationOffset + base * inner, panels,
                    scratch, n, inner, columns);
            VectorProjectionArgMaxKernel.finish(scratch, n, columns, bias, 0,
                    indices, logits, probabilities, base, greedy);
        }
    }

    @Override
    public void projectionArgMax(float[] activations, int activationOffset,
                                 float[] weights, int weightOffset,
                                 float[] bias, int biasOffset,
                                 int rows, int inner, int columns,
                                 int[] bestIndices, float[] bestLogits,
                                 float[] bestProbabilities, float[] rowScratch) {
        if (activations == null || weights == null || bias == null || bestIndices == null ||
                bestLogits == null || bestProbabilities == null || rowScratch == null ||
                rows <= 0 || inner <= 0 || columns <= 0 || activationOffset < 0 ||
                weightOffset < 0 || biasOffset < 0 ||
                (long) rows * inner > activations.length - activationOffset ||
                (long) inner * columns > weights.length - weightOffset ||
                columns > bias.length - biasOffset || bestIndices.length < rows ||
                bestLogits.length < rows || bestProbabilities.length < rows ||
                rowScratch.length < (long) Math.min(rows, 4) * columns) {
            throw new IllegalArgumentException("projection buffers or dimensions are invalid");
        }
        int rowTile = Math.min(32, rowScratch.length / columns);
        for (int rowBase = 0; rowBase < rows; rowBase += rowTile) {
            int blockRows = Math.min(rowTile, rows - rowBase);
            matMul(activations, activationOffset + rowBase * inner, weights, weightOffset,
                    rowScratch, 0, blockRows, inner, columns);
            VectorProjectionArgMaxKernel.finish(rowScratch, blockRows, columns, bias, biasOffset,
                    bestIndices, bestLogits, bestProbabilities, rowBase, false);
        }
    }

    @Override
    public void conv(float[] input, int inputOffset, float[] weights, int weightOffset,
                     float[] bias, int biasOffset, float[] output, int outputOffset,
                     int batch, int channels, int height, int width, int outputChannels,
                     int kernelHeight, int kernelWidth, int strideHeight, int strideWidth,
                     int dilationHeight, int dilationWidth, int padTop, int padLeft,
                     int groups, int outputHeight, int outputWidth) {
        conv(input, inputOffset, weights, weightOffset, bias, biasOffset, output, outputOffset,
                batch, channels, height, width, outputChannels, kernelHeight, kernelWidth,
                strideHeight, strideWidth, dilationHeight, dilationWidth, padTop, padLeft,
                padTop, padLeft, groups, outputHeight, outputWidth);
    }

    @Override
    public void conv(float[] input, int inputOffset, float[] weights, int weightOffset,
                     float[] bias, int biasOffset, float[] output, int outputOffset,
                     int batch, int channels, int height, int width, int outputChannels,
                     int kernelHeight, int kernelWidth, int strideHeight, int strideWidth,
                     int dilationHeight, int dilationWidth, int padTop, int padLeft,
                     int padBottom, int padRight, int groups, int outputHeight, int outputWidth) {
        if (kernelHeight == 1 && kernelWidth == 1 && strideHeight == 1 && strideWidth == 1 &&
                dilationHeight == 1 && dilationWidth == 1 && padTop == 0 && padLeft == 0 &&
                padBottom == 0 && padRight == 0 && outputHeight == height && outputWidth == width) {
            VectorPointwiseKernel.apply(input, inputOffset, weights, weightOffset, bias, biasOffset, output,
                    outputOffset, batch, channels, height * width, outputChannels, groups);
            return;
        }
        if (groups == channels && outputChannels == channels && strideWidth == 1) {
            if (VectorDepthwiseRegister.supports(channels, outputChannels, groups, height, width,
                    kernelHeight, kernelWidth, strideHeight, strideWidth, dilationHeight, dilationWidth,
                    padTop, padLeft, padBottom, padRight, outputHeight, outputWidth)) {
                VectorDepthwiseRegister.apply(input, inputOffset, weights, weightOffset, bias, biasOffset,
                        output, outputOffset, batch, channels, height, width,
                        kernelHeight, strideHeight, outputHeight, null);
                return;
            }
            if (kernelHeight == 5 && kernelWidth == 5 && strideHeight == 1
                    && dilationHeight == 1 && dilationWidth == 1
                    && padTop == 2 && padLeft == 2 && padBottom == 2 && padRight == 2
                    && outputHeight == height && outputWidth == width && width >= 5) {
                depthwiseFiveByFive(input, inputOffset, weights, weightOffset, bias, biasOffset,
                        output, outputOffset, batch, channels, height, width);
                return;
            }
            depthwise(input, inputOffset, weights, weightOffset, bias, biasOffset, output,
                    outputOffset, batch, channels, height, width, kernelHeight, kernelWidth,
                    strideHeight, dilationHeight, dilationWidth, padTop, padLeft,
                    outputHeight, outputWidth);
            return;
        }
        if (strideWidth == 1) {
            if (!Boolean.getBoolean("lwppocr.disableWideConv") && groups == 1
                    && ((kernelHeight == 7 && kernelWidth == 7)
                        || (kernelHeight == 1 && kernelWidth == 7)
                        || (kernelHeight == 7 && kernelWidth == 1))
                    && strideHeight == 1 && dilationHeight == 1 && dilationWidth == 1
                    && padTop == kernelHeight / 2 && padBottom == padTop
                    && padLeft == kernelWidth / 2 && padRight == padLeft
                    && outputHeight == height && outputWidth == width) {
                VectorWideConv.apply(input, inputOffset, weights, weightOffset, bias, biasOffset,
                        output, outputOffset, batch, channels, height, width, outputChannels,
                        kernelHeight, kernelWidth, padTop, padLeft);
                return;
            }
            if (groups == 1 && channels >= 8 && outputChannels >= 8
                    && outputChannels % 8 == 0
                    && kernelHeight == 3 && kernelWidth == 3 && strideHeight == 1
                    && dilationHeight == 1 && dilationWidth == 1
                    && padTop == 1 && padLeft == 1 && padBottom == 1 && padRight == 1
                    && outputHeight == height && outputWidth == width && width >= 3) {
                VectorConv3x3Kernel.strideOne(input, inputOffset, weights, weightOffset,
                        bias, biasOffset, output, outputOffset, batch, channels,
                        height, width, outputChannels);
                return;
            }
            if (groups == 1 && outputChannels >= 8 && outputChannels % 8 == 0
                    && kernelHeight == 2 && kernelWidth == 2 && strideHeight == 1
                    && dilationHeight == 1 && dilationWidth == 1
                    && padTop == 0 && padLeft == 0 && padBottom == 1 && padRight == 1
                    && outputHeight == height && outputWidth == width) {
                VectorConv2x2Kernel.strideOne(input, inputOffset, weights, weightOffset,
                        bias, biasOffset, output, outputOffset, batch, channels, height, width,
                        outputChannels);
                return;
            }
            generalStrideOne(input, inputOffset, weights, weightOffset, bias, biasOffset,
                    output, outputOffset, batch, channels, height, width, outputChannels,
                    kernelHeight, kernelWidth, strideHeight, dilationHeight, dilationWidth,
                    padTop, padLeft, groups, outputHeight, outputWidth);
            return;
        }
        if (strideWidth == 2) {
            if (VectorRecConv3x3Stride2Kernel.supports(batch, channels, height, width,
                    outputChannels, outputHeight, outputWidth, kernelHeight, kernelWidth,
                    strideHeight, strideWidth, padTop, padLeft, padBottom, padRight,
                    groups)) {
                VectorRecConv3x3Stride2Kernel.apply(input, inputOffset, weights, weightOffset,
                        bias, biasOffset, output, outputOffset, width, outputWidth);
                return;
            }
            // REC's short feature maps are faster and create less Vector API
            // temporary state through the generic path on current JDK 25 builds.
            if (groups == 1 && outputChannels >= 16
                    && outputChannels % 8 == 0
                    && kernelHeight == 3 && kernelWidth == 3
                    && strideHeight == 2 && dilationHeight == 1 && dilationWidth == 1
                    && padTop == 1 && padLeft == 1 && padBottom == 1 && padRight == 1
                    && outputHeight == (height + 1) / 2
                    && outputWidth == (width + 1) / 2
                    && !(height <= 48 && width >= 96)) {
                VectorConv3x3Stride2Kernel.apply(input, inputOffset, weights, weightOffset,
                        bias, biasOffset, output, outputOffset, batch, channels, height, width,
                        outputChannels, outputHeight, outputWidth);
                return;
            }
            generalStrideTwo(input, inputOffset, weights, weightOffset, bias, biasOffset,
                    output, outputOffset, batch, channels, height, width, outputChannels,
                    kernelHeight, kernelWidth, strideHeight, dilationHeight, dilationWidth,
                    padTop, padLeft, groups, outputHeight, outputWidth);
            return;
        }
        scalar.conv(input, inputOffset, weights, weightOffset, bias, biasOffset, output, outputOffset,
                batch, channels, height, width, outputChannels, kernelHeight, kernelWidth,
                strideHeight, strideWidth, dilationHeight, dilationWidth, padTop, padLeft,
                padBottom, padRight, groups, outputHeight, outputWidth);
    }

    private static void depthwiseFiveByFive(float[] input, int inputOffset, float[] weights,
                                             int weightOffset, float[] bias, int biasOffset,
                                             float[] output, int outputOffset, int batch,
                                             int channels, int height, int width) {
        int plane = height * width;
        int fullColumnStart = 2;
        int fullColumnEnd = width - 2;
        int vectorStart = fullColumnEnd - fullColumnStart >= SPECIES.length()
                ? fullColumnStart : fullColumnEnd;
        int lastVectorStart = fullColumnEnd - SPECIES.length();
        for (int n = 0; n < batch; n++) {
            for (int channel = 0; channel < channels; channel++) {
                int inputBase = inputOffset + (n * channels + channel) * plane;
                int outputBase = outputOffset + (n * channels + channel) * plane;
                int kernelBase = weightOffset + channel * 25;
                float initial = bias == null ? 0.0f : bias[biasOffset + channel];
                for (int oh = 0; oh < height; oh++) {
                    int outputRow = outputBase + oh * width;
                    int firstKernelRow = Math.max(0, 2 - oh);
                    int lastKernelRow = Math.min(5, height + 2 - oh);
                    int ow = vectorStart;
                    // Shift the final block left to avoid a scalar interior tail.
                    while (ow < fullColumnEnd) {
                        FloatVector sum = FloatVector.broadcast(SPECIES, initial);
                        for (int kh = firstKernelRow; kh < lastKernelRow; kh++) {
                            int ih = oh - 2 + kh;
                            int inputRow = inputBase + ih * width + ow - 2;
                            int kernelRow = kernelBase + kh * 5;
                            for (int kw = 0; kw < 5; kw++) {
                                sum = sum.add(FloatVector.fromArray(SPECIES, input,
                                        inputRow + kw).mul(weights[kernelRow + kw]));
                            }
                        }
                        sum.intoArray(output, outputRow + ow);
                        if (ow == lastVectorStart) break;
                        ow = Math.min(ow + SPECIES.length(), lastVectorStart);
                    }
                    depthwiseFiveByFiveScalar(input, inputBase, weights, kernelBase,
                            output, outputRow, initial, width, oh,
                            firstKernelRow, lastKernelRow, 0, vectorStart);
                    depthwiseFiveByFiveScalar(input, inputBase, weights, kernelBase,
                            output, outputRow, initial, width, oh,
                            firstKernelRow, lastKernelRow, fullColumnEnd, width);
                }
            }
        }
    }

    private static void depthwiseFiveByFiveScalar(float[] input, int inputBase,
                                                   float[] weights, int kernelBase,
                                                   float[] output, int outputRow,
                                                   float initial, int width,
                                                   int oh, int firstKernelRow, int lastKernelRow,
                                                   int firstColumn, int lastColumn) {
        for (int ow = firstColumn; ow < lastColumn; ow++) {
            float value = initial;
            for (int kh = firstKernelRow; kh < lastKernelRow; kh++) {
                int ih = oh - 2 + kh;
                int kernelRow = kernelBase + kh * 5;
                for (int kw = 0; kw < 5; kw++) {
                    int iw = ow - 2 + kw;
                    if (iw < 0 || iw >= width) continue;
                    value += input[inputBase + ih * width + iw] * weights[kernelRow + kw];
                }
            }
            output[outputRow + ow] = value;
        }
    }

    private static void generalStrideTwo(float[] input, int inputOffset, float[] weights,
                                         int weightOffset, float[] bias, int biasOffset,
                                         float[] output, int outputOffset, int batch, int channels,
                                         int height, int width, int outputChannels, int kernelHeight,
                                         int kernelWidth, int strideHeight, int dilationHeight,
                                         int dilationWidth, int padTop, int padLeft, int groups,
                                         int outputHeight, int outputWidth) {
        int inputChannelsPerGroup = channels / groups;
        int outputChannelsPerGroup = outputChannels / groups;
        int inputPlane = height * width;
        int outputPlane = outputHeight * outputWidth;
        int kernelPlane = kernelHeight * kernelWidth;
        for (int n = 0; n < batch; n++) {
            for (int group = 0; group < groups; group++) {
                int oc = 0;
                // Two eight-channel blocks are faster than 12+4 for the DET 16-channel layer.
                for (; oc + 11 < outputChannelsPerGroup && outputChannelsPerGroup != 16;
                     oc += 12) {
                    int outputChannel = group * outputChannelsPerGroup + oc;
                    int outputBase0 = outputOffset +
                            (n * outputChannels + outputChannel) * outputPlane;
                    int outputBase1 = outputBase0 + outputPlane;
                    int outputBase2 = outputBase1 + outputPlane;
                    int outputBase3 = outputBase2 + outputPlane;
                    int outputBase4 = outputBase3 + outputPlane;
                    int outputBase5 = outputBase4 + outputPlane;
                    int outputBase6 = outputBase5 + outputPlane;
                    int outputBase7 = outputBase6 + outputPlane;
                    int outputBase8 = outputBase7 + outputPlane;
                    int outputBase9 = outputBase8 + outputPlane;
                    int outputBase10 = outputBase9 + outputPlane;
                    int outputBase11 = outputBase10 + outputPlane;
                    Arrays.fill(output, outputBase0, outputBase0 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel]);
                    Arrays.fill(output, outputBase1, outputBase1 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 1]);
                    Arrays.fill(output, outputBase2, outputBase2 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 2]);
                    Arrays.fill(output, outputBase3, outputBase3 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 3]);
                    Arrays.fill(output, outputBase4, outputBase4 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 4]);
                    Arrays.fill(output, outputBase5, outputBase5 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 5]);
                    Arrays.fill(output, outputBase6, outputBase6 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 6]);
                    Arrays.fill(output, outputBase7, outputBase7 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 7]);
                    Arrays.fill(output, outputBase8, outputBase8 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 8]);
                    Arrays.fill(output, outputBase9, outputBase9 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 9]);
                    Arrays.fill(output, outputBase10, outputBase10 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 10]);
                    Arrays.fill(output, outputBase11, outputBase11 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 11]);
                    int channelWeightStride = inputChannelsPerGroup * kernelPlane;
                    for (int ic = 0; ic < inputChannelsPerGroup; ic++) {
                        int inputChannel = group * inputChannelsPerGroup + ic;
                        int inputBase = inputOffset +
                                (n * channels + inputChannel) * inputPlane;
                        int weightBase0 = weightOffset +
                                (outputChannel * inputChannelsPerGroup + ic) * kernelPlane;
                        int weightBase1 = weightBase0 + channelWeightStride;
                        int weightBase2 = weightBase1 + channelWeightStride;
                        int weightBase3 = weightBase2 + channelWeightStride;
                        int weightBase4 = weightBase3 + channelWeightStride;
                        int weightBase5 = weightBase4 + channelWeightStride;
                        int weightBase6 = weightBase5 + channelWeightStride;
                        int weightBase7 = weightBase6 + channelWeightStride;
                        int weightBase8 = weightBase7 + channelWeightStride;
                        int weightBase9 = weightBase8 + channelWeightStride;
                        int weightBase10 = weightBase9 + channelWeightStride;
                        int weightBase11 = weightBase10 + channelWeightStride;
                        for (int kh = 0; kh < kernelHeight; kh++) {
                            for (int kw = 0; kw < kernelWidth; kw++) {
                                int kernelIndex = kh * kernelWidth + kw;
                                float weight0 = weights[weightBase0 + kernelIndex];
                                float weight1 = weights[weightBase1 + kernelIndex];
                                float weight2 = weights[weightBase2 + kernelIndex];
                                float weight3 = weights[weightBase3 + kernelIndex];
                                float weight4 = weights[weightBase4 + kernelIndex];
                                float weight5 = weights[weightBase5 + kernelIndex];
                                float weight6 = weights[weightBase6 + kernelIndex];
                                float weight7 = weights[weightBase7 + kernelIndex];
                                float weight8 = weights[weightBase8 + kernelIndex];
                                float weight9 = weights[weightBase9 + kernelIndex];
                                float weight10 = weights[weightBase10 + kernelIndex];
                                float weight11 = weights[weightBase11 + kernelIndex];
                                int shift = padLeft - kw * dilationWidth;
                                int start = Math.max(0, ceilDiv(shift, 2));
                                int end = Math.min(outputWidth, ceilDiv(width + shift, 2));
                                int vectorEnd = start +
                                        SPECIES.loopBound(Math.max(0, end - start));
                                for (int oh = 0; oh < outputHeight; oh++) {
                                    int ih = oh * strideHeight - padTop + kh * dilationHeight;
                                    if (ih < 0 || ih >= height) continue;
                                    int source = inputBase + ih * width + start * 2 - shift;
                                    int destination0 = outputBase0 + oh * outputWidth;
                                    int destination1 = outputBase1 + oh * outputWidth;
                                    int destination2 = outputBase2 + oh * outputWidth;
                                    int destination3 = outputBase3 + oh * outputWidth;
                                    int destination4 = outputBase4 + oh * outputWidth;
                                    int destination5 = outputBase5 + oh * outputWidth;
                                    int destination6 = outputBase6 + oh * outputWidth;
                                    int destination7 = outputBase7 + oh * outputWidth;
                                    int destination8 = outputBase8 + oh * outputWidth;
                                    int destination9 = outputBase9 + oh * outputWidth;
                                    int destination10 = outputBase10 + oh * outputWidth;
                                    int destination11 = outputBase11 + oh * outputWidth;
                                    strideTwoRow12(input, source, output, start, end, vectorEnd,
                                            destination0, destination1, destination2, destination3,
                                            destination4, destination5, destination6, destination7,
                                            destination8, destination9, destination10, destination11,
                                            weight0, weight1, weight2, weight3,
                                            weight4, weight5, weight6, weight7,
                                            weight8, weight9, weight10, weight11);
                                }
                            }
                        }
                    }
                }
                for (; oc + 7 < outputChannelsPerGroup; oc += 8) {
                    int outputChannel = group * outputChannelsPerGroup + oc;
                    int outputBase0 = outputOffset +
                            (n * outputChannels + outputChannel) * outputPlane;
                    int outputBase1 = outputBase0 + outputPlane;
                    int outputBase2 = outputBase1 + outputPlane;
                    int outputBase3 = outputBase2 + outputPlane;
                    int outputBase4 = outputBase3 + outputPlane;
                    int outputBase5 = outputBase4 + outputPlane;
                    int outputBase6 = outputBase5 + outputPlane;
                    int outputBase7 = outputBase6 + outputPlane;
                    Arrays.fill(output, outputBase0, outputBase0 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel]);
                    Arrays.fill(output, outputBase1, outputBase1 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 1]);
                    Arrays.fill(output, outputBase2, outputBase2 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 2]);
                    Arrays.fill(output, outputBase3, outputBase3 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 3]);
                    Arrays.fill(output, outputBase4, outputBase4 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 4]);
                    Arrays.fill(output, outputBase5, outputBase5 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 5]);
                    Arrays.fill(output, outputBase6, outputBase6 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 6]);
                    Arrays.fill(output, outputBase7, outputBase7 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 7]);
                    int channelWeightStride = inputChannelsPerGroup * kernelPlane;
                    for (int ic = 0; ic < inputChannelsPerGroup; ic++) {
                        int inputChannel = group * inputChannelsPerGroup + ic;
                        int inputBase = inputOffset +
                                (n * channels + inputChannel) * inputPlane;
                        int weightBase0 = weightOffset +
                                (outputChannel * inputChannelsPerGroup + ic) * kernelPlane;
                        int weightBase1 = weightBase0 + channelWeightStride;
                        int weightBase2 = weightBase1 + channelWeightStride;
                        int weightBase3 = weightBase2 + channelWeightStride;
                        int weightBase4 = weightBase3 + channelWeightStride;
                        int weightBase5 = weightBase4 + channelWeightStride;
                        int weightBase6 = weightBase5 + channelWeightStride;
                        int weightBase7 = weightBase6 + channelWeightStride;
                        for (int kh = 0; kh < kernelHeight; kh++) {
                            for (int kw = 0; kw < kernelWidth; kw++) {
                                int kernelIndex = kh * kernelWidth + kw;
                                float weight0 = weights[weightBase0 + kernelIndex];
                                float weight1 = weights[weightBase1 + kernelIndex];
                                float weight2 = weights[weightBase2 + kernelIndex];
                                float weight3 = weights[weightBase3 + kernelIndex];
                                float weight4 = weights[weightBase4 + kernelIndex];
                                float weight5 = weights[weightBase5 + kernelIndex];
                                float weight6 = weights[weightBase6 + kernelIndex];
                                float weight7 = weights[weightBase7 + kernelIndex];
                                int shift = padLeft - kw * dilationWidth;
                                int start = Math.max(0, ceilDiv(shift, 2));
                                int end = Math.min(outputWidth, ceilDiv(width + shift, 2));
                                int vectorEnd = start +
                                        SPECIES.loopBound(Math.max(0, end - start));
                                for (int oh = 0; oh < outputHeight; oh++) {
                                    int ih = oh * strideHeight - padTop + kh * dilationHeight;
                                    if (ih < 0 || ih >= height) continue;
                                    int source = inputBase + ih * width + start * 2 - shift;
                                    int destination0 = outputBase0 + oh * outputWidth;
                                    int destination1 = outputBase1 + oh * outputWidth;
                                    int destination2 = outputBase2 + oh * outputWidth;
                                    int destination3 = outputBase3 + oh * outputWidth;
                                    int destination4 = outputBase4 + oh * outputWidth;
                                    int destination5 = outputBase5 + oh * outputWidth;
                                    int destination6 = outputBase6 + oh * outputWidth;
                                    int destination7 = outputBase7 + oh * outputWidth;
                                    strideTwoRow8(input, source, output, start, end, vectorEnd,
                                            destination0, destination1, destination2, destination3,
                                            destination4, destination5, destination6, destination7,
                                            weight0, weight1, weight2, weight3, weight4, weight5, weight6, weight7);
                                }
                            }
                        }
                    }
                }
                for (; oc + 3 < outputChannelsPerGroup; oc += 4) {
                    int outputChannel = group * outputChannelsPerGroup + oc;
                    int outputBase0 = outputOffset +
                            (n * outputChannels + outputChannel) * outputPlane;
                    int outputBase1 = outputBase0 + outputPlane;
                    int outputBase2 = outputBase1 + outputPlane;
                    int outputBase3 = outputBase2 + outputPlane;
                    Arrays.fill(output, outputBase0, outputBase0 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel]);
                    Arrays.fill(output, outputBase1, outputBase1 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 1]);
                    Arrays.fill(output, outputBase2, outputBase2 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 2]);
                    Arrays.fill(output, outputBase3, outputBase3 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 3]);
                    int channelWeightStride = inputChannelsPerGroup * kernelPlane;
                    for (int ic = 0; ic < inputChannelsPerGroup; ic++) {
                        int inputChannel = group * inputChannelsPerGroup + ic;
                        int inputBase = inputOffset +
                                (n * channels + inputChannel) * inputPlane;
                        int weightBase0 = weightOffset +
                                (outputChannel * inputChannelsPerGroup + ic) * kernelPlane;
                        int weightBase1 = weightBase0 + channelWeightStride;
                        int weightBase2 = weightBase1 + channelWeightStride;
                        int weightBase3 = weightBase2 + channelWeightStride;
                        for (int kh = 0; kh < kernelHeight; kh++) {
                            for (int kw = 0; kw < kernelWidth; kw++) {
                                int kernelIndex = kh * kernelWidth + kw;
                                float weight0 = weights[weightBase0 + kernelIndex];
                                float weight1 = weights[weightBase1 + kernelIndex];
                                float weight2 = weights[weightBase2 + kernelIndex];
                                float weight3 = weights[weightBase3 + kernelIndex];
                                int shift = padLeft - kw * dilationWidth;
                                int start = Math.max(0, ceilDiv(shift, 2));
                                int end = Math.min(outputWidth, ceilDiv(width + shift, 2));
                                int vectorEnd = start +
                                        SPECIES.loopBound(Math.max(0, end - start));
                                for (int oh = 0; oh < outputHeight; oh++) {
                                    int ih = oh * strideHeight - padTop + kh * dilationHeight;
                                    if (ih < 0 || ih >= height) continue;
                                    int source = inputBase + ih * width + start * 2 - shift;
                                    int destination0 = outputBase0 + oh * outputWidth;
                                    int destination1 = outputBase1 + oh * outputWidth;
                                    int destination2 = outputBase2 + oh * outputWidth;
                                    int destination3 = outputBase3 + oh * outputWidth;
                                    strideTwoRow4(input, source, output, start, end, vectorEnd,
                                            destination0, destination1, destination2, destination3,
                                            weight0, weight1, weight2, weight3);
                                }
                            }
                        }
                    }
                }
                for (; oc < outputChannelsPerGroup; oc++) {
                    int outputChannel = group * outputChannelsPerGroup + oc;
                    int outputBase = outputOffset + (n * outputChannels + outputChannel) * outputPlane;
                    Arrays.fill(output, outputBase, outputBase + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel]);
                    for (int ic = 0; ic < inputChannelsPerGroup; ic++) {
                        int inputChannel = group * inputChannelsPerGroup + ic;
                        int inputBase = inputOffset + (n * channels + inputChannel) * inputPlane;
                        int weightBase = weightOffset +
                                (outputChannel * inputChannelsPerGroup + ic) * kernelPlane;
                        for (int kh = 0; kh < kernelHeight; kh++) {
                            for (int kw = 0; kw < kernelWidth; kw++) {
                                float weight = weights[weightBase + kh * kernelWidth + kw];
                                int shift = padLeft - kw * dilationWidth;
                                int start = Math.max(0, ceilDiv(shift, 2));
                                int end = Math.min(outputWidth, ceilDiv(width + shift, 2));
                                int vectorEnd = start + SPECIES.loopBound(Math.max(0, end - start));
                                for (int oh = 0; oh < outputHeight; oh++) {
                                    int ih = oh * strideHeight - padTop + kh * dilationHeight;
                                    if (ih < 0 || ih >= height) continue;
                                    int source = inputBase + ih * width + start * 2 - shift;
                                    int destination = outputBase + oh * outputWidth;
                                    strideTwoRow1(input, source, output, start, end, vectorEnd,
                                            destination,
                                            weight);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Array/scalar entry points keep Vector temporaries within a compact C2 loop.
    private static void strideTwoRow12(float[] input, int source, float[] output,
                                      int start, int end, int vectorEnd,
                                      int destination0, int destination1, int destination2, int destination3,
                                      int destination4, int destination5, int destination6, int destination7,
                                      int destination8, int destination9, int destination10, int destination11,
                                      float weight0, float weight1, float weight2, float weight3,
                                      float weight4, float weight5, float weight6, float weight7,
                                      float weight8, float weight9, float weight10, float weight11) {
        int ow = start;
        for (; ow < vectorEnd; ow += SPECIES.length()) {
            // Keep the Vector in this compilation unit; do not return it from a helper.
            FloatVector first = FloatVector.fromArray(SPECIES, input, source);
            FloatVector second = FloatVector.fromArray(SPECIES, input, source + SPECIES.length() - 1);
            FloatVector sample = first.rearrange(VectorStrideTwoLoad.EVEN)
                    .blend(second.rearrange(VectorStrideTwoLoad.ODD), VectorStrideTwoLoad.UPPER);
            FloatVector.fromArray(SPECIES, output, destination0 + ow)
                    .add(sample.mul(weight0))
                    .intoArray(output, destination0 + ow);
            FloatVector.fromArray(SPECIES, output, destination1 + ow)
                    .add(sample.mul(weight1))
                    .intoArray(output, destination1 + ow);
            FloatVector.fromArray(SPECIES, output, destination2 + ow)
                    .add(sample.mul(weight2))
                    .intoArray(output, destination2 + ow);
            FloatVector.fromArray(SPECIES, output, destination3 + ow)
                    .add(sample.mul(weight3))
                    .intoArray(output, destination3 + ow);
            FloatVector.fromArray(SPECIES, output, destination4 + ow)
                    .add(sample.mul(weight4))
                    .intoArray(output, destination4 + ow);
            FloatVector.fromArray(SPECIES, output, destination5 + ow)
                    .add(sample.mul(weight5))
                    .intoArray(output, destination5 + ow);
            FloatVector.fromArray(SPECIES, output, destination6 + ow)
                    .add(sample.mul(weight6))
                    .intoArray(output, destination6 + ow);
            FloatVector.fromArray(SPECIES, output, destination7 + ow)
                    .add(sample.mul(weight7))
                    .intoArray(output, destination7 + ow);
            FloatVector.fromArray(SPECIES, output, destination8 + ow)
                    .add(sample.mul(weight8))
                    .intoArray(output, destination8 + ow);
            FloatVector.fromArray(SPECIES, output, destination9 + ow)
                    .add(sample.mul(weight9))
                    .intoArray(output, destination9 + ow);
            FloatVector.fromArray(SPECIES, output, destination10 + ow)
                    .add(sample.mul(weight10))
                    .intoArray(output, destination10 + ow);
            FloatVector.fromArray(SPECIES, output, destination11 + ow)
                    .add(sample.mul(weight11))
                    .intoArray(output, destination11 + ow);
            source += SPECIES.length() * 2;
        }
        for (; ow < end; ow++) {
            float sample = input[source];
            output[destination0 + ow] += sample * weight0;
            output[destination1 + ow] += sample * weight1;
            output[destination2 + ow] += sample * weight2;
            output[destination3 + ow] += sample * weight3;
            output[destination4 + ow] += sample * weight4;
            output[destination5 + ow] += sample * weight5;
            output[destination6 + ow] += sample * weight6;
            output[destination7 + ow] += sample * weight7;
            output[destination8 + ow] += sample * weight8;
            output[destination9 + ow] += sample * weight9;
            output[destination10 + ow] += sample * weight10;
            output[destination11 + ow] += sample * weight11;
            source += 2;
        }
    }

    private static void strideTwoRow8(float[] input, int source, float[] output,
                                      int start, int end, int vectorEnd,
                                      int destination0, int destination1, int destination2, int destination3,
                                      int destination4, int destination5, int destination6, int destination7,
                                      float weight0, float weight1, float weight2, float weight3,
                                      float weight4, float weight5, float weight6, float weight7) {
        int ow = start;
        for (; ow < vectorEnd; ow += SPECIES.length()) {
            FloatVector first = FloatVector.fromArray(SPECIES, input, source);
            FloatVector second = FloatVector.fromArray(SPECIES, input, source + SPECIES.length() - 1);
            FloatVector sample = first.rearrange(VectorStrideTwoLoad.EVEN)
                    .blend(second.rearrange(VectorStrideTwoLoad.ODD), VectorStrideTwoLoad.UPPER);
            FloatVector.fromArray(SPECIES, output, destination0 + ow)
                    .add(sample.mul(weight0))
                    .intoArray(output, destination0 + ow);
            FloatVector.fromArray(SPECIES, output, destination1 + ow)
                    .add(sample.mul(weight1))
                    .intoArray(output, destination1 + ow);
            FloatVector.fromArray(SPECIES, output, destination2 + ow)
                    .add(sample.mul(weight2))
                    .intoArray(output, destination2 + ow);
            FloatVector.fromArray(SPECIES, output, destination3 + ow)
                    .add(sample.mul(weight3))
                    .intoArray(output, destination3 + ow);
            FloatVector.fromArray(SPECIES, output, destination4 + ow)
                    .add(sample.mul(weight4))
                    .intoArray(output, destination4 + ow);
            FloatVector.fromArray(SPECIES, output, destination5 + ow)
                    .add(sample.mul(weight5))
                    .intoArray(output, destination5 + ow);
            FloatVector.fromArray(SPECIES, output, destination6 + ow)
                    .add(sample.mul(weight6))
                    .intoArray(output, destination6 + ow);
            FloatVector.fromArray(SPECIES, output, destination7 + ow)
                    .add(sample.mul(weight7))
                    .intoArray(output, destination7 + ow);
            source += SPECIES.length() * 2;
        }
        for (; ow < end; ow++) {
            float sample = input[source];
            output[destination0 + ow] += sample * weight0;
            output[destination1 + ow] += sample * weight1;
            output[destination2 + ow] += sample * weight2;
            output[destination3 + ow] += sample * weight3;
            output[destination4 + ow] += sample * weight4;
            output[destination5 + ow] += sample * weight5;
            output[destination6 + ow] += sample * weight6;
            output[destination7 + ow] += sample * weight7;
            source += 2;
        }
    }

    private static void strideTwoRow4(float[] input, int source, float[] output,
                                      int start, int end, int vectorEnd,
                                      int destination0, int destination1, int destination2, int destination3,
                                      float weight0, float weight1, float weight2, float weight3) {
        int ow = start;
        for (; ow < vectorEnd; ow += SPECIES.length()) {
            FloatVector first = FloatVector.fromArray(SPECIES, input, source);
            FloatVector second = FloatVector.fromArray(SPECIES, input, source + SPECIES.length() - 1);
            FloatVector sample = first.rearrange(VectorStrideTwoLoad.EVEN)
                    .blend(second.rearrange(VectorStrideTwoLoad.ODD), VectorStrideTwoLoad.UPPER);
            FloatVector.fromArray(SPECIES, output, destination0 + ow)
                    .add(sample.mul(weight0))
                    .intoArray(output, destination0 + ow);
            FloatVector.fromArray(SPECIES, output, destination1 + ow)
                    .add(sample.mul(weight1))
                    .intoArray(output, destination1 + ow);
            FloatVector.fromArray(SPECIES, output, destination2 + ow)
                    .add(sample.mul(weight2))
                    .intoArray(output, destination2 + ow);
            FloatVector.fromArray(SPECIES, output, destination3 + ow)
                    .add(sample.mul(weight3))
                    .intoArray(output, destination3 + ow);
            source += SPECIES.length() * 2;
        }
        for (; ow < end; ow++) {
            float sample = input[source];
            output[destination0 + ow] += sample * weight0;
            output[destination1 + ow] += sample * weight1;
            output[destination2 + ow] += sample * weight2;
            output[destination3 + ow] += sample * weight3;
            source += 2;
        }
    }

    private static void strideTwoRow1(float[] input, int source, float[] output,
                                      int start, int end, int vectorEnd,
                                      int destination,
                                      float weight) {
        int ow = start;
        for (; ow < vectorEnd; ow += SPECIES.length()) {
            FloatVector first = FloatVector.fromArray(SPECIES, input, source);
            FloatVector second = FloatVector.fromArray(SPECIES, input, source + SPECIES.length() - 1);
            FloatVector sample = first.rearrange(VectorStrideTwoLoad.EVEN)
                    .blend(second.rearrange(VectorStrideTwoLoad.ODD), VectorStrideTwoLoad.UPPER);
            FloatVector result = FloatVector.fromArray(
                    SPECIES, output, destination + ow)
                    .add(sample.mul(weight));
            result.intoArray(output, destination + ow);
            source += SPECIES.length() * 2;
        }
        for (; ow < end; ow++) {
            output[destination + ow] += input[source] * weight;
            source += 2;
        }
    }

    private static int ceilDiv(int value, int divisor) {
        return -Math.floorDiv(-value, divisor);
    }

    private static void generalStrideOne(float[] input, int inputOffset, float[] weights,
                                         int weightOffset, float[] bias, int biasOffset,
                                         float[] output, int outputOffset, int batch, int channels,
                                         int height, int width, int outputChannels, int kernelHeight,
                                         int kernelWidth, int strideHeight, int dilationHeight,
                                         int dilationWidth, int padTop, int padLeft, int groups,
                                         int outputHeight, int outputWidth) {
        int inputChannelsPerGroup = channels / groups;
        int outputChannelsPerGroup = outputChannels / groups;
        int inputPlane = height * width;
        int outputPlane = outputHeight * outputWidth;
        for (int n = 0; n < batch; n++) {
            for (int group = 0; group < groups; group++) {
                int oc = 0;
                for (; oc + 7 < outputChannelsPerGroup; oc += 8) {
                    int outputChannel = group * outputChannelsPerGroup + oc;
                    int outputBase0 = outputOffset +
                            (n * outputChannels + outputChannel) * outputPlane;
                    int outputBase1 = outputBase0 + outputPlane;
                    int outputBase2 = outputBase1 + outputPlane;
                    int outputBase3 = outputBase2 + outputPlane;
                    int outputBase4 = outputBase3 + outputPlane;
                    int outputBase5 = outputBase4 + outputPlane;
                    int outputBase6 = outputBase5 + outputPlane;
                    int outputBase7 = outputBase6 + outputPlane;
                    Arrays.fill(output, outputBase0, outputBase0 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel]);
                    Arrays.fill(output, outputBase1, outputBase1 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 1]);
                    Arrays.fill(output, outputBase2, outputBase2 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 2]);
                    Arrays.fill(output, outputBase3, outputBase3 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 3]);
                    Arrays.fill(output, outputBase4, outputBase4 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 4]);
                    Arrays.fill(output, outputBase5, outputBase5 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 5]);
                    Arrays.fill(output, outputBase6, outputBase6 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 6]);
                    Arrays.fill(output, outputBase7, outputBase7 + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel + 7]);
                    int channelWeightStride =
                            inputChannelsPerGroup * kernelHeight * kernelWidth;
                    for (int ic = 0; ic < inputChannelsPerGroup; ic++) {
                        int inputChannel = group * inputChannelsPerGroup + ic;
                        int inputBase = inputOffset +
                                (n * channels + inputChannel) * inputPlane;
                        int weightBase0 = weightOffset +
                                (outputChannel * inputChannelsPerGroup + ic)
                                        * kernelHeight * kernelWidth;
                        int weightBase1 = weightBase0 + channelWeightStride;
                        int weightBase2 = weightBase1 + channelWeightStride;
                        int weightBase3 = weightBase2 + channelWeightStride;
                        int weightBase4 = weightBase3 + channelWeightStride;
                        int weightBase5 = weightBase4 + channelWeightStride;
                        int weightBase6 = weightBase5 + channelWeightStride;
                        int weightBase7 = weightBase6 + channelWeightStride;
                        for (int kh = 0; kh < kernelHeight; kh++) {
                            for (int kw = 0; kw < kernelWidth; kw++) {
                                int kernelIndex = kh * kernelWidth + kw;
                                float weight0 = weights[weightBase0 + kernelIndex];
                                float weight1 = weights[weightBase1 + kernelIndex];
                                float weight2 = weights[weightBase2 + kernelIndex];
                                float weight3 = weights[weightBase3 + kernelIndex];
                                float weight4 = weights[weightBase4 + kernelIndex];
                                float weight5 = weights[weightBase5 + kernelIndex];
                                float weight6 = weights[weightBase6 + kernelIndex];
                                float weight7 = weights[weightBase7 + kernelIndex];
                                int shift = padLeft - kw * dilationWidth;
                                int start = Math.max(0, shift);
                                int end = Math.min(outputWidth, width + shift);
                                int vectorEnd = start + SPECIES.loopBound(end - start);
                                for (int oh = 0; oh < outputHeight; oh++) {
                                    int ih = oh * strideHeight - padTop + kh * dilationHeight;
                                    if (ih < 0 || ih >= height) continue;
                                    int source = inputBase + ih * width + start - shift;
                                    int destination0 = outputBase0 + oh * outputWidth;
                                    int destination1 = outputBase1 + oh * outputWidth;
                                    int destination2 = outputBase2 + oh * outputWidth;
                                    int destination3 = outputBase3 + oh * outputWidth;
                                    int destination4 = outputBase4 + oh * outputWidth;
                                    int destination5 = outputBase5 + oh * outputWidth;
                                    int destination6 = outputBase6 + oh * outputWidth;
                                    int destination7 = outputBase7 + oh * outputWidth;
                                    int ow = start;
                                    for (; ow < vectorEnd; ow += SPECIES.length()) {
                                        FloatVector sample = FloatVector.fromArray(
                                                SPECIES, input, source);
                                        FloatVector.fromArray(SPECIES, output, destination0 + ow)
                                                .add(sample.mul(weight0))
                                                .intoArray(output, destination0 + ow);
                                        FloatVector.fromArray(SPECIES, output, destination1 + ow)
                                                .add(sample.mul(weight1))
                                                .intoArray(output, destination1 + ow);
                                        FloatVector.fromArray(SPECIES, output, destination2 + ow)
                                                .add(sample.mul(weight2))
                                                .intoArray(output, destination2 + ow);
                                        FloatVector.fromArray(SPECIES, output, destination3 + ow)
                                                .add(sample.mul(weight3))
                                                .intoArray(output, destination3 + ow);
                                        FloatVector.fromArray(SPECIES, output, destination4 + ow)
                                                .add(sample.mul(weight4))
                                                .intoArray(output, destination4 + ow);
                                        FloatVector.fromArray(SPECIES, output, destination5 + ow)
                                                .add(sample.mul(weight5))
                                                .intoArray(output, destination5 + ow);
                                        FloatVector.fromArray(SPECIES, output, destination6 + ow)
                                                .add(sample.mul(weight6))
                                                .intoArray(output, destination6 + ow);
                                        FloatVector.fromArray(SPECIES, output, destination7 + ow)
                                                .add(sample.mul(weight7))
                                                .intoArray(output, destination7 + ow);
                                        source += SPECIES.length();
                                    }
                                    for (; ow < end; ow++) {
                                        float sample = input[source++];
                                        output[destination0 + ow] += sample * weight0;
                                        output[destination1 + ow] += sample * weight1;
                                        output[destination2 + ow] += sample * weight2;
                                        output[destination3 + ow] += sample * weight3;
                                        output[destination4 + ow] += sample * weight4;
                                        output[destination5 + ow] += sample * weight5;
                                        output[destination6 + ow] += sample * weight6;
                                        output[destination7 + ow] += sample * weight7;
                                    }
                                }
                            }
                        }
                    }
                }
                for (; oc < outputChannelsPerGroup; oc++) {
                    int outputChannel = group * outputChannelsPerGroup + oc;
                    int outputBase = outputOffset + (n * outputChannels + outputChannel) * outputPlane;
                    Arrays.fill(output, outputBase, outputBase + outputPlane,
                            bias == null ? 0.0f : bias[biasOffset + outputChannel]);
                    for (int ic = 0; ic < inputChannelsPerGroup; ic++) {
                        int inputChannel = group * inputChannelsPerGroup + ic;
                        int inputBase = inputOffset + (n * channels + inputChannel) * inputPlane;
                        int weightBase = weightOffset +
                                (outputChannel * inputChannelsPerGroup + ic) * kernelHeight * kernelWidth;
                        for (int kh = 0; kh < kernelHeight; kh++) {
                            for (int kw = 0; kw < kernelWidth; kw++) {
                                float weight = weights[weightBase + kh * kernelWidth + kw];
                                int shift = padLeft - kw * dilationWidth;
                                int start = Math.max(0, shift);
                                int end = Math.min(outputWidth, width + shift);
                                int vectorEnd = start + SPECIES.loopBound(end - start);
                                for (int oh = 0; oh < outputHeight; oh++) {
                                    int ih = oh * strideHeight - padTop + kh * dilationHeight;
                                    if (ih < 0 || ih >= height) continue;
                                    int source = inputBase + ih * width + start - shift;
                                    int destination = outputBase + oh * outputWidth;
                                    int ow = start;
                                    for (; ow < vectorEnd; ow += SPECIES.length()) {
                                        FloatVector result = FloatVector.fromArray(
                                                SPECIES, output, destination + ow)
                                                .add(FloatVector.fromArray(SPECIES, input, source)
                                                        .mul(weight));
                                        result.intoArray(output, destination + ow);
                                        source += SPECIES.length();
                                    }
                                    for (; ow < end; ow++) {
                                        output[destination + ow] += input[source++] * weight;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private static void depthwise(float[] input, int inputOffset, float[] weights,
                                  int weightOffset, float[] bias, int biasOffset,
                                  float[] output, int outputOffset, int batch, int channels,
                                  int height, int width, int kernelHeight, int kernelWidth,
                                  int strideHeight, int dilationHeight, int dilationWidth,
                                  int padTop, int padLeft, int outputHeight, int outputWidth) {
        int inputPlane = height * width;
        int outputPlane = outputHeight * outputWidth;
        int kernelPlane = kernelHeight * kernelWidth;
        for (int n = 0; n < batch; n++) {
            for (int channel = 0; channel < channels; channel++) {
                int inputBase = inputOffset + (n * channels + channel) * inputPlane;
                int outputBase = outputOffset + (n * channels + channel) * outputPlane;
                Arrays.fill(output, outputBase, outputBase + outputPlane,
                        bias == null ? 0.0f : bias[biasOffset + channel]);
                int kernelBase = weightOffset + channel * kernelPlane;
                for (int kh = 0; kh < kernelHeight; kh++) {
                    for (int kw = 0; kw < kernelWidth; kw++) {
                        float weight = weights[kernelBase + kh * kernelWidth + kw];
                        int shift = padLeft - kw * dilationWidth;
                        int start = Math.max(0, shift);
                        int end = Math.min(outputWidth, width + shift);
                        int vectorEnd = start + SPECIES.loopBound(end - start);
                        for (int oh = 0; oh < outputHeight; oh++) {
                            int ih = oh * strideHeight - padTop + kh * dilationHeight;
                            if (ih < 0 || ih >= height) continue;
                            int inputRow = inputBase + ih * width;
                            int outputRow = outputBase + oh * outputWidth;
                            int source = inputRow + start - shift;
                            int ow = start;
                            for (; ow < vectorEnd; ow += SPECIES.length()) {
                                FloatVector result = FloatVector.fromArray(SPECIES, output, outputRow + ow)
                                        .add(FloatVector.fromArray(SPECIES, input, source).mul(weight));
                                result.intoArray(output, outputRow + ow);
                                source += SPECIES.length();
                            }
                            for (; ow < end; ow++) output[outputRow + ow] += input[source++] * weight;
                        }
                    }
                }
            }
        }
    }

    @Override public void batchNormalization(float[] input, int inputOffset, float[] scale, int scaleOffset,
                                             float[] bias, int biasOffset, float[] mean, int meanOffset,
                                             float[] variance, int varianceOffset, float epsilon,
                                             float[] output, int outputOffset, int[] dimensions) {
        scalar.batchNormalization(input, inputOffset, scale, scaleOffset, bias, biasOffset,
                mean, meanOffset, variance, varianceOffset, epsilon, output, outputOffset, dimensions);
    }
    @Override public void softmax(float[] input, int inputOffset, float[] output, int outputOffset,
                                  int outer, int axisLength, int inner) {
        if (inner != 1) {
            scalar.softmax(input, inputOffset, output, outputOffset, outer, axisLength, inner);
            return;
        }
        int bound = SPECIES.loopBound(axisLength);
        for (int outerIndex = 0; outerIndex < outer; outerIndex++) {
            int inputBase = inputOffset + outerIndex * axisLength;
            int outputBase = outputOffset + outerIndex * axisLength;
            FloatVector vectorMaximum = FloatVector.broadcast(SPECIES, -Float.MAX_VALUE);
            int axis = 0;
            for (; axis < bound; axis += SPECIES.length()) {
                vectorMaximum = vectorMaximum.max(
                        FloatVector.fromArray(SPECIES, input, inputBase + axis));
            }
            float maximum = vectorMaximum.reduceLanes(VectorOperators.MAX);
            for (; axis < axisLength; axis++) maximum = Math.max(maximum, input[inputBase + axis]);

            FloatVector vectorSum = FloatVector.zero(SPECIES);
            axis = 0;
            for (; axis < bound; axis += SPECIES.length()) {
                FloatVector values = FloatVector.fromArray(SPECIES, input, inputBase + axis)
                        .sub(maximum).lanewise(VectorOperators.EXP);
                values.intoArray(output, outputBase + axis);
                vectorSum = vectorSum.add(values);
            }
            float sum = vectorSum.reduceLanes(VectorOperators.ADD);
            for (; axis < axisLength; axis++) {
                float value = (float) Math.exp(input[inputBase + axis] - maximum);
                output[outputBase + axis] = value;
                sum += value;
            }

            axis = 0;
            for (; axis < bound; axis += SPECIES.length()) {
                FloatVector.fromArray(SPECIES, output, outputBase + axis).div(sum)
                        .intoArray(output, outputBase + axis);
            }
            for (; axis < axisLength; axis++) output[outputBase + axis] /= sum;
        }
    }
    @Override public void pool(float[] input, int inputOffset, float[] output, int outputOffset,
                               int batch, int channels, int height, int width, int kernelHeight,
                               int kernelWidth, int strideHeight, int strideWidth, int padTop,
                               int padLeft, int outputHeight, int outputWidth, boolean maximum,
                               boolean countIncludePad) {
        scalar.pool(input, inputOffset, output, outputOffset, batch, channels, height, width,
                kernelHeight, kernelWidth, strideHeight, strideWidth, padTop, padLeft,
                outputHeight, outputWidth, maximum, countIncludePad);
    }
    @Override public void pool(float[] input, int inputOffset, float[] output, int outputOffset,
                               int batch, int channels, int height, int width, int kernelHeight,
                               int kernelWidth, int strideHeight, int strideWidth, int padTop,
                               int padLeft, int padBottom, int padRight, int outputHeight,
                               int outputWidth, boolean maximum, boolean countIncludePad) {
        if (maximum && kernelHeight == 2 && kernelWidth == 2
                && strideHeight == 1 && strideWidth == 1
                && padTop == 0 && padLeft == 0 && padBottom == 1 && padRight == 1
                && outputHeight == height && outputWidth == width && width >= 2) {
            maxPoolTwoByTwoStrideOne(input, inputOffset, output, outputOffset,
                    batch, channels, height, width);
            return;
        }
        scalar.pool(input, inputOffset, output, outputOffset, batch, channels, height, width,
                kernelHeight, kernelWidth, strideHeight, strideWidth, padTop, padLeft,
                padBottom, padRight, outputHeight, outputWidth, maximum, countIncludePad);
    }

    private static void maxPoolTwoByTwoStrideOne(float[] input, int inputOffset,
                                                  float[] output, int outputOffset,
                                                  int batch, int channels,
                                                  int height, int width) {
        int plane = height * width;
        int interiorLength = width - 1;
        int vectorLength = SPECIES.loopBound(interiorLength);
        for (int n = 0; n < batch; n++) {
            for (int channel = 0; channel < channels; channel++) {
                int inputPlane = inputOffset + (n * channels + channel) * plane;
                int outputPlane = outputOffset + (n * channels + channel) * plane;
                for (int oh = 0; oh < height; oh++) {
                    int firstInputRow = inputPlane + oh * width;
                    int secondInputRow = firstInputRow + width;
                    boolean hasSecondRow = oh + 1 < height;
                    int outputRow = outputPlane + oh * width;

                    int ow = 0;
                    int vectorEnd = vectorLength;
                    for (; ow < vectorEnd; ow += SPECIES.length()) {
                        FloatVector value = FloatVector.fromArray(SPECIES, input,
                                firstInputRow + ow).max(FloatVector.fromArray(SPECIES, input,
                                firstInputRow + ow + 1));
                        if (hasSecondRow) {
                            value = value.max(FloatVector.fromArray(SPECIES, input,
                                    secondInputRow + ow)).max(FloatVector.fromArray(SPECIES,
                                    input, secondInputRow + ow + 1));
                        }
                        value.intoArray(output, outputRow + ow);
                    }
                    for (; ow < width - 1; ow++) {
                        float value = Math.max(input[firstInputRow + ow],
                                input[firstInputRow + ow + 1]);
                        if (hasSecondRow) {
                            value = Math.max(value, input[secondInputRow + ow]);
                            value = Math.max(value, input[secondInputRow + ow + 1]);
                        }
                        output[outputRow + ow] = value;
                    }

                    float right = input[firstInputRow + width - 1];
                    if (hasSecondRow) {
                        right = Math.max(right, input[secondInputRow + width - 1]);
                    }
                    output[outputRow + width - 1] = right;
                }
            }
        }
    }
    @Override public void resizeNearest(float[] input, int inputOffset, float[] output, int outputOffset,
                                        int batch, int channels, int inputHeight, int inputWidth,
                                        int outputHeight, int outputWidth, float scaleHeight, float scaleWidth) {
        scalar.resizeNearest(input, inputOffset, output, outputOffset, batch, channels,
                inputHeight, inputWidth, outputHeight, outputWidth, scaleHeight, scaleWidth);
    }
    public boolean supportsConvTransposeRows(int[] p) {
        return !Boolean.getBoolean("lwppocr.disableTransposePair")
                && p[15]==1 && p[5]==2 && p[6]==2 && p[7]==2 && p[8]==2
                && p[9]==1 && p[10]==1 && p[11]==0 && p[12]==0
                && p[16]==p[2]*2 && p[17]==p[3]*2;
    }

    public void convTransposeRows(float[] input, int inputOffset, float[] weights, int weightOffset,
                                  float[] bias, int biasOffset, float[] output, int outputOffset,
                                  int[] p, int firstRow, int endRow) {
        VectorConvTranspose2x2.run(input,inputOffset,weights,weightOffset,bias,biasOffset,output,outputOffset,
                p[1],p[2],p[3],p[4],firstRow,endRow);
    }

    @Override public void convTranspose(float[] input, int inputOffset, float[] weights, int weightOffset,
                                        float[] bias, int biasOffset, float[] output, int outputOffset,
                                        int batch, int inputChannels, int inputHeight, int inputWidth,
                                        int outputChannels, int kernelHeight, int kernelWidth,
                                        int strideHeight, int strideWidth, int dilationHeight,
                                        int dilationWidth, int padTop, int padLeft, int groups,
                                        int outputHeight, int outputWidth) {
        if (groups == 1 && kernelHeight == 2 && kernelWidth == 2 &&
                strideHeight == 2 && strideWidth == 2 &&
                dilationHeight == 1 && dilationWidth == 1 &&
                padTop == 0 && padLeft == 0 &&
                outputHeight == inputHeight * 2 && outputWidth == inputWidth * 2) {
            if (!Boolean.getBoolean("lwppocr.disableTransposePair")) {
                VectorConvTranspose2x2.run(input,inputOffset,weights,weightOffset,bias,biasOffset,output,outputOffset,
                        inputChannels,inputHeight,inputWidth,outputChannels,0,batch*outputChannels);
                return;
            }
            convTransposeTwoByTwo(input, inputOffset, weights, weightOffset, bias, biasOffset,
                    output, outputOffset, batch, inputChannels, inputHeight, inputWidth,
                    outputChannels, outputHeight, outputWidth);
            return;
        }
        scalar.convTranspose(input, inputOffset, weights, weightOffset, bias, biasOffset,
                output, outputOffset, batch, inputChannels, inputHeight, inputWidth, outputChannels,
                kernelHeight, kernelWidth, strideHeight, strideWidth, dilationHeight, dilationWidth,
                padTop, padLeft, groups, outputHeight, outputWidth);
    }

    private static void convTransposeTwoByTwo(float[] input, int inputOffset, float[] weights,
                                               int weightOffset, float[] bias, int biasOffset,
                                               float[] output, int outputOffset, int batch,
                                               int inputChannels, int inputHeight, int inputWidth,
                                               int outputChannels, int outputHeight, int outputWidth) {
        int inputPlane = inputHeight * inputWidth;
        int outputPlane = outputHeight * outputWidth;
        int bound = SPECIES.loopBound(inputWidth);
        for (int n = 0; n < batch; n++) {
            for (int oc = 0; oc < outputChannels; oc++) {
                float initial = bias == null ? 0.0f : bias[biasOffset + oc];
                FloatVector initialVector = FloatVector.broadcast(SPECIES, initial);
                int outputBase = outputOffset + (n * outputChannels + oc) * outputPlane;
                for (int ih = 0; ih < inputHeight; ih++) {
                    int outputRow0 = outputBase + ih * 2 * outputWidth;
                    int outputRow1 = outputRow0 + outputWidth;
                    int iw = 0;
                    for (; iw < bound; iw += SPECIES.length()) {
                        FloatVector sum00 = initialVector;
                        FloatVector sum01 = initialVector;
                        FloatVector sum10 = initialVector;
                        FloatVector sum11 = initialVector;
                        for (int ic = 0; ic < inputChannels; ic++) {
                            int inputBase = inputOffset +
                                    (n * inputChannels + ic) * inputPlane + ih * inputWidth + iw;
                            int kernel = weightOffset + (ic * outputChannels + oc) * 4;
                            FloatVector sample = FloatVector.fromArray(SPECIES, input, inputBase);
                            sum00 = sum00.add(sample.mul(weights[kernel]));
                            sum01 = sum01.add(sample.mul(weights[kernel + 1]));
                            sum10 = sum10.add(sample.mul(weights[kernel + 2]));
                            sum11 = sum11.add(sample.mul(weights[kernel + 3]));
                        }
                        int outputColumn = iw * 2;
                        sum00.rearrange(ZIP_LOW).blend(sum01.rearrange(ZIP_LOW),ZIP_ODD)
                                .intoArray(output, outputRow0 + outputColumn);
                        sum00.rearrange(ZIP_HIGH).blend(sum01.rearrange(ZIP_HIGH),ZIP_ODD)
                                .intoArray(output, outputRow0 + outputColumn + SPECIES.length());
                        sum10.rearrange(ZIP_LOW).blend(sum11.rearrange(ZIP_LOW),ZIP_ODD)
                                .intoArray(output, outputRow1 + outputColumn);
                        sum10.rearrange(ZIP_HIGH).blend(sum11.rearrange(ZIP_HIGH),ZIP_ODD)
                                .intoArray(output, outputRow1 + outputColumn + SPECIES.length());
                    }
                    for (; iw < inputWidth; iw++) {
                        float sum00 = initial;
                        float sum01 = initial;
                        float sum10 = initial;
                        float sum11 = initial;
                        for (int ic = 0; ic < inputChannels; ic++) {
                            float sample = input[inputOffset +
                                    (n * inputChannels + ic) * inputPlane + ih * inputWidth + iw];
                            int kernel = weightOffset + (ic * outputChannels + oc) * 4;
                            sum00 += sample * weights[kernel];
                            sum01 += sample * weights[kernel + 1];
                            sum10 += sample * weights[kernel + 2];
                            sum11 += sample * weights[kernel + 3];
                        }
                        int outputColumn = iw * 2;
                        output[outputRow0 + outputColumn] = sum00;
                        output[outputRow0 + outputColumn + 1] = sum01;
                        output[outputRow1 + outputColumn] = sum10;
                        output[outputRow1 + outputColumn + 1] = sum11;
                    }
                }
            }
        }
    }
}
