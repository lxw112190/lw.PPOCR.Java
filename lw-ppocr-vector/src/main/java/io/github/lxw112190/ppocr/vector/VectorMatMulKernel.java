package io.github.lxw112190.ppocr.vector;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;

/** Vector microkernel for row-major matrix multiplication. */
final class VectorMatMulKernel {
    private static final VectorSpecies<Float> SPECIES = VectorSupport.F32;

    private VectorMatMulKernel() { }

    static void multiply(float[] left, int leftOffset, float[] right, int rightOffset,
                         float[] output, int outputOffset, int rows, int inner, int columns) {
        // A dictionary weight matrix is much larger than cache. Keep one 128-class
        // panel hot across all row microtiles instead of rescanning it every four rows.
        if (rows >= 8 && columns >= 1024 && !Boolean.getBoolean("lwppocr.disableProjectionPanel")) {
            for (int column = 0; column < columns; column += 128) {
                multiplyRange(left, leftOffset, right, rightOffset, output, outputOffset,
                        rows, inner, columns, column, Math.min(columns, column + 128), columns);
            }
        } else {
            multiplyRange(left, leftOffset, right, rightOffset, output, outputOffset,
                    rows, inner, columns, 0, columns, columns);
        }
    }

    // Keep one K x 16 block resident for every four-row group in this tile.
    static void multiplyPanels(float[] left, int offset, float[] panels, float[] output,
                               int rows, int inner, int columns) {
        for (int col = 0; col < columns; col += 16) {
            int width = Math.min(16, columns - col);
            multiplyRange(left, offset, panels, col * inner, output, col, rows, inner,
                    columns, 0, width, width);
        }
    }

    private static void multiplyRange(float[] left, int leftOffset, float[] right, int rightOffset,
                                      float[] output, int outputOffset, int rows, int inner,
                                      int columns, int firstColumn, int endColumn, int stride) {
        int bound = SPECIES.loopBound(endColumn);
        int vectorWidth = SPECIES.length();
        int pairedBound = endColumn - endColumn % (vectorWidth * 2);
        int row = 0;
        for (; row + 3 < rows; row += 4) {
            int leftRow0 = leftOffset + row * inner;
            int leftRow1 = leftRow0 + inner;
            int leftRow2 = leftRow1 + inner;
            int leftRow3 = leftRow2 + inner;
            int outputRow0 = outputOffset + row * columns;
            int outputRow1 = outputRow0 + columns;
            int outputRow2 = outputRow1 + columns;
            int outputRow3 = outputRow2 + columns;
            int column = firstColumn;
            for (; column < pairedBound; column += vectorWidth * 2) {
                multiplyFourRowsPair(left, leftRow0, right, rightOffset + column,
                        output, outputRow0 + column, inner, columns, stride);
            }
            for (; column < bound; column += vectorWidth) {
                FloatVector sum0 = FloatVector.zero(SPECIES);
                FloatVector sum1 = FloatVector.zero(SPECIES);
                FloatVector sum2 = FloatVector.zero(SPECIES);
                FloatVector sum3 = FloatVector.zero(SPECIES);
                int rightRow = rightOffset + column;
                for (int k = 0; k < inner; k++) {
                    FloatVector values = FloatVector.fromArray(SPECIES, right, rightRow);
                    sum0 = sum0.add(values.mul(left[leftRow0 + k]));
                    sum1 = sum1.add(values.mul(left[leftRow1 + k]));
                    sum2 = sum2.add(values.mul(left[leftRow2 + k]));
                    sum3 = sum3.add(values.mul(left[leftRow3 + k]));
                    rightRow += stride;
                }
                sum0.intoArray(output, outputRow0 + column);
                sum1.intoArray(output, outputRow1 + column);
                sum2.intoArray(output, outputRow2 + column);
                sum3.intoArray(output, outputRow3 + column);
            }
            for (; column < endColumn; column++) {
                float sum0 = 0.0f;
                float sum1 = 0.0f;
                float sum2 = 0.0f;
                float sum3 = 0.0f;
                int rightIndex = rightOffset + column;
                for (int k = 0; k < inner; k++) {
                    float value = right[rightIndex];
                    sum0 += left[leftRow0 + k] * value;
                    sum1 += left[leftRow1 + k] * value;
                    sum2 += left[leftRow2 + k] * value;
                    sum3 += left[leftRow3 + k] * value;
                    rightIndex += stride;
                }
                output[outputRow0 + column] = sum0;
                output[outputRow1 + column] = sum1;
                output[outputRow2 + column] = sum2;
                output[outputRow3 + column] = sum3;
            }
        }
        multiplyRemainingRows(left, leftOffset, right, rightOffset, output, outputOffset,
                row, rows, inner, columns, firstColumn, endColumn, stride);
    }

    // Array-only boundaries keep vector values local to this compact hot method.
    // Calling per column microtile also avoids waiting for the panel dispatcher
    // to accumulate enough invocations before C2 compiles the arithmetic loop.
    private static void multiplyFourRowsPair(float[] left, int leftRow0,
                                            float[] right, int rightRow,
                                            float[] output, int outputRow0,
                                            int inner, int columns, int stride) {
        int vectorWidth = SPECIES.length();
        int leftRow1 = leftRow0 + inner;
        int leftRow2 = leftRow1 + inner;
        int leftRow3 = leftRow2 + inner;
        int outputRow1 = outputRow0 + columns;
        int outputRow2 = outputRow1 + columns;
        int outputRow3 = outputRow2 + columns;
        FloatVector sum00 = FloatVector.zero(SPECIES);
        FloatVector sum01 = FloatVector.zero(SPECIES);
        FloatVector sum10 = FloatVector.zero(SPECIES);
        FloatVector sum11 = FloatVector.zero(SPECIES);
        FloatVector sum20 = FloatVector.zero(SPECIES);
        FloatVector sum21 = FloatVector.zero(SPECIES);
        FloatVector sum30 = FloatVector.zero(SPECIES);
        FloatVector sum31 = FloatVector.zero(SPECIES);
        for (int k = 0; k < inner; k++) {
            FloatVector values0 = FloatVector.fromArray(SPECIES, right, rightRow);
            FloatVector values1 = FloatVector.fromArray(
                    SPECIES, right, rightRow + vectorWidth);
            float left0 = left[leftRow0 + k];
            float left1 = left[leftRow1 + k];
            float left2 = left[leftRow2 + k];
            float left3 = left[leftRow3 + k];
            sum00 = sum00.add(values0.mul(left0));
            sum01 = sum01.add(values1.mul(left0));
            sum10 = sum10.add(values0.mul(left1));
            sum11 = sum11.add(values1.mul(left1));
            sum20 = sum20.add(values0.mul(left2));
            sum21 = sum21.add(values1.mul(left2));
            sum30 = sum30.add(values0.mul(left3));
            sum31 = sum31.add(values1.mul(left3));
            rightRow += stride;
        }
        sum00.intoArray(output, outputRow0);
        sum01.intoArray(output, outputRow0 + vectorWidth);
        sum10.intoArray(output, outputRow1);
        sum11.intoArray(output, outputRow1 + vectorWidth);
        sum20.intoArray(output, outputRow2);
        sum21.intoArray(output, outputRow2 + vectorWidth);
        sum30.intoArray(output, outputRow3);
        sum31.intoArray(output, outputRow3 + vectorWidth);
    }

    private static void multiplyRemainingRows(float[] left, int leftOffset,
                                              float[] right, int rightOffset,
                                              float[] output, int outputOffset,
                                              int row, int rows, int inner, int columns,
                                              int firstColumn, int endColumn, int stride) {
        int vectorWidth = SPECIES.length();
        int bound = SPECIES.loopBound(endColumn);
        int blockWidth = vectorWidth * 4;
        int blockBound = endColumn - endColumn % blockWidth;
        for (; row < rows; row++) {
            int outputRow = outputOffset + row * columns;
            int leftRow = leftOffset + row * inner;
            int column = firstColumn;
            for (; column < blockBound; column += blockWidth) {
                FloatVector sum0 = FloatVector.zero(SPECIES);
                FloatVector sum1 = FloatVector.zero(SPECIES);
                FloatVector sum2 = FloatVector.zero(SPECIES);
                FloatVector sum3 = FloatVector.zero(SPECIES);
                int rightRow = rightOffset + column;
                for (int k = 0; k < inner; k++) {
                    float value = left[leftRow + k];
                    sum0 = sum0.add(FloatVector.fromArray(SPECIES, right, rightRow).mul(value));
                    sum1 = sum1.add(FloatVector.fromArray(
                            SPECIES, right, rightRow + vectorWidth).mul(value));
                    sum2 = sum2.add(FloatVector.fromArray(
                            SPECIES, right, rightRow + vectorWidth * 2).mul(value));
                    sum3 = sum3.add(FloatVector.fromArray(
                            SPECIES, right, rightRow + vectorWidth * 3).mul(value));
                    rightRow += stride;
                }
                sum0.intoArray(output, outputRow + column);
                sum1.intoArray(output, outputRow + column + vectorWidth);
                sum2.intoArray(output, outputRow + column + vectorWidth * 2);
                sum3.intoArray(output, outputRow + column + vectorWidth * 3);
            }
            for (; column < bound; column += vectorWidth) {
                FloatVector sum = FloatVector.zero(SPECIES);
                int rightRow = rightOffset + column;
                for (int k = 0; k < inner; k++) {
                    sum = sum.add(FloatVector.fromArray(SPECIES, right, rightRow)
                            .mul(left[leftRow + k]));
                    rightRow += stride;
                }
                sum.intoArray(output, outputRow + column);
            }
            for (; column < endColumn; column++) {
                float sum = 0.0f;
                int rightIndex = rightOffset + column;
                for (int k = 0; k < inner; k++) {
                    sum += left[leftRow + k] * right[rightIndex];
                    rightIndex += stride;
                }
                output[outputRow + column] = sum;
            }
        }
    }
}
