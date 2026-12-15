package io.github.lxw112190.ppocr.runtime;

import io.github.lxw112190.ppocr.vector.VectorBackend;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Random;
import org.junit.Test;
import static org.junit.Assert.*;

public final class PanelProjectionTest {
    @Test public void compactPanelsPreserveScoresAcrossRowAndClassTails() {
        VectorBackend backend = new VectorBackend();
        Random rng = new Random(117);
        for (int classes : new int[] {16, 17, 31, 1024, 1057, 6906, 18710}) {
            int rows = 35, inner = 19;
            float[] left = new float[rows * inner + 5], bias = new float[classes];
            float[] weights = new float[inner * classes];
            ByteBuffer raw = ByteBuffer.allocate(weights.length * 4).order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < weights.length; i++) raw.putFloat(weights[i] = rng.nextFloat() - 0.5f);
            for (int i = 0; i < left.length; i++) left[i] = rng.nextFloat() - 0.5f;
            for (int i = 0; i < classes; i++) bias[i] = rng.nextFloat() - 0.5f;
            PreparedMatMulWeights packed = PreparedMatMulWeights.fromLittleEndian(raw.flip(), inner, classes, true);
            assertEquals(weights.length, packed.data().length);
            int[] expected = new int[rows], actual = new int[rows];
            float[] logits = new float[rows], scores = new float[rows];
            float[] l = new float[rows], s = new float[rows];
            backend.projectionArgMax(left, 5, weights, 0, bias, 0, rows, inner, classes,
                    expected, logits, scores, new float[4 * classes]);
            backend.projectPanels(left, 5, packed.data(), bias, rows, inner, classes,
                    actual, l, s, new float[32 * classes]);
            assertArrayEquals(expected, actual);
            assertArrayEquals(logits, l, 0f);
            assertArrayEquals(scores, s, 0f);
            backend.projectGreedyPanels(left, 5, packed.data(), bias, rows, inner, classes,
                    actual, l, s, new float[32 * classes]);
            assertArrayEquals(expected, actual);
            assertArrayEquals(logits, l, 0f);
            for (int i = 0; i < rows; i++) {
                assertEquals(expected[i] == 0 ? 0f : scores[i], s[i], 0f);
            }
        }
    }

    @Test public void greedyBlankTiesClearStaleScoresAndStillValidateLogits() {
        VectorBackend backend = new VectorBackend();
        int classes = 32;
        float[] input = {1f}, weights = new float[classes], bias = new float[classes];
        int[] ids = {7};
        float[] logits = {1f}, scores = {1f}, scratch = new float[32 * classes];
        backend.projectPanels(input, 0, weights, bias, 1, 1, classes, ids, logits, scores, scratch);
        assertEquals(0, ids[0]);
        assertEquals(1f / classes, scores[0], 0f);
        backend.projectGreedyPanels(input, 0, weights, bias, 1, 1, classes, ids, logits, scores, scratch);
        assertEquals(0, ids[0]);
        assertEquals(0f, scores[0], 0f);
        bias[classes - 1] = Float.NaN;
        assertThrows(IllegalArgumentException.class, () -> backend.projectGreedyPanels(
                input, 0, weights, bias, 1, 1, classes, ids, logits, scores, scratch));
    }
}
