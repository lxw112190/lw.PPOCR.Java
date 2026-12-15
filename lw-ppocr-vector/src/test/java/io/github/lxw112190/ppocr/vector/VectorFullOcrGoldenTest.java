package io.github.lxw112190.ppocr.vector;

import io.github.lxw112190.ppocr.golden.FullOcrGoldenFixture;
import io.github.lxw112190.ppocr.image.BgrImage;
import io.github.lxw112190.ppocr.ppocr.PaddleOcr;
import io.github.lxw112190.ppocr.ppocr.PaddleOcrRecognizer;
import io.github.lxw112190.ppocr.ppocr.RecRecognitionResult;
import java.util.Arrays;
import java.util.List;
import org.junit.Assert;
import org.junit.Assume;
import io.github.lxw112190.ppocr.ppocr.PaddleOcrOptions;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import org.junit.Test;

/** End-to-end Vector API parity against the same pinned C Golden as Scalar. */
public final class VectorFullOcrGoldenTest {
    @Test
    public void matchesPinnedCPipeline() throws Exception {
        matchesPinnedCPipeline(false);
    }

    @Test public void automaticOperatorParallelismMatchesPinnedCPipeline() throws Exception {
        matchesPinnedCPipeline(true);
    }

    @Test public void pairedRecognitionKeepsBoundariesOrderAndOddTail() throws Exception {
        Assume.assumeTrue(Runtime.getRuntime().availableProcessors() >= 2);
        for (String option : new String[] {"disableRecPair", "disableProjectionPanel",
                "disableIntraOp", "disableProjectionFusion"}) {
            Assume.assumeFalse(Boolean.getBoolean("lwppocr." + option));
        }
        Path dir = Files.createTempDirectory(Paths.get("target"), "rec-pair-");
        Path model = dir.resolve("rec.lwm"), dictionary = dir.resolve("keys.txt");
        copyResource(model, FullOcrGoldenFixture.ROOT + "rec/rec.lwm");
        copyResource(dictionary, FullOcrGoldenFixture.ROOT + "rec/ppocr_keys.txt");
        String key = "lwppocr.recPairMinimumClasses";
        String saved = System.getProperty(key);
        System.setProperty(key, "1024");
        try (PaddleOcrRecognizer rec = PaddleOcrRecognizer.load(model, dictionary, new VectorBackend())) {
            BgrImage a = FullOcrGoldenFixture.loadImage(getClass());
            BgrImage b = new BgrImage(new byte[15 * 6], 5, 6, 15);
            BgrImage longLine = new BgrImage(new byte[75 * 5], 25, 5, 75);
            List<BgrImage> inputs = Arrays.asList(a, longLine, b, a, a, b);
            List<RecRecognitionResult> expected = rec.recognizeAll(inputs, 1);
            long[] initial = rec.workspaceBytesByWidth();
            long weightBytes = rec.packedWeightBytes();
            rec.setIntraOpParallelism(2);
            List<RecRecognitionResult> actual = rec.recognizeAll(inputs, 1);
            long[] after = rec.workspaceBytesByWidth();
            Assert.assertEquals(2 * initial[0], after[0]);
            Assert.assertEquals(initial[1], after[1]);
            Assert.assertEquals(3, rec.preparedSessionCount());
            int n = inputs.size();
            String[] text = new String[n];
            float[] scores = new float[n];
            int[] counts = new int[n], widths = new int[n];
            rec.recognizeAllInto(inputs, 1, text, scores, counts, widths);
            for (int i = 0; i < n; i++) {
                RecRecognitionResult ref = expected.get(i);
                Assert.assertEquals(ref.getText(), actual.get(i).getText());
                Assert.assertEquals(ref.getText(), text[i]);
                Assert.assertEquals(ref.getScore(), actual.get(i).getScore(), 1e-6f);
                Assert.assertEquals(ref.getScore(), scores[i], 1e-6f);
                Assert.assertEquals(ref.getEmittedCount(), counts[i]);
                Assert.assertEquals(ref.getResizedWidth(), widths[i]);
            }
            Assert.assertArrayEquals(after, rec.workspaceBytesByWidth());
            Assert.assertEquals(weightBytes, rec.packedWeightBytes());
            rec.setIntraOpParallelism(1);
            Assert.assertEquals(expected.get(0).getText(), rec.recognize(a).getText());
        } finally {
            if (saved == null) System.clearProperty(key);
            else System.setProperty(key, saved);
        }
    }

    private void matchesPinnedCPipeline(boolean automatic) throws Exception {
        VectorBackend backend = new VectorBackend();
        BgrImage image = FullOcrGoldenFixture.loadImage(VectorFullOcrGoldenTest.class);
        Path directory = Files.createTempDirectory(Paths.get("target"),
                "lw-ppocr-vector-golden-");
        Path detector = directory.resolve("det.lwm");
        Path classifier = directory.resolve("cls.lwm");
        Path recognizer = directory.resolve("rec.lwm");
        Path dictionary = directory.resolve("ppocr_keys.txt");
        copyResource(detector, FullOcrGoldenFixture.ROOT + "det/det.lwm");
        copyResource(classifier, FullOcrGoldenFixture.ROOT + "cls/cls.lwm");
        copyResource(recognizer, FullOcrGoldenFixture.ROOT + "rec/rec.lwm");
        copyResource(dictionary, FullOcrGoldenFixture.ROOT + "rec/ppocr_keys.txt");
        PaddleOcrOptions.Builder builder = PaddleOcrOptions.builder()
                .setDetectionMaximumSideLength(320)
                .setClassificationParallelism(4)
                .setRecognitionParallelism(4);
        if (automatic) builder.setParallelism(0);
        PaddleOcrOptions options = builder.build();
        try (PaddleOcr ocr = PaddleOcr.load(detector, classifier, recognizer,
                dictionary, options, backend)) {
            FullOcrGoldenFixture.assertMatches(ocr.recognize(image));
        }
    }

    private static void copyResource(Path destination, String resource) throws IOException {
        try (InputStream input = VectorFullOcrGoldenTest.class.getResourceAsStream(resource)) {
            if (input == null) throw new IOException("missing Golden resource: " + resource);
            Files.copy(input, destination);
        }
    }
}
