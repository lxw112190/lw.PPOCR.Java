package io.github.lxw112190.ppocr.runtime;

import io.github.lxw112190.ppocr.model.OcrErrorCode;
import io.github.lxw112190.ppocr.model.OcrException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** Immutable projection weights, shared across widths. */
public final class PreparedMatMulWeights {
    private final float[] data;
    private final boolean panels;
    private final int offset;
    private final int inner;
    private final int columns;

    PreparedMatMulWeights(float[] canonical, int offset, int inner, int columns) {
        this(canonical, offset, inner, columns, false);
    }

    private PreparedMatMulWeights(float[] canonical, int offset, int inner, int columns, boolean panels) {
        if (canonical == null || offset < 0 || inner <= 0 || columns <= 0 ||
                (long) inner * columns > canonical.length - offset) {
            throw new OcrException(OcrErrorCode.INVALID_ARGUMENT,
                    "projection weights are invalid");
        }
        this.data = canonical;
        this.panels = panels;
        this.offset = offset;
        this.inner = inner;
        this.columns = columns;
    }

    /** Materializes projection weights directly from little-endian LWM bytes. */
    static PreparedMatMulWeights fromLittleEndian(ByteBuffer raw, int inner, int columns, boolean panels) {
        if (raw == null || inner <= 0 || columns <= 0
                || (long) inner * columns > Integer.MAX_VALUE / 4L
                || raw.remaining() != (long) inner * columns * 4L) {
            throw new OcrException(OcrErrorCode.INVALID_ARGUMENT,
                    "projection weights are invalid");
        }
        float[] prepared = new float[inner * columns];
        ByteBuffer source = raw.slice().order(ByteOrder.LITTLE_ENDIAN);
        // Decode directly to compact [block][K][16] panels. The final block
        // has its real width, so no padding or second copy of the vocabulary.
        int block = panels ? 16 : columns;
        int dest = 0;
        for (int col = 0; col < columns; col += block) {
            int width = Math.min(columns - col, block);
            for (int k = 0; k < inner; k++) {
                int start = (k * columns + col) * Float.BYTES;
                for (int x = 0; x < width; x++)
                    prepared[dest++] = source.getFloat(start + x * Float.BYTES);
            }
        }
        return new PreparedMatMulWeights(prepared, 0, inner, columns, panels);
    }

    float[] data() { return data; }
    boolean isPanelMajor() { return panels; }
    int offset() { return offset; }
    public int getInner() { return inner; }
    public int getColumns() { return columns; }
    long packedBytes() { return (long) inner * columns * Float.BYTES; }
}
