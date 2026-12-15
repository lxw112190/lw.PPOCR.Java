package io.github.lxw112190.ppocr.kernels;

/** Optional projection specialization for compact 16-class panels. */
public interface PanelProjectionBackend extends ProjectionArgMaxBackend {
    /** Weights are [block][inner][16], with an unpadded final block. */
    void projectPanels(float[] activations, int activationOffset, float[] panels,
                       float[] bias, int rows, int inner, int columns,
                       int[] indices, float[] logits, float[] probabilities, float[] scratch);

    /** Opt in only when two lines can reuse the scratch allocated for a single line. */
    default boolean supportsPairedPanels(int rowsPerLine, int inner, int columns) { return false; }

    /** Greedy CTC consumes scores only for nonblank labels. Blank is class zero. */
    default void projectGreedyPanels(float[] activations, int activationOffset, float[] panels,
                                    float[] bias, int rows, int inner, int columns,
                                    int[] indices, float[] logits, float[] probabilities, float[] scratch) {
        projectPanels(activations, activationOffset, panels, bias, rows, inner, columns,
                indices, logits, probabilities, scratch);
    }
}
