package io.github.lxw112190.ppocr.kernels;

/** Optional projection specialization for compact 16-class panels. */
public interface PanelProjectionBackend extends ProjectionArgMaxBackend {
    /** Weights are [block][inner][16], with an unpadded final block. */
    void projectPanels(float[] activations, int activationOffset, float[] panels,
                       float[] bias, int rows, int inner, int columns,
                       int[] indices, float[] logits, float[] probabilities, float[] scratch);
}
