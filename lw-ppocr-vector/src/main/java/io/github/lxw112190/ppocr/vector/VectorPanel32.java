package io.github.lxw112190.ppocr.vector;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;

/** 32 spatial positions from a K x 32 panel. Caller checks for eight lanes and even OC. */
final class VectorPanel32 {
    private static final VectorSpecies<Float> S = VectorSupport.F32;

    private VectorPanel32() { }

    static void multiply(float[] panel, float[] weights, int offset, int inner, int outputs,
                         float[] bias, int bo, float[] output, int dest, int plane, int pixels) {
        for (int oc = 0; oc < outputs; oc += 2) {
            pair(panel, weights, offset + oc * inner, inner,
                    bias == null ? 0 : bias[bo + oc], bias == null ? 0 : bias[bo + oc + 1],
                    output, dest + oc * plane, plane, pixels);
        }
    }

    // Broadcast each weight once for four vectors. All Vector values stay
    // local so HotSpot can eliminate boxing without inlining the dispatcher.
    private static void pair(float[] panel, float[] weights, int w, int inner,
                             float bias0, float bias1, float[] output, int dest, int plane, int pixels) {
        FloatVector a = FloatVector.broadcast(S, bias0), b = a, c = a, d = a;
        FloatVector e = FloatVector.broadcast(S, bias1), f = e, g = e, h = e;
        for (int k = 0; k < inner; k++) {
            FloatVector w0 = FloatVector.broadcast(S, weights[w + k]);
            FloatVector w1 = FloatVector.broadcast(S, weights[w + inner + k]);
            FloatVector x = FloatVector.fromArray(S, panel, k * 32);
            a = a.add(x.mul(w0)); e = e.add(x.mul(w1));
            x = FloatVector.fromArray(S, panel, k * 32 + 8);
            b = b.add(x.mul(w0)); f = f.add(x.mul(w1));
            x = FloatVector.fromArray(S, panel, k * 32 + 16);
            c = c.add(x.mul(w0)); g = g.add(x.mul(w1));
            x = FloatVector.fromArray(S, panel, k * 32 + 24);
            d = d.add(x.mul(w0)); h = h.add(x.mul(w1));
        }
        a.intoArray(output, dest);
        b.intoArray(output, dest + 8);
        e.intoArray(output, dest + plane);
        f.intoArray(output, dest + plane + 8);
        if (pixels == 32) {
            c.intoArray(output, dest + 16);
            d.intoArray(output, dest + 24);
            g.intoArray(output, dest + plane + 16);
            h.intoArray(output, dest + plane + 24);
        }
    }
}
