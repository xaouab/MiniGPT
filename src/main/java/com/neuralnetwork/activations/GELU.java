package com.neuralnetwork.activations;

public final class GELU implements Activation {
    private static final long serialVersionUID = 1L;
    public double apply(double x) {
        double c = Math.sqrt(2.0 / Math.PI);
        double inner = c * (x + 0.044715 * x * x * x);
        return 0.5 * x * (1.0 + Math.tanh(inner));
    }

    public double derivative(double x) {
        double c = Math.sqrt(2.0 / Math.PI);
        double inner = c * (x + 0.044715 * x * x * x);
        double tanh = Math.tanh(inner);
        double sech2 = 1.0 - tanh * tanh;
        double innerDerivative = c * (1.0 + 3.0 * 0.044715 * x * x);
        return 0.5 * (1.0 + tanh) + 0.5 * x * sech2 * innerDerivative;
    }
}
