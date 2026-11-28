package com.neuralnetwork.activations;

public final class ReLU implements Activation {
    private static final long serialVersionUID = 1L;
    public double apply(double x) {
        return Math.max(0.0, x);
    }

    public double derivative(double x) {
        return x > 0.0 ? 1.0 : 0.0;
    }
}
