package com.neuralnetwork.activations;

public final class LinearActivation implements Activation {
    private static final long serialVersionUID = 1L;
    public double apply(double x) {
        return x;
    }

    public double derivative(double x) {
        return 1.0;
    }
}
