package com.neuralnetwork.layers;

import com.neuralnetwork.activations.Activation;

public final class ActivationLayer implements MatrixLayer {
    private static final long serialVersionUID = 1L;

    private final Activation activation;
    private transient double[][] lastInput;

    public ActivationLayer(Activation activation) {
        this.activation = activation;
    }

    public double[][] forward(double[][] input) {
        lastInput = copy(input);
        double[][] out = new double[input.length][input[0].length];
        for (int i = 0; i < input.length; i++) {
            for (int j = 0; j < input[i].length; j++) {
                out[i][j] = activation.apply(input[i][j]);
            }
        }
        return out;
    }

    public double[][] backward(double[][] outputGradient, double learningRate) {
        double[][] inputGradient = new double[outputGradient.length][outputGradient[0].length];
        for (int i = 0; i < outputGradient.length; i++) {
            for (int j = 0; j < outputGradient[i].length; j++) {
                inputGradient[i][j] = outputGradient[i][j] * activation.derivative(lastInput[i][j]);
            }
        }
        return inputGradient;
    }

    private double[][] copy(double[][] input) {
        double[][] out = new double[input.length][];
        for (int i = 0; i < input.length; i++) {
            out[i] = input[i].clone();
        }
        return out;
    }
}
