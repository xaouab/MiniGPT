package com.neuralnetwork.layers;

import com.neuralnetwork.activations.Activation;
import com.neuralnetwork.math.Tensor;

import java.io.Serializable;

public final class TensorActivationLayer implements Serializable {
    private static final long serialVersionUID = 1L;

    private final Activation activation;
    private transient double[][][] lastInput;

    public TensorActivationLayer(Activation activation) {
        this.activation = activation;
    }

    public double[][][] forward(double[][][] input) {
        lastInput = Tensor.copy(input);
        double[][][] out = new double[input.length][input[0].length][input[0][0].length];
        for (int c = 0; c < input.length; c++) {
            for (int y = 0; y < input[c].length; y++) {
                for (int x = 0; x < input[c][y].length; x++) {
                    out[c][y][x] = activation.apply(input[c][y][x]);
                }
            }
        }
        return out;
    }

    public double[][][] backward(double[][][] outputGradient) {
        double[][][] inputGradient = new double[outputGradient.length][outputGradient[0].length][outputGradient[0][0].length];
        for (int c = 0; c < outputGradient.length; c++) {
            for (int y = 0; y < outputGradient[c].length; y++) {
                for (int x = 0; x < outputGradient[c][y].length; x++) {
                    inputGradient[c][y][x] = outputGradient[c][y][x] * activation.derivative(lastInput[c][y][x]);
                }
            }
        }
        return inputGradient;
    }
}
