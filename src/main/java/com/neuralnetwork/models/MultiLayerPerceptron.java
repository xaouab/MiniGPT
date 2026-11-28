package com.neuralnetwork.models;

import com.neuralnetwork.activations.Activation;
import com.neuralnetwork.activations.LinearActivation;
import com.neuralnetwork.layers.ActivationLayer;
import com.neuralnetwork.layers.LinearLayer;
import com.neuralnetwork.layers.MatrixLayer;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public final class MultiLayerPerceptron implements Serializable {
    private static final long serialVersionUID = 1L;

    private final List<MatrixLayer> layers = new ArrayList<MatrixLayer>();
    private transient double[][] lastOutput;

    public void addLayer(MatrixLayer layer) {
        layers.add(layer);
    }

    public double[] forward(double[] input) {
        double[][] state = new double[][]{input.clone()};
        for (MatrixLayer layer : layers) {
            state = layer.forward(state);
        }
        lastOutput = state;
        return state[0].clone();
    }

    public double[] backward(double[] outputGradient, double learningRate) {
        double[][] gradient = new double[][]{outputGradient.clone()};
        for (int i = layers.size() - 1; i >= 0; i--) {
            gradient = layers.get(i).backward(gradient, learningRate);
        }
        return gradient[0].clone();
    }

    public double trainMeanSquaredError(double[] input, double[] target, double learningRate) {
        double[] output = forward(input);
        double[] gradient = new double[output.length];
        double loss = 0.0;
        for (int i = 0; i < output.length; i++) {
            double error = output[i] - target[i];
            loss += error * error;
            gradient[i] = 2.0 * error / output.length;
        }
        backward(gradient, learningRate);
        return loss / output.length;
    }

    public double[] lastOutput() {
        return lastOutput == null ? null : lastOutput[0].clone();
    }

    public static MultiLayerPerceptron dense(int[] layerSizes, Activation hiddenActivation, Random random) {
        return dense(layerSizes, hiddenActivation, new LinearActivation(), random);
    }

    public static MultiLayerPerceptron dense(
            int[] layerSizes,
            Activation hiddenActivation,
            Activation outputActivation,
            Random random
    ) {
        if (layerSizes.length < 2) {
            throw new IllegalArgumentException("At least input and output sizes are required.");
        }

        MultiLayerPerceptron mlp = new MultiLayerPerceptron();
        Activation hidden = hiddenActivation == null ? new LinearActivation() : hiddenActivation;
        Activation output = outputActivation == null ? new LinearActivation() : outputActivation;
        for (int i = 0; i < layerSizes.length - 1; i++) {
            mlp.addLayer(new LinearLayer(layerSizes[i], layerSizes[i + 1], random));
            Activation activation = i == layerSizes.length - 2 ? output : hidden;
            if (!(activation instanceof LinearActivation)) {
                mlp.addLayer(new ActivationLayer(activation));
            }
        }
        return mlp;
    }
}
