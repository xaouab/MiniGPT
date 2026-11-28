package com.neuralnetwork.layers;

import com.neuralnetwork.activations.Activation;

import java.util.Random;

public final class FeedForwardNetwork implements MatrixLayer {
    private static final long serialVersionUID = 1L;

    private final LinearLayer first;
    private final ActivationLayer activation;
    private final LinearLayer second;

    public FeedForwardNetwork(int inputSize, int hiddenSize, int outputSize, Activation activation, Random random) {
        this.first = new LinearLayer(inputSize, hiddenSize, random);
        this.activation = new ActivationLayer(activation);
        this.second = new LinearLayer(hiddenSize, outputSize, random);
    }

    public double[][] forward(double[][] input) {
        return second.forward(activation.forward(first.forward(input)));
    }

    public double[][] backward(double[][] outputGradient, double learningRate) {
        double[][] gradient = second.backward(outputGradient, learningRate);
        gradient = activation.backward(gradient, learningRate);
        return first.backward(gradient, learningRate);
    }

    public double[][] backwardAccumulate(double[][] outputGradient) {
        double[][] gradient = second.backwardAccumulate(outputGradient);
        gradient = activation.backward(gradient, 0.0);
        return first.backwardAccumulate(gradient);
    }

    public void applyAccumulatedGradients(double learningRate, double gradientScale) {
        second.applyAccumulatedGradients(learningRate, gradientScale);
        first.applyAccumulatedGradients(learningRate, gradientScale);
    }
}
