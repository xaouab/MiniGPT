package com.neuralnetwork.layers;

import com.neuralnetwork.math.Matrix;
import com.neuralnetwork.optim.Adam;
import com.neuralnetwork.optim.AdamVector;

import java.util.Random;

public final class LinearLayer implements MatrixLayer {
    private static final long serialVersionUID = 1L;

    private final int inputSize;
    private final int outputSize;
    private final double[][] weights;
    private final double[] bias;
    private final Adam weightAdam;
    private final AdamVector biasAdam;
    private transient double[][] lastInput;
    private transient double[][] accumulatedWeightGradient;
    private transient double[] accumulatedBiasGradient;

    public LinearLayer(int inputSize, int outputSize, Random random) {
        this.inputSize = inputSize;
        this.outputSize = outputSize;
        this.weights = Matrix.randomNormal(inputSize, outputSize, Math.sqrt(2.0 / inputSize), random);
        this.bias = new double[outputSize];
        this.weightAdam = new Adam(inputSize, outputSize);
        this.biasAdam = new AdamVector(outputSize);
    }

    public double[][] forward(double[][] input) {
        lastInput = input;
        double[][] out = Matrix.matmul(input, weights);
        for (int i = 0; i < out.length; i++) {
            for (int j = 0; j < outputSize; j++) {
                out[i][j] += bias[j];
            }
        }
        return out;
    }

    public double[][] backward(double[][] outputGradient, double learningRate) {
        double[][] inputGradient = Matrix.matmulTransposeRight(outputGradient, weights);
        double[][] gradientWeights = Matrix.matmulTransposeLeft(lastInput, outputGradient);
        double[] gradientBias = new double[outputSize];

        for (double[] row : outputGradient) {
            for (int j = 0; j < outputSize; j++) {
                gradientBias[j] += row[j];
            }
        }

        Matrix.clip(gradientWeights, 5.0);
        weightAdam.update(weights, gradientWeights, learningRate);
        biasAdam.update(bias, gradientBias, learningRate);
        return inputGradient;
    }

    public double[][] backwardAccumulate(double[][] outputGradient) {
        double[][] inputGradient = Matrix.matmulTransposeRight(outputGradient, weights);
        double[][] gradientWeights = Matrix.matmulTransposeLeft(lastInput, outputGradient);
        double[] gradientBias = new double[outputSize];

        for (double[] row : outputGradient) {
            for (int j = 0; j < outputSize; j++) {
                gradientBias[j] += row[j];
            }
        }

        ensureAccumulatedGradients();
        Matrix.addInPlace(accumulatedWeightGradient, gradientWeights);
        for (int j = 0; j < outputSize; j++) {
            accumulatedBiasGradient[j] += gradientBias[j];
        }
        return inputGradient;
    }

    public void applyAccumulatedGradients(double learningRate, double gradientScale) {
        if (accumulatedWeightGradient == null) {
            return;
        }
        Matrix.scaleInPlace(accumulatedWeightGradient, gradientScale);
        Matrix.clip(accumulatedWeightGradient, 5.0);
        weightAdam.update(weights, accumulatedWeightGradient, learningRate);
        biasAdam.update(bias, accumulatedBiasGradient, learningRate, gradientScale);
        clearAccumulatedGradients();
    }

    private void ensureAccumulatedGradients() {
        if (accumulatedWeightGradient == null) {
            accumulatedWeightGradient = new double[inputSize][outputSize];
            accumulatedBiasGradient = new double[outputSize];
        }
    }

    private void clearAccumulatedGradients() {
        Matrix.clear(accumulatedWeightGradient);
        for (int i = 0; i < accumulatedBiasGradient.length; i++) {
            accumulatedBiasGradient[i] = 0.0;
        }
    }

    public int inputSize() {
        return inputSize;
    }

    public int outputSize() {
        return outputSize;
    }
}
