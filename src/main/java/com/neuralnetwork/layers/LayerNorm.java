package com.neuralnetwork.layers;

import com.neuralnetwork.optim.AdamVector;

public final class LayerNorm implements MatrixLayer {
    private static final long serialVersionUID = 1L;

    private static final double EPSILON = 1e-5;

    private final int featureSize;
    private final double[] gamma;
    private final double[] beta;
    private final AdamVector gammaAdam;
    private final AdamVector betaAdam;

    private transient double[][] normalized;
    private transient double[] variance;
    private transient double[] accumulatedGammaGradient;
    private transient double[] accumulatedBetaGradient;

    public LayerNorm(int featureSize) {
        this.featureSize = featureSize;
        this.gamma = new double[featureSize];
        this.beta = new double[featureSize];
        for (int i = 0; i < featureSize; i++) {
            gamma[i] = 1.0;
        }
        this.gammaAdam = new AdamVector(featureSize);
        this.betaAdam = new AdamVector(featureSize);
    }

    public double[][] forward(double[][] input) {
        int rows = input.length;
        normalized = new double[rows][featureSize];
        variance = new double[rows];
        double[][] out = new double[rows][featureSize];

        for (int row = 0; row < rows; row++) {
            double mean = 0.0;
            for (int d = 0; d < featureSize; d++) {
                mean += input[row][d];
            }
            mean /= featureSize;

            for (int d = 0; d < featureSize; d++) {
                double centered = input[row][d] - mean;
                variance[row] += centered * centered;
            }
            variance[row] /= featureSize;

            double invStd = 1.0 / Math.sqrt(variance[row] + EPSILON);
            for (int d = 0; d < featureSize; d++) {
                normalized[row][d] = (input[row][d] - mean) * invStd;
                out[row][d] = normalized[row][d] * gamma[d] + beta[d];
            }
        }

        return out;
    }

    public double[][] backward(double[][] outputGradient, double learningRate) {
        int rows = outputGradient.length;
        double[] gradientGamma = new double[featureSize];
        double[] gradientBeta = new double[featureSize];
        double[][] inputGradient = new double[rows][featureSize];

        for (int row = 0; row < rows; row++) {
            double meanDy = 0.0;
            double meanDyNorm = 0.0;
            double invStd = 1.0 / Math.sqrt(variance[row] + EPSILON);
            double[] dyGamma = new double[featureSize];

            for (int d = 0; d < featureSize; d++) {
                gradientGamma[d] += outputGradient[row][d] * normalized[row][d];
                gradientBeta[d] += outputGradient[row][d];
                dyGamma[d] = outputGradient[row][d] * gamma[d];
                meanDy += dyGamma[d];
                meanDyNorm += dyGamma[d] * normalized[row][d];
            }

            meanDy /= featureSize;
            meanDyNorm /= featureSize;

            for (int d = 0; d < featureSize; d++) {
                inputGradient[row][d] = invStd * (dyGamma[d] - meanDy - normalized[row][d] * meanDyNorm);
            }
        }

        gammaAdam.update(gamma, gradientGamma, learningRate);
        betaAdam.update(beta, gradientBeta, learningRate);
        return inputGradient;
    }

    public double[][] backwardAccumulate(double[][] outputGradient) {
        Gradients gradients = gradients(outputGradient);
        ensureAccumulatedGradients();
        for (int i = 0; i < featureSize; i++) {
            accumulatedGammaGradient[i] += gradients.gamma[i];
            accumulatedBetaGradient[i] += gradients.beta[i];
        }
        return gradients.input;
    }

    public void applyAccumulatedGradients(double learningRate, double gradientScale) {
        if (accumulatedGammaGradient == null) {
            return;
        }
        gammaAdam.update(gamma, accumulatedGammaGradient, learningRate, gradientScale);
        betaAdam.update(beta, accumulatedBetaGradient, learningRate, gradientScale);
        for (int i = 0; i < featureSize; i++) {
            accumulatedGammaGradient[i] = 0.0;
            accumulatedBetaGradient[i] = 0.0;
        }
    }

    private Gradients gradients(double[][] outputGradient) {
        int rows = outputGradient.length;
        double[] gradientGamma = new double[featureSize];
        double[] gradientBeta = new double[featureSize];
        double[][] inputGradient = new double[rows][featureSize];

        for (int row = 0; row < rows; row++) {
            double meanDy = 0.0;
            double meanDyNorm = 0.0;
            double invStd = 1.0 / Math.sqrt(variance[row] + EPSILON);
            double[] dyGamma = new double[featureSize];

            for (int d = 0; d < featureSize; d++) {
                gradientGamma[d] += outputGradient[row][d] * normalized[row][d];
                gradientBeta[d] += outputGradient[row][d];
                dyGamma[d] = outputGradient[row][d] * gamma[d];
                meanDy += dyGamma[d];
                meanDyNorm += dyGamma[d] * normalized[row][d];
            }

            meanDy /= featureSize;
            meanDyNorm /= featureSize;

            for (int d = 0; d < featureSize; d++) {
                inputGradient[row][d] = invStd * (dyGamma[d] - meanDy - normalized[row][d] * meanDyNorm);
            }
        }
        return new Gradients(inputGradient, gradientGamma, gradientBeta);
    }

    private void ensureAccumulatedGradients() {
        if (accumulatedGammaGradient == null) {
            accumulatedGammaGradient = new double[featureSize];
            accumulatedBetaGradient = new double[featureSize];
        }
    }

    private static final class Gradients {
        final double[][] input;
        final double[] gamma;
        final double[] beta;

        Gradients(double[][] input, double[] gamma, double[] beta) {
            this.input = input;
            this.gamma = gamma;
            this.beta = beta;
        }
    }
}
