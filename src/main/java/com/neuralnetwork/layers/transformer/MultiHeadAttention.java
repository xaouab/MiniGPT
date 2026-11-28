package com.neuralnetwork.layers.transformer;

import com.neuralnetwork.layers.MatrixLayer;
import com.neuralnetwork.math.Matrix;
import com.neuralnetwork.optim.Adam;

import java.io.Serializable;
import java.util.Random;

public final class MultiHeadAttention implements MatrixLayer {
    private static final long serialVersionUID = 1L;

    private final int embeddingSize;
    private final int headCount;
    private final int headSize;
    private final boolean causal;
    private final double[][] weightsQ;
    private final double[][] weightsK;
    private final double[][] weightsV;
    private final double[][] weightsO;
    private final Adam adamQ;
    private final Adam adamK;
    private final Adam adamV;
    private final Adam adamO;

    private transient double[][] input;
    private transient double[][] q;
    private transient double[][] k;
    private transient double[][] v;
    private transient double[][] concatenatedHeads;
    private transient double[][][] attention;
    private transient double[][] accumulatedWeightsQ;
    private transient double[][] accumulatedWeightsK;
    private transient double[][] accumulatedWeightsV;
    private transient double[][] accumulatedWeightsO;

    public MultiHeadAttention(int embeddingSize, int headCount, boolean causal, Random random) {
        if (embeddingSize % headCount != 0) {
            throw new IllegalArgumentException("Embedding size must be divisible by head count.");
        }
        this.embeddingSize = embeddingSize;
        this.headCount = headCount;
        this.headSize = embeddingSize / headCount;
        this.causal = causal;
        double stdDev = Math.sqrt(2.0 / embeddingSize);
        this.weightsQ = Matrix.randomNormal(embeddingSize, embeddingSize, stdDev, random);
        this.weightsK = Matrix.randomNormal(embeddingSize, embeddingSize, stdDev, random);
        this.weightsV = Matrix.randomNormal(embeddingSize, embeddingSize, stdDev, random);
        this.weightsO = Matrix.randomNormal(embeddingSize, embeddingSize, stdDev, random);
        this.adamQ = new Adam(embeddingSize, embeddingSize);
        this.adamK = new Adam(embeddingSize, embeddingSize);
        this.adamV = new Adam(embeddingSize, embeddingSize);
        this.adamO = new Adam(embeddingSize, embeddingSize);
    }

    public double[][] forward(double[][] input) {
        this.input = input;
        this.q = Matrix.matmul(input, weightsQ);
        this.k = Matrix.matmul(input, weightsK);
        this.v = Matrix.matmul(input, weightsV);

        int tokens = input.length;
        attention = new double[headCount][tokens][tokens];
        concatenatedHeads = new double[tokens][embeddingSize];
        double scale = 1.0 / Math.sqrt(headSize);

        for (int head = 0; head < headCount; head++) {
            int offset = head * headSize;
            for (int target = 0; target < tokens; target++) {
                int sourceCount = causal ? target + 1 : tokens;
                double[] scores = new double[sourceCount];
                for (int source = 0; source < sourceCount; source++) {
                    double dot = 0.0;
                    for (int d = 0; d < headSize; d++) {
                        dot += q[target][offset + d] * k[source][offset + d];
                    }
                    scores[source] = dot * scale;
                }

                double[] probabilities = Matrix.softmax(scores, scores.length);
                for (int source = 0; source < sourceCount; source++) {
                    attention[head][target][source] = probabilities[source];
                    for (int d = 0; d < headSize; d++) {
                        concatenatedHeads[target][offset + d] += probabilities[source] * v[source][offset + d];
                    }
                }
            }
        }

        return Matrix.matmul(concatenatedHeads, weightsO);
    }

    public double[][] backward(double[][] outputGradient, double learningRate) {
        Gradients gradients = gradients(outputGradient);
        Matrix.clip(gradients.weightsQ, 5.0);
        Matrix.clip(gradients.weightsK, 5.0);
        Matrix.clip(gradients.weightsV, 5.0);
        Matrix.clip(gradients.weightsO, 5.0);

        adamQ.update(weightsQ, gradients.weightsQ, learningRate);
        adamK.update(weightsK, gradients.weightsK, learningRate);
        adamV.update(weightsV, gradients.weightsV, learningRate);
        adamO.update(weightsO, gradients.weightsO, learningRate);
        return gradients.input;
    }

    public double[][] backwardAccumulate(double[][] outputGradient) {
        Gradients gradients = gradients(outputGradient);
        ensureAccumulatedGradients();
        Matrix.addInPlace(accumulatedWeightsQ, gradients.weightsQ);
        Matrix.addInPlace(accumulatedWeightsK, gradients.weightsK);
        Matrix.addInPlace(accumulatedWeightsV, gradients.weightsV);
        Matrix.addInPlace(accumulatedWeightsO, gradients.weightsO);
        return gradients.input;
    }

    public void applyAccumulatedGradients(double learningRate, double gradientScale) {
        if (accumulatedWeightsQ == null) {
            return;
        }
        Matrix.scaleInPlace(accumulatedWeightsQ, gradientScale);
        Matrix.scaleInPlace(accumulatedWeightsK, gradientScale);
        Matrix.scaleInPlace(accumulatedWeightsV, gradientScale);
        Matrix.scaleInPlace(accumulatedWeightsO, gradientScale);
        Matrix.clip(accumulatedWeightsQ, 5.0);
        Matrix.clip(accumulatedWeightsK, 5.0);
        Matrix.clip(accumulatedWeightsV, 5.0);
        Matrix.clip(accumulatedWeightsO, 5.0);
        adamQ.update(weightsQ, accumulatedWeightsQ, learningRate);
        adamK.update(weightsK, accumulatedWeightsK, learningRate);
        adamV.update(weightsV, accumulatedWeightsV, learningRate);
        adamO.update(weightsO, accumulatedWeightsO, learningRate);
        Matrix.clear(accumulatedWeightsQ);
        Matrix.clear(accumulatedWeightsK);
        Matrix.clear(accumulatedWeightsV);
        Matrix.clear(accumulatedWeightsO);
    }

    private Gradients gradients(double[][] outputGradient) {
        int tokens = outputGradient.length;
        double[][] gradientHeads = Matrix.matmulTransposeRight(outputGradient, weightsO);
        double[][] gradientWeightsO = Matrix.matmulTransposeLeft(concatenatedHeads, outputGradient);

        double[][] gradientQ = new double[tokens][embeddingSize];
        double[][] gradientK = new double[tokens][embeddingSize];
        double[][] gradientV = new double[tokens][embeddingSize];
        double scale = 1.0 / Math.sqrt(headSize);

        for (int head = 0; head < headCount; head++) {
            int offset = head * headSize;

            for (int target = 0; target < tokens; target++) {
                int sourceCount = causal ? target + 1 : tokens;
                double[] gradientAttention = new double[sourceCount];
                for (int source = 0; source < sourceCount; source++) {
                    double dot = 0.0;
                    for (int d = 0; d < headSize; d++) {
                        dot += gradientHeads[target][offset + d] * v[source][offset + d];
                        gradientV[source][offset + d] += attention[head][target][source] * gradientHeads[target][offset + d];
                    }
                    gradientAttention[source] = dot;
                }

                double weightedGradientSum = 0.0;
                for (int source = 0; source < sourceCount; source++) {
                    weightedGradientSum += gradientAttention[source] * attention[head][target][source];
                }

                for (int source = 0; source < sourceCount; source++) {
                    double gradientScore = attention[head][target][source] * (gradientAttention[source] - weightedGradientSum);
                    gradientScore *= scale;
                    for (int d = 0; d < headSize; d++) {
                        gradientQ[target][offset + d] += gradientScore * k[source][offset + d];
                        gradientK[source][offset + d] += gradientScore * q[target][offset + d];
                    }
                }
            }
        }

        double[][] gradientWeightsQ = Matrix.matmulTransposeLeft(input, gradientQ);
        double[][] gradientWeightsK = Matrix.matmulTransposeLeft(input, gradientK);
        double[][] gradientWeightsV = Matrix.matmulTransposeLeft(input, gradientV);

        double[][] inputGradient = Matrix.matmulTransposeRight(gradientQ, weightsQ);
        Matrix.addInPlace(inputGradient, Matrix.matmulTransposeRight(gradientK, weightsK));
        Matrix.addInPlace(inputGradient, Matrix.matmulTransposeRight(gradientV, weightsV));

        return new Gradients(inputGradient, gradientWeightsQ, gradientWeightsK, gradientWeightsV, gradientWeightsO);
    }

    private void ensureAccumulatedGradients() {
        if (accumulatedWeightsQ == null) {
            accumulatedWeightsQ = new double[embeddingSize][embeddingSize];
            accumulatedWeightsK = new double[embeddingSize][embeddingSize];
            accumulatedWeightsV = new double[embeddingSize][embeddingSize];
            accumulatedWeightsO = new double[embeddingSize][embeddingSize];
        }
    }

    private static final class Gradients {
        final double[][] input;
        final double[][] weightsQ;
        final double[][] weightsK;
        final double[][] weightsV;
        final double[][] weightsO;

        Gradients(
                double[][] input,
                double[][] weightsQ,
                double[][] weightsK,
                double[][] weightsV,
                double[][] weightsO
        ) {
            this.input = input;
            this.weightsQ = weightsQ;
            this.weightsK = weightsK;
            this.weightsV = weightsV;
            this.weightsO = weightsO;
        }
    }
}
