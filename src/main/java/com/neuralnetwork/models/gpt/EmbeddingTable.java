package com.neuralnetwork.models.gpt;

import com.neuralnetwork.math.Matrix;
import com.neuralnetwork.optim.Adam;

import java.io.Serializable;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Random;

final class EmbeddingTable implements Serializable {
    private static final long serialVersionUID = 1L;

    private final int maxTokens;
    private final int maxSequenceLength;
    private final int embeddingSize;
    private final double[][] tokenEmbeddings;
    private final double[][] positionEmbeddings;
    private final Adam tokenAdam;
    private final Adam positionAdam;
    private transient int[] lastTokenIds;
    private transient Map<Integer, double[]> accumulatedTokenGradient;
    private transient Map<Integer, double[]> accumulatedPositionGradient;

    EmbeddingTable(int maxTokens, int maxSequenceLength, int embeddingSize, Random random) {
        this.maxTokens = maxTokens;
        this.maxSequenceLength = maxSequenceLength;
        this.embeddingSize = embeddingSize;
        this.tokenEmbeddings = Matrix.randomNormal(maxTokens, embeddingSize, 0.02, random);
        this.positionEmbeddings = Matrix.randomNormal(maxSequenceLength, embeddingSize, 0.02, random);
        this.tokenAdam = new Adam(maxTokens, embeddingSize);
        this.positionAdam = new Adam(maxSequenceLength, embeddingSize);
    }

    double[][] forward(int[] tokenIds) {
        if (tokenIds.length > maxSequenceLength) {
            throw new IllegalArgumentException("Sequence is longer than max sequence length.");
        }
        lastTokenIds = tokenIds.clone();
        double[][] out = new double[tokenIds.length][embeddingSize];
        for (int t = 0; t < tokenIds.length; t++) {
            int tokenId = tokenIds[t];
            if (tokenId < 0 || tokenId >= maxTokens) {
                throw new IllegalArgumentException("Token id outside embedding table.");
            }
            for (int d = 0; d < embeddingSize; d++) {
                out[t][d] = tokenEmbeddings[tokenId][d] + positionEmbeddings[t][d];
            }
        }
        return out;
    }

    void backward(double[][] outputGradient, double learningRate) {
        int[] tokenRows = new int[lastTokenIds.length];
        double[][] tokenGradient = new double[lastTokenIds.length][embeddingSize];
        int uniqueTokens = 0;

        int[] positionRows = new int[lastTokenIds.length];
        double[][] positionGradient = new double[lastTokenIds.length][embeddingSize];

        for (int t = 0; t < lastTokenIds.length; t++) {
            int tokenId = lastTokenIds[t];
            int compactTokenIndex = find(tokenRows, uniqueTokens, tokenId);
            if (compactTokenIndex < 0) {
                compactTokenIndex = uniqueTokens;
                tokenRows[uniqueTokens] = tokenId;
                uniqueTokens++;
            }
            positionRows[t] = t;
            for (int d = 0; d < embeddingSize; d++) {
                tokenGradient[compactTokenIndex][d] += outputGradient[t][d];
                positionGradient[t][d] += outputGradient[t][d];
            }
        }

        tokenRows = copyPrefix(tokenRows, uniqueTokens);
        tokenGradient = copyRows(tokenGradient, uniqueTokens);
        Matrix.clip(positionGradient, 5.0);
        Matrix.clip(tokenGradient, 5.0);
        tokenAdam.updateRows(tokenEmbeddings, tokenRows, tokenGradient, learningRate);
        positionAdam.updateRows(positionEmbeddings, positionRows, positionGradient, learningRate);
    }

    void backwardAccumulate(double[][] outputGradient) {
        ensureAccumulatedGradients();
        for (int t = 0; t < lastTokenIds.length; t++) {
            int tokenId = lastTokenIds[t];
            double[] tokenGradient = accumulatedTokenGradient.get(tokenId);
            if (tokenGradient == null) {
                tokenGradient = new double[embeddingSize];
                accumulatedTokenGradient.put(tokenId, tokenGradient);
            }
            double[] positionGradient = accumulatedPositionGradient.get(t);
            if (positionGradient == null) {
                positionGradient = new double[embeddingSize];
                accumulatedPositionGradient.put(t, positionGradient);
            }
            for (int d = 0; d < embeddingSize; d++) {
                tokenGradient[d] += outputGradient[t][d];
                positionGradient[d] += outputGradient[t][d];
            }
        }
    }

    void applyAccumulatedGradients(double learningRate, double gradientScale) {
        if (accumulatedTokenGradient == null || accumulatedTokenGradient.isEmpty()) {
            return;
        }
        SparseGradients token = sparseGradients(accumulatedTokenGradient);
        SparseGradients position = sparseGradients(accumulatedPositionGradient);
        Matrix.scaleInPlace(token.gradients, gradientScale);
        Matrix.scaleInPlace(position.gradients, gradientScale);
        Matrix.clip(token.gradients, 5.0);
        Matrix.clip(position.gradients, 5.0);
        tokenAdam.updateRows(tokenEmbeddings, token.rows, token.gradients, learningRate);
        positionAdam.updateRows(positionEmbeddings, position.rows, position.gradients, learningRate);
        accumulatedTokenGradient.clear();
        accumulatedPositionGradient.clear();
    }

    private void ensureAccumulatedGradients() {
        if (accumulatedTokenGradient == null) {
            accumulatedTokenGradient = new LinkedHashMap<Integer, double[]>();
            accumulatedPositionGradient = new LinkedHashMap<Integer, double[]>();
        }
    }

    private SparseGradients sparseGradients(Map<Integer, double[]> values) {
        int[] rows = new int[values.size()];
        double[][] gradients = new double[values.size()][embeddingSize];
        int index = 0;
        for (Map.Entry<Integer, double[]> entry : values.entrySet()) {
            rows[index] = entry.getKey();
            gradients[index] = entry.getValue();
            index++;
        }
        return new SparseGradients(rows, gradients);
    }

    private int find(int[] values, int length, int target) {
        for (int i = 0; i < length; i++) {
            if (values[i] == target) {
                return i;
            }
        }
        return -1;
    }

    private int[] copyPrefix(int[] values, int length) {
        int[] out = new int[length];
        System.arraycopy(values, 0, out, 0, length);
        return out;
    }

    private double[][] copyRows(double[][] values, int rows) {
        double[][] out = new double[rows][];
        for (int i = 0; i < rows; i++) {
            out[i] = values[i];
        }
        return out;
    }

    private static final class SparseGradients {
        final int[] rows;
        final double[][] gradients;

        SparseGradients(int[] rows, double[][] gradients) {
            this.rows = rows;
            this.gradients = gradients;
        }
    }
}
