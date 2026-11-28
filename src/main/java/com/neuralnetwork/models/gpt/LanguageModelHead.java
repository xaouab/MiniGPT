package com.neuralnetwork.models.gpt;

import com.neuralnetwork.math.Matrix;
import com.neuralnetwork.math.Parallelism;
import com.neuralnetwork.optim.Adam;
import com.neuralnetwork.optim.AdamVector;

import java.io.Serializable;
import java.util.Random;

final class LanguageModelHead implements Serializable {
    private static final long serialVersionUID = 1L;

    private final int embeddingSize;
    private final int maxVocabularySize;
    private final double[][] weights;
    private final double[] bias;
    private final Adam weightAdam;
    private final AdamVector biasAdam;
    private transient double[][] lastInput;
    private transient double[][] accumulatedWeightGradient;
    private transient double[] accumulatedBiasGradient;
    private transient int accumulatedVocabularySize;

    LanguageModelHead(int embeddingSize, int maxVocabularySize, Random random) {
        this.embeddingSize = embeddingSize;
        this.maxVocabularySize = maxVocabularySize;
        this.weights = Matrix.randomNormal(embeddingSize, maxVocabularySize, Math.sqrt(2.0 / embeddingSize), random);
        this.bias = new double[maxVocabularySize];
        this.weightAdam = new Adam(embeddingSize, maxVocabularySize);
        this.biasAdam = new AdamVector(maxVocabularySize);
    }

    double[][] logits(double[][] input, int vocabularySize) {
        return logits(input, vocabularySize, null);
    }

    double[][] logits(double[][] input, int vocabularySize, boolean[] activeRows) {
        if (vocabularySize > maxVocabularySize) {
            throw new IllegalArgumentException("Vocabulary exceeds output head size.");
        }
        lastInput = input;
        double[][] out = new double[input.length][vocabularySize];
        Parallelism.run(input.length, (long) input.length * vocabularySize * embeddingSize, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int t = startInclusive; t < endExclusive; t++) {
                    if (activeRows != null && !activeRows[t]) {
                        continue;
                    }
                    double[] outRow = out[t];
                    double[] inputRow = input[t];
                    for (int token = 0; token < vocabularySize; token++) {
                        double sum = bias[token];
                        for (int d = 0; d < embeddingSize; d++) {
                            sum += inputRow[d] * weights[d][token];
                        }
                        outRow[token] = sum;
                    }
                }
            }
        });
        return out;
    }

    double[][] logitsAtPositions(double[][] input, int vocabularySize, int[] positions) {
        if (vocabularySize > maxVocabularySize) {
            throw new IllegalArgumentException("Vocabulary exceeds output head size.");
        }
        lastInput = input;
        double[][] out = new double[positions.length][vocabularySize];
        Parallelism.run(positions.length, (long) positions.length * vocabularySize * embeddingSize, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int p = startInclusive; p < endExclusive; p++) {
                    int t = positions[p];
                    double[] outRow = out[p];
                    double[] inputRow = input[t];
                    for (int token = 0; token < vocabularySize; token++) {
                        double sum = bias[token];
                        for (int d = 0; d < embeddingSize; d++) {
                            sum += inputRow[d] * weights[d][token];
                        }
                        outRow[token] = sum;
                    }
                }
            }
        });
        return out;
    }

    double[][] backward(double[][] logitGradient, double learningRate) {
        int tokens = logitGradient.length;
        int vocabularySize = logitGradient[0].length;
        double[][] inputGradient = new double[tokens][embeddingSize];
        double[][] weightGradient = new double[embeddingSize][maxVocabularySize];
        double[] biasGradient = new double[maxVocabularySize];

        for (int t = 0; t < tokens; t++) {
            if (isZeroRow(logitGradient[t])) {
                continue;
            }
            for (int token = 0; token < vocabularySize; token++) {
                double gradient = logitGradient[t][token];
                biasGradient[token] += gradient;
                for (int d = 0; d < embeddingSize; d++) {
                    inputGradient[t][d] += gradient * weights[d][token];
                    weightGradient[d][token] += lastInput[t][d] * gradient;
                }
            }
        }

        Matrix.clip(weightGradient, 5.0);
        weightAdam.update(weights, weightGradient, learningRate);
        biasAdam.update(bias, biasGradient, learningRate);
        return inputGradient;
    }

    double[][] backwardAtPositions(double[][] logitGradient, int[] positions, int sequenceLength, double learningRate) {
        int vocabularySize = logitGradient[0].length;
        double[][] inputGradient = new double[sequenceLength][embeddingSize];
        double[][] weightGradient = new double[embeddingSize][vocabularySize];
        double[] biasGradient = new double[vocabularySize];

        Parallelism.run(positions.length, (long) positions.length * vocabularySize * embeddingSize, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int p = startInclusive; p < endExclusive; p++) {
                    int t = positions[p];
                    double[] inputGradientRow = inputGradient[t];
                    for (int d = 0; d < embeddingSize; d++) {
                        double sum = 0.0;
                        double[] weightRow = weights[d];
                        for (int token = 0; token < vocabularySize; token++) {
                            sum += logitGradient[p][token] * weightRow[token];
                        }
                        inputGradientRow[d] = sum;
                    }
                }
            }
        });

        Parallelism.run(embeddingSize, (long) embeddingSize * vocabularySize * positions.length, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int d = startInclusive; d < endExclusive; d++) {
                    double[] gradientRow = weightGradient[d];
                    for (int token = 0; token < vocabularySize; token++) {
                        double sum = 0.0;
                        for (int p = 0; p < positions.length; p++) {
                            sum += lastInput[positions[p]][d] * logitGradient[p][token];
                        }
                        gradientRow[token] = sum;
                    }
                }
            }
        });

        Parallelism.run(vocabularySize, (long) vocabularySize * positions.length, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int token = startInclusive; token < endExclusive; token++) {
                    double sum = 0.0;
                    for (int p = 0; p < positions.length; p++) {
                        sum += logitGradient[p][token];
                    }
                    biasGradient[token] = sum;
                }
            }
        });

        Matrix.clip(weightGradient, 5.0);
        weightAdam.updateColumns(weights, weightGradient, vocabularySize, learningRate);
        biasAdam.updatePrefix(bias, biasGradient, vocabularySize, learningRate);
        return inputGradient;
    }

    double[][] backwardAtPositionsAccumulate(double[][] logitGradient, int[] positions, int sequenceLength) {
        int vocabularySize = logitGradient[0].length;
        ensureAccumulatedGradients(vocabularySize);
        double[][] inputGradient = new double[sequenceLength][embeddingSize];
        double[][] weightGradient = new double[embeddingSize][vocabularySize];
        double[] biasGradient = new double[vocabularySize];

        Parallelism.run(positions.length, (long) positions.length * vocabularySize * embeddingSize, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int p = startInclusive; p < endExclusive; p++) {
                    int t = positions[p];
                    double[] inputGradientRow = inputGradient[t];
                    for (int d = 0; d < embeddingSize; d++) {
                        double sum = 0.0;
                        double[] weightRow = weights[d];
                        for (int token = 0; token < vocabularySize; token++) {
                            sum += logitGradient[p][token] * weightRow[token];
                        }
                        inputGradientRow[d] = sum;
                    }
                }
            }
        });

        Parallelism.run(embeddingSize, (long) embeddingSize * vocabularySize * positions.length, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int d = startInclusive; d < endExclusive; d++) {
                    double[] gradientRow = weightGradient[d];
                    for (int token = 0; token < vocabularySize; token++) {
                        double sum = 0.0;
                        for (int p = 0; p < positions.length; p++) {
                            sum += lastInput[positions[p]][d] * logitGradient[p][token];
                        }
                        gradientRow[token] = sum;
                    }
                }
            }
        });

        Parallelism.run(vocabularySize, (long) vocabularySize * positions.length, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int token = startInclusive; token < endExclusive; token++) {
                    double sum = 0.0;
                    for (int p = 0; p < positions.length; p++) {
                        sum += logitGradient[p][token];
                    }
                    biasGradient[token] = sum;
                }
            }
        });

        Matrix.addInPlace(accumulatedWeightGradient, weightGradient);
        for (int token = 0; token < vocabularySize; token++) {
            accumulatedBiasGradient[token] += biasGradient[token];
        }
        return inputGradient;
    }

    void applyAccumulatedGradients(double learningRate, double gradientScale) {
        if (accumulatedWeightGradient == null) {
            return;
        }
        Matrix.scaleInPlace(accumulatedWeightGradient, gradientScale);
        Matrix.clip(accumulatedWeightGradient, 5.0);
        weightAdam.updateColumns(weights, accumulatedWeightGradient, accumulatedVocabularySize, learningRate);
        biasAdam.updatePrefix(bias, accumulatedBiasGradient, accumulatedVocabularySize, learningRate, gradientScale);
        Matrix.clear(accumulatedWeightGradient);
        for (int i = 0; i < accumulatedVocabularySize; i++) {
            accumulatedBiasGradient[i] = 0.0;
        }
    }

    private void ensureAccumulatedGradients(int vocabularySize) {
        if (accumulatedWeightGradient == null || accumulatedVocabularySize != vocabularySize) {
            accumulatedWeightGradient = new double[embeddingSize][vocabularySize];
            accumulatedBiasGradient = new double[vocabularySize];
            accumulatedVocabularySize = vocabularySize;
        }
    }

    private boolean isZeroRow(double[] row) {
        for (int i = 0; i < row.length; i++) {
            if (row[i] != 0.0) {
                return false;
            }
        }
        return true;
    }
}
