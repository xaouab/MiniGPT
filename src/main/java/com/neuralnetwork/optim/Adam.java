package com.neuralnetwork.optim;

import com.neuralnetwork.math.Parallelism;

import java.io.Serializable;

public final class Adam implements Serializable {
    private static final long serialVersionUID = 1L;
    private static final double BETA1 = 0.9;
    private static final double BETA2 = 0.999;
    private static final double EPSILON = 1e-8;

    private final double[][] m;
    private final double[][] v;
    private int timestep = 0;

    public Adam(int rows, int cols) {
        this.m = new double[rows][cols];
        this.v = new double[rows][cols];
    }

    public void update(double[][] parameters, double[][] gradients, double learningRate) {
        update(parameters, gradients, learningRate, 1.0);
    }

    public void update(double[][] parameters, double[][] gradients, double learningRate, double gradientScale) {
        timestep++;
        double beta1Correction = 1.0 - Math.pow(BETA1, timestep);
        double beta2Correction = 1.0 - Math.pow(BETA2, timestep);

        int rows = parameters.length;
        int cols = parameters[0].length;
        Parallelism.run(rows, (long) rows * cols, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int i = startInclusive; i < endExclusive; i++) {
                    for (int j = 0; j < parameters[i].length; j++) {
                        double gradient = gradients[i][j] * gradientScale;
                        m[i][j] = BETA1 * m[i][j] + (1.0 - BETA1) * gradient;
                        v[i][j] = BETA2 * v[i][j] + (1.0 - BETA2) * gradient * gradient;
                        double mHat = m[i][j] / beta1Correction;
                        double vHat = v[i][j] / beta2Correction;
                        parameters[i][j] -= learningRate * mHat / (Math.sqrt(vHat) + EPSILON);
                    }
                }
            }
        });
    }

    public void updateRows(double[][] parameters, int[] rows, double[][] gradients, double learningRate) {
        updateRows(parameters, rows, gradients, learningRate, 1.0);
    }

    public void updateRows(double[][] parameters, int[] rows, double[][] gradients, double learningRate, double gradientScale) {
        timestep++;
        double beta1Correction = 1.0 - Math.pow(BETA1, timestep);
        double beta2Correction = 1.0 - Math.pow(BETA2, timestep);

        int cols = rows.length == 0 ? 0 : parameters[rows[0]].length;
        Parallelism.run(rows.length, (long) rows.length * cols, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int r = startInclusive; r < endExclusive; r++) {
                    int row = rows[r];
                    for (int j = 0; j < parameters[row].length; j++) {
                        double gradient = gradients[r][j] * gradientScale;
                        m[row][j] = BETA1 * m[row][j] + (1.0 - BETA1) * gradient;
                        v[row][j] = BETA2 * v[row][j] + (1.0 - BETA2) * gradient * gradient;
                        double mHat = m[row][j] / beta1Correction;
                        double vHat = v[row][j] / beta2Correction;
                        parameters[row][j] -= learningRate * mHat / (Math.sqrt(vHat) + EPSILON);
                    }
                }
            }
        });
    }

    public void updateColumns(double[][] parameters, double[][] gradients, int columnCount, double learningRate) {
        updateColumns(parameters, gradients, columnCount, learningRate, 1.0);
    }

    public void updateColumns(double[][] parameters, double[][] gradients, int columnCount, double learningRate, double gradientScale) {
        timestep++;
        double beta1Correction = 1.0 - Math.pow(BETA1, timestep);
        double beta2Correction = 1.0 - Math.pow(BETA2, timestep);

        int rows = parameters.length;
        Parallelism.run(rows, (long) rows * columnCount, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int i = startInclusive; i < endExclusive; i++) {
                    for (int j = 0; j < columnCount; j++) {
                        double gradient = gradients[i][j] * gradientScale;
                        m[i][j] = BETA1 * m[i][j] + (1.0 - BETA1) * gradient;
                        v[i][j] = BETA2 * v[i][j] + (1.0 - BETA2) * gradient * gradient;
                        double mHat = m[i][j] / beta1Correction;
                        double vHat = v[i][j] / beta2Correction;
                        parameters[i][j] -= learningRate * mHat / (Math.sqrt(vHat) + EPSILON);
                    }
                }
            }
        });
    }
}
