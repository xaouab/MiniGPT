package com.neuralnetwork.optim;

import java.io.Serializable;

public final class AdamTensor4D implements Serializable {
    private static final long serialVersionUID = 1L;
    private static final double BETA1 = 0.9;
    private static final double BETA2 = 0.999;
    private static final double EPSILON = 1e-8;

    private final double[][][][] m;
    private final double[][][][] v;
    private int timestep = 0;

    public AdamTensor4D(int a, int b, int c, int d) {
        this.m = new double[a][b][c][d];
        this.v = new double[a][b][c][d];
    }

    public void update(double[][][][] parameters, double[][][][] gradients, double learningRate) {
        timestep++;
        double beta1Correction = 1.0 - Math.pow(BETA1, timestep);
        double beta2Correction = 1.0 - Math.pow(BETA2, timestep);

        for (int i = 0; i < parameters.length; i++) {
            for (int j = 0; j < parameters[i].length; j++) {
                for (int k = 0; k < parameters[i][j].length; k++) {
                    for (int l = 0; l < parameters[i][j][k].length; l++) {
                        double gradient = gradients[i][j][k][l];
                        m[i][j][k][l] = BETA1 * m[i][j][k][l] + (1.0 - BETA1) * gradient;
                        v[i][j][k][l] = BETA2 * v[i][j][k][l] + (1.0 - BETA2) * gradient * gradient;
                        double mHat = m[i][j][k][l] / beta1Correction;
                        double vHat = v[i][j][k][l] / beta2Correction;
                        parameters[i][j][k][l] -= learningRate * mHat / (Math.sqrt(vHat) + EPSILON);
                    }
                }
            }
        }
    }
}
