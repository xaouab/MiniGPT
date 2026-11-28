package com.neuralnetwork.math;

public final class Tensor {
    private Tensor() {
    }

    public static double[][][] copy(double[][][] input) {
        double[][][] out = new double[input.length][][];
        for (int c = 0; c < input.length; c++) {
            out[c] = new double[input[c].length][];
            for (int y = 0; y < input[c].length; y++) {
                out[c][y] = input[c][y].clone();
            }
        }
        return out;
    }

    public static double l2Norm(double[][][][] values) {
        double sum = 0.0;
        for (double[][][] a : values) {
            for (double[][] b : a) {
                for (double[] c : b) {
                    for (double value : c) {
                        sum += value * value;
                    }
                }
            }
        }
        return Math.sqrt(sum);
    }

    public static void clip(double[][][][] values, double maxNorm) {
        double norm = l2Norm(values);
        if (norm <= maxNorm || norm == 0.0) {
            return;
        }
        double scale = maxNorm / norm;
        for (int i = 0; i < values.length; i++) {
            for (int j = 0; j < values[i].length; j++) {
                for (int k = 0; k < values[i][j].length; k++) {
                    for (int l = 0; l < values[i][j][k].length; l++) {
                        values[i][j][k][l] *= scale;
                    }
                }
            }
        }
    }
}
