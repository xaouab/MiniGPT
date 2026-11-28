package com.neuralnetwork.layers;

import java.io.Serializable;

public final class FlattenLayer implements Serializable {
    private static final long serialVersionUID = 1L;

    private int channels;
    private int height;
    private int width;

    public double[][] forward(double[][][] input) {
        channels = input.length;
        height = input[0].length;
        width = input[0][0].length;
        double[][] out = new double[1][channels * height * width];
        int index = 0;
        for (int c = 0; c < channels; c++) {
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    out[0][index++] = input[c][y][x];
                }
            }
        }
        return out;
    }

    public double[][][] backward(double[][] outputGradient) {
        double[][][] out = new double[channels][height][width];
        int index = 0;
        for (int c = 0; c < channels; c++) {
            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    out[c][y][x] = outputGradient[0][index++];
                }
            }
        }
        return out;
    }

    public static int flatSize(int channels, int height, int width) {
        return channels * height * width;
    }
}
