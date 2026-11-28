package com.neuralnetwork.layers;

import com.neuralnetwork.math.Tensor;
import com.neuralnetwork.optim.AdamTensor4D;
import com.neuralnetwork.optim.AdamVector;

import java.io.Serializable;
import java.util.Random;

public final class Convolution2DLayer implements Serializable {
    private static final long serialVersionUID = 1L;

    private final int inputChannels;
    private final int inputHeight;
    private final int inputWidth;
    private final int filters;
    private final int kernelHeight;
    private final int kernelWidth;
    private final int stride;
    private final int padding;
    private final int outputHeight;
    private final int outputWidth;
    private final double[][][][] kernels;
    private final double[] bias;
    private final AdamTensor4D kernelAdam;
    private final AdamVector biasAdam;
    private transient double[][][] lastInput;

    public Convolution2DLayer(
            int inputChannels,
            int inputHeight,
            int inputWidth,
            int filters,
            int kernelHeight,
            int kernelWidth,
            int stride,
            int padding,
            Random random
    ) {
        if (inputChannels <= 0 || inputHeight <= 0 || inputWidth <= 0 || filters <= 0) {
            throw new IllegalArgumentException("Input and filter dimensions must be positive.");
        }
        if (kernelHeight <= 0 || kernelWidth <= 0 || stride <= 0 || padding < 0) {
            throw new IllegalArgumentException("Kernel dimensions and stride must be positive; padding cannot be negative.");
        }
        this.inputChannels = inputChannels;
        this.inputHeight = inputHeight;
        this.inputWidth = inputWidth;
        this.filters = filters;
        this.kernelHeight = kernelHeight;
        this.kernelWidth = kernelWidth;
        this.stride = stride;
        this.padding = padding;
        this.outputHeight = ((inputHeight + 2 * padding - kernelHeight) / stride) + 1;
        this.outputWidth = ((inputWidth + 2 * padding - kernelWidth) / stride) + 1;
        if (outputHeight <= 0 || outputWidth <= 0) {
            throw new IllegalArgumentException("Convolution output dimensions must be positive.");
        }

        double stdDev = Math.sqrt(2.0 / (inputChannels * kernelHeight * kernelWidth));
        this.kernels = new double[filters][inputChannels][kernelHeight][kernelWidth];
        for (int f = 0; f < filters; f++) {
            for (int c = 0; c < inputChannels; c++) {
                for (int y = 0; y < kernelHeight; y++) {
                    for (int x = 0; x < kernelWidth; x++) {
                        kernels[f][c][y][x] = random.nextGaussian() * stdDev;
                    }
                }
            }
        }
        this.bias = new double[filters];
        this.kernelAdam = new AdamTensor4D(filters, inputChannels, kernelHeight, kernelWidth);
        this.biasAdam = new AdamVector(filters);
    }

    public double[][][] forward(double[][][] input) {
        if (input.length != inputChannels || input[0].length != inputHeight || input[0][0].length != inputWidth) {
            throw new IllegalArgumentException("Input shape does not match convolution layer.");
        }
        lastInput = Tensor.copy(input);
        double[][][] out = new double[filters][outputHeight][outputWidth];

        for (int f = 0; f < filters; f++) {
            for (int oy = 0; oy < outputHeight; oy++) {
                for (int ox = 0; ox < outputWidth; ox++) {
                    double sum = bias[f];
                    for (int c = 0; c < inputChannels; c++) {
                        for (int ky = 0; ky < kernelHeight; ky++) {
                            int iy = oy * stride + ky - padding;
                            if (iy < 0 || iy >= inputHeight) {
                                continue;
                            }
                            for (int kx = 0; kx < kernelWidth; kx++) {
                                int ix = ox * stride + kx - padding;
                                if (ix >= 0 && ix < inputWidth) {
                                    sum += input[c][iy][ix] * kernels[f][c][ky][kx];
                                }
                            }
                        }
                    }
                    out[f][oy][ox] = sum;
                }
            }
        }

        return out;
    }

    public double[][][] backward(double[][][] outputGradient, double learningRate) {
        double[][][] inputGradient = new double[inputChannels][inputHeight][inputWidth];
        double[][][][] kernelGradient = new double[filters][inputChannels][kernelHeight][kernelWidth];
        double[] biasGradient = new double[filters];

        for (int f = 0; f < filters; f++) {
            for (int oy = 0; oy < outputHeight; oy++) {
                for (int ox = 0; ox < outputWidth; ox++) {
                    double gradient = outputGradient[f][oy][ox];
                    biasGradient[f] += gradient;
                    for (int c = 0; c < inputChannels; c++) {
                        for (int ky = 0; ky < kernelHeight; ky++) {
                            int iy = oy * stride + ky - padding;
                            if (iy < 0 || iy >= inputHeight) {
                                continue;
                            }
                            for (int kx = 0; kx < kernelWidth; kx++) {
                                int ix = ox * stride + kx - padding;
                                if (ix >= 0 && ix < inputWidth) {
                                    kernelGradient[f][c][ky][kx] += lastInput[c][iy][ix] * gradient;
                                    inputGradient[c][iy][ix] += kernels[f][c][ky][kx] * gradient;
                                }
                            }
                        }
                    }
                }
            }
        }

        Tensor.clip(kernelGradient, 5.0);
        kernelAdam.update(kernels, kernelGradient, learningRate);
        biasAdam.update(bias, biasGradient, learningRate);
        return inputGradient;
    }

    public int outputChannels() {
        return filters;
    }

    public int outputHeight() {
        return outputHeight;
    }

    public int outputWidth() {
        return outputWidth;
    }
}
