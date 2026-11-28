package com.neuralnetwork.models;

import com.neuralnetwork.activations.Activation;
import com.neuralnetwork.activations.LinearActivation;
import com.neuralnetwork.layers.Convolution2DLayer;
import com.neuralnetwork.layers.FlattenLayer;
import com.neuralnetwork.layers.TensorActivationLayer;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public final class ConvolutionalMLP implements Serializable {
    private static final long serialVersionUID = 1L;

    private final List<Convolution2DLayer> convolutions = new ArrayList<Convolution2DLayer>();
    private final List<TensorActivationLayer> activations = new ArrayList<TensorActivationLayer>();
    private final FlattenLayer flatten = new FlattenLayer();
    private final MultiLayerPerceptron head;

    public ConvolutionalMLP(
            int inputChannels,
            int inputHeight,
            int inputWidth,
            ConvSpec[] convSpecs,
            int[] mlpHiddenAndOutputSizes,
            Activation headHiddenActivation,
            Random random
    ) {
        if (convSpecs.length == 0) {
            throw new IllegalArgumentException("At least one convolution stage is required.");
        }
        if (mlpHiddenAndOutputSizes.length == 0) {
            throw new IllegalArgumentException("At least one MLP output size is required.");
        }

        int channels = inputChannels;
        int height = inputHeight;
        int width = inputWidth;

        for (ConvSpec spec : convSpecs) {
            Convolution2DLayer convolution = new Convolution2DLayer(
                    channels,
                    height,
                    width,
                    spec.filters,
                    spec.kernelHeight,
                    spec.kernelWidth,
                    spec.stride,
                    spec.padding,
                    random
            );
            convolutions.add(convolution);
            Activation activation = spec.activation == null ? new LinearActivation() : spec.activation;
            activations.add(new TensorActivationLayer(activation));
            channels = convolution.outputChannels();
            height = convolution.outputHeight();
            width = convolution.outputWidth();
        }

        int[] layerSizes = new int[mlpHiddenAndOutputSizes.length + 1];
        layerSizes[0] = FlattenLayer.flatSize(channels, height, width);
        for (int i = 0; i < mlpHiddenAndOutputSizes.length; i++) {
            layerSizes[i + 1] = mlpHiddenAndOutputSizes[i];
        }
        this.head = MultiLayerPerceptron.dense(layerSizes, headHiddenActivation, new LinearActivation(), random);
    }

    public double[] forward(double[][][] input) {
        double[][][] state = input;
        for (int i = 0; i < convolutions.size(); i++) {
            state = convolutions.get(i).forward(state);
            state = activations.get(i).forward(state);
        }
        return head.forward(flatten.forward(state)[0]);
    }

    public double[] backward(double[] outputGradient, double learningRate) {
        double[] flatGradient = head.backward(outputGradient, learningRate);
        double[][][] tensorGradient = flatten.backward(new double[][]{flatGradient});
        for (int i = convolutions.size() - 1; i >= 0; i--) {
            tensorGradient = activations.get(i).backward(tensorGradient);
            tensorGradient = convolutions.get(i).backward(tensorGradient, learningRate);
        }
        return flattenTensor(tensorGradient);
    }

    public double trainMeanSquaredError(double[][][] input, double[] target, double learningRate) {
        double[] output = forward(input);
        double[] gradient = new double[output.length];
        double loss = 0.0;
        for (int i = 0; i < output.length; i++) {
            double error = output[i] - target[i];
            loss += error * error;
            gradient[i] = 2.0 * error / output.length;
        }
        backward(gradient, learningRate);
        return loss / output.length;
    }

    private double[] flattenTensor(double[][][] tensor) {
        int size = tensor.length * tensor[0].length * tensor[0][0].length;
        double[] out = new double[size];
        int index = 0;
        for (int c = 0; c < tensor.length; c++) {
            for (int y = 0; y < tensor[c].length; y++) {
                for (int x = 0; x < tensor[c][y].length; x++) {
                    out[index++] = tensor[c][y][x];
                }
            }
        }
        return out;
    }
}
