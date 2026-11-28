package com.neuralnetwork.layers;

import java.io.Serializable;

public interface MatrixLayer extends Serializable {
    double[][] forward(double[][] input);

    double[][] backward(double[][] outputGradient, double learningRate);
}
