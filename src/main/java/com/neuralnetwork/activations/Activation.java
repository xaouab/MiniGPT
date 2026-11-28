package com.neuralnetwork.activations;

import java.io.Serializable;

public interface Activation extends Serializable {
    double apply(double x);

    double derivative(double x);
}
