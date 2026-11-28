package com.neuralnetwork.models;

import com.neuralnetwork.activations.Activation;

import java.io.Serializable;

public final class ConvSpec implements Serializable {
    private static final long serialVersionUID = 1L;

    public final int filters;
    public final int kernelHeight;
    public final int kernelWidth;
    public final int stride;
    public final int padding;
    public final Activation activation;

    public ConvSpec(
            int filters,
            int kernelHeight,
            int kernelWidth,
            int stride,
            int padding,
            Activation activation
    ) {
        this.filters = filters;
        this.kernelHeight = kernelHeight;
        this.kernelWidth = kernelWidth;
        this.stride = stride;
        this.padding = padding;
        this.activation = activation;
    }
}
