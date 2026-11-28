package com.neuralnetwork.layers.transformer;

import com.neuralnetwork.activations.GELU;
import com.neuralnetwork.layers.FeedForwardNetwork;
import com.neuralnetwork.layers.LayerNorm;
import com.neuralnetwork.math.Matrix;

import java.io.Serializable;
import java.util.Random;

public final class TransformerBlock implements Serializable {
    private static final long serialVersionUID = 1L;

    private final LayerNorm attentionNorm;
    private final MultiHeadAttention attention;
    private final LayerNorm feedForwardNorm;
    private final FeedForwardNetwork feedForward;

    public TransformerBlock(int embeddingSize, int headCount, int feedForwardSize, boolean causal, Random random) {
        this.attentionNorm = new LayerNorm(embeddingSize);
        this.attention = new MultiHeadAttention(embeddingSize, headCount, causal, random);
        this.feedForwardNorm = new LayerNorm(embeddingSize);
        this.feedForward = new FeedForwardNetwork(embeddingSize, feedForwardSize, embeddingSize, new GELU(), random);
    }

    public double[][] forward(double[][] input) {
        double[][] attentionOut = attention.forward(attentionNorm.forward(input));
        double[][] attentionResidual = Matrix.add(input, attentionOut);
        double[][] feedForwardOut = feedForward.forward(feedForwardNorm.forward(attentionResidual));
        return Matrix.add(attentionResidual, feedForwardOut);
    }

    public double[][] backward(double[][] outputGradient, double learningRate) {
        double[][] feedForwardGradient = feedForward.backward(outputGradient, learningRate);
        feedForwardGradient = feedForwardNorm.backward(feedForwardGradient, learningRate);

        double[][] attentionResidualGradient = Matrix.add(outputGradient, feedForwardGradient);
        double[][] attentionGradient = attention.backward(attentionResidualGradient, learningRate);
        attentionGradient = attentionNorm.backward(attentionGradient, learningRate);

        return Matrix.add(attentionResidualGradient, attentionGradient);
    }

    public double[][] backwardAccumulate(double[][] outputGradient) {
        double[][] feedForwardGradient = feedForward.backwardAccumulate(outputGradient);
        feedForwardGradient = feedForwardNorm.backwardAccumulate(feedForwardGradient);

        double[][] attentionResidualGradient = Matrix.add(outputGradient, feedForwardGradient);
        double[][] attentionGradient = attention.backwardAccumulate(attentionResidualGradient);
        attentionGradient = attentionNorm.backwardAccumulate(attentionGradient);

        return Matrix.add(attentionResidualGradient, attentionGradient);
    }

    public void applyAccumulatedGradients(double learningRate, double gradientScale) {
        feedForward.applyAccumulatedGradients(learningRate, gradientScale);
        feedForwardNorm.applyAccumulatedGradients(learningRate, gradientScale);
        attention.applyAccumulatedGradients(learningRate, gradientScale);
        attentionNorm.applyAccumulatedGradients(learningRate, gradientScale);
    }
}
