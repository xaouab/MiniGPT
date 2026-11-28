package com.neuralnetwork.optim;

import com.neuralnetwork.math.Parallelism;

import java.io.Serializable;

public final class AdamVector implements Serializable {
    private static final long serialVersionUID = 1L;
    private static final double BETA1 = 0.9;
    private static final double BETA2 = 0.999;
    private static final double EPSILON = 1e-8;

    private final double[] m;
    private final double[] v;
    private int timestep = 0;

    public AdamVector(int size) {
        this.m = new double[size];
        this.v = new double[size];
    }

    public void update(double[] parameters, double[] gradients, double learningRate) {
        update(parameters, gradients, learningRate, 1.0);
    }

    public void update(double[] parameters, double[] gradients, double learningRate, double gradientScale) {
        timestep++;
        double beta1Correction = 1.0 - Math.pow(BETA1, timestep);
        double beta2Correction = 1.0 - Math.pow(BETA2, timestep);

        Parallelism.run(parameters.length, parameters.length, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int i = startInclusive; i < endExclusive; i++) {
                    double gradient = gradients[i] * gradientScale;
                    m[i] = BETA1 * m[i] + (1.0 - BETA1) * gradient;
                    v[i] = BETA2 * v[i] + (1.0 - BETA2) * gradient * gradient;
                    double mHat = m[i] / beta1Correction;
                    double vHat = v[i] / beta2Correction;
                    parameters[i] -= learningRate * mHat / (Math.sqrt(vHat) + EPSILON);
                }
            }
        });
    }

    public void updatePrefix(double[] parameters, double[] gradients, int count, double learningRate) {
        updatePrefix(parameters, gradients, count, learningRate, 1.0);
    }

    public void updatePrefix(double[] parameters, double[] gradients, int count, double learningRate, double gradientScale) {
        timestep++;
        double beta1Correction = 1.0 - Math.pow(BETA1, timestep);
        double beta2Correction = 1.0 - Math.pow(BETA2, timestep);

        Parallelism.run(count, count, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int i = startInclusive; i < endExclusive; i++) {
                    double gradient = gradients[i] * gradientScale;
                    m[i] = BETA1 * m[i] + (1.0 - BETA1) * gradient;
                    v[i] = BETA2 * v[i] + (1.0 - BETA2) * gradient * gradient;
                    double mHat = m[i] / beta1Correction;
                    double vHat = v[i] / beta2Correction;
                    parameters[i] -= learningRate * mHat / (Math.sqrt(vHat) + EPSILON);
                }
            }
        });
    }
}
