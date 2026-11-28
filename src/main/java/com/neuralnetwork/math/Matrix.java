package com.neuralnetwork.math;

import java.util.Random;

public final class Matrix {
    private Matrix() {
    }

    public static double[][] zeros(int rows, int cols) {
        return new double[rows][cols];
    }

    public static double[][] randomNormal(int rows, int cols, double stdDev, Random random) {
        double[][] out = new double[rows][cols];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                out[i][j] = random.nextGaussian() * stdDev;
            }
        }
        return out;
    }

    public static double[] zeros(int size) {
        return new double[size];
    }

    public static double[][] copy(double[][] input) {
        double[][] out = new double[input.length][];
        for (int i = 0; i < input.length; i++) {
            out[i] = input[i].clone();
        }
        return out;
    }

    public static double[][] matmul(double[][] a, double[][] b) {
        int rows = a.length;
        int inner = b.length;
        int cols = b[0].length;
        double[][] out = new double[rows][cols];
        Parallelism.run(rows, (long) rows * inner * cols, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int i = startInclusive; i < endExclusive; i++) {
                    double[] outRow = out[i];
                    double[] aRow = a[i];
                    for (int k = 0; k < inner; k++) {
                        double av = aRow[k];
                        double[] bRow = b[k];
                        for (int j = 0; j < cols; j++) {
                            outRow[j] += av * bRow[j];
                        }
                    }
                }
            }
        });
        return out;
    }

    public static double[][] matmulTransposeLeft(double[][] a, double[][] b) {
        int rows = a.length;
        int leftCols = a[0].length;
        int rightCols = b[0].length;
        double[][] out = new double[leftCols][rightCols];
        Parallelism.run(leftCols, (long) leftCols * rows * rightCols, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int i = startInclusive; i < endExclusive; i++) {
                    double[] outRow = out[i];
                    for (int k = 0; k < rows; k++) {
                        double av = a[k][i];
                        double[] bRow = b[k];
                        for (int j = 0; j < rightCols; j++) {
                            outRow[j] += av * bRow[j];
                        }
                    }
                }
            }
        });
        return out;
    }

    public static double[][] matmulTransposeRight(double[][] a, double[][] b) {
        int rows = a.length;
        int cols = b.length;
        int inner = b[0].length;
        double[][] out = new double[rows][cols];
        Parallelism.run(rows, (long) rows * cols * inner, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int i = startInclusive; i < endExclusive; i++) {
                    double[] outRow = out[i];
                    double[] aRow = a[i];
                    for (int j = 0; j < cols; j++) {
                        double[] bRow = b[j];
                        double sum = 0.0;
                        for (int k = 0; k < inner; k++) {
                            sum += aRow[k] * bRow[k];
                        }
                        outRow[j] = sum;
                    }
                }
            }
        });
        return out;
    }

    public static double[][] transpose(double[][] input) {
        int rows = input.length;
        int cols = input[0].length;
        double[][] out = new double[cols][rows];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                out[j][i] = input[i][j];
            }
        }
        return out;
    }

    public static double[][] add(double[][] a, double[][] b) {
        int rows = a.length;
        int cols = a[0].length;
        double[][] out = new double[rows][cols];
        Parallelism.run(rows, (long) rows * cols, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int i = startInclusive; i < endExclusive; i++) {
                    double[] outRow = out[i];
                    double[] aRow = a[i];
                    double[] bRow = b[i];
                    for (int j = 0; j < cols; j++) {
                        outRow[j] = aRow[j] + bRow[j];
                    }
                }
            }
        });
        return out;
    }

    public static void addInPlace(double[][] target, double[][] source) {
        int rows = target.length;
        int cols = target[0].length;
        Parallelism.run(rows, (long) rows * cols, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int i = startInclusive; i < endExclusive; i++) {
                    double[] targetRow = target[i];
                    double[] sourceRow = source[i];
                    for (int j = 0; j < targetRow.length; j++) {
                        targetRow[j] += sourceRow[j];
                    }
                }
            }
        });
    }

    public static void scaleInPlace(double[][] target, double scale) {
        int rows = target.length;
        int cols = target.length == 0 ? 0 : target[0].length;
        Parallelism.run(rows, (long) rows * cols, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int i = startInclusive; i < endExclusive; i++) {
                    for (int j = 0; j < target[i].length; j++) {
                        target[i][j] *= scale;
                    }
                }
            }
        });
    }

    public static void clear(double[][] target) {
        int rows = target.length;
        int cols = target.length == 0 ? 0 : target[0].length;
        Parallelism.run(rows, (long) rows * cols, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int i = startInclusive; i < endExclusive; i++) {
                    for (int j = 0; j < target[i].length; j++) {
                        target[i][j] = 0.0;
                    }
                }
            }
        });
    }

    public static double[][] gelu(double[][] input) {
        double[][] out = new double[input.length][input[0].length];
        for (int i = 0; i < input.length; i++) {
            for (int j = 0; j < input[i].length; j++) {
                out[i][j] = gelu(input[i][j]);
            }
        }
        return out;
    }

    public static double[][] geluDerivative(double[][] input) {
        double[][] out = new double[input.length][input[0].length];
        for (int i = 0; i < input.length; i++) {
            for (int j = 0; j < input[i].length; j++) {
                out[i][j] = geluDerivative(input[i][j]);
            }
        }
        return out;
    }

    public static double gelu(double x) {
        double c = Math.sqrt(2.0 / Math.PI);
        double inner = c * (x + 0.044715 * x * x * x);
        return 0.5 * x * (1.0 + Math.tanh(inner));
    }

    public static double geluDerivative(double x) {
        double c = Math.sqrt(2.0 / Math.PI);
        double inner = c * (x + 0.044715 * x * x * x);
        double tanh = Math.tanh(inner);
        double sech2 = 1.0 - tanh * tanh;
        double innerDerivative = c * (1.0 + 3.0 * 0.044715 * x * x);
        return 0.5 * (1.0 + tanh) + 0.5 * x * sech2 * innerDerivative;
    }

    public static double[] softmax(double[] logits, int length) {
        double max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < length; i++) {
            max = Math.max(max, logits[i]);
        }
        double sum = 0.0;
        double[] out = new double[length];
        for (int i = 0; i < length; i++) {
            out[i] = Math.exp(logits[i] - max);
            sum += out[i];
        }
        for (int i = 0; i < length; i++) {
            out[i] /= sum;
        }
        return out;
    }

    public static double l2Norm(double[][] values) {
        double sum = 0.0;
        for (double[] row : values) {
            for (double value : row) {
                sum += value * value;
            }
        }
        return Math.sqrt(sum);
    }

    public static double[][] clip(double[][] values, double maxNorm) {
        double norm = l2Norm(values);
        if (norm <= maxNorm || norm == 0.0) {
            return values;
        }
        double scale = maxNorm / norm;
        int rows = values.length;
        int cols = values[0].length;
        Parallelism.run(rows, (long) rows * cols, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int i = startInclusive; i < endExclusive; i++) {
                    for (int j = 0; j < values[i].length; j++) {
                        values[i][j] *= scale;
                    }
                }
            }
        });
        return values;
    }
}
