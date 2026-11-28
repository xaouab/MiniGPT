package com.neuralnetwork.math;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

public final class Parallelism {
    public interface RangeTask {
        void run(int startInclusive, int endExclusive);
    }

    private static final int DEFAULT_THREADS = Math.max(1, Runtime.getRuntime().availableProcessors() - 1);
    private static final int THREADS = configuredThreads();
    private static final long MIN_PARALLEL_OPS = configuredMinimumOperations();
    private static final ThreadLocal<Boolean> WORKER_THREAD = new ThreadLocal<Boolean>();
    private static final ThreadPoolExecutor POOL = THREADS <= 1 ? null : createPool();

    private Parallelism() {
    }

    public static int threads() {
        return THREADS;
    }

    public static long minimumOperations() {
        return MIN_PARALLEL_OPS;
    }

    public static void run(int workItems, long estimatedOperations, RangeTask task) {
        if (workItems <= 0) {
            return;
        }
        if (THREADS <= 1
                || workItems == 1
                || estimatedOperations < MIN_PARALLEL_OPS
                || Boolean.TRUE.equals(WORKER_THREAD.get())) {
            task.run(0, workItems);
            return;
        }

        int chunks = Math.min(THREADS, workItems);
        CountDownLatch done = new CountDownLatch(chunks);
        AtomicReference<RuntimeException> failure = new AtomicReference<RuntimeException>();

        for (int chunk = 0; chunk < chunks; chunk++) {
            final int start = chunk * workItems / chunks;
            final int end = (chunk + 1) * workItems / chunks;
            POOL.execute(new Runnable() {
                public void run() {
                    WORKER_THREAD.set(Boolean.TRUE);
                    try {
                        task.run(start, end);
                    } catch (RuntimeException exception) {
                        failure.compareAndSet(null, exception);
                    } finally {
                        WORKER_THREAD.remove();
                        done.countDown();
                    }
                }
            });
        }

        try {
            done.await();
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Interrupted while waiting for parallel math work.", exception);
        }

        RuntimeException exception = failure.get();
        if (exception != null) {
            throw exception;
        }
    }

    private static ThreadPoolExecutor createPool() {
        ThreadPoolExecutor pool = new ThreadPoolExecutor(
                THREADS,
                THREADS,
                0L,
                TimeUnit.MILLISECONDS,
                new LinkedBlockingQueue<Runnable>(),
                new MathThreadFactory()
        );
        pool.prestartAllCoreThreads();
        return pool;
    }

    private static int configuredThreads() {
        String configured = System.getProperty("nn.threads");
        if (configured == null || configured.trim().length() == 0) {
            configured = System.getenv("NN_THREADS");
        }
        if (configured == null || configured.trim().length() == 0) {
            return DEFAULT_THREADS;
        }
        try {
            return Math.max(1, Integer.parseInt(configured.trim()));
        } catch (NumberFormatException exception) {
            return DEFAULT_THREADS;
        }
    }

    private static long configuredMinimumOperations() {
        String configured = System.getProperty("nn.parallelMinOps");
        if (configured == null || configured.trim().length() == 0) {
            configured = System.getenv("NN_PARALLEL_MIN_OPS");
        }
        if (configured == null || configured.trim().length() == 0) {
            return 300000L;
        }
        try {
            return Math.max(1L, Long.parseLong(configured.trim()));
        } catch (NumberFormatException exception) {
            return 300000L;
        }
    }

    private static final class MathThreadFactory implements ThreadFactory {
        private final AtomicInteger count = new AtomicInteger(1);

        public Thread newThread(Runnable runnable) {
            Thread thread = new Thread(runnable, "nn-math-" + count.getAndIncrement());
            thread.setDaemon(true);
            return thread;
        }
    }
}
