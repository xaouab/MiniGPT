package com.neuralnetwork;

import com.neuralnetwork.api.ChatApiServer;
import com.neuralnetwork.data.ConversationCorpus;
import com.neuralnetwork.data.DailyDialogConverter;
import com.neuralnetwork.data.WhatsAppCleaner;
import com.neuralnetwork.math.Parallelism;
import com.neuralnetwork.models.gpt.GPT;
import com.neuralnetwork.models.gpt.ModelArchive;
import com.neuralnetwork.models.gpt.ModelIO;

import java.io.File;
import java.io.IOException;
import java.nio.charset.Charset;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

public final class Main {
    private static final File DEFAULT_WHATSAPP_EXPORT = new File("chat.txt");
    private static final File DEFAULT_FRIEND_CORPUS = new File("src/main/resources/friend-conversations.txt");
    private static final File DEFAULT_DAILY_DIALOG_RAW = new File("data/raw/dailydialog");
    private static final File DEFAULT_DAILY_DIALOG_CORPUS = new File("src/main/resources/dailydialog-conversations.txt");
    private static final File DEFAULT_MODEL = new File("target/models/friend-chatbot.nngp");
    private static final String DEFAULT_FRIEND = "assia";
    private static final long PROGRESS_REFRESH_MILLIS = 250L;
    private static final long PROGRESS_RATE_SAMPLE_MILLIS = 1000L;
    private static final int DEFAULT_PROGRESS_LINE_WIDTH = 100;
    private static final long CHECKPOINT_SAVE_MILLIS = 60000L;
    private static final int DEFAULT_BATCH_SIZE = 8;
    private static final String ANSI = "\033[";
    private static final String RESET = ANSI + "0m";
    private static final String BOLD = ANSI + "1m";
    private static final String DIM = ANSI + "2m";
    private static final String GREEN = ANSI + "38;5;82m";
    private static final String CYAN = ANSI + "38;5;45m";
    private static final String BLUE = ANSI + "38;5;39m";
    private static final String YELLOW = ANSI + "38;5;220m";
    private static final String MAGENTA = ANSI + "38;5;177m";
    private static final String GRAY = ANSI + "38;5;245m";
    private static final String RED = ANSI + "38;5;203m";
    private static final String HIDE_CURSOR = ANSI + "?25l";
    private static final String SHOW_CURSOR = ANSI + "?25h";
    private static final String CLEAR_SCREEN = ANSI + "2J";
    private static final String CURSOR_HOME = ANSI + "H";
    private static final Object PROGRESS_LOCK = new Object();
    private static volatile TrainingCheckpoint activeTrainingCheckpoint;
    private static volatile boolean trainingShutdownInProgress = false;
    private static int lastProgressLineLength = 0;
    private static boolean progressScreenInitialized = false;

    private Main() {
    }

    public static void main(String[] args) {
        String command = args.length == 0 ? "train" : args[0];
        if ("clean-whatsapp".equalsIgnoreCase(command)) {
            cleanWhatsApp(args);
        } else if ("clean-dailydialog".equalsIgnoreCase(command)) {
            cleanDailyDialog(args);
        } else if ("train".equalsIgnoreCase(command)) {
            train(args);
        } else if ("benchmark-batch".equalsIgnoreCase(command)) {
            benchmarkBatch(args);
        } else if ("chat-api".equalsIgnoreCase(command)) {
            chatApi(args);
        } else if ("reply".equalsIgnoreCase(command)) {
            reply(args);
        } else {
            printUsage();
        }
    }

    private static void cleanWhatsApp(String[] args) {
        File input = args.length > 1 ? new File(args[1]) : DEFAULT_WHATSAPP_EXPORT;
        File output = args.length > 2 ? new File(args[2]) : DEFAULT_FRIEND_CORPUS;
        String friend = args.length > 3 ? args[3] : DEFAULT_FRIEND;
        int contextBlocks = args.length > 4 ? Integer.parseInt(args[4]) : 8;
        int examples = WhatsAppCleaner.clean(input, output, friend, contextBlocks);
        System.out.println("Wrote " + examples + " chatbot examples to " + output.getPath());
    }

    private static void cleanDailyDialog(String[] args) {
        File input = args.length > 1 ? new File(args[1]) : DEFAULT_DAILY_DIALOG_RAW;
        File output = args.length > 2 ? new File(args[2]) : DEFAULT_DAILY_DIALOG_CORPUS;
        int contextPairs = args.length > 3 ? Integer.parseInt(args[3]) : 8;
        int examples = DailyDialogConverter.convert(input, output, contextPairs);
        System.out.println("Wrote " + examples + " DailyDialog chatbot examples to " + output.getPath());
    }

    private static void train(String[] args) {
        int maxEpochs = args.length > 1 ? Integer.parseInt(args[1]) : 30;
        File corpusFile = args.length > 2 ? new File(args[2]) : preferredCorpus();
        File modelFile = args.length > 3 ? new File(args[3]) : DEFAULT_MODEL;
        int examplesPerEpoch = args.length > 4 ? Integer.parseInt(args[4]) : 0;
        int batchSize = args.length > 5 ? Integer.parseInt(args[5]) : configuredBatchSize();
        batchSize = Math.max(1, batchSize);
        String[] trainingLines = corpusFile.exists() ? ConversationCorpus.load(corpusFile) : ConversationCorpus.load();

        GPT gpt;
        Map<String, String> loadedMetadata = null;
        if (modelFile.exists()) {
            try {
                ModelArchive archive = ModelIO.load(modelFile);
                gpt = archive.model();
                loadedMetadata = archive.metadata();
                System.out.println("Loaded existing model from " + modelFile.getPath());
            } catch (RuntimeException exception) {
                File corrupted = moveCorruptedModelAside(modelFile);
                System.out.println("Existing model archive is corrupted and could not be loaded.");
                System.out.println("Moved corrupted archive to " + corrupted.getPath());
                System.out.println("Starting a fresh model. If you have a backup, put it back at " + modelFile.getPath() + " before training.");
                System.out.println("Load failure: " + rootMessage(exception));
                gpt = newDefaultGpt();
            }
        } else {
            gpt = newDefaultGpt();
        }
        for (String line : trainingLines) {
            if (line.trim().length() > 0) {
                gpt.observeText(line);
            }
        }
        System.out.printf("Prepared vocabulary %d from %d examples%n", gpt.vocabularySize(), trainingLines.length);
        System.out.printf(
                "Using %d math worker thread(s), parallel threshold %d estimated ops, batch size %d%n",
                Parallelism.threads(),
                Parallelism.minimumOperations(),
                batchSize
        );

        double previousAverage = Double.POSITIVE_INFINITY;
        int staleEpochs = 0;
        List<String> trainingExamples = new ArrayList<String>(Arrays.asList(trainingLines));
        int plannedExamplesPerEpoch = examplesPerEpoch <= 0
                ? trainingExamples.size()
                : Math.min(examplesPerEpoch, trainingExamples.size());
        int plannedExamples = plannedExamplesPerEpoch * maxEpochs;
        ResumeState resumeState = resumeState(loadedMetadata, corpusFile, maxEpochs, examplesPerEpoch, plannedExamplesPerEpoch, batchSize);
        int learnedExamples = resumeState.learnedExamples;
        previousAverage = resumeState.previousAverage;
        staleEpochs = resumeState.staleEpochs;
        long trainingStartedAt = System.currentTimeMillis();
        long lastProgressPrintedAt = trainingStartedAt;
        ProgressRate progressRate = new ProgressRate(learnedExamples, trainingStartedAt);
        long lastCheckpointSavedAt = trainingStartedAt;
        long checkpointSaveMillis = checkpointSaveMillis();
        TrainingCheckpoint checkpoint = new TrainingCheckpoint(
                gpt,
                modelFile,
                corpusFile,
                maxEpochs,
                examplesPerEpoch,
                batchSize,
                plannedExamplesPerEpoch,
                trainingLines.length
        );
        checkpoint.learnedExamples = learnedExamples;
        checkpoint.completedEpochs = resumeState.completedEpochs;
        checkpoint.currentEpoch = resumeState.startEpoch;
        checkpoint.currentExampleInEpoch = resumeState.skipExamplesInStartEpoch;
        checkpoint.previousAverage = previousAverage;
        checkpoint.staleEpochs = staleEpochs;
        activeTrainingCheckpoint = checkpoint;
        Thread shutdownHook = new Thread(new Runnable() {
            public void run() {
                TrainingCheckpoint active = activeTrainingCheckpoint;
                if (active != null && !active.finished) {
                    trainingShutdownInProgress = true;
                    finishTrainingProgressScreen();
                    active.save("interrupted");
                    System.out.println("Saved interrupted training checkpoint to " + active.modelFile.getPath());
                }
            }
        });
        Runtime.getRuntime().addShutdownHook(shutdownHook);
        lastProgressLineLength = 0;
        trainingShutdownInProgress = false;
        List<String> completedEpochLines = new ArrayList<String>(resumeState.completedEpochLines);
        checkpoint.epochHistory = encodeEpochHistory(completedEpochLines);
        for (int epoch = resumeState.startEpoch; epoch <= maxEpochs; epoch++) {
            long epochStartedAt = System.currentTimeMillis();
            double totalLoss = epoch == resumeState.startEpoch ? resumeState.currentEpochLossSum : 0.0;
            int examples = epoch == resumeState.startEpoch ? resumeState.skipExamplesInStartEpoch : 0;
            Collections.shuffle(trainingExamples, new Random(42L + epoch));
            int limit = plannedExamplesPerEpoch;

            checkpoint.currentEpoch = epoch;
            checkpoint.currentExampleInEpoch = examples;
            checkpoint.currentEpochLossSum = totalLoss;

            long epochStartRenderNow = System.currentTimeMillis();
            double startOverallRate = progressRate.current();
            printTrainingProgress(
                    completedEpochLines,
                    epoch,
                    maxEpochs,
                    examples,
                    limit,
                    learnedExamples,
                    plannedExamples,
                    examples == 0 ? Double.NaN : totalLoss / examples,
                    Double.NaN,
                    previousAverage,
                    gpt.vocabularySize(),
                    startOverallRate,
                    0.0,
                    trainingStartedAt,
                    epochStartedAt,
                    epochStartRenderNow
            );

            int i = examples;
            while (i < limit) {
                double batchLoss = 0.0;
                double lastLoss = 0.0;
                int batchExamples = 0;
                synchronized (checkpoint.lock) {
                    while (i < limit && batchExamples < batchSize) {
                        String line = trainingExamples.get(i);
                        i++;
                        if (line.trim().length() == 0) {
                            continue;
                        }
                        double loss;
                        if (line.indexOf(GPT.BOT_TOKEN) >= 0 && line.indexOf(GPT.EOS_TOKEN) >= 0) {
                            loss = batchSize <= 1
                                    ? gpt.learnResponseFromText(line)
                                    : gpt.accumulateResponseFromText(line);
                        } else {
                            loss = batchSize <= 1
                                    ? gpt.learnFromText(line)
                                    : gpt.accumulateFromText(line);
                        }
                        batchLoss += loss;
                        lastLoss = loss;
                        batchExamples++;
                    }
                    if (batchExamples > 0 && batchSize > 1) {
                        gpt.applyAccumulatedGradients(batchExamples);
                    }
                    totalLoss += batchLoss;
                    examples += batchExamples;
                    learnedExamples += batchExamples;
                    checkpoint.currentEpoch = epoch;
                    checkpoint.currentExampleInEpoch = examples;
                    checkpoint.currentEpochLossSum = totalLoss;
                    checkpoint.learnedExamples = learnedExamples;
                }

                if (batchExamples == 0) {
                    continue;
                }
                long now = System.currentTimeMillis();
                boolean shouldRefreshProgress = now - lastProgressPrintedAt >= PROGRESS_REFRESH_MILLIS
                        || examples == limit
                        || learnedExamples == plannedExamples;
                if (shouldRefreshProgress) {
                    double runningAverage = totalLoss / examples;
                    double examplesPerSecond = progressRate.update(learnedExamples, now);
                    printTrainingProgress(
                            completedEpochLines,
                            epoch,
                            maxEpochs,
                            examples,
                            limit,
                            learnedExamples,
                            plannedExamples,
                            runningAverage,
                            lastLoss,
                            previousAverage,
                            gpt.vocabularySize(),
                            examplesPerSecond,
                            examples / Math.max(0.001, (now - epochStartedAt) / 1000.0),
                            trainingStartedAt,
                            epochStartedAt,
                            now
                    );
                    lastProgressPrintedAt = now;
                }
                if (checkpointSaveMillis > 0L && now - lastCheckpointSavedAt >= checkpointSaveMillis) {
                    checkpoint.save("autosave");
                    lastCheckpointSavedAt = now;
                }
            }

            double averageLoss = totalLoss / examples;
            double previousEpochAverage = previousAverage;
            double epochSeconds = Math.max(0.001, (System.currentTimeMillis() - epochStartedAt) / 1000.0);
            double epochExamplesPerSecond = examples / epochSeconds;
            completedEpochLines.add(formatCompletedEpochLine(
                    epoch,
                    examples,
                    averageLoss,
                    previousEpochAverage,
                    epochExamplesPerSecond,
                    System.currentTimeMillis() - epochStartedAt
            ));
            if (averageLoss + 1e-5 < previousAverage) {
                staleEpochs = 0;
            } else {
                staleEpochs++;
            }
            previousAverage = averageLoss;
            synchronized (checkpoint.lock) {
                checkpoint.completedEpochs = epoch;
                checkpoint.currentEpoch = epoch + 1;
                checkpoint.currentExampleInEpoch = 0;
                checkpoint.currentEpochLossSum = 0.0;
                checkpoint.learnedExamples = learnedExamples;
                checkpoint.previousAverage = previousAverage;
                checkpoint.staleEpochs = staleEpochs;
                checkpoint.epochHistory = encodeEpochHistory(completedEpochLines);
            }
            printCompletedTrainingProgress(
                    completedEpochLines,
                    epoch,
                    maxEpochs,
                    learnedExamples,
                    plannedExamples,
                    averageLoss,
                    previousEpochAverage,
                    trainingStartedAt,
                    System.currentTimeMillis()
            );

            if (averageLoss < 0.15 || staleEpochs >= 20) {
                break;
            }
        }
        finishTrainingProgressLine();

        Map<String, String> metadata = new LinkedHashMap<String, String>();
        metadata.put("corpus", corpusFile.exists() ? corpusFile.getPath() : "built-in conversations.txt");
        metadata.put("epochs", String.valueOf(maxEpochs));
        metadata.put("examples", String.valueOf(trainingLines.length));
        metadata.put("examplesPerEpoch", String.valueOf(examplesPerEpoch));
        metadata.put("batchSize", String.valueOf(batchSize));
        metadata.put("responseStartToken", GPT.BOT_TOKEN);
        metadata.put("responseEndToken", GPT.EOS_TOKEN);
        metadata.put("trainingComplete", "true");
        metadata.put("completedEpochs", String.valueOf(checkpoint.completedEpochs));
        metadata.put("learnedExamples", String.valueOf(checkpoint.learnedExamples));
        metadata.put("epochHistory", encodeEpochHistory(completedEpochLines));
        checkpoint.finished = true;
        ModelIO.save(gpt, modelFile, metadata);
        activeTrainingCheckpoint = null;
        trainingShutdownInProgress = false;
        try {
            Runtime.getRuntime().removeShutdownHook(shutdownHook);
        } catch (IllegalStateException ignored) {
        }
        System.out.println("Saved model to " + modelFile.getPath());

        System.out.println("Predictions:");
        String[] prompts = {"salam", "ach", "fin", "how are", "i want"};
        for (String prompt : prompts) {
            System.out.println(prompt + " -> " + gpt.generateResponse(prompt, 24, 0.65, 30));
        }
    }

    private static void chatApi(String[] args) {
        File modelFile = args.length > 1 ? new File(args[1]) : DEFAULT_MODEL;
        int port = args.length > 2 ? Integer.parseInt(args[2]) : 8080;
        new ChatApiServer(modelFile).start(port);
    }

    private static GPT newDefaultGpt() {
        return new GPT(
                50000,
                96,
                96,
                4,
                3,
                0.001,
                42L
        );
    }

    private static File moveCorruptedModelAside(File modelFile) {
        File parent = modelFile.getParentFile();
        if (parent == null) {
            parent = new File(".");
        }
        File corrupted = new File(parent, modelFile.getName() + ".corrupt-" + System.currentTimeMillis());
        int suffix = 1;
        while (corrupted.exists()) {
            corrupted = new File(parent, modelFile.getName() + ".corrupt-" + System.currentTimeMillis() + "-" + suffix);
            suffix++;
        }
        try {
            Files.move(modelFile.toPath(), corrupted.toPath());
            return corrupted;
        } catch (IOException exception) {
            throw new IllegalStateException("Could not move corrupted model archive " + modelFile.getAbsolutePath(), exception);
        }
    }

    private static String rootMessage(Throwable throwable) {
        Throwable current = throwable;
        while (current.getCause() != null) {
            current = current.getCause();
        }
        String message = current.getMessage();
        return current.getClass().getSimpleName() + (message == null ? "" : ": " + message);
    }

    private static void reply(String[] args) {
        File modelFile = args.length > 1 ? new File(args[1]) : DEFAULT_MODEL;
        String message = args.length > 2 ? join(args, 2) : "salam";
        ModelArchive archive = ModelIO.load(modelFile);
        GPT model = archive.model();
        System.out.println(model.generateResponse(message, 60, 0.65, 30));
    }

    private static void benchmarkBatch(String[] args) {
        File corpusFile = args.length > 1 ? new File(args[1]) : preferredCorpus();
        int examples = args.length > 2 ? Integer.parseInt(args[2]) : 24;
        String[] trainingLines = corpusFile.exists() ? ConversationCorpus.load(corpusFile) : ConversationCorpus.load();
        List<String> trainingExamples = new ArrayList<String>(Arrays.asList(trainingLines));
        Collections.shuffle(trainingExamples, new Random(43L));
        int limit = Math.min(examples, trainingExamples.size());
        int[] batchSizes = {1, 2, 4, 8, 16};

        System.out.printf("Benchmarking %d examples with %d math thread(s)%n", limit, Parallelism.threads());
        double bestRate = -1.0;
        int bestBatchSize = 1;
        for (int i = 0; i < batchSizes.length; i++) {
            int batchSize = batchSizes[i];
            GPT gpt = new GPT(50000, 96, 96, 4, 3, 0.001, 42L);
            for (String line : trainingLines) {
                if (line.trim().length() > 0) {
                    gpt.observeText(line);
                }
            }
            long started = System.nanoTime();
            double loss = trainExamplesOnce(gpt, trainingExamples, limit, batchSize);
            long elapsed = System.nanoTime() - started;
            double seconds = Math.max(0.001, elapsed / 1_000_000_000.0);
            double rate = limit / seconds;
            System.out.printf(
                    "batch %2d | %.2f ex/s | %.3fs | avg loss %.6f%n",
                    batchSize,
                    rate,
                    seconds,
                    loss / Math.max(1, limit)
            );
            if (rate > bestRate) {
                bestRate = rate;
                bestBatchSize = batchSize;
            }
        }
        System.out.println("Fastest batch size in this benchmark: " + bestBatchSize);
    }

    private static double trainExamplesOnce(GPT gpt, List<String> examples, int limit, int batchSize) {
        double totalLoss = 0.0;
        int i = 0;
        while (i < limit) {
            int batchExamples = 0;
            double batchLoss = 0.0;
            while (i < limit && batchExamples < batchSize) {
                String line = examples.get(i);
                i++;
                if (line.trim().length() == 0) {
                    continue;
                }
                double loss;
                if (line.indexOf(GPT.BOT_TOKEN) >= 0 && line.indexOf(GPT.EOS_TOKEN) >= 0) {
                    loss = batchSize <= 1
                            ? gpt.learnResponseFromText(line)
                            : gpt.accumulateResponseFromText(line);
                } else {
                    loss = batchSize <= 1
                            ? gpt.learnFromText(line)
                            : gpt.accumulateFromText(line);
                }
                batchLoss += loss;
                batchExamples++;
            }
            if (batchExamples > 0 && batchSize > 1) {
                gpt.applyAccumulatedGradients(batchExamples);
            }
            totalLoss += batchLoss;
        }
        return totalLoss;
    }

    private static File preferredCorpus() {
        if (DEFAULT_DAILY_DIALOG_CORPUS.exists()) {
            return DEFAULT_DAILY_DIALOG_CORPUS;
        }
        return DEFAULT_FRIEND_CORPUS.exists() ? DEFAULT_FRIEND_CORPUS : new File("src/main/resources/conversations.txt");
    }

    private static String join(String[] values, int start) {
        StringBuilder out = new StringBuilder();
        for (int i = start; i < values.length; i++) {
            if (out.length() > 0) {
                out.append(' ');
            }
            out.append(values[i]);
        }
        return out.toString();
    }

    private static void printUsage() {
        System.out.println("Commands:");
        System.out.println("  train [epochs] [corpusFile] [modelFile] [examplesPerEpoch] [batchSize]");
        System.out.println("  benchmark-batch [corpusFile] [examples]");
        System.out.println("  clean-whatsapp [inputChatTxt] [outputCorpusFile] [friendSpeaker] [contextBlocks]");
        System.out.println("  clean-dailydialog [rawDirOrZip] [outputCorpusFile] [contextPairs]");
        System.out.println("  reply [modelFile] [message...]");
        System.out.println("  chat-api [modelFile] [port]");
    }

    private static void finishTrainingProgressLine() {
        finishTrainingProgress(false);
    }

    private static void finishTrainingProgressScreen() {
        finishTrainingProgress(true);
    }

    private static void finishTrainingProgress(boolean clearScreen) {
        synchronized (PROGRESS_LOCK) {
            if (lastProgressLineLength > 0) {
                if (clearScreen) {
                    System.out.print(RESET + SHOW_CURSOR + CLEAR_SCREEN + CURSOR_HOME);
                } else {
                    System.out.print(RESET + SHOW_CURSOR + "\r\n");
                }
                System.out.flush();
                lastProgressLineLength = 0;
                progressScreenInitialized = false;
            }
        }
    }

    private static ResumeState resumeState(
            Map<String, String> metadata,
            File corpusFile,
            int maxEpochs,
            int examplesPerEpoch,
            int plannedExamplesPerEpoch,
            int batchSize
    ) {
        ResumeState out = new ResumeState();
        if (metadata == null) {
            return out;
        }

        boolean incompleteCheckpoint = "false".equals(metadata.get("trainingComplete"))
                || "interrupted".equals(metadata.get("checkpointReason"));
        boolean sameRunShape = stringValue(corpusFile.exists() ? corpusFile.getPath() : "built-in conversations.txt").equals(metadata.get("corpus"))
                && String.valueOf(maxEpochs).equals(metadata.get("epochs"))
                && String.valueOf(examplesPerEpoch).equals(metadata.get("examplesPerEpoch"))
                && String.valueOf(plannedExamplesPerEpoch).equals(metadata.get("examplesPerEpochLimit"))
                && String.valueOf(batchSize).equals(metadata.get("batchSize"));

        if (!incompleteCheckpoint || !sameRunShape) {
            System.out.println("Continuing from loaded weights with a fresh training schedule.");
            return out;
        }

        out.startEpoch = intMetadata(metadata, "currentEpoch", 1);
        out.skipExamplesInStartEpoch = intMetadata(metadata, "currentExampleInEpoch", 0);
        out.completedEpochs = intMetadata(metadata, "completedEpochs", Math.max(0, out.startEpoch - 1));
        out.learnedExamples = intMetadata(metadata, "learnedExamples", 0);
        out.currentEpochLossSum = doubleMetadata(metadata, "currentEpochLossSum", 0.0);
        out.previousAverage = doubleMetadata(metadata, "previousAverage", Double.POSITIVE_INFINITY);
        out.staleEpochs = intMetadata(metadata, "staleEpochs", 0);
        out.completedEpochLines.addAll(decodeEpochHistory(metadata.get("epochHistory")));
        if (out.startEpoch < 1) {
            out.startEpoch = 1;
        }
        if (out.startEpoch > maxEpochs) {
            out.startEpoch = maxEpochs;
        }
        if (out.skipExamplesInStartEpoch < 0 || out.skipExamplesInStartEpoch >= plannedExamplesPerEpoch) {
            out.skipExamplesInStartEpoch = 0;
        }
        int expectedLearnedExamples = Math.max(0, out.startEpoch - 1) * plannedExamplesPerEpoch + out.skipExamplesInStartEpoch;
        if (out.learnedExamples != expectedLearnedExamples) {
            out.learnedExamples = expectedLearnedExamples;
        }
        if (out.completedEpochLines.isEmpty() && out.completedEpochs > 0) {
            out.completedEpochLines.addAll(syntheticEpochHistory(out.completedEpochs, out.previousAverage));
        }
        System.out.println("Resuming interrupted training at epoch "
                + out.startEpoch
                + ", example "
                + out.skipExamplesInStartEpoch
                + "/"
                + plannedExamplesPerEpoch
                + ".");
        return out;
    }

    private static String stringValue(String value) {
        return value == null ? "" : value;
    }

    private static int intMetadata(Map<String, String> metadata, String key, int fallback) {
        try {
            String value = metadata.get(key);
            return value == null ? fallback : Integer.parseInt(value);
        } catch (NumberFormatException exception) {
            return fallback;
        }
    }

    private static double doubleMetadata(Map<String, String> metadata, String key, double fallback) {
        try {
            String value = metadata.get(key);
            return value == null ? fallback : Double.parseDouble(value);
        } catch (NumberFormatException exception) {
            return fallback;
        }
    }

    private static String encodeEpochHistory(List<String> lines) {
        if (lines == null || lines.isEmpty()) {
            return "";
        }
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < lines.size(); i++) {
            if (i > 0) {
                out.append(',');
            }
            byte[] bytes = lines.get(i).getBytes(java.nio.charset.StandardCharsets.UTF_8);
            out.append(Base64.getEncoder().encodeToString(bytes));
        }
        return out.toString();
    }

    private static List<String> decodeEpochHistory(String encoded) {
        List<String> lines = new ArrayList<String>();
        if (encoded == null || encoded.trim().length() == 0) {
            return lines;
        }
        String[] parts = encoded.split(",");
        for (int i = 0; i < parts.length; i++) {
            String part = parts[i].trim();
            if (part.length() == 0) {
                continue;
            }
            try {
                byte[] bytes = Base64.getDecoder().decode(part);
                lines.add(new String(bytes, java.nio.charset.StandardCharsets.UTF_8));
            } catch (IllegalArgumentException ignored) {
            }
        }
        return lines;
    }

    private static List<String> syntheticEpochHistory(int completedEpochs, double previousAverage) {
        List<String> lines = new ArrayList<String>();
        for (int epoch = 1; epoch <= completedEpochs; epoch++) {
            String avg = epoch == completedEpochs ? formatLossShort(previousAverage) : "n/a";
            lines.add(String.format(
                    "%sDONE%s E%d | resumed checkpoint | avg %s | details unavailable",
                    GREEN,
                    RESET,
                    epoch,
                    avg
            ));
        }
        return lines;
    }

    private static long checkpointSaveMillis() {
        String configured = System.getProperty("nn.checkpointSeconds");
        if (configured == null || configured.trim().length() == 0) {
            configured = System.getenv("NN_CHECKPOINT_SECONDS");
        }
        if (configured == null || configured.trim().length() == 0) {
            return CHECKPOINT_SAVE_MILLIS;
        }
        try {
            double seconds = Double.parseDouble(configured.trim());
            if (seconds <= 0.0) {
                return 0L;
            }
            return Math.max(1000L, (long) (seconds * 1000.0));
        } catch (NumberFormatException exception) {
            return CHECKPOINT_SAVE_MILLIS;
        }
    }

    private static int configuredBatchSize() {
        String configured = System.getProperty("nn.batchSize");
        if (configured == null || configured.trim().length() == 0) {
            configured = System.getenv("NN_BATCH_SIZE");
        }
        if (configured == null || configured.trim().length() == 0) {
            return DEFAULT_BATCH_SIZE;
        }
        try {
            return Math.max(1, Integer.parseInt(configured.trim()));
        } catch (NumberFormatException exception) {
            return DEFAULT_BATCH_SIZE;
        }
    }

    private static final class ResumeState {
        int startEpoch = 1;
        int skipExamplesInStartEpoch = 0;
        int completedEpochs = 0;
        int learnedExamples = 0;
        double currentEpochLossSum = 0.0;
        double previousAverage = Double.POSITIVE_INFINITY;
        int staleEpochs = 0;
        final List<String> completedEpochLines = new ArrayList<String>();
    }

    private static final class ProgressRate {
        private final int learnedAtStart;
        private long lastSampleAt;
        private int lastSampleLearned;
        private double smoothedExamplesPerSecond = Double.NaN;

        ProgressRate(int learnedAtStart, long now) {
            this.learnedAtStart = learnedAtStart;
            this.lastSampleAt = now;
            this.lastSampleLearned = learnedAtStart;
        }

        double current() {
            return smoothedExamplesPerSecond;
        }

        double update(int learnedExamples, long now) {
            long elapsed = now - lastSampleAt;
            int learnedThisRun = Math.max(0, learnedExamples - learnedAtStart);
            int learnedSinceSample = Math.max(0, learnedExamples - lastSampleLearned);
            if (elapsed >= PROGRESS_RATE_SAMPLE_MILLIS && learnedSinceSample > 0 && learnedThisRun > 0) {
                double instant = learnedSinceSample / (elapsed / 1000.0);
                if (Double.isNaN(smoothedExamplesPerSecond)) {
                    smoothedExamplesPerSecond = instant;
                } else {
                    smoothedExamplesPerSecond = smoothedExamplesPerSecond * 0.70 + instant * 0.30;
                }
                lastSampleAt = now;
                lastSampleLearned = learnedExamples;
            }
            return smoothedExamplesPerSecond;
        }
    }
    private static final class TrainingCheckpoint {
        final Object lock = new Object();
        final GPT model;
        final File modelFile;
        final File corpusFile;
        final int maxEpochs;
        final int examplesPerEpoch;
        final int batchSize;
        final int examplesPerEpochLimit;
        final int corpusExamples;
        volatile boolean finished;
        volatile int currentEpoch = 1;
        volatile int currentExampleInEpoch;
        volatile int completedEpochs;
        volatile int learnedExamples;
        volatile double currentEpochLossSum;
        volatile double previousAverage = Double.POSITIVE_INFINITY;
        volatile int staleEpochs;
        volatile String epochHistory = "";

        TrainingCheckpoint(
                GPT model,
                File modelFile,
                File corpusFile,
                int maxEpochs,
                int examplesPerEpoch,
                int batchSize,
                int examplesPerEpochLimit,
                int corpusExamples
        ) {
            this.model = model;
            this.modelFile = modelFile;
            this.corpusFile = corpusFile;
            this.maxEpochs = maxEpochs;
            this.examplesPerEpoch = examplesPerEpoch;
            this.batchSize = batchSize;
            this.examplesPerEpochLimit = examplesPerEpochLimit;
            this.corpusExamples = corpusExamples;
        }

        void save(String reason) {
            synchronized (lock) {
                Map<String, String> metadata = new LinkedHashMap<String, String>();
                metadata.put("corpus", corpusFile.exists() ? corpusFile.getPath() : "built-in conversations.txt");
                metadata.put("epochs", String.valueOf(maxEpochs));
                metadata.put("examples", String.valueOf(corpusExamples));
                metadata.put("examplesPerEpoch", String.valueOf(examplesPerEpoch));
                metadata.put("batchSize", String.valueOf(batchSize));
                metadata.put("examplesPerEpochLimit", String.valueOf(examplesPerEpochLimit));
                metadata.put("responseStartToken", GPT.BOT_TOKEN);
                metadata.put("responseEndToken", GPT.EOS_TOKEN);
                metadata.put("trainingComplete", "false");
                metadata.put("checkpointReason", reason);
                metadata.put("completedEpochs", String.valueOf(completedEpochs));
                metadata.put("currentEpoch", String.valueOf(currentEpoch));
                metadata.put("currentExampleInEpoch", String.valueOf(currentExampleInEpoch));
                metadata.put("currentEpochLossSum", String.valueOf(currentEpochLossSum));
                metadata.put("learnedExamples", String.valueOf(learnedExamples));
                metadata.put("previousAverage", String.valueOf(previousAverage));
                metadata.put("staleEpochs", String.valueOf(staleEpochs));
                metadata.put("epochHistory", epochHistory == null ? "" : epochHistory);
                metadata.put("checkpointSavedAtEpochMillis", String.valueOf(System.currentTimeMillis()));
                ModelIO.save(model, modelFile, metadata);
            }
        }
    }

    private static void printTrainingProgress(
            List<String> completedEpochLines,
            int epoch,
            int maxEpochs,
            int examplesInEpoch,
            int examplesPerEpoch,
            int learnedExamples,
            int plannedExamples,
            double averageLoss,
            double lastLoss,
            double previousEpochAverage,
            int vocabularySize,
            double overallExamplesPerSecond,
            double epochExamplesPerSecond,
            long trainingStartedAt,
            long epochStartedAt,
            long now
    ) {
        String summaryLine = formatTrainingSummary(
                epoch,
                maxEpochs,
                learnedExamples,
                plannedExamples,
                averageLoss,
                previousEpochAverage,
                overallExamplesPerSecond,
                trainingStartedAt,
                now,
                vocabularySize
        );
        String currentLine = formatCurrentEpochLine(
                epoch,
                examplesInEpoch,
                examplesPerEpoch,
                averageLoss,
                lastLoss,
                previousEpochAverage,
                overallExamplesPerSecond,
                epochStartedAt,
                now,
                learnedExamples
        );
        String metricsLine = formatTrainingMetricsLine(
                averageLoss,
                lastLoss,
                previousEpochAverage,
                overallExamplesPerSecond
        );
        renderProgressBlock(summaryLine, completedEpochLines, currentLine, metricsLine);
    }

    private static void printCompletedTrainingProgress(
            List<String> completedEpochLines,
            int epoch,
            int maxEpochs,
            int learnedExamples,
            int plannedExamples,
            double averageLoss,
            double previousEpochAverage,
            long trainingStartedAt,
            long now
    ) {
        finishTrainingProgressLine();
    }

    private static String formatTrainingSummary(
            int epoch,
            int maxEpochs,
            int learnedExamples,
            int plannedExamples,
            double latestAverage,
            double previousEpochAverage,
            double overallExamplesPerSecond,
            long trainingStartedAt,
            long now,
            int vocabularySize
    ) {
        double overallProgress = plannedExamples <= 0 ? 1.0 : Math.min(1.0, learnedExamples / (double) plannedExamples);
        long eta = estimateRemainingMillis(learnedExamples, plannedExamples, overallExamplesPerSecond);
        return String.format(
                "%sTraining%s %s[%s]%s %5.1f%% | epoch %s%d/%d%s | learned %s%d/%d%s | eta %s%s%s",
                BOLD,
                RESET,
                GRAY,
                progressBar(overallProgress, 28, GREEN),
                RESET,
                overallProgress * 100.0,
                CYAN,
                epoch,
                maxEpochs,
                RESET,
                BLUE,
                learnedExamples,
                plannedExamples,
                RESET,
                YELLOW,
                formatDurationShort(eta),
                RESET
        );
    }

    private static String formatCurrentEpochLine(
            int epoch,
            int examplesInEpoch,
            int examplesPerEpoch,
            double averageLoss,
            double lastLoss,
            double previousEpochAverage,
            double examplesPerSecond,
            long epochStartedAt,
            long now,
            int learnedExamples
    ) {
        double progress = examplesPerEpoch <= 0 ? 1.0 : Math.min(1.0, examplesInEpoch / (double) examplesPerEpoch);
        return String.format(
                "%s%s Epoch %d%s %s[%s]%s %5.1f%% | example %s%d/%d%s | elapsed %s",
                MAGENTA,
                spinner(learnedExamples),
                epoch,
                RESET,
                GRAY,
                progressBar(progress, 28, CYAN),
                RESET,
                progress * 100.0,
                BLUE,
                examplesInEpoch,
                examplesPerEpoch,
                RESET,
                formatDurationShort(now - epochStartedAt)
        );
    }

    private static String formatTrainingMetricsLine(
            double averageLoss,
            double lastLoss,
            double previousEpochAverage,
            double examplesPerSecond
    ) {
        return String.format(
                "loss avg %s%s%s | last %s%s%s | delta %s%s%s | speed %s%s ex/s%s",
                GREEN,
                formatLossShort(averageLoss),
                RESET,
                CYAN,
                formatLossShort(lastLoss),
                RESET,
                colorForDelta(averageLoss, previousEpochAverage),
                formatDeltaShort(averageLoss, previousEpochAverage),
                RESET,
                YELLOW,
                formatRate(examplesPerSecond),
                RESET
        );
    }

    private static String formatCompletedEpochLine(
            int epoch,
            int examples,
            double averageLoss,
            double previousEpochAverage,
            double epochExamplesPerSecond,
            long elapsed
    ) {
        return String.format(
                "%sDONE%s E%d | %d ex | avg %s | prev %s | delta %s | %s/s | %s",
                GREEN,
                RESET,
                epoch,
                examples,
                formatLossShort(averageLoss),
                formatLossShort(previousEpochAverage),
                formatDeltaShort(averageLoss, previousEpochAverage),
                formatRate(epochExamplesPerSecond),
                formatDurationShort(elapsed)
        );
    }

    private static String progressBar(double progress, int width, String color) {
        int filled = (int) Math.round(Math.max(0.0, Math.min(1.0, progress)) * width);
        StringBuilder bar = new StringBuilder();
        bar.append(color);
        for (int i = 0; i < width; i++) {
            if (i == filled) {
                bar.append(GRAY);
            }
            bar.append(i < filled ? filledBarSymbol() : emptyBarSymbol());
        }
        bar.append(RESET);
        return bar.toString();
    }

    private static String formatMaybe(double value) {
        if (Double.isInfinite(value) || Double.isNaN(value)) {
            return "n/a";
        }
        return String.format("%.6f", value);
    }

    private static String formatDelta(double value, double previous) {
        if (Double.isInfinite(previous) || Double.isNaN(previous) || Double.isNaN(value)) {
            return "n/a";
        }
        return String.format("%+.6f", value - previous);
    }

    private static String formatLossShort(double value) {
        if (Double.isInfinite(value) || Double.isNaN(value)) {
            return "n/a";
        }
        return String.format("%.2f", value);
    }

    private static String formatDeltaShort(double value, double previous) {
        if (Double.isInfinite(previous) || Double.isNaN(previous) || Double.isNaN(value)) {
            return "n/a";
        }
        return String.format("%+.2f", value - previous);
    }

    private static String colorForDelta(double value, double previous) {
        if (Double.isInfinite(previous) || Double.isNaN(previous) || Double.isNaN(value)) {
            return GRAY;
        }
        double delta = value - previous;
        if (delta < 0.0) {
            return GREEN;
        }
        if (delta > 0.0) {
            return RED;
        }
        return GRAY;
    }

    private static String formatRate(double examplesPerSecond) {
        if (Double.isInfinite(examplesPerSecond) || Double.isNaN(examplesPerSecond) || examplesPerSecond <= 0.0) {
            return "--";
        }
        if (examplesPerSecond >= 100.0) {
            return String.format("%.0f", examplesPerSecond);
        }
        if (examplesPerSecond >= 10.0) {
            return String.format("%.1f", examplesPerSecond);
        }
        return String.format("%.2f", examplesPerSecond);
    }

    private static boolean unicodeDashboardEnabled() {
        String configured = System.getProperty("nn.unicode");
        if (configured == null || configured.trim().length() == 0) {
            configured = System.getenv("NN_UNICODE");
        }
        if (configured != null && configured.trim().length() > 0) {
            String value = configured.trim().toLowerCase();
            return "true".equals(value) || "1".equals(value) || "yes".equals(value) || "on".equals(value);
        }
        String stdoutEncoding = System.getProperty("sun.stdout.encoding");
        String nativeEncoding = System.getProperty("native.encoding");
        String candidate = stdoutEncoding != null && stdoutEncoding.trim().length() > 0
                ? stdoutEncoding
                : nativeEncoding;
        if (candidate == null || candidate.trim().length() == 0) {
            candidate = Charset.defaultCharset().name();
        }
        return isUtf8Encoding(candidate);
    }

    private static boolean isUtf8Encoding(String encoding) {
        if (encoding == null) {
            return false;
        }
        String normalized = encoding.toLowerCase().replace("_", "").replace("-", "");
        return normalized.contains("utf8");
    }

    private static String topBorderSymbol() {
        return unicodeDashboardEnabled() ? "\u256d\u2500" : "+-";
    }

    private static String sideBorderSymbol() {
        return unicodeDashboardEnabled() ? "\u2502" : "|";
    }

    private static String bottomBorderSymbol() {
        return unicodeDashboardEnabled() ? "\u2570\u2500" : "+-";
    }

    private static String filledBarSymbol() {
        return unicodeDashboardEnabled() ? "\u2588" : "#";
    }

    private static String emptyBarSymbol() {
        return unicodeDashboardEnabled() ? "\u2591" : "-";
    }
    private static long estimateRemainingMillis(int learnedExamples, int plannedExamples, double examplesPerSecond) {
        if (plannedExamples <= learnedExamples) {
            return 0L;
        }
        if (Double.isInfinite(examplesPerSecond) || Double.isNaN(examplesPerSecond) || examplesPerSecond <= 0.0) {
            return -1L;
        }
        return (long) ((plannedExamples - learnedExamples) / examplesPerSecond * 1000.0);
    }

    private static int progressLineWidth() {
        String configured = System.getProperty("nn.progressWidth");
        if (configured == null || configured.trim().length() == 0) {
            configured = System.getenv("NN_PROGRESS_WIDTH");
        }
        if (configured == null || configured.trim().length() == 0) {
            configured = System.getenv("COLUMNS");
        }
        if (configured != null && configured.trim().length() > 0) {
            try {
                return Math.max(40, Integer.parseInt(configured.trim()) - 1);
            } catch (NumberFormatException ignored) {
            }
        }
        return DEFAULT_PROGRESS_LINE_WIDTH;
    }

    private static String fitProgressLine(String line) {
        return fitProgressLine(line, progressLineWidth());
    }

    private static String fitProgressLine(String line, int width) {
        if (visibleLength(line) <= width) {
            return line;
        }
        return truncateAnsi(line, Math.max(1, width - 3)) + RESET + "...";
    }

    private static int visibleLength(String value) {
        int length = 0;
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            if (c == '\033' && i + 1 < value.length() && value.charAt(i + 1) == '[') {
                i += 2;
                while (i < value.length()) {
                    char end = value.charAt(i);
                    if (end >= '@' && end <= '~') {
                        break;
                    }
                    i++;
                }
            } else {
                length++;
            }
        }
        return length;
    }

    private static String truncateAnsi(String value, int maxVisibleLength) {
        StringBuilder out = new StringBuilder();
        int visible = 0;
        for (int i = 0; i < value.length() && visible < maxVisibleLength; i++) {
            char c = value.charAt(i);
            if (c == '\033' && i + 1 < value.length() && value.charAt(i + 1) == '[') {
                int start = i;
                i += 2;
                while (i < value.length()) {
                    char end = value.charAt(i);
                    if (end >= '@' && end <= '~') {
                        break;
                    }
                    i++;
                }
                out.append(value, start, Math.min(i + 1, value.length()));
            } else {
                out.append(c);
                visible++;
            }
        }
        return out.toString();
    }

    private static void renderProgressBlock(
            String summaryLine,
            List<String> completedEpochLines,
            String currentLine,
            String metricsLine
    ) {
        synchronized (PROGRESS_LOCK) {
            if (trainingShutdownInProgress) {
                return;
            }
            List<String> lines = new ArrayList<String>();
            int contentWidth = Math.max(1, progressLineWidth() - 2);
            String side = sideBorderSymbol();
            lines.add(BOLD + BLUE + topBorderSymbol() + " GPT training" + RESET);
            lines.add(side + " " + fitProgressLine(summaryLine, contentWidth));
            if (completedEpochLines != null && !completedEpochLines.isEmpty()) {
                lines.add(side + " " + DIM + "finished epochs" + RESET);
                for (int i = 0; i < completedEpochLines.size(); i++) {
                    lines.add(side + " " + fitProgressLine(completedEpochLines.get(i), contentWidth));
                }
            }
            lines.add(side + " " + fitProgressLine(currentLine == null ? "" : currentLine, contentWidth));
            lines.add(side + " " + fitProgressLine(metricsLine == null ? "" : metricsLine, contentWidth));
            lines.add(GRAY + bottomBorderSymbol() + " autosave on | Ctrl+C saves checkpoint | live dashboard" + RESET);
            StringBuilder out = new StringBuilder();
            if (!progressScreenInitialized) {
                out.append(CLEAR_SCREEN).append(CURSOR_HOME).append(HIDE_CURSOR);
                progressScreenInitialized = true;
            } else if (lastProgressLineLength > 0) {
                out.append('\r');
                if (lastProgressLineLength > 1) {
                    out.append(ANSI).append(lastProgressLineLength - 1).append('A');
                }
            }
            int rows = Math.max(lastProgressLineLength, lines.size());
            for (int i = 0; i < rows; i++) {
                out.append('\r').append(ANSI).append("2K");
                if (i < lines.size()) {
                    out.append(lines.get(i));
                }
                if (i < rows - 1) {
                    out.append('\n');
                }
            }
            System.out.print(out.toString());
            lastProgressLineLength = lines.size();
            System.out.flush();
        }
    }

    private static String spinner(int epoch) {
        if (!unicodeDashboardEnabled()) {
            String[] frames = {"*", "+", "x", "+"};
            return frames[epoch % frames.length];
        }
        String[] frames = {"\u25d0", "\u25d3", "\u25d1", "\u25d2"};
        return frames[epoch % frames.length];
    }
    private static String formatDurationShort(long millis) {
        if (millis < 0L) {
            return "n/a";
        }
        long totalSeconds = Math.max(0L, millis / 1000L);
        long hours = totalSeconds / 3600L;
        long minutes = (totalSeconds % 3600L) / 60L;
        long seconds = totalSeconds % 60L;
        if (hours > 0L) {
            return String.format("%dh%02dm", hours, minutes);
        }
        if (minutes > 0L) {
            return String.format("%dm%02ds", minutes, seconds);
        }
        return seconds + "s";
    }
    private static String formatDuration(long millis) {
        long totalSeconds = Math.max(0L, millis / 1000L);
        long hours = totalSeconds / 3600L;
        long minutes = (totalSeconds % 3600L) / 60L;
        long seconds = totalSeconds % 60L;
        if (hours > 0L) {
            return String.format("%dh%02dm%02ds", hours, minutes, seconds);
        }
        return String.format("%dm%02ds", minutes, seconds);
    }
}








