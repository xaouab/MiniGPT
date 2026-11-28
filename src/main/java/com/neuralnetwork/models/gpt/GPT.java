package com.neuralnetwork.models.gpt;

import com.neuralnetwork.layers.transformer.TransformerBlock;
import com.neuralnetwork.math.Matrix;
import com.neuralnetwork.math.Parallelism;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

public final class GPT implements Serializable {
    private static final long serialVersionUID = 1L;
    public static final String USER_TOKEN = "<user>";
    public static final String BOT_TOKEN = "<bot>";
    public static final String EOS_TOKEN = "<eos>";
    public static final String SESSION_TOKEN = "<session>";

    private final int maxVocabularySize;
    private final int maxSequenceLength;
    private final int embeddingSize;
    private final int headCount;
    private final int layerCount;
    private final double learningRate;
    private final SimpleTokenizer tokenizer = new SimpleTokenizer();
    private final Map<String, Integer> vocabulary = new HashMap<String, Integer>();
    private final List<String> reverseVocabulary = new ArrayList<String>();
    private final EmbeddingTable embeddings;
    private final TransformerBlock[] blocks;
    private final LanguageModelHead outputHead;
    private transient Random generationRandom = new Random();

    public GPT(
            int maxVocabularySize,
            int maxSequenceLength,
            int embeddingSize,
            int headCount,
            int layerCount,
            double learningRate,
            long seed
    ) {
        if (embeddingSize % headCount != 0) {
            throw new IllegalArgumentException("Embedding size must be divisible by head count.");
        }
        this.maxVocabularySize = maxVocabularySize;
        this.maxSequenceLength = maxSequenceLength;
        this.embeddingSize = embeddingSize;
        this.headCount = headCount;
        this.layerCount = layerCount;
        this.learningRate = learningRate;

        Random random = new Random(seed);
        this.embeddings = new EmbeddingTable(maxVocabularySize, maxSequenceLength, embeddingSize, random);
        this.blocks = new TransformerBlock[layerCount];
        for (int i = 0; i < layerCount; i++) {
            blocks[i] = new TransformerBlock(embeddingSize, headCount, embeddingSize * 4, true, random);
        }
        this.outputHead = new LanguageModelHead(embeddingSize, maxVocabularySize, random);

        addToken("<unk>");
        addToken(SESSION_TOKEN);
        addToken(USER_TOKEN);
        addToken(BOT_TOKEN);
        addToken(EOS_TOKEN);
    }

    public void observeText(String text) {
        List<String> tokens = tokenizer.tokenize(text);
        for (String token : tokens) {
            ensureToken(token);
        }
    }

    public double learnFromText(String text) {
        return learnFromText(text, false);
    }

    public double learnResponseFromText(String text) {
        return learnFromText(text, true);
    }

    public double accumulateFromText(String text) {
        return learnFromText(text, false, true);
    }

    public double accumulateResponseFromText(String text) {
        return learnFromText(text, true, true);
    }

    public void applyAccumulatedGradients(int examplesInBatch) {
        if (examplesInBatch <= 0) {
            return;
        }
        double gradientScale = 1.0 / examplesInBatch;
        outputHead.applyAccumulatedGradients(learningRate, gradientScale);
        for (int i = blocks.length - 1; i >= 0; i--) {
            blocks[i].applyAccumulatedGradients(learningRate, gradientScale);
        }
        embeddings.applyAccumulatedGradients(learningRate, gradientScale);
    }

    private double learnFromText(String text, boolean responseOnly) {
        return learnFromText(text, responseOnly, false);
    }

    private double learnFromText(String text, boolean responseOnly, boolean accumulateOnly) {
        List<String> tokens = tokenizer.tokenize(text);
        for (String token : tokens) {
            ensureToken(token);
        }
        if (tokens.size() < 2) {
            return 0.0;
        }

        int usableLength = Math.min(tokens.size() - 1, maxSequenceLength);
        int start = Math.max(0, tokens.size() - usableLength - 1);
        int[] inputIds = new int[usableLength];
        int[] targetIds = new int[usableLength];
        for (int i = 0; i < usableLength; i++) {
            inputIds[i] = tokenId(tokens.get(start + i));
            targetIds[i] = tokenId(tokens.get(start + i + 1));
        }

        boolean[] trainPosition = trainPositions(tokens, start, usableLength, responseOnly);
        int[] activePositions = activePositions(trainPosition);
        int trainedPositions = activePositions.length;
        if (trainedPositions == 0) {
            return 0.0;
        }

        int vocabularyCount = vocabularySize();
        double[][] state = transformerState(inputIds);
        double[][] logits = outputHead.logitsAtPositions(state, vocabularyCount, activePositions);
        double[][] logitGradient = new double[trainedPositions][vocabularyCount];
        double[] losses = new double[trainedPositions];

        Parallelism.run(trainedPositions, (long) trainedPositions * vocabularyCount, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int p = startInclusive; p < endExclusive; p++) {
                    int t = activePositions[p];
                    double[] probabilities = Matrix.softmax(logits[p], vocabularyCount);
                    int targetId = targetIds[t];
                    losses[p] = -Math.log(Math.max(probabilities[targetId], 1e-12));
                    for (int token = 0; token < vocabularyCount; token++) {
                        logitGradient[p][token] = probabilities[token];
                    }
                    logitGradient[p][targetId] -= 1.0;
                }
            }
        });

        double loss = 0.0;
        for (int p = 0; p < losses.length; p++) {
            loss += losses[p];
        }

        double normalizer = 1.0 / trainedPositions;
        Parallelism.run(trainedPositions, (long) trainedPositions * vocabularyCount, new Parallelism.RangeTask() {
            public void run(int startInclusive, int endExclusive) {
                for (int p = startInclusive; p < endExclusive; p++) {
                    for (int token = 0; token < vocabularyCount; token++) {
                        logitGradient[p][token] *= normalizer;
                    }
                }
            }
        });

        if (accumulateOnly) {
            backwardAccumulate(logitGradient, activePositions, usableLength);
        } else {
            backward(logitGradient, activePositions, usableLength);
        }
        return loss * normalizer;
    }

    private boolean[] trainPositions(List<String> tokens, int start, int usableLength, boolean responseOnly) {
        boolean[] positions = new boolean[usableLength];
        if (!responseOnly) {
            for (int i = 0; i < usableLength; i++) {
                positions[i] = true;
            }
            return positions;
        }

        int lastBot = -1;
        for (int i = start; i < start + usableLength + 1 && i < tokens.size(); i++) {
            if (BOT_TOKEN.equals(tokens.get(i))) {
                lastBot = i;
            }
        }
        if (lastBot < 0) {
            return positions;
        }

        for (int t = 0; t < usableLength; t++) {
            int targetTokenIndex = start + t + 1;
            if (targetTokenIndex > lastBot) {
                positions[t] = true;
                if (EOS_TOKEN.equals(tokens.get(targetTokenIndex))) {
                    break;
                }
            }
        }
        return positions;
    }

    private int[] activePositions(boolean[] positions) {
        int count = 0;
        for (int i = 0; i < positions.length; i++) {
            if (positions[i]) {
                count++;
            }
        }
        int[] active = new int[count];
        int out = 0;
        for (int i = 0; i < positions.length; i++) {
            if (positions[i]) {
                active[out] = i;
                out++;
            }
        }
        return active;
    }

    public String predictNext(String text) {
        return predictNext(text, 0.65, 24);
    }

    public String predictNext(String text, double temperature, int topK) {
        List<String> tokens = tokenizer.tokenize(text);
        if (tokens.isEmpty()) {
            return text;
        }

        int usableLength = Math.min(tokens.size(), maxSequenceLength);
        int start = tokens.size() - usableLength;
        int[] inputIds = new int[usableLength];
        for (int i = 0; i < usableLength; i++) {
            inputIds[i] = tokenId(tokens.get(start + i));
        }

        double[][] logits = forward(inputIds);
        int sampledToken = sample(logits[usableLength - 1], temperature, topK);
        return text + " " + reverseVocabulary.get(sampledToken);
    }

    public String generate(String prompt, int maxNewTokens, double temperature, int topK) {
        String generated = prompt;
        for (int i = 0; i < maxNewTokens; i++) {
            String next = nextToken(generated, temperature, topK);
            if (EOS_TOKEN.equals(next)) {
                break;
            }
            generated = appendToken(generated, next);
        }
        return generated;
    }

    public String generateResponse(String userMessage, int maxNewTokens, double temperature, int topK) {
        String prompt = SESSION_TOKEN + " " + USER_TOKEN + " " + userMessage + " " + BOT_TOKEN;
        String generated = prompt;
        StringBuilder response = new StringBuilder();
        for (int i = 0; i < maxNewTokens; i++) {
            String next = nextToken(generated, temperature, topK);
            if (EOS_TOKEN.equals(next) || USER_TOKEN.equals(next) || BOT_TOKEN.equals(next)) {
                break;
            }
            generated = appendToken(generated, next);
            if (isPunctuation(next)) {
                response.append(next);
            } else {
                if (response.length() > 0) {
                    response.append(' ');
                }
                response.append(next);
            }
        }
        return response.toString().trim();
    }

    public int vocabularySize() {
        return reverseVocabulary.size();
    }

    public int maxVocabularySize() {
        return maxVocabularySize;
    }

    public int maxSequenceLength() {
        return maxSequenceLength;
    }

    public int embeddingSize() {
        return embeddingSize;
    }

    public int headCount() {
        return headCount;
    }

    public int layerCount() {
        return layerCount;
    }

    public double learningRate() {
        return learningRate;
    }

    public void setGenerationSeed(long seed) {
        generationRandom = new Random(seed);
    }

    private double[][] forward(int[] tokenIds) {
        double[][] state = transformerState(tokenIds);
        return outputHead.logits(state, vocabularySize());
    }

    private double[][] transformerState(int[] tokenIds) {
        if (generationRandom == null) {
            generationRandom = new Random();
        }
        double[][] state = embeddings.forward(tokenIds);
        for (TransformerBlock block : blocks) {
            state = block.forward(state);
        }
        return state;
    }

    private void backward(double[][] logitGradient) {
        double[][] gradient = outputHead.backward(logitGradient, learningRate);
        for (int i = blocks.length - 1; i >= 0; i--) {
            gradient = blocks[i].backward(gradient, learningRate);
        }
        embeddings.backward(gradient, learningRate);
    }

    private void backward(double[][] logitGradient, int[] activePositions, int sequenceLength) {
        double[][] gradient = outputHead.backwardAtPositions(logitGradient, activePositions, sequenceLength, learningRate);
        for (int i = blocks.length - 1; i >= 0; i--) {
            gradient = blocks[i].backward(gradient, learningRate);
        }
        embeddings.backward(gradient, learningRate);
    }

    private void backwardAccumulate(double[][] logitGradient, int[] activePositions, int sequenceLength) {
        double[][] gradient = outputHead.backwardAtPositionsAccumulate(logitGradient, activePositions, sequenceLength);
        for (int i = blocks.length - 1; i >= 0; i--) {
            gradient = blocks[i].backwardAccumulate(gradient);
        }
        embeddings.backwardAccumulate(gradient);
    }

    private void ensureToken(String token) {
        if (!vocabulary.containsKey(token)) {
            addToken(token);
        }
    }

    private void addToken(String token) {
        if (reverseVocabulary.size() >= maxVocabularySize) {
            throw new IllegalStateException("Vocabulary is full. Increase maxVocabularySize.");
        }
        vocabulary.put(token, reverseVocabulary.size());
        reverseVocabulary.add(token);
    }

    private int tokenId(String token) {
        Integer id = vocabulary.get(token);
        return id == null ? 0 : id.intValue();
    }

    private String nextToken(String text, double temperature, int topK) {
        List<String> tokens = tokenizer.tokenize(text);
        if (tokens.isEmpty()) {
            return EOS_TOKEN;
        }
        int usableLength = Math.min(tokens.size(), maxSequenceLength);
        int start = tokens.size() - usableLength;
        int[] inputIds = new int[usableLength];
        for (int i = 0; i < usableLength; i++) {
            inputIds[i] = tokenId(tokens.get(start + i));
        }
        double[][] logits = forward(inputIds);
        return reverseVocabulary.get(sample(logits[usableLength - 1], temperature, topK));
    }

    private int sample(double[] logits, double temperature, int topK) {
        if (generationRandom == null) {
            generationRandom = new Random();
        }
        double safeTemperature = Math.max(temperature, 1e-6);
        int vocabularyCount = vocabularySize();
        int limit = topK <= 0 ? vocabularyCount : Math.min(topK, vocabularyCount);
        int[] candidates = topCandidates(logits, limit, vocabularyCount);
        double max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < candidates.length; i++) {
            max = Math.max(max, logits[candidates[i]] / safeTemperature);
        }
        double sum = 0.0;
        double[] weights = new double[candidates.length];
        for (int i = 0; i < candidates.length; i++) {
            weights[i] = Math.exp((logits[candidates[i]] / safeTemperature) - max);
            sum += weights[i];
        }
        double draw = generationRandom.nextDouble() * sum;
        double cumulative = 0.0;
        for (int i = 0; i < candidates.length; i++) {
            cumulative += weights[i];
            if (draw <= cumulative) {
                return candidates[i];
            }
        }
        return candidates[candidates.length - 1];
    }

    private int[] topCandidates(double[] logits, int limit, int vocabularyCount) {
        int[] candidates = new int[limit];
        double[] scores = new double[limit];
        for (int i = 0; i < limit; i++) {
            candidates[i] = i;
            scores[i] = Double.NEGATIVE_INFINITY;
        }
        for (int token = 0; token < vocabularyCount; token++) {
            double score = logits[token];
            for (int i = 0; i < limit; i++) {
                if (score > scores[i]) {
                    for (int j = limit - 1; j > i; j--) {
                        scores[j] = scores[j - 1];
                        candidates[j] = candidates[j - 1];
                    }
                    scores[i] = score;
                    candidates[i] = token;
                    break;
                }
            }
        }
        return candidates;
    }

    private String appendToken(String text, String token) {
        if (isPunctuation(token)) {
            return text + token;
        }
        return text + " " + token;
    }

    private boolean isPunctuation(String token) {
        return token.length() == 1 && !Character.isLetterOrDigit(token.charAt(0));
    }
}
