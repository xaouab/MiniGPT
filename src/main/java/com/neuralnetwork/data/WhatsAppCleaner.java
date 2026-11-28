package com.neuralnetwork.data;

import com.neuralnetwork.models.gpt.GPT;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.time.LocalDate;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public final class WhatsAppCleaner {
    private static final Pattern MESSAGE_PATTERN = Pattern.compile("^\\[(.+?)]\\s*([^:]+):\\s*(.*)$");
    private static final int DEFAULT_CONTEXT_BLOCKS = 8;
    private static final long SESSION_GAP_MINUTES = 360;
    private static final DateTimeFormatter[] TIMESTAMP_FORMATS = {
            DateTimeFormatter.ofPattern("M/d/yy, h:mm:ss a", Locale.US),
            DateTimeFormatter.ofPattern("M/d/yyyy, h:mm:ss a", Locale.US),
            DateTimeFormatter.ofPattern("dd/MM/yy, HH:mm:ss", Locale.US),
            DateTimeFormatter.ofPattern("dd/MM/yyyy, HH:mm:ss", Locale.US)
    };

    private WhatsAppCleaner() {
    }

    public static int clean(File input, File output, String friendSpeaker) {
        return clean(input, output, friendSpeaker, DEFAULT_CONTEXT_BLOCKS);
    }

    public static int clean(File input, File output, String friendSpeaker, int contextBlocks) {
        List<MessageBlock> blocks = parse(input);
        List<String> examples = new ArrayList<String>();

        for (int i = 1; i < blocks.size(); i++) {
            MessageBlock current = blocks.get(i);
            MessageBlock previous = blocks.get(i - 1);
            if (sameSpeaker(current.speaker, friendSpeaker)
                    && !sameSpeaker(previous.speaker, friendSpeaker)
                    && sameSession(previous, current)) {
                String example = buildExample(blocks, i, friendSpeaker, Math.max(1, contextBlocks));
                if (example.length() > 0) {
                    examples.add(example);
                }
            }
        }

        writeLines(output, examples);
        return examples.size();
    }

    private static List<MessageBlock> parse(File input) {
        List<MessageBlock> blocks = new ArrayList<MessageBlock>();
        BufferedReader reader = null;
        try {
            reader = new BufferedReader(new InputStreamReader(new FileInputStream(input), "UTF-8"));
            String line;
            MessageBlock current = null;
            while ((line = reader.readLine()) != null) {
                line = normalizeEncoding(line).trim();
                if (line.length() == 0 || isSystemLine(line)) {
                    continue;
                }

                Matcher matcher = MESSAGE_PATTERN.matcher(line);
                if (matcher.matches()) {
                    LocalDateTime timestamp = parseTimestamp(matcher.group(1).trim());
                    String speaker = matcher.group(2).trim();
                    String text = normalizeText(matcher.group(3));
                    if (shouldSkipMessage(text)) {
                        current = null;
                        continue;
                    }
                    if (current != null && sameSpeaker(current.speaker, speaker)
                            && sameSession(current.timestamp, timestamp)) {
                        current.text = current.text + " " + text;
                    } else {
                        current = new MessageBlock(speaker, text, timestamp);
                        blocks.add(current);
                    }
                } else if (current != null) {
                    String text = normalizeText(line);
                    if (!shouldSkipMessage(text)) {
                        current.text = current.text + " " + text;
                    }
                }
            }
        } catch (IOException exception) {
            throw new IllegalStateException("Could not read WhatsApp export " + input.getAbsolutePath(), exception);
        } finally {
            if (reader != null) {
                try {
                    reader.close();
                } catch (IOException ignored) {
                }
            }
        }
        return blocks;
    }

    private static String buildExample(List<MessageBlock> blocks, int currentIndex, String friendSpeaker, int contextBlocks) {
        int start = currentIndex;
        int included = 0;
        while (start > 0 && included < contextBlocks) {
            MessageBlock previous = blocks.get(start - 1);
            MessageBlock next = blocks.get(start);
            if (!sameSession(previous, next)) {
                break;
            }
            start--;
            included++;
        }

        StringBuilder example = new StringBuilder(GPT.SESSION_TOKEN);
        boolean hasUserBeforeTarget = false;
        for (int i = start; i <= currentIndex; i++) {
            MessageBlock block = blocks.get(i);
            String text = normalizeText(block.text);
            if (text.length() == 0) {
                continue;
            }
            if (sameSpeaker(block.speaker, friendSpeaker)) {
                example.append(' ').append(GPT.BOT_TOKEN).append(' ').append(text).append(' ').append(GPT.EOS_TOKEN);
            } else {
                hasUserBeforeTarget = true;
                example.append(' ').append(GPT.USER_TOKEN).append(' ').append(text);
            }
        }

        MessageBlock target = blocks.get(currentIndex);
        if (!hasUserBeforeTarget || !sameSpeaker(target.speaker, friendSpeaker)) {
            return "";
        }
        return example.toString();
    }

    private static void writeLines(File output, List<String> examples) {
        BufferedWriter writer = null;
        try {
            File parent = output.getParentFile();
            if (parent != null && !parent.exists() && !parent.mkdirs()) {
                throw new IOException("Could not create directory " + parent.getAbsolutePath());
            }
            writer = new BufferedWriter(new OutputStreamWriter(new FileOutputStream(output), "UTF-8"));
            for (String example : examples) {
                writer.write(example);
                writer.newLine();
            }
        } catch (IOException exception) {
            throw new IllegalStateException("Could not write cleaned corpus " + output.getAbsolutePath(), exception);
        } finally {
            if (writer != null) {
                try {
                    writer.close();
                } catch (IOException ignored) {
                }
            }
        }
    }

    private static String normalizeText(String text) {
        String normalized = normalizeEncoding(text);
        normalized = normalized.replaceAll("https?://\\S+", " ");
        normalized = normalized.replaceAll("\\s+", " ");
        return normalized.trim();
    }

    private static String normalizeEncoding(String text) {
        String normalized = text;
        if (normalized.indexOf('Ã') >= 0 || normalized.indexOf('â') >= 0 || normalized.indexOf('ð') >= 0) {
            normalized = new String(normalized.getBytes(StandardCharsets.ISO_8859_1), StandardCharsets.UTF_8);
        }
        return normalized
                .replace("â€™", "'")
                .replace("’", "'")
                .replace("â€œ", "\"")
                .replace("â€", "\"")
                .replace("“", "\"")
                .replace("”", "\"")
                .replace("â€¦", "...")
                .replace("…", "...")
                .replace("Ã‡", "C")
                .replace("Ã§", "c")
                .replace("Ã©", "e")
                .replace("Ã¨", "e")
                .replace("Ãª", "e")
                .replace("Ã´", "o")
                .replace("Ã¢", "a")
                .replace("Ã ", "a")
                .replace("Ã¹", "u")
                .replace("Ã®", "i")
                .replace("Ç", "C")
                .replace("ç", "c")
                .replace("é", "e")
                .replace("è", "e")
                .replace("ê", "e")
                .replace("ô", "o")
                .replace("â", "a")
                .replace("à", "a")
                .replace("ù", "u")
                .replace("î", "i")
                .replace("Â", "")
                .replaceAll("[^\\x00-\\x7F]", " ")
                .replaceAll("[\\p{Cntrl}&&[^\\r\\n\\t]]", "");
    }

    private static boolean isSystemLine(String line) {
        String lower = line.toLowerCase();
        return lower.contains("messages and calls are end-to-end encrypted")
                || lower.contains("missed voice call")
                || lower.contains("missed video call")
                || lower.contains("this message was deleted");
    }

    private static boolean shouldSkipMessage(String text) {
        String lower = text.toLowerCase();
        return lower.length() == 0
                || lower.contains("<media omitted>")
                || lower.contains("image omitted")
                || lower.contains("video omitted")
                || lower.contains("sticker omitted")
                || lower.contains("audio omitted")
                || lower.contains("document omitted")
                || lower.contains("this message was deleted");
    }

    private static boolean sameSpeaker(String a, String b) {
        return a != null && b != null && a.trim().equalsIgnoreCase(b.trim());
    }

    private static boolean sameSession(MessageBlock a, MessageBlock b) {
        return sameSession(a.timestamp, b.timestamp);
    }

    private static boolean sameSession(LocalDateTime a, LocalDateTime b) {
        if (a == null || b == null) {
            return true;
        }
        LocalDate dayA = a.toLocalDate();
        LocalDate dayB = b.toLocalDate();
        if (!dayA.equals(dayB)) {
            return false;
        }
        long minutes = java.time.Duration.between(a, b).toMinutes();
        return Math.abs(minutes) <= SESSION_GAP_MINUTES;
    }

    private static LocalDateTime parseTimestamp(String raw) {
        for (DateTimeFormatter formatter : TIMESTAMP_FORMATS) {
            try {
                return LocalDateTime.parse(raw, formatter);
            } catch (DateTimeParseException ignored) {
            }
        }
        return null;
    }

    private static final class MessageBlock {
        private final String speaker;
        private final LocalDateTime timestamp;
        private String text;

        private MessageBlock(String speaker, String text, LocalDateTime timestamp) {
            this.speaker = speaker;
            this.text = text;
            this.timestamp = timestamp;
        }
    }
}
