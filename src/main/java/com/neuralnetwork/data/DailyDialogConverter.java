package com.neuralnetwork.data;

import com.neuralnetwork.models.gpt.GPT;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.util.ArrayList;
import java.util.List;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

public final class DailyDialogConverter {
    private DailyDialogConverter() {
    }

    public static int convert(File input, File output, int contextPairs) {
        if (!input.exists()) {
            throw new IllegalArgumentException("DailyDialog input does not exist: " + input.getAbsolutePath());
        }

        int safeContextPairs = Math.max(1, contextPairs);
        File parent = output.getParentFile();
        if (parent != null) {
            parent.mkdirs();
        }

        BufferedWriter writer = null;
        try {
            writer = new BufferedWriter(new OutputStreamWriter(new FileOutputStream(output), "UTF-8"));
            writer.write("# Cleaned DailyDialog chatbot corpus");
            writer.newLine();
            writer.write("# Format: " + GPT.SESSION_TOKEN + " " + GPT.USER_TOKEN + " message "
                    + GPT.BOT_TOKEN + " response " + GPT.EOS_TOKEN);
            writer.newLine();
            writer.write("# Earlier turns are kept as rolling context; training focuses on the final bot reply.");
            writer.newLine();

            if (input.isDirectory()) {
                return convertDirectory(input, writer, safeContextPairs);
            }
            return convertFile(input, writer, safeContextPairs);
        } catch (IOException exception) {
            throw new IllegalStateException("Could not convert DailyDialog data", exception);
        } finally {
            if (writer != null) {
                try {
                    writer.close();
                } catch (IOException ignored) {
                }
            }
        }
    }

    private static int convertDirectory(File directory, BufferedWriter writer, int contextPairs) throws IOException {
        File[] files = directory.listFiles();
        if (files == null) {
            return 0;
        }

        int examples = 0;
        for (int i = 0; i < files.length; i++) {
            File file = files[i];
            if (file.isDirectory()) {
                examples += convertDirectory(file, writer, contextPairs);
            } else {
                examples += convertFile(file, writer, contextPairs);
            }
        }
        return examples;
    }

    private static int convertFile(File file, BufferedWriter writer, int contextPairs) throws IOException {
        String name = file.getName().toLowerCase();
        if (name.endsWith(".zip")) {
            FileInputStream input = null;
            try {
                input = new FileInputStream(file);
                return convertZip(input, writer, contextPairs);
            } finally {
                if (input != null) {
                    input.close();
                }
            }
        }

        if (isDialogTextFile(name)) {
            FileInputStream input = null;
            try {
                input = new FileInputStream(file);
                return convertDialogStream(input, writer, contextPairs);
            } finally {
                if (input != null) {
                    input.close();
                }
            }
        }
        return 0;
    }

    private static int convertZip(InputStream input, BufferedWriter writer, int contextPairs) throws IOException {
        ZipInputStream zip = new ZipInputStream(input);
        int examples = 0;
        try {
            ZipEntry entry;
            while ((entry = zip.getNextEntry()) != null) {
                String name = new File(entry.getName()).getName().toLowerCase();
                if (!entry.isDirectory() && isDialogTextFile(name)) {
                    examples += convertDialogStream(zip, writer, contextPairs);
                }
                zip.closeEntry();
            }
        } finally {
            zip.close();
        }
        return examples;
    }

    private static boolean isDialogTextFile(String name) {
        return name.startsWith("dialogues_")
                && name.endsWith(".txt")
                && !name.contains("_act_")
                && !name.contains("_emotion_");
    }

    private static int convertDialogStream(InputStream input, BufferedWriter writer, int contextPairs) throws IOException {
        BufferedReader reader = new BufferedReader(new InputStreamReader(input, "UTF-8"));
        int examples = 0;
        String line;
        while ((line = reader.readLine()) != null) {
            List<String> utterances = parseUtterances(line);
            examples += writeDialogExamples(utterances, writer, contextPairs);
        }
        return examples;
    }

    private static List<String> parseUtterances(String line) {
        List<String> utterances = new ArrayList<String>();
        String[] parts = line.split("__eou__");
        for (int i = 0; i < parts.length; i++) {
            String cleaned = cleanUtterance(parts[i]);
            if (cleaned.length() > 0) {
                utterances.add(cleaned);
            }
        }
        return utterances;
    }

    private static int writeDialogExamples(List<String> utterances, BufferedWriter writer, int contextPairs) throws IOException {
        int examples = 0;
        for (int responseIndex = 1; responseIndex < utterances.size(); responseIndex += 2) {
            int responsePair = responseIndex / 2;
            int firstPair = Math.max(0, responsePair - contextPairs + 1);

            StringBuilder line = new StringBuilder();
            line.append(GPT.SESSION_TOKEN);
            for (int pair = firstPair; pair <= responsePair; pair++) {
                int userIndex = pair * 2;
                int botIndex = userIndex + 1;
                if (botIndex >= utterances.size()) {
                    break;
                }

                line.append(' ')
                        .append(GPT.USER_TOKEN)
                        .append(' ')
                        .append(utterances.get(userIndex))
                        .append(' ')
                        .append(GPT.BOT_TOKEN)
                        .append(' ')
                        .append(utterances.get(botIndex))
                        .append(' ')
                        .append(GPT.EOS_TOKEN);
            }

            writer.write(line.toString());
            writer.newLine();
            examples++;
        }
        return examples;
    }

    private static String cleanUtterance(String value) {
        String text = value
                .replace('\u2018', '\'')
                .replace('\u2019', '\'')
                .replace('\u201c', '"')
                .replace('\u201d', '"')
                .replace('\u2013', '-')
                .replace('\u2014', '-')
                .replace('\u00a0', ' ');

        StringBuilder ascii = new StringBuilder();
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c >= 32 && c < 127) {
                ascii.append(c);
            } else if (Character.isWhitespace(c)) {
                ascii.append(' ');
            }
        }

        text = ascii.toString();
        text = text.replaceAll("\\s+", " ").trim();
        text = text.replaceAll("\\s+'\\s+", "'");
        text = text.replaceAll("\\s+([,.!?;:])", "$1");
        text = text.replaceAll("([,.!?;:])(?=\\S)", "$1 ");
        text = text.replaceAll("\\s+", " ").trim();
        return text;
    }
}
