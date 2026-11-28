package com.neuralnetwork.data;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.List;

public final class ConversationCorpus {
    private ConversationCorpus() {
    }

    public static String[] load() {
        InputStream stream = ConversationCorpus.class.getResourceAsStream("/conversations.txt");
        if (stream == null) {
            return Salutations.VALUES;
        }

        List<String> lines = new ArrayList<String>();
        BufferedReader reader = null;
        try {
            reader = new BufferedReader(new InputStreamReader(stream, "UTF-8"));
            String line;
            while ((line = reader.readLine()) != null) {
                line = line.trim();
                if (line.length() > 0 && !line.startsWith("#")) {
                    lines.add(line);
                }
            }
        } catch (IOException exception) {
            throw new IllegalStateException("Could not read conversations.txt", exception);
        } finally {
            if (reader != null) {
                try {
                    reader.close();
                } catch (IOException ignored) {
                }
            }
        }

        return lines.toArray(new String[lines.size()]);
    }

    public static String[] load(File file) {
        List<String> lines = new ArrayList<String>();
        BufferedReader reader = null;
        try {
            reader = new BufferedReader(new InputStreamReader(new FileInputStream(file), "UTF-8"));
            String line;
            while ((line = reader.readLine()) != null) {
                line = line.trim();
                if (line.length() > 0 && !line.startsWith("#")) {
                    lines.add(line);
                }
            }
        } catch (IOException exception) {
            throw new IllegalStateException("Could not read corpus " + file.getAbsolutePath(), exception);
        } finally {
            if (reader != null) {
                try {
                    reader.close();
                } catch (IOException ignored) {
                }
            }
        }
        return lines.toArray(new String[lines.size()]);
    }
}
