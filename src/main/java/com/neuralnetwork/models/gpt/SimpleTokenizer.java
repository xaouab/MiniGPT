package com.neuralnetwork.models.gpt;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

final class SimpleTokenizer implements Serializable {
    private static final long serialVersionUID = 1L;

    List<String> tokenize(String text) {
        List<String> tokens = new ArrayList<>();
        StringBuilder current = new StringBuilder();

        for (int i = 0; i < text.length(); i++) {
            char ch = Character.toLowerCase(text.charAt(i));
            if (ch == '<') {
                flush(current, tokens);
                int end = text.indexOf('>', i);
                if (end > i) {
                    tokens.add(text.substring(i, end + 1).toLowerCase());
                    i = end;
                    continue;
                }
            }
            if (Character.isLetterOrDigit(ch) || ch == '\'') {
                current.append(ch);
            } else {
                flush(current, tokens);
                if (!Character.isWhitespace(ch)) {
                    tokens.add(String.valueOf(ch));
                }
            }
        }
        flush(current, tokens);
        return tokens;
    }

    private void flush(StringBuilder current, List<String> tokens) {
        if (current.length() > 0) {
            tokens.add(current.toString());
            current.setLength(0);
        }
    }
}
