package com.neuralnetwork.models.gpt;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

public final class ModelArchive {
    private final Map<String, String> metadata;
    private final GPT model;

    ModelArchive(Map<String, String> metadata, GPT model) {
        this.metadata = new LinkedHashMap<String, String>(metadata);
        this.model = model;
    }

    public Map<String, String> metadata() {
        return Collections.unmodifiableMap(metadata);
    }

    public GPT model() {
        return model;
    }
}
