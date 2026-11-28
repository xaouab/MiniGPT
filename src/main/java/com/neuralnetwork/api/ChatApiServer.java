package com.neuralnetwork.api;

import com.neuralnetwork.models.gpt.GPT;
import com.neuralnetwork.models.gpt.ModelArchive;
import com.neuralnetwork.models.gpt.ModelIO;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpHandler;
import com.sun.net.httpserver.HttpServer;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.Map;

public final class ChatApiServer {
    private final GPT model;
    private final Map<String, String> metadata;

    public ChatApiServer(File modelFile) {
        ModelArchive archive = ModelIO.load(modelFile);
        this.model = archive.model();
        this.metadata = archive.metadata();
    }

    public void start(int port) {
        try {
            HttpServer server = HttpServer.create(new InetSocketAddress(port), 0);
            server.createContext("/health", new HealthHandler());
            server.createContext("/chat", new ChatHandler());
            server.setExecutor(null);
            server.start();
            System.out.println("Chat API listening on http://localhost:" + port);
        } catch (IOException exception) {
            throw new IllegalStateException("Could not start chat API", exception);
        }
    }

    private final class HealthHandler implements HttpHandler {
        public void handle(HttpExchange exchange) throws IOException {
            if (handleCors(exchange)) {
                return;
            }
            String json = "{\"ok\":true,\"vocabularySize\":" + model.vocabularySize()
                    + ",\"architectureVersion\":\"" + escape(metadata.get("architectureVersion")) + "\"}";
            writeJson(exchange, 200, json);
        }
    }

    private final class ChatHandler implements HttpHandler {
        public void handle(HttpExchange exchange) throws IOException {
            if (handleCors(exchange)) {
                return;
            }
            if (!"POST".equalsIgnoreCase(exchange.getRequestMethod())) {
                writeJson(exchange, 405, "{\"error\":\"POST required\"}");
                return;
            }

            String body = readBody(exchange);
            String message = jsonString(body, "message");
            if (message == null || message.trim().length() == 0) {
                writeJson(exchange, 400, "{\"error\":\"message is required\"}");
                return;
            }
            double temperature = jsonDouble(body, "temperature", 0.65);
            int topK = jsonInt(body, "topK", 30);
            int maxTokens = jsonInt(body, "maxTokens", 60);
            String reply = model.generateResponse(message, maxTokens, temperature, topK);
            if (reply.length() == 0) {
                reply = model.generate(message, Math.min(maxTokens, 24), temperature, topK);
            }

            writeJson(exchange, 200, "{\"reply\":\"" + escape(reply) + "\"}");
        }
    }

    private boolean handleCors(HttpExchange exchange) throws IOException {
        exchange.getResponseHeaders().add("Access-Control-Allow-Origin", "*");
        exchange.getResponseHeaders().add("Access-Control-Allow-Methods", "GET,POST,OPTIONS");
        exchange.getResponseHeaders().add("Access-Control-Allow-Headers", "Content-Type");
        if ("OPTIONS".equalsIgnoreCase(exchange.getRequestMethod())) {
            exchange.sendResponseHeaders(204, -1);
            exchange.close();
            return true;
        }
        return false;
    }

    private String readBody(HttpExchange exchange) throws IOException {
        InputStream input = exchange.getRequestBody();
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        byte[] buffer = new byte[4096];
        int read;
        while ((read = input.read(buffer)) != -1) {
            output.write(buffer, 0, read);
        }
        return new String(output.toByteArray(), StandardCharsets.UTF_8);
    }

    private void writeJson(HttpExchange exchange, int status, String json) throws IOException {
        byte[] bytes = json.getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
        exchange.sendResponseHeaders(status, bytes.length);
        OutputStream output = exchange.getResponseBody();
        output.write(bytes);
        output.close();
    }

    private String jsonString(String json, String key) {
        String pattern = "\"" + key + "\"";
        int keyIndex = json.indexOf(pattern);
        if (keyIndex < 0) {
            return null;
        }
        int colon = json.indexOf(':', keyIndex + pattern.length());
        if (colon < 0) {
            return null;
        }
        int start = json.indexOf('"', colon + 1);
        if (start < 0) {
            return null;
        }
        StringBuilder out = new StringBuilder();
        boolean escaping = false;
        for (int i = start + 1; i < json.length(); i++) {
            char ch = json.charAt(i);
            if (escaping) {
                if (ch == 'n') {
                    out.append('\n');
                } else if (ch == 't') {
                    out.append('\t');
                } else {
                    out.append(ch);
                }
                escaping = false;
            } else if (ch == '\\') {
                escaping = true;
            } else if (ch == '"') {
                return out.toString();
            } else {
                out.append(ch);
            }
        }
        return null;
    }

    private double jsonDouble(String json, String key, double fallback) {
        String raw = jsonNumber(json, key);
        if (raw == null) {
            return fallback;
        }
        try {
            return Double.parseDouble(raw);
        } catch (NumberFormatException exception) {
            return fallback;
        }
    }

    private int jsonInt(String json, String key, int fallback) {
        String raw = jsonNumber(json, key);
        if (raw == null) {
            return fallback;
        }
        try {
            return Integer.parseInt(raw);
        } catch (NumberFormatException exception) {
            return fallback;
        }
    }

    private String jsonNumber(String json, String key) {
        String pattern = "\"" + key + "\"";
        int keyIndex = json.indexOf(pattern);
        if (keyIndex < 0) {
            return null;
        }
        int colon = json.indexOf(':', keyIndex + pattern.length());
        if (colon < 0) {
            return null;
        }
        int start = colon + 1;
        while (start < json.length() && Character.isWhitespace(json.charAt(start))) {
            start++;
        }
        int end = start;
        while (end < json.length()) {
            char ch = json.charAt(end);
            if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+'
                    || ch == '.' || ch == 'e' || ch == 'E') {
                end++;
            } else {
                break;
            }
        }
        return start == end ? null : json.substring(start, end);
    }

    private String escape(String value) {
        if (value == null) {
            return "";
        }
        return value
                .replace("\\", "\\\\")
                .replace("\"", "\\\"")
                .replace("\r", "\\r")
                .replace("\n", "\\n");
    }
}
