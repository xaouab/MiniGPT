package com.neuralnetwork.models.gpt;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.LinkedHashMap;
import java.util.Map;

public final class ModelIO {
    private static final int MAGIC = 0x4E4E4750;
    private static final int FORMAT_VERSION = 1;
    private static final String ARCHITECTURE_VERSION = "gpt-mini-v1";

    private ModelIO() {
    }

    public static void save(GPT model, File file, Map<String, String> extraMetadata) {
        Map<String, String> metadata = metadataFor(model);
        if (extraMetadata != null) {
            metadata.putAll(extraMetadata);
        }

        File parent = file.getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            throw new IllegalStateException("Could not create directory " + parent.getAbsolutePath());
        }
        File temporary = new File(
                parent == null ? new File(".") : parent,
                file.getName() + ".tmp"
        );
        File backup = new File(
                parent == null ? new File(".") : parent,
                file.getName() + ".bak"
        );
        try {
            if (temporary.exists() && !temporary.delete()) {
                throw new IOException("Could not remove old temporary archive " + temporary.getAbsolutePath());
            }
            writeArchive(model, temporary, metadata);
            if (file.exists()) {
                Files.copy(file.toPath(), backup.toPath(), StandardCopyOption.REPLACE_EXISTING);
            }
            try {
                Files.move(temporary.toPath(), file.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (IOException atomicMoveFailed) {
                Files.move(temporary.toPath(), file.toPath(), StandardCopyOption.REPLACE_EXISTING);
            }
        } catch (IOException exception) {
            throw new IllegalStateException("Could not replace model archive " + file.getAbsolutePath(), exception);
        } finally {
            if (temporary.exists()) {
                temporary.delete();
            }
        }
    }

    private static void writeArchive(GPT model, File file, Map<String, String> metadata) {
        DataOutputStream dataOut = null;
        ObjectOutputStream objectOut = null;
        try {
            dataOut = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(file)));
            dataOut.writeInt(MAGIC);
            dataOut.writeInt(FORMAT_VERSION);
            dataOut.writeInt(metadata.size());
            for (Map.Entry<String, String> entry : metadata.entrySet()) {
                dataOut.writeUTF(entry.getKey());
                dataOut.writeUTF(entry.getValue());
            }
            dataOut.flush();

            objectOut = new ObjectOutputStream(dataOut);
            objectOut.writeObject(model);
            objectOut.flush();
        } catch (IOException exception) {
            throw new IllegalStateException("Could not save model archive " + file.getAbsolutePath(), exception);
        } finally {
            if (objectOut != null) {
                try {
                    objectOut.close();
                } catch (IOException ignored) {
                }
            } else if (dataOut != null) {
                try {
                    dataOut.close();
                } catch (IOException ignored) {
                }
            }
        }
    }

    public static ModelArchive load(File file) {
        RuntimeException primaryFailure = null;
        try {
            return loadDirect(file);
        } catch (RuntimeException exception) {
            primaryFailure = exception;
        }

        File parent = file.getParentFile();
        if (parent == null) {
            parent = new File(".");
        }
        File[] fallbacks = new File[]{
                new File(parent, file.getName() + ".tmp"),
                new File(parent, file.getName() + ".bak")
        };
        for (int i = 0; i < fallbacks.length; i++) {
            File fallback = fallbacks[i];
            if (!fallback.exists()) {
                continue;
            }
            try {
                return loadDirect(fallback);
            } catch (RuntimeException fallbackFailure) {
                primaryFailure.addSuppressed(fallbackFailure);
            }
        }
        throw primaryFailure;
    }

    private static ModelArchive loadDirect(File file) {
        DataInputStream dataIn = null;
        ObjectInputStream objectIn = null;
        try {
            dataIn = new DataInputStream(new BufferedInputStream(new FileInputStream(file)));
            int magic = dataIn.readInt();
            if (magic != MAGIC) {
                throw new IllegalArgumentException("Not a NeuralNetwork GPT model archive.");
            }

            int formatVersion = dataIn.readInt();
            if (formatVersion != FORMAT_VERSION) {
                throw new IllegalArgumentException("Unsupported model archive format version " + formatVersion);
            }

            int metadataSize = dataIn.readInt();
            Map<String, String> metadata = new LinkedHashMap<String, String>();
            for (int i = 0; i < metadataSize; i++) {
                metadata.put(dataIn.readUTF(), dataIn.readUTF());
            }
            validateMetadata(metadata);

            objectIn = new ObjectInputStream(dataIn);
            Object object = objectIn.readObject();
            if (!(object instanceof GPT)) {
                throw new IllegalArgumentException("Archive payload is not a GPT model.");
            }
            return new ModelArchive(metadata, (GPT) object);
        } catch (IOException exception) {
            throw new IllegalStateException("Could not load model archive " + file.getAbsolutePath(), exception);
        } catch (ClassNotFoundException exception) {
            throw new IllegalStateException("Model class is not available for this archive.", exception);
        } finally {
            if (objectIn != null) {
                try {
                    objectIn.close();
                } catch (IOException ignored) {
                }
            } else if (dataIn != null) {
                try {
                    dataIn.close();
                } catch (IOException ignored) {
                }
            }
        }
    }

    private static Map<String, String> metadataFor(GPT model) {
        Map<String, String> metadata = new LinkedHashMap<String, String>();
        metadata.put("formatVersion", String.valueOf(FORMAT_VERSION));
        metadata.put("architectureVersion", ARCHITECTURE_VERSION);
        metadata.put("modelClass", GPT.class.getName());
        metadata.put("maxVocabularySize", String.valueOf(model.maxVocabularySize()));
        metadata.put("vocabularySize", String.valueOf(model.vocabularySize()));
        metadata.put("maxSequenceLength", String.valueOf(model.maxSequenceLength()));
        metadata.put("embeddingSize", String.valueOf(model.embeddingSize()));
        metadata.put("headCount", String.valueOf(model.headCount()));
        metadata.put("layerCount", String.valueOf(model.layerCount()));
        metadata.put("learningRate", String.valueOf(model.learningRate()));
        metadata.put("createdAtEpochMillis", String.valueOf(System.currentTimeMillis()));
        return metadata;
    }

    private static void validateMetadata(Map<String, String> metadata) {
        String architectureVersion = metadata.get("architectureVersion");
        if (!ARCHITECTURE_VERSION.equals(architectureVersion)) {
            throw new IllegalArgumentException("Unsupported architecture version " + architectureVersion);
        }

        String modelClass = metadata.get("modelClass");
        if (!GPT.class.getName().equals(modelClass)) {
            throw new IllegalArgumentException("Unsupported model class " + modelClass);
        }
    }
}
