# NeuralNetwork

This repository is now a small, dependency-free Java implementation of a GPT-style causal language model.

It includes:

- generic dense MLP building blocks
- generic convolutional MLP building blocks
- token and position embeddings
- repeated transformer blocks with separate parameters
- row-wise layer normalization
- causal multi-head self-attention
- GELU feed-forward networks
- softmax cross-entropy training
- Adam updates for attention, feed-forward, layer norm, output head, and embeddings

Build with Maven:

```powershell
mvn compile
```

Download the DailyDialog raw zips into `data/raw/dailydialog`, then clean them into the repo training format:

```powershell
mkdir data\raw\dailydialog
Invoke-WebRequest "https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/train.zip" -OutFile data\raw\dailydialog\train.zip
Invoke-WebRequest "https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/validation.zip" -OutFile data\raw\dailydialog\validation.zip
Invoke-WebRequest "https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/test.zip" -OutFile data\raw\dailydialog\test.zip
mvn exec:java "-Dexec.args=clean-dailydialog data/raw/dailydialog src/main/resources/dailydialog-conversations.txt 8"
```

Clean a WhatsApp export into chatbot training examples:

```powershell
mvn exec:java "-Dexec.args=clean-whatsapp chat.txt src/main/resources/friend-conversations.txt assia"
```

The cleaned format uses explicit response tokens:

```text
<user> your message <bot> friend's reply <eos>
```

The cleaner resets context at day boundaries and after long gaps. It keeps a small rolling context window from the same session, so the model sees nearby conversation without mixing unrelated days.

Train and export a binary model archive:

```powershell
mvn exec:java "-Dexec.args=train 30 src/main/resources/dailydialog-conversations.txt target/models/dailydialog-chatbot.nngp"
```

Training uses mini-batches by default. The current default is batch size `8`, chosen because the local benchmark was fastest at `8` on a 20-example DailyDialog slice:

```text
batch  1 | 4.23 ex/s
batch  2 | 4.67 ex/s
batch  4 | 4.93 ex/s
batch  8 | 5.25 ex/s
batch 16 | 5.23 ex/s
```

To choose a batch size manually, pass it as the fifth training argument:

```powershell
mvn exec:java "-Dexec.args=train 30 src/main/resources/dailydialog-conversations.txt target/models/dailydialog-chatbot.nngp 0 8"
```

The `0` keeps the full corpus per epoch; the final `8` is the batch size. You can rerun the batch benchmark on your machine:

```powershell
mvn exec:java "-Dnn.threads=8" "-Dexec.args=benchmark-batch src/main/resources/dailydialog-conversations.txt 20"
```

Large matrix and output-head operations run on multiple CPU threads by default. The default is one fewer than your available CPU core count. The math threads are prestarted once, stay waiting for work, and each large operation is split into at most one chunk per worker. Small operations stay single-threaded to avoid thread overhead. To choose the number yourself:

```powershell
mvn exec:java "-Dnn.threads=8" "-Dexec.args=train 30 src/main/resources/dailydialog-conversations.txt target/models/dailydialog-chatbot.nngp"
```

Set `-Dnn.threads=1` to force single-threaded math. You can also tune when parallelism starts with `-Dnn.parallelMinOps=300000`; lower values parallelize smaller operations but can add overhead.

Training writes restartable checkpoints to the same model file. During each save it writes `target/models/dailydialog-chatbot.nngp.tmp`, copies the previous model to `target/models/dailydialog-chatbot.nngp.bak`, then replaces the main file. It autosaves about once per minute, and it also tries to save when you press `Ctrl+C` in a normal terminal. If the main model is damaged but `.tmp` or `.bak` is readable, loading automatically falls back to that valid copy. If all copies are damaged, training moves the corrupt main archive to a `.corrupt-...` file before starting fresh so the broken file is not silently overwritten. If the model file already exists and contains an interrupted checkpoint, running the exact same command resumes from the saved epoch/example and restores the finished-epoch dashboard history:

```powershell
mvn exec:java "-Dexec.args=train 30 src/main/resources/dailydialog-conversations.txt target/models/dailydialog-chatbot.nngp"
```

For testing or more frequent checkpoints, lower the autosave interval:

```powershell
mvn exec:java "-Dnn.checkpointSeconds=10" "-Dexec.args=train 30 src/main/resources/dailydialog-conversations.txt target/models/dailydialog-chatbot.nngp"
```

Set `-Dnn.checkpointSeconds=0` to disable periodic autosave. The final completed save still happens at the end.

Training clears the terminal once before the first live dashboard, then redraws the same dashboard lines in place with ANSI cursor movement. By default it uses ASCII-safe dashboard symbols on non-UTF-8 Windows consoles, while keeping ANSI colors:

```text
+- GPT training
| Training [##############--------------]  50.0% | epoch 6/30 | learned 454125/2724750 | eta 3h44m
| finished epochs
| DONE E1 | 90825 ex | avg 7.80 | prev n/a | delta n/a | 12.1/s | 2h05m
| DONE E2 | 90825 ex | avg 7.33 | prev 7.80 | delta -0.47 | 12.3/s | 2h03m
| DONE E3 | 90825 ex | avg 7.12 | prev 7.33 | delta -0.21 | 12.4/s | 2h02m
| DONE E4 | 90825 ex | avg 6.95 | prev 7.12 | delta -0.17 | 12.2/s | 2h04m
| DONE E5 | 90825 ex | avg 6.81 | prev 6.95 | delta -0.14 | 12.5/s | 2h01m
| * Epoch 6 [##############--------------]  50.0% | example 45412/90825 | elapsed 1h02m
| loss avg 6.72 | last 6.51 | delta -0.09 | speed 12.3 ex/s
+- autosave on | Ctrl+C saves checkpoint | live dashboard
```

If your terminal is set to UTF-8 and you want filled block bars and box drawing, opt in with `-Dnn.unicode=true`. In Windows PowerShell, switch the console to UTF-8 first:

```powershell
chcp 65001
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$OutputEncoding = [System.Text.UTF8Encoding]::new()
mvn exec:java "-Dnn.threads=8" "-Dnn.unicode=true" "-Dnn.progressWidth=110" "-Dexec.args=train 30 src/main/resources/dailydialog-conversations.txt target/models/dailydialog-chatbot.nngp"
```

The full training ETA is based on the requested maximum epoch count, so early stopping can finish before it reaches 100%. The epoch bar resets at the start of each epoch. `avg` is the current epoch average loss, `last` is the latest batch loss, and `delta` compares the current epoch average to the previous finished epoch. The live `ex/s` value is a recent smoothed rate from examples already applied to the model, so it does not start with a fake high number from a tiny startup interval. If your terminal is narrow or wide, override the display cap with `-Dnn.progressWidth=110` or `NN_PROGRESS_WIDTH=110`.
That trains on the full corpus each epoch. For a quick smoke test, pass a fourth training argument to limit shuffled examples per epoch:

```powershell
mvn exec:java "-Dexec.args=train 1 src/main/resources/dailydialog-conversations.txt target/models/smoke.nngp 100 8"
```

The archive contains a binary model payload plus metadata such as architecture version, vocabulary size, context length, embedding size, head count, layer count, source corpus, epoch count, and response boundary tokens. Loading checks the architecture metadata before returning the model.

Generate one reply from a saved model:

```powershell
mvn exec:java "-Dexec.args=reply target/models/dailydialog-chatbot.nngp hello how are you"
```

Start the local API:

```powershell
mvn exec:java "-Dexec.args=chat-api target/models/dailydialog-chatbot.nngp 8080"
```

Run the React chatbot UI:

```powershell
cd web
bun install
bun run dev
```

Package a runnable jar:

```powershell
mvn package
java -jar target/neural-network-1.0.0.jar
```

No third-party runtime libraries are required.

Package layout:

- `com.neuralnetwork.activations`: reusable activation functions
- `com.neuralnetwork.layers`: dense, activation, normalization, convolution, flattening, and feed-forward layers
- `com.neuralnetwork.layers.transformer`: transformer attention and block implementations
- `com.neuralnetwork.models`: reusable MLP and convolutional MLP wrappers
- `com.neuralnetwork.models.gpt`: GPT-specific vocabulary, embeddings, LM head, and training flow
- `com.neuralnetwork.math` and `com.neuralnetwork.optim`: matrix/tensor helpers and Adam optimizers

Training data lives in:

- `src/main/resources/conversations.txt`: original synthetic Darija/English conversational seed data
- `src/main/resources/friend-conversations.txt`: generated from your WhatsApp export after cleaning
- `src/main/resources/dailydialog-conversations.txt`: generated from DailyDialog after cleaning

The web client calls `http://localhost:8080` by default. Override it with `VITE_API_URL` if the API runs somewhere else.

Example dense MLP:

```java
MultiLayerPerceptron mlp = MultiLayerPerceptron.dense(
        new int[]{4, 16, 2},
        new ReLU(),
        new Random(42L)
);

double loss = mlp.trainMeanSquaredError(
        new double[]{1.0, 0.0, 0.0, 1.0},
        new double[]{0.0, 1.0},
        0.001
);
```

Example convolutional MLP:

```java
ConvolutionalMLP model = new ConvolutionalMLP(
        1,
        28,
        28,
        new ConvSpec[]{
                new ConvSpec(8, 3, 3, 1, 1, new ReLU()),
                new ConvSpec(16, 3, 3, 2, 1, new ReLU())
        },
        new int[]{64, 10},
        new ReLU(),
        new Random(42L)
);
```




