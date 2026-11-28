# NeuralNetwork: agent context

Dependency-free Java 8 GPT-style causal language model (Maven). Rewritten from the earlier TypeScript version (removed in this branch).

- Entry: `com.neuralnetwork.Main` (`mvn compile`, `mvn exec:java "-Dexec.args=..."`). See README.md for commands (train, clean-dailydialog, clean-whatsapp, chat API).
- Layout: `activations/`, `layers/` (+ `transformer/`), `math/` (Matrix, Tensor), `models/` (MLP, ConvolutionalMLP, `gpt/`), `optim/` (Adam), `data/` (corpus tools), `api/ChatApiServer`; `web/` is a small Vite/React chat front end.
- NOT in git (by design): `chat.txt` and `src/main/resources/friend-conversations.txt` (private WhatsApp data), `models/*.nngp` (64 MB trained weights), `data/raw/`. Re-create them locally: see README; ask the owner for the weights.
- On a new machine: JDK 8+ and Maven; `web/` needs Bun or Node (`bun install`).
- Windows ownership quirk: Git may report "dubious ownership"; fix with `git config --global --add safe.directory <path>`.
