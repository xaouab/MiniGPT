import React, { useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { AnimatePresence, motion } from "framer-motion";
import { Send, Sparkles } from "lucide-react";
import "./styles.css";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8080";

function App() {
  const [messages, setMessages] = useState([
    { role: "bot", text: "salam, send me something." },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const inputRef = useRef(null);

  const canSend = useMemo(() => input.trim().length > 0 && !loading, [input, loading]);

  async function sendMessage(event) {
    event.preventDefault();
    if (!canSend) return;

    const text = input.trim();
    setInput("");
    setMessages((items) => [...items, { role: "user", text }]);
    setLoading(true);

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          temperature: 0.65,
          topK: 30,
          maxTokens: 64,
        }),
      });
      const data = await response.json();
      setMessages((items) => [
        ...items,
        { role: "bot", text: data.reply || "hmm, ma fhemtch." },
      ]);
    } catch (error) {
      setMessages((items) => [
        ...items,
        { role: "bot", text: "api ma jawbatch. check wach server khdam." },
      ]);
    } finally {
      setLoading(false);
      window.setTimeout(() => inputRef.current?.focus(), 0);
    }
  }

  return (
    <main className="shell">
      <section className="chat">
        <header className="topbar">
          <div className="avatar">
            <Sparkles size={18} />
          </div>
          <div>
            <h1>Friend Chatbot</h1>
            <p>local mini GPT</p>
          </div>
        </header>

        <div className="messages">
          <AnimatePresence initial={false}>
            {messages.map((message, index) => (
              <motion.div
                key={`${message.role}-${index}-${message.text}`}
                className={`row ${message.role}`}
                initial={{ opacity: 0, y: 12, scale: 0.98 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={{ opacity: 0, y: -8 }}
                transition={{ duration: 0.18, ease: "easeOut" }}
              >
                <div className="bubble">{message.text}</div>
              </motion.div>
            ))}
            {loading && (
              <motion.div
                className="row bot"
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
              >
                <div className="bubble typing">
                  <span />
                  <span />
                  <span />
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        <form className="composer" onSubmit={sendMessage}>
          <input
            ref={inputRef}
            value={input}
            onChange={(event) => setInput(event.target.value)}
            placeholder="type a message..."
            autoComplete="off"
          />
          <button type="submit" disabled={!canSend} aria-label="Send message">
            <Send size={18} />
          </button>
        </form>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);
