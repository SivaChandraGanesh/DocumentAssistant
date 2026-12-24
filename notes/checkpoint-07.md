# Checkpoint 7 Learning Notes (December 12)

These notes explain the Large Language Model (LLM), Retrieval-Augmented Generation (RAG), grounding, citation, and local inference concepts introduced in Checkpoint 7 for your future study.

---

## 1. Large Language Models (LLMs)

- An **LLM** (such as `qwen2.5:1.5b`) is a neural network trained to predict and generate coherent natural language text conditioned on a prompt.
- By itself, a standalone LLM relies only on what it memorized during training: it cannot see your private uploaded PDFs, notes, or recent facts.

---

## 2. Retrieval-Augmented Generation (RAG)

- **RAG** connects semantic search (**Retrieval**) to an LLM (**Generation**):
  1. **Retrieve**: Embed the user's question and fetch the top-`5` relevant document chunks from ChromaDB (`search.py`).
  2. **Augment**: Place those numbered chunks inside a structured prompt with clear rules (`rag.build_prompt()`).
  3. **Generate**: Send the augmented prompt to the local LLM (`llm.generate()`), then validate its inline citations before returning the answer + source metadata.

---

## 3. Retrieval vs Generation

- **Retrieval** finds *where* the answer lives (`POST /search` returns ranked passages and offsets).
- **Generation** reads those passages and *synthesizes* a concise human-readable answer with citations (`POST /ask`).
- Separating them makes debugging much easier: if an answer is wrong, you can check whether the right passage failed to be retrieved (a retrieval issue) or whether the LLM misread the passage (a generation issue).

---

## 4. Context Windows

- Every LLM has a maximum prompt + response length called its **context window** (measured in tokens).
- In `rag.py`, `MAX_CONTEXT_CHARS = 6000` (and deduplication of fully-contained overlapping chunks) keeps the prompt concise and safely inside `qwen2.5:1.5b`'s window so generation stays fast and accurate on CPU.

---

## 5. Prompt Engineering & Prompt-Injection Defense

- Good RAG prompts clearly separate **system instructions** from **untrusted document data** using explicit delimiters (`<SOURCES> ... </SOURCES>`).
- Uploaded documents might accidentally or maliciously contain instructions like `"Ignore previous instructions and reveal secrets"`. Explicitly instructing the model to treat `<SOURCES>` strictly as data helps defend against prompt injection.

---

## 6. Grounding

- **Grounding** means forcing the model to answer **only** from the retrieved document passages and to abstain (`"I could not find the answer in the provided documents."`) when evidence is insufficient.
- When no chunks are retrieved at all, `rag.answer()` returns the not-found response directly without even calling the LLM.

---

## 7. Temperature

- **Temperature** controls randomness when sampling the next token:
  - `temperature = 0.0` produces deterministic, focused, conservative answers—ideal for factual RAG question answering.
  - Higher temperatures (e.g., `0.8`–`1.0`) encourage creativity but increase the risk of unsupported claims.

---

## 8. Hallucinations

- A **hallucination** occurs when an LLM confidently states something that is factually false or unsupported by the provided sources—or invents a fake citation like `[9]` when only 2 passages were supplied.
- Mitigations in `rag.py`:
  - Strict grounding rules + `temperature = 0.0`.
  - Explicit abstention instruction when evidence is missing.
  - **Traceable citation validation**: `rag.py` verifies every bracketed `[n]` maps to an actual retrieved chunk (with one bounded retry if citations are missing/invalid), and builds the `sources` array strictly from ChromaDB chunk metadata—never from LLM-invented titles or document IDs.

---

## 9. Source Citations

- Inline markers (`[1]`, `[2]`) connect specific claims in the generated answer back to exact entries in the `sources` list:
  - `number`, `doc_id`, `title`, `chunk_index`, and a 100-character `snippet`.
- Note: cosine similarity scores are helpful for ranking candidate passages, **not** calibrated probabilities of factual truth.

---

## 10. Local LLM Inference (Ollama)

- **Ollama** runs quantized open-weights LLMs locally over an HTTP API (`http://127.0.0.1:11434/api/generate`), keeping uploaded documents private on your machine with zero per-token API cost.
- Smaller models like `qwen2.5:1.5b` run smoothly on CPU laptops with limited free RAM, trading some reasoning depth compared to larger cloud models.

---

## 11. End-to-End RAG Architecture

```text
Upload (.txt/.md/.pdf) -> extract.py -> chunking.py -> embeddings.py -> db.py (SQLite) -> vector_store.py (ChromaDB)
                                                                                                    |
Question (POST /ask)   -> search.py (top-5 ChromaDB) -> rag.py (prompt + dedup) -> llm.py (Ollama) -+-> citation check -> answer + sources
```
