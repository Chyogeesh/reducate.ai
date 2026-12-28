"""On-device question answering over one PDF, with page citations."""
import argparse, math, re
from collections import Counter

import numpy as np
import ollama
from pypdf import PdfReader

LLM = "qwen2.5:1.5b"          # 1.5B parameters, under the 4B limit
EMBED = "nomic-embed-text"
REFUSAL = "Not found in the document."


def load_chunks(path, size=180, overlap=40):
    """Split each page into overlapping word windows, so every chunk has one page number."""
    chunks = []
    for page_no, page in enumerate(PdfReader(path).pages, 1):
        words = (page.extract_text() or "").split()
        for i in range(0, len(words), size - overlap):
            chunks.append({"page": page_no, "text": " ".join(words[i:i + size])})
            if i + size >= len(words):
                break
    return chunks


def embed(texts, prefix):
    out = []
    for i in range(0, len(texts), 32):
        batch = [prefix + t for t in texts[i:i + 32]]
        out += ollama.embed(model=EMBED, input=batch)["embeddings"]
    v = np.array(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Assistant:
    def __init__(self, pdf, mode="vector", k=4):
        self.mode, self.k = mode, k
        self.chunks = load_chunks(pdf)
        if not self.chunks:
            raise SystemExit("No text found. Use a text PDF, not a scanned one.")
        self.vectors = embed([c["text"] for c in self.chunks], "search_document: ")
        self.tf = [Counter(tokens(c["text"])) for c in self.chunks]
        self.df = Counter(w for t in self.tf for w in t)
        self.avg = sum(sum(t.values()) for t in self.tf) / len(self.tf)

    def bm25(self, question):
        n, scores = len(self.tf), np.zeros(len(self.tf))
        for w in set(tokens(question)):
            if w not in self.df:
                continue
            idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
            for i, t in enumerate(self.tf):
                f = t[w]
                norm = 1.5 * (0.25 + 0.75 * sum(t.values()) / self.avg)
                scores[i] += idf * f * 2.5 / (f + norm)
        return scores

    def retrieve(self, question):
        sims = self.vectors @ embed([question], "search_query: ")[0]
        order = np.argsort(-sims)
        if self.mode == "hybrid":  # reciprocal rank fusion of meaning and keyword ranks
            fused = np.zeros(len(sims))
            for ranking in (order, np.argsort(-self.bm25(question))):
                fused[ranking] += 1 / (60 + np.arange(len(sims)))
            order = np.argsort(-fused)
        return [self.chunks[i] for i in order[:self.k]]

    def ask(self, question):
        hits = self.retrieve(question)
        context = "\n\n".join(f"[Page {h['page']}] {h['text']}" for h in hits)
        system = ("Answer only from the context. Be brief and cite pages like (Page 3). "
                  f"If the context does not contain the answer, reply exactly: {REFUSAL}")
        reply = ollama.chat(
            model=LLM,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
            options={"temperature": 0, "num_ctx": 4096},
        )
        return reply["message"]["content"].strip(), hits


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pdf")
    p.add_argument("--mode", choices=["vector", "hybrid"], default="vector")
    args = p.parse_args()
    print("Indexing...")
    bot = Assistant(args.pdf, args.mode)
    print("Ready. Press Enter on an empty line to quit.")
    while q := input("\nQuestion: ").strip():
        answer, hits = bot.ask(q)
        print(f"\n{answer}\n\nPassages used:")
        for h in hits:
            print(f"  Page {h['page']}: {h['text'][:200]}...")
