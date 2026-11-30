"""Retrieval-Augmented Generation for LoreSmith.

Pipeline: load document -> split into chunks -> embed with Gemini -> store in Chroma -> search.
"""
import hashlib
import io
import math
import os
import re
import time

EMBED_MODEL = os.getenv("LORESMITH_EMBED_MODEL", "gemini-embedding-2")
EMBED_DIM = 768
EMBED_BATCH = 50
SUPPORTED_TYPES = ["txt", "md", "pdf", "docx"]
MAX_FILE_BYTES = 5 * 1024 * 1024


# --------------------------------------------------------------------------
# 1. Document loading
# --------------------------------------------------------------------------
def load_document(name, data):
    """Return the plain text of an uploaded file (txt, md, pdf, or docx)."""
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext in ("txt", "md"):
        return data.decode("utf-8", errors="ignore")
    if ext == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    if ext == "docx":
        import docx

        document = docx.Document(io.BytesIO(data))
        return "\n\n".join(p.text for p in document.paragraphs)
    raise ValueError(f"unsupported file type '.{ext}'")


# --------------------------------------------------------------------------
# 2. Chunking
# --------------------------------------------------------------------------
def chunk_text(text, size=800, overlap=100):
    """Split text into chunks of about `size` characters.

    Paragraphs are kept whole where possible, long paragraphs are split on
    sentence boundaries, and each chunk starts with the tail of the previous one
    (`overlap` characters) so ideas that span a boundary are not lost.
    """
    size = max(100, int(size))
    overlap = max(0, min(int(overlap), size // 2))
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []

    pieces = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            pieces.append(para)
            continue
        buf = ""
        for sent in re.split(r"(?<=[.!?])\s+", para):
            while len(sent) > size:
                if buf:
                    pieces.append(buf)
                    buf = ""
                pieces.append(sent[:size])
                sent = sent[size:]
            if buf and len(buf) + 1 + len(sent) > size:
                pieces.append(buf)
                buf = sent
            else:
                buf = f"{buf} {sent}".strip() if buf else sent
        if buf:
            pieces.append(buf)

    chunks, cur = [], ""
    for piece in pieces:
        if cur and len(cur) + 2 + len(piece) > size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            if " " in tail:
                tail = tail.split(" ", 1)[1]  # do not start mid-word
            cur = f"{tail}\n\n{piece}".strip() if tail else piece
        else:
            cur = f"{cur}\n\n{piece}" if cur else piece
    if cur:
        chunks.append(cur)
    return chunks


# --------------------------------------------------------------------------
# 3. Embeddings (Gemini)
# --------------------------------------------------------------------------
def _normalize(vec):
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class GeminiEmbedder:
    """Embeds text with the Gemini API (free tier)."""

    def __init__(self, api_key, model=EMBED_MODEL):
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model
        # gemini-embedding-2 has no task_type; the task goes into the text instead.
        self.v2 = "embedding-2" in model

    def _call(self, texts, task_type):
        from google.genai import types

        kwargs = {"output_dimensionality": EMBED_DIM}
        if not self.v2:
            kwargs["task_type"] = task_type
        config = types.EmbedContentConfig(**kwargs)
        for attempt in range(3):
            try:
                res = self.client.models.embed_content(model=self.model, contents=texts, config=config)
                return [_normalize(list(e.values)) for e in res.embeddings]
            except Exception as exc:
                if getattr(exc, "code", None) == 429 and attempt < 2:
                    time.sleep(5 * (attempt + 1))  # free-tier rate limit: back off and retry
                    continue
                raise

    def embed_documents(self, texts):
        vectors = []
        for i in range(0, len(texts), EMBED_BATCH):
            batch = texts[i:i + EMBED_BATCH]
            if self.v2:
                batch = [f"title: none | text: {t}" for t in batch]
            vectors += self._call(batch, "RETRIEVAL_DOCUMENT")
        return vectors

    def embed_query(self, text):
        if self.v2:
            text = f"task: search result | query: {text}"
        return self._call([text], "RETRIEVAL_QUERY")[0]


# --------------------------------------------------------------------------
# 4. Vector store (Chroma)
# --------------------------------------------------------------------------
def make_client(path):
    """Persistent Chroma client at `path`, or an in-memory one for ':memory:'."""
    import chromadb

    if path == ":memory:":
        return chromadb.EphemeralClient()
    return chromadb.PersistentClient(path=path)


class KnowledgeBase:
    @staticmethod
    def default_name():
        return "loresmith_" + re.sub(r"[^a-zA-Z0-9]", "_", EMBED_MODEL) + f"_{EMBED_DIM}"

    def __init__(self, client, embedder=None, name=None):
        self.embedder = embedder
        self.name = name or self.default_name()
        self.col = client.get_or_create_collection(self.name, metadata={"hnsw:space": "cosine"})

    def count(self):
        return self.col.count()

    def list_documents(self):
        """Return {file name: number of chunks}."""
        data = self.col.get(include=["metadatas"])
        counts = {}
        for meta in data["metadatas"]:
            counts[meta["source"]] = counts.get(meta["source"], 0) + 1
        return dict(sorted(counts.items()))

    def add_document(self, source, text, chunk_size=800, overlap=100):
        """Chunk, embed and store a document. Re-adding a file replaces the old copy."""
        chunks = chunk_text(text, chunk_size, overlap)
        if not chunks:
            return 0
        if self.embedder is None:
            raise RuntimeError("no embedder configured")
        vectors = self.embedder.embed_documents(chunks)  # embed first so a failure keeps the old copy
        self.delete_document(source)
        prefix = hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]
        self.col.add(
            ids=[f"{prefix}-{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=vectors,
            metadatas=[{"source": source, "chunk": i} for i in range(len(chunks))],
        )
        return len(chunks)

    def delete_document(self, source):
        self.col.delete(where={"source": source})

    def clear(self):
        ids = self.col.get()["ids"]
        if ids:
            self.col.delete(ids=ids)

    def search(self, query, k=4):
        """Return the k most similar chunks: [{text, source, chunk, score}]."""
        total = self.count()
        if not total or not query.strip():
            return []
        if self.embedder is None:
            raise RuntimeError("no embedder configured")
        res = self.col.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=min(int(k), total),
            include=["documents", "metadatas", "distances"],
        )
        return [
            {"text": doc, "source": meta["source"], "chunk": meta["chunk"], "score": round(1 - dist, 3)}
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]
