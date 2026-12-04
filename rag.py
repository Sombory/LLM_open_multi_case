"""Base de conocimiento mínima: chunks de archivos .md + búsqueda por similitud (sin vector DB).

Embeddings por defecto: multilingual-e5-small (liviano, multilingüe). Si no está disponible,
usa TF-IDF (scikit-learn) para que corra offline. Para producción: OpenSearch / Bedrock Knowledge Bases.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

DEFAULT_EMBEDDER = "intfloat/multilingual-e5-small"
# Alternativas: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "BAAI/bge-m3" (más pesado)


class KnowledgeBase:
    def __init__(self, docs_dir: str | Path, embedder: str | None = DEFAULT_EMBEDDER, k: int = 3):
        self.k, self.chunks = k, []
        for f in sorted(Path(docs_dir).glob("*.md")):
            for part in re.split(r"\n(?=## )", f.read_text(encoding="utf-8")):   # 1 chunk por sección
                if part.strip():
                    self.chunks.append({"fuente": f.name, "texto": part.strip()})
        texts = [c["texto"] for c in self.chunks]
        try:
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(embedder)
            self._emb = self._st.encode([f"passage: {t}" for t in texts], normalize_embeddings=True)
            self._q = lambda q: self._st.encode([f"query: {q}"], normalize_embeddings=True)
        except Exception:  # sin red / sin librería -> TF-IDF
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._vec = TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True)
            self._emb = self._vec.fit_transform(texts).toarray()
            self._q = lambda q: self._vec.transform([q]).toarray()

    def search(self, query: str, k: int | None = None) -> list[dict]:
        sims = (self._emb @ self._q(query).T).ravel()
        return [{**self.chunks[i], "score": float(sims[i])} for i in np.argsort(-sims)[: k or self.k]]
