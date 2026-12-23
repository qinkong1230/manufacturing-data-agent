"""基于 ChromaDB 向量检索、BM25 和 RRF 融合的 RAG 模块。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import io
import math
import re
import time
import uuid
import zlib

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.config import Settings
from openai import OpenAI

from core.data_utils import decode_bytes


def tokenize_mixed(text: str) -> list[str]:
    """Tokenize Chinese (unigrams + bigrams) and English/numeric terms for BM25 & local hashing."""
    text = (text or "").lower()
    tokens: list[str] = []

    # Chinese bigrams & unigrams
    cn_chars = [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]
    tokens.extend(cn_chars)
    for i in range(len(text) - 1):
        a, b = text[i], text[i + 1]
        if "\u4e00" <= a <= "\u9fff" and "\u4e00" <= b <= "\u9fff":
            tokens.append(a + b)

    # English / numeric / identifier tokens
    tokens.extend(re.findall(r"[a-z0-9_]+(?:\.[a-z0-9_]+)?", text))
    return tokens


class LocalHashEmbeddingFunction(EmbeddingFunction):
    """Zero-dependency offline fallback embedding using signed feature hashing."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "local_hash_embedding"

    def get_config(self) -> dict[str, int]:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict) -> "LocalHashEmbeddingFunction":
        return LocalHashEmbeddingFunction(dim=int(config.get("dim", 512)))

    def __call__(self, input: Documents) -> Embeddings:
        vecs: list[list[float]] = []
        for text in input:
            vec = [0.0] * self.dim
            for tok in tokenize_mixed(text):
                h = zlib.crc32(tok.encode("utf-8"))
                idx = h % self.dim
                sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vecs.append([v / norm for v in vec])
        return vecs


class OpenAICompatEmbeddingFunction(EmbeddingFunction):
    """Dense semantic embeddings via any OpenAI-compatible /embeddings endpoint."""

    def __init__(self, api_key: str, base_url: str, model: str, batch_size: int = 32):
        self.api_key = api_key.strip()
        self.base_url = base_url.strip()
        self.model = model.strip()
        self.batch_size = batch_size
        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=30)

    @staticmethod
    def name() -> str:
        return "openai_compat_embedding"

    def get_config(self) -> dict[str, str | int]:
        return {"base_url": self.base_url, "model": self.model, "batch_size": self.batch_size}

    @staticmethod
    def build_from_config(config: dict) -> "OpenAICompatEmbeddingFunction":
        return OpenAICompatEmbeddingFunction(
            api_key="",
            base_url=str(config.get("base_url", "")),
            model=str(config.get("model", "")),
            batch_size=int(config.get("batch_size", 32)),
        )

    def __call__(self, input: Documents) -> Embeddings:
        all_vecs: list[list[float]] = []
        texts = [t if (t and t.strip()) else " " for t in input]
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            resp = self._client.embeddings.create(model=self.model, input=batch)
            # Ensure order matches input indices
            ordered = sorted(resp.data, key=lambda item: item.index)
            all_vecs.extend([list(item.embedding) for item in ordered])
        return all_vecs


class SimpleBM25Index:
    """Lightweight Okapi BM25 scorer over chunked documents."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize_mixed(d) for d in docs]
        self.doc_lens = [len(t) for t in self.doc_tokens]
        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        self.doc_freqs: list[Counter[str]] = [Counter(t) for t in self.doc_tokens]

        df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                df[term] += 1
        self.df = df
        self.n_docs = len(docs)

    def score_all(self, query: str) -> list[float]:
        q_tokens = tokenize_mixed(query)
        if not q_tokens or self.n_docs == 0:
            return [0.0] * self.n_docs

        scores = [0.0] * self.n_docs
        for term in set(q_tokens):
            doc_freq = self.df.get(term, 0)
            if doc_freq == 0:
                continue
            idf = math.log((self.n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)
            for idx, freq_map in enumerate(self.doc_freqs):
                tf = freq_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[idx] or 1
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


@dataclass
class RetrievedChunk:
    text: str
    source: str
    chunk_id: str
    vector_score: float
    bm25_score: float
    rrf_score: float


def split_markdown_or_text(text: str, chunk_size: int = 420, overlap: int = 60) -> list[str]:
    """Heading- and paragraph-aware splitter that keeps rules intact."""
    # Split before markdown headings or double newlines
    blocks = [
        b.strip()
        for b in re.split(r"(?=\n#{1,4}\s)|\n\s*\n+", text.strip())
        if b and b.strip()
    ]
    chunks: list[str] = []
    current = ""

    for block in blocks:
        if len(block) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            start = 0
            while start < len(block):
                end = min(start + chunk_size, len(block))
                piece = block[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(block):
                    break
                start += max(1, chunk_size - overlap)
        elif not current:
            current = block
        elif len(current) + 2 + len(block) <= chunk_size and not block.startswith("#"):
            current = f"{current}\n\n{block}"
        else:
            chunks.append(current)
            current = block

    if current:
        chunks.append(current)
    return chunks


def extract_text_from_file(file_name: str, raw_bytes: bytes) -> tuple[str, str]:
    """Extract text from txt, md, csv, or pdf bytes. Returns (text, warning_msg)."""
    suffix = file_name.lower().rsplit(".", 1)[-1] if "." in file_name else "txt"
    if suffix in ("txt", "md", "csv"):
        return decode_bytes(raw_bytes), ""
    if suffix == "pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(raw_bytes))
            text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
            return text, ""
        except ImportError:
            return "", "读取 PDF 需要先安装 pypdf：pip install pypdf"
        except Exception as exc:
            return "", f"PDF 解析失败（{file_name}）：{exc}"
    return "", f"暂不支持的知识库文件格式：{file_name}"


class HybridRAGStore:
    """In-memory ChromaDB + BM25 hybrid retrieval store with clean lifecycle management."""

    def __init__(self) -> None:
        self._client = chromadb.Client(Settings(anonymized_telemetry=False))
        self.collection = None
        self.collection_name: str = ""
        self.docs: list[str] = []
        self.sources: list[str] = []
        self.ids: list[str] = []
        self.bm25: SimpleBM25Index | None = None
        self.file_names: list[str] = []
        self.embedding_mode: str = "未构建"
        self.fallback_note: str = ""

    @property
    def is_ready(self) -> bool:
        return self.collection is not None and len(self.docs) > 0

    @property
    def chunk_count(self) -> int:
        return len(self.docs)

    def clear(self) -> None:
        if self.collection_name:
            try:
                self._client.delete_collection(self.collection_name)
            except Exception:
                pass
        self.collection = None
        self.collection_name = ""
        self.docs = []
        self.sources = []
        self.ids = []
        self.bm25 = None
        self.file_names = []
        self.embedding_mode = "未构建"
        self.fallback_note = ""

    def build(
        self,
        documents: list[tuple[str, str]],
        api_key: str = "",
        base_url: str = "",
        embedding_model: str = "",
        prefer_api_embedding: bool = True,
    ) -> tuple[int, str, str]:
        """Build hybrid index from list of (source_name, raw_text).

        Returns:
            (chunk_count, embedding_mode_label, fallback_note)
        """
        self.clear()

        chunks: list[str] = []
        sources: list[str] = []
        active_files: list[str] = []
        for src_name, raw_text in documents:
            file_chunks = split_markdown_or_text(raw_text)
            if file_chunks:
                active_files.append(src_name)
                chunks.extend(file_chunks)
                sources.extend([src_name] * len(file_chunks))

        if not chunks:
            return 0, "未构建", "文档内容为空，无法切分片段。"

        ids = [f"chunk_{i}" for i in range(len(chunks))]
        metadatas = [{"source": s, "idx": i} for i, s in enumerate(sources)]
        col_name = f"kb_{int(time.time())}_{uuid.uuid4().hex[:6]}"

        fallback_note = ""
        use_api = bool(prefer_api_embedding and api_key.strip() and base_url.strip() and embedding_model.strip())

        if use_api:
            try:
                embed_fn = OpenAICompatEmbeddingFunction(
                    api_key=api_key,
                    base_url=base_url,
                    model=embedding_model,
                )
                col = self._client.create_collection(
                    name=col_name,
                    embedding_function=embed_fn,
                    metadata={"hnsw:space": "cosine"},
                )
                col.add(documents=chunks, metadatas=metadatas, ids=ids)
                self.collection = col
                self.embedding_mode = f"语义向量 ({embedding_model}) + BM25 混合"
            except Exception as exc:
                try:
                    self._client.delete_collection(col_name)
                except Exception:
                    pass
                fallback_note = f"Embedding API 调用失败，已自动降级为本地混合检索（原因：{str(exc)[:120]}）"
                use_api = False

        if not use_api:
            col_name = f"kb_{int(time.time())}_{uuid.uuid4().hex[:6]}"
            embed_fn = LocalHashEmbeddingFunction(dim=512)
            col = self._client.create_collection(
                name=col_name,
                embedding_function=embed_fn,
                metadata={"hnsw:space": "cosine"},
            )
            col.add(documents=chunks, metadatas=metadatas, ids=ids)
            self.collection = col
            self.embedding_mode = "离线哈希向量 + BM25 混合"

        self.collection_name = col_name
        self.docs = chunks
        self.sources = sources
        self.ids = ids
        self.bm25 = SimpleBM25Index(chunks)
        self.file_names = active_files
        self.fallback_note = fallback_note
        return len(chunks), self.embedding_mode, fallback_note

    def search(self, query: str, top_k: int = 3, rrf_k: int = 60) -> list[RetrievedChunk]:
        """Hybrid dense + BM25 retrieval fused via Reciprocal Rank Fusion (RRF)."""
        if not self.is_ready or not query.strip():
            return []

        candidate_k = min(max(top_k * 3, 8), len(self.docs))

        # 1. Dense vector retrieval via ChromaDB
        vec_res = self.collection.query(
            query_texts=[query],
            n_results=candidate_k,
            include=["documents", "metadatas", "distances"],
        )
        vec_ids = vec_res.get("ids", [[]])[0]
        vec_dists = vec_res.get("distances", [[]])[0]
        vec_rank_map: dict[int, int] = {}
        vec_sim_map: dict[int, float] = {}
        for rank, (cid, dist) in enumerate(zip(vec_ids, vec_dists), start=1):
            idx = int(cid.split("_")[-1])
            vec_rank_map[idx] = rank
            # Cosine distance in [0, 2] -> similarity in [-1, 1], clamp to [0, 1]
            vec_sim_map[idx] = max(0.0, min(1.0, 1.0 - float(dist)))

        # 2. Sparse BM25 retrieval
        bm25_scores = self.bm25.score_all(query) if self.bm25 else [0.0] * len(self.docs)
        max_bm25 = max(bm25_scores) if bm25_scores else 0.0
        bm25_ranked = sorted(
            [i for i, s in enumerate(bm25_scores) if s > 0],
            key=lambda i: bm25_scores[i],
            reverse=True,
        )[:candidate_k]
        bm25_rank_map = {idx: rank for rank, idx in enumerate(bm25_ranked, start=1)}

        # 3. Reciprocal Rank Fusion (RRF)
        candidate_indices = set(vec_rank_map.keys()) | set(bm25_rank_map.keys())
        fused: list[RetrievedChunk] = []
        for idx in candidate_indices:
            rrf = 0.0
            if idx in vec_rank_map:
                rrf += 1.0 / (rrf_k + vec_rank_map[idx])
            if idx in bm25_rank_map:
                rrf += 1.0 / (rrf_k + bm25_rank_map[idx])
            norm_bm25 = (bm25_scores[idx] / max_bm25) if max_bm25 > 0 else 0.0
            fused.append(
                RetrievedChunk(
                    text=self.docs[idx],
                    source=self.sources[idx],
                    chunk_id=self.ids[idx],
                    vector_score=round(vec_sim_map.get(idx, 0.0), 3),
                    bm25_score=round(norm_bm25, 3),
                    rrf_score=round(rrf, 4),
                )
            )

        fused.sort(key=lambda item: (item.rrf_score, item.vector_score, item.bm25_score), reverse=True)
        return fused[:top_k]
