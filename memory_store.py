import json
import os
import re
import threading
import time
import uuid

from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi

from config import Config
from embeddings import LocalEmbeddings

_PLACEHOLDER = "__init__"  # FAISS 需要至少一条数据才能建索引，占位用
_DEDUP_THRESHOLD = 0.4     # L2 距离阈值（BGE 已归一化），低于视为重复记忆


def _tokenize(text):
    """中文按字二元切分（bigram），英文/数字按词切分，用于 BM25 关键词检索。

    单字切分时「我/是/的」这类高频字会给不相关记忆加分（评测中 BM25 误召回的主因），
    改成 bigram 后只有相邻两字都匹配才计分，误匹配明显减少。
    """
    tokens = []
    for seg in re.findall(r"[一-鿿]+|[a-zA-Z0-9]+", text.lower()):
        if re.match(r"[一-鿿]", seg):
            if len(seg) == 1:
                tokens.append(seg)
            else:
                tokens.extend(seg[i:i + 2] for i in range(len(seg) - 1))
        else:
            tokens.append(seg)
    return tokens


class MemoryStore:
    """记忆存储：FAISS 向量索引 + BM25 关键词索引 + 结构化 JSON。

    - memory_dir 可传自定义目录（评测脚本 / API 多用户隔离都用它），默认用 Config.MEMORY_DIR
    - embeddings 可传入共享实例（多个 MemoryStore 共用同一个 BGE 模型，避免重复加载）
    - 所有读写都经过可重入锁，防止并发写覆盖 / 写索引时读崩溃
    """

    def __init__(self, memory_dir=None, embeddings=None):
        self.embeddings = embeddings or LocalEmbeddings()
        self.memory_dir = memory_dir or Config.MEMORY_DIR
        self.index_path = os.path.join(self.memory_dir, "faiss_index")
        self.memories_path = os.path.join(self.memory_dir, "memories.json")
        self._lock = threading.RLock()
        self.available = True
        self.memories = self._load_memories()
        self.vector_store = self._load_or_create_index()
        self._bm25 = self._build_bm25()

    # ── 加载 / 保存 ─────────────────────────────────────────
    def _load_memories(self):
        if os.path.exists(self.memories_path):
            with open(self.memories_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def _save_memories(self):
        with open(self.memories_path, "w", encoding="utf-8") as f:
            json.dump(self.memories, f, ensure_ascii=False, indent=2)

    def _load_or_create_index(self):
        try:
            if os.path.exists(self.index_path):
                return FAISS.load_local(
                    self.index_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
            return FAISS.from_texts([_PLACEHOLDER], self.embeddings)
        except Exception as e:
            self.available = False
            print(f"[MemoryStore] embedding 不可用，记忆功能已降级：{e}")
            return None

    def _persist(self):
        os.makedirs(self.memory_dir, exist_ok=True)
        self.vector_store.save_local(self.index_path)
        self._save_memories()

    def _rebuild_index(self):
        """按当前 memories 全量重建 FAISS 索引（删除记忆后调用）。"""
        texts = [_PLACEHOLDER] + [m["content"] for m in self.memories]
        metadatas = [{"memory_id": ""}] + [
            {"memory_id": m["id"], "created_at": m["created_at"]} for m in self.memories
        ]
        self.vector_store = FAISS.from_texts(texts, self.embeddings, metadatas=metadatas)
        self._bm25 = self._build_bm25()

    def _build_bm25(self):
        corpus = [_tokenize(m["content"]) for m in self.memories]
        return BM25Okapi(corpus) if corpus else None

    # ── 写入（带去重）────────────────────────────────────────
    def add_memory(self, content):
        if not self.available:
            return None
        content = content.strip()
        if not content:
            return None
        with self._lock:
            # 去重：与最相似的现有记忆对比，低于阈值视为重复
            if self.memories:
                try:
                    hits = self.vector_store.similarity_search_with_score(content, k=1)
                    if hits:
                        doc, score = hits[0]
                        if doc.page_content != _PLACEHOLDER and score < _DEDUP_THRESHOLD:
                            return None
                except Exception as e:
                    print(f"[MemoryStore] 去重检测失败：{e}")

            memory_id = uuid.uuid4().hex[:12]
            created_at = time.strftime("%Y-%m-%d %H:%M:%S")
            meta = {"memory_id": memory_id, "created_at": created_at}
            self.vector_store.add_texts([content], metadatas=[meta])
            self.memories.append(
                {"id": memory_id, "content": content, "created_at": created_at}
            )
            self._persist()
            self._bm25 = self._build_bm25()
            return memory_id

    def delete_memory(self, memory_id):
        """按 id 删除一条记忆（隐私删除权），重建索引后返回是否删除成功。"""
        if not self.available:
            return False
        with self._lock:
            remaining = [m for m in self.memories if m["id"] != memory_id]
            if len(remaining) == len(self.memories):
                return False
            self.memories = remaining
            self._rebuild_index()
            self._persist()
            return True

    # ── 检索（混合：BM25 + 向量 + RRF 融合）──────────────────
    def search(self, query, top_k=None, mode="hybrid"):
        """检索相关记忆。

        mode:
          - "hybrid"：BM25 + 向量两路召回，RRF 融合（默认，线上用这个）
          - "vector"：仅向量召回（用于评测对比）
          - "bm25"：仅关键词召回（用于评测对比）
        """
        if mode not in ("hybrid", "vector", "bm25"):
            raise ValueError(f"未知检索模式: {mode}")
        if not self.available or not self.memories:
            return []
        top_k = top_k or Config.TOP_K_MEMORIES
        with self._lock:
            if mode == "vector":
                return self._vector_only(query, top_k)
            if mode == "bm25":
                return self._bm25_only(query, top_k)
            return self._hybrid(query, top_k)

    def _vector_only(self, query, top_k):
        try:
            hits = self.vector_store.similarity_search_with_score(query, k=top_k)
        except Exception as e:
            print(f"[MemoryStore] 向量检索失败：{e}")
            return []
        by_id = {m["id"]: m for m in self.memories}
        results = []
        for doc, _ in hits:
            if doc.page_content == _PLACEHOLDER:
                continue
            m = by_id.get(doc.metadata.get("memory_id", ""))
            if m:
                results.append({"id": m["id"], "content": m["content"], "created_at": m["created_at"]})
        return results

    def _bm25_only(self, query, top_k):
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda x: -x[1])
        results = []
        for idx, score in ranked:
            if score <= 0 or len(results) >= top_k:
                break
            m = self.memories[idx]
            results.append({"id": m["id"], "content": m["content"], "created_at": m["created_at"]})
        return results

    def _hybrid(self, query, top_k):
        recall_k = top_k * 2

        rrf = {}  # memory_id -> RRF 分数
        meta_by_id = {m["id"]: m for m in self.memories}

        # 1. 向量召回（语义）
        try:
            vector_hits = self.vector_store.similarity_search_with_score(query, k=recall_k)
            for rank, (doc, score) in enumerate(vector_hits):
                if doc.page_content == _PLACEHOLDER:
                    continue
                mid = doc.metadata.get("memory_id", doc.page_content)
                rrf[mid] = rrf.get(mid, 0) + 1.0 / (60 + rank)
        except Exception as e:
            print(f"[MemoryStore] 向量检索失败：{e}")

        # 2. BM25 召回（关键词）
        if self._bm25 is not None:
            scores = self._bm25.get_scores(_tokenize(query))
            ranked = sorted(enumerate(scores), key=lambda x: -x[1])[:recall_k]
            for rank, (idx, score) in enumerate(ranked):
                if score <= 0:
                    continue
                mid = self.memories[idx]["id"]
                rrf[mid] = rrf.get(mid, 0) + 1.0 / (60 + rank)

        # 3. 按 RRF 分数排序取 top-k
        ranked_ids = sorted(rrf.items(), key=lambda x: -x[1])[:top_k]
        results = []
        for mid, _ in ranked_ids:
            m = meta_by_id.get(mid)
            if m:
                results.append({"id": mid, "content": m["content"], "created_at": m["created_at"]})
        return results

    def get_all_memories(self):
        with self._lock:
            return list(self.memories)

    def clear(self):
        with self._lock:
            self.memories = []
            self._bm25 = None
            if not self.available:
                return
            self.vector_store = FAISS.from_texts([_PLACEHOLDER], self.embeddings)
            self._persist()
