"""FastAPI 服务层：把「记忆检索 + 对话生成 + 记忆提取」封装成 HTTP 接口。

相比 Streamlit 本地演示版，这里补上了走向服务化的三件事：
1. 按 user_id 隔离：每个用户一个独立记忆目录 + MemoryStore + 关系状态 + 对话历史
2. 并发安全：MemoryStore 读写加可重入锁；同一用户的对话按用户级锁串行
3. 共享 BGE embedding 实例：多个 MemoryStore 共用同一个模型，避免按用户重复加载

启动（在 ai-companion 目录下）：
    uvicorn api:app --host 127.0.0.1 --port 8000
文档：http://127.0.0.1:8000/docs
"""
import os
import re
import threading

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import Config
from embeddings import LocalEmbeddings
from llm_client import LLMClient
from memory_extractor import MemoryExtractor
from memory_store import MemoryStore
from persona import PERSONA_NAME, build_system_prompt
from relationship_state import RelationshipState

app = FastAPI(title="ai-companion API", description="基于 RAG 记忆的 AI 伴侣对话服务", version="0.1.0")

_USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

_init_lock = threading.RLock()
_llm = None
_extractor = None
_embeddings = None
_sessions = {}  # user_id -> {"store", "rel", "messages", "lock"}


# ── 懒加载的共享组件 ──────────────────────────────────────
def _get_llm():
    global _llm
    with _init_lock:
        if _llm is None:
            Config.validate()
            _llm = LLMClient()
        return _llm


def _get_extractor():
    global _extractor
    with _init_lock:
        if _extractor is None:
            _extractor = MemoryExtractor(_get_llm())
        return _extractor


def _get_embeddings():
    global _embeddings
    with _init_lock:
        if _embeddings is None:
            _embeddings = LocalEmbeddings()
        return _embeddings


def _get_session(user_id):
    if not _USER_ID_RE.match(user_id):
        raise HTTPException(status_code=400, detail="user_id 只能包含字母、数字、下划线、短横线（1-32 位）")
    with _init_lock:
        if user_id not in _sessions:
            user_dir = os.path.join(Config.MEMORY_DIR, "users", user_id)
            store = MemoryStore(memory_dir=user_dir, embeddings=_get_embeddings())
            sess = {
                "store": store,
                "rel": RelationshipState(_get_llm(), state_dir=user_dir),
                "messages": [],
                "lock": threading.Lock(),
            }
            _sessions[user_id] = sess
        return _sessions[user_id]


# ── 请求体 ────────────────────────────────────────────────
class ChatRequest(BaseModel):
    user_id: str = "demo"
    message: str = Field(..., min_length=1, max_length=2000)


class MemoryCreate(BaseModel):
    content: str = Field(..., min_length=1, max_length=500)


# ── 接口 ──────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "persona": PERSONA_NAME,
        "model": Config.MODEL_NAME,
        "active_users": sorted(_sessions.keys()),
    }


@app.post("/chat")
def chat(req: ChatRequest):
    """一轮对话：检索记忆 → 生成回复 → 提取新记忆 → 更新关系状态。"""
    sess = _get_session(req.user_id)
    with sess["lock"]:
        store = sess["store"]
        messages = sess["messages"]
        messages.append({"role": "user", "content": req.message})

        retrieved = store.search(req.message, Config.TOP_K_MEMORIES)
        memories_text = "\n".join(f"- {m['content']}" for m in retrieved)
        system_prompt = build_system_prompt(memories_text, sess["rel"].get())
        recent = messages[-Config.RECENT_TURNS * 2:]

        try:
            reply = _get_llm().chat(system_prompt, recent)
        except Exception as e:
            messages.pop()
            raise HTTPException(status_code=502, detail=f"LLM 调用失败：{e}")
        messages.append({"role": "assistant", "content": reply})

        new_memories = []
        if store.available:
            try:
                for mem in _get_extractor().extract(req.message, reply):
                    if store.add_memory(mem):
                        new_memories.append(mem)
            except Exception as e:
                print(f"[api] 记忆提取失败（不影响本轮回复）：{e}")

        sess["rel"].update(req.message, reply)

    return {
        "user_id": req.user_id,
        "reply": reply,
        "retrieved_memories": [m["content"] for m in retrieved],
        "new_memories": new_memories,
    }


@app.delete("/users/{user_id}/session")
def reset_session(user_id: str):
    """清空某个用户的对话历史（不影响长期记忆）。"""
    sess = _get_session(user_id)
    with sess["lock"]:
        sess["messages"].clear()
    return {"user_id": user_id, "cleared": True}


@app.get("/users/{user_id}/memories")
def list_memories(user_id: str):
    sess = _get_session(user_id)
    return {"user_id": user_id, "memories": sess["store"].get_all_memories()}


@app.post("/users/{user_id}/memories")
def add_memory(user_id: str, body: MemoryCreate):
    sess = _get_session(user_id)
    mid = sess["store"].add_memory(body.content)
    return {"user_id": user_id, "id": mid, "duplicate": mid is None}


@app.delete("/users/{user_id}/memories/{memory_id}")
def delete_memory(user_id: str, memory_id: str):
    """删除单条记忆（隐私删除权）。"""
    sess = _get_session(user_id)
    if not sess["store"].delete_memory(memory_id):
        raise HTTPException(status_code=404, detail="记忆不存在")
    return {"user_id": user_id, "deleted": memory_id}


@app.delete("/users/{user_id}/memories")
def clear_memories(user_id: str):
    sess = _get_session(user_id)
    sess["store"].clear()
    return {"user_id": user_id, "cleared": True}
