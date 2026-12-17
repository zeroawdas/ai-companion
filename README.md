# AI 伴侣记忆系统（ai-companion）

一个基于 **RAG 记忆** 的 AI 伴侣对话系统：不再用全量历史拼接撑上下文，而是把「值得长期记住的信息」抽成结构化记忆存入向量库，每轮对话按需检索相关记忆注入，实现低成本的长期记忆能力。

> 已完成 **P1 + P2 + P4（评测 / 服务化）**：近期窗口 + 混合检索（BM25+向量+RRF）记忆 + 去重 + 人设注入 + 关系状态摘要 + 联网搜索 + recall@k 评测 + FastAPI 服务层。

![主界面截图](docs/screenshots/main.png)

## 项目简介

传统长对话受上下文窗口限制，聊天轮次越多，每轮携带的历史越重，token 成本随轮数快速上升。本项目的思路是：

- 为 AI 伴侣建立**独立记忆库**（FAISS 向量索引 + 结构化 JSON）。
- 每轮聊天用当前输入做**语义检索**，只取 top-k 相关记忆注入上下文。
- 同时保留**近期窗口**（最近若干轮原始对话）兜底语气与指代。
- 对话结束后，用 LLM **异步提取**新记忆写入记忆库。

### 技术选型

- **Python 3.12** + **Streamlit**（交互界面）
- **LangChain**（编排 + FAISS 向量库封装）
- **FAISS**（本地向量索引）+ **BM25**（关键词检索，混合召回，RRF 融合）
- **DeepSeek**（对话生成 + 记忆提取）
- **本地 BGE 模型**（fastembed + bge-small-zh-v1.5 向量化，免费离线）
- **博查 Bocha**（联网搜索 API，国内直连，按需获取实时信息）
- **FastAPI + Uvicorn**（HTTP 服务层）

## 系统架构

```mermaid
flowchart TD
    U[用户输入] --> S[Streamlit 界面 app.py]
    S --> R[记忆检索 MemoryStore.search]
    R -->|向量召回 top 2k<br/>FAISS + 本地 BGE| F[RRF 融合排序<br/>score += 1 / 60 + rank]
    R -->|关键词召回 top 2k<br/>BM25 中文 bigram 切分| F
    F --> P[组装 System Prompt<br/>人设 + 关系状态摘要 + top-5 记忆 + 近期窗口]
    P --> L[DeepSeek 流式生成回复]
    L --> O[展示回复]
    L --> E[MemoryExtractor<br/>LLM 提取新记忆]
    E --> D{去重检查<br/>L2 距离 < 0.4 ?}
    D -->|重复| X[丢弃]
    D -->|新记忆| W[写入 FAISS + memories.json<br/>重建 BM25 索引]
    L --> RS[RelationshipState<br/>更新关系状态摘要]
    P -. 联网模式开启 .-> BS[Bocha 联网搜索]
    BS -.-> P
```

## 快速开始

### 环境要求

- Python 3.10+
- DeepSeek API Key（联网需额外配置博查 Bocha API Key，可选）

### 安装运行

```bash
# 1. 进入项目目录
cd ai-companion

# 2. 配置 .env（填写你的 API Key）
cp .env.example .env   # 如已存在则直接编辑

# 3. 安装依赖
pip install -r requirements.txt

# 4. 启动
streamlit run app.py
```

Windows 用户也可以直接双击 `start.bat`（自动启动 Streamlit 并打开浏览器）。
浏览器打开 `http://localhost:8501` 即可开始聊天。

`.env` 需包含：

```
DEEPSEEK_API_KEY=sk-...
DEEPSEEK_API_BASE=https://api.deepseek.com
BOCHA_API_KEY=           # 可选，联网搜索用
```

## 使用说明

- 左侧边栏实时展示**当前记忆库**，可一键「清空对话」或「清空记忆库」。
- 聊天时系统会：检索相关记忆 → 组装（人设 + 记忆 + 近期窗口）→ 流式生成回复 → 提取新记忆写入。
- 人设定义在 `persona.py`，可自行修改角色名、性格与说话风格。
- 记忆库默认持久化在 `~/.ai-companion/memory_data`（英文路径，因 FAISS 不支持中文路径），可通过 `.env` 的 `MEMORY_DIR` 覆盖。
- 左侧边栏可打开「🌐 联网模式」，打开后小满会在需要时联网搜索实时信息（天气、新闻、日期等）。
- 首次启动会从国内镜像下载 BGE 模型（约 100MB），缓存到 `~/.ai-companion/models`。
- Live2D 形象为可选功能：在 `.env` 配置 `LIVE2D_URL`（及 `LIVE2D_EMOTION_FILE` / `LIVE2D_DIR`）后启用，不配置时界面不显示。

## 离线评测（Recall@k）

`eval/eval_recall.py` 在预置的 **28 条记忆 × 28 个问题**（`data/eval_queries.json`）上评测记忆检索效果，对比「仅向量 / 仅 BM25 / 混合 RRF」三种方式（临时目录建库，不影响真实记忆库）：

```bash
python eval/eval_recall.py
```

| 检索方式 | Recall@1 | Recall@3 | Recall@5 |
|----------|---------:|---------:|---------:|
| 仅向量检索 | 89.3% | 92.9% | **100.0%** |
| 仅 BM25 检索 | 71.4% | 75.0% | 75.0% |
| 混合检索（RRF） | 85.7% | 92.9% | **100.0%** |

调参记录：

- **改进前**：BM25 按单字切分，中文高频字（我/是/的）造成大量误匹配，混合检索 Recall@5 只有 **92.9%**（2 条正确记忆被挤出 top-5）。
- **改进后**：BM25 改为中文 **bigram 二元切分**，误匹配减少，混合检索 Recall@5 提升到 **100%**，与仅向量持平；仅 BM25 自身的 Recall@5 从 89.3% 降到 75.0%（单字带来的虚高召回消失，结果更准）。
- 线上注入的是 top-5 记忆，因此以 Recall@5 为核心指标；Recall@1 上混合（85.7%）略低于仅向量（89.3%），是因为 RRF 融合时关键词命中的非目标记忆会排在向量第 1 名之前，这是 RRF 的正常特性。

## HTTP API（FastAPI）

`api.py` 把「记忆检索 + 对话生成 + 记忆提取」封装成 HTTP 接口：

```bash
uvicorn api:app --host 127.0.0.1 --port 8000
# 交互式文档：http://127.0.0.1:8000/docs
```

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查 |
| POST | `/chat` | 一轮对话：检索记忆 → 生成回复 → 提取新记忆 → 更新关系状态 |
| GET | `/users/{user_id}/memories` | 查看某用户的记忆库 |
| POST | `/users/{user_id}/memories` | 手动添加一条记忆（自动去重） |
| DELETE | `/users/{user_id}/memories/{memory_id}` | 删除单条记忆（隐私删除权） |
| DELETE | `/users/{user_id}/memories` | 清空某用户记忆库 |
| DELETE | `/users/{user_id}/session` | 清空某用户对话历史（保留长期记忆） |

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id": "demo", "message": "你好小满，我叫路辉"}'
```

服务化相关的设计：

- **按 user_id 隔离**：每个用户独立的记忆目录（`MEMORY_DIR/users/{user_id}`）、对话历史与关系状态。
- **共享 BGE embedding 实例**：多个用户共用同一个本地模型，避免按用户重复加载。
- **并发安全**：`MemoryStore` 读写加可重入锁；同一用户的对话按用户级锁串行。
- **数据布局**：本地文件（FAISS + JSON）适合单机演示；上多实例时替换为外部向量库 + 数据库即可（接口保持不变）。

## 项目结构

```
ai-companion/
├── app.py               # Streamlit 主程序（编排数据流）
├── api.py               # FastAPI 服务层（多用户隔离 + 并发保护）
├── config.py            # 配置（读 .env）
├── embeddings.py        # 本地 BGE embedding 封装
├── llm_client.py        # DeepSeek LLM 客户端
├── persona.py           # 人设与系统提示词
├── memory_store.py      # FAISS + BM25 混合检索记忆存储（加锁 / 可指定目录）
├── memory_extractor.py  # LLM 记忆提取
├── relationship_state.py # 关系状态摘要
├── bocha_search.py      # 博查联网搜索客户端
├── eval/eval_recall.py  # 记忆检索评测（Recall@1/3/5）
├── data/eval_queries.json # 评测集（28 条记忆 × 28 个问题）
├── docs/screenshots/    # 界面截图
├── start.bat            # Windows 一键启动
└── .env                 # API Key 配置
```

## 实施路线

- [x] **P1 MVP**：近期窗口 + 向量记忆检索 + 人设 + 记忆写入
- [x] **P2 记忆质量**：去重合并、混合检索（BM25+向量+RRF）、关系状态摘要
- [ ] **P3 体验增强**：三层记忆架构、指代消解、主动回忆、遗忘/压缩机制
- [x] **P4 生产化（部分）**：评测集（recall@k）、FastAPI 服务层、隐私删除权
- [ ] **P4 剩余**：成本监控、流式接口（SSE）、外部向量库/数据库替换

## 许可证

MIT
