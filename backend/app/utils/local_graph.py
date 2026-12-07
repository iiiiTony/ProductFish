"""本地图谱后端：在 SQLite 中实现 MiroFish 用到的 Zep Cloud SDK 子集。

只实现上层代码真正调用的接口（graph / node / edge / episode / batch），返回对象的
字段与 Zep SDK 一致，因此 GraphBuilder、实体读取、人设生成、记忆更新和报告检索都无需改动。

与 Zep Cloud 的差异：
- 实体抽取由配置的 LLM 完成，并且默认只抽取 ProductFish 自动生成的角色设定文档
  （模拟角色本就来自那里），原始材料只做全文检索，避免大量 LLM 调用。
- 模拟中的 Agent 活动不经 LLM，按发言人姓名直接挂到对应实体上。
- 检索使用 BM25（中文按字二元组切分），不依赖向量模型。
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from zep_cloud import NotFoundError

from ..config import Config
from .logger import get_logger

logger = get_logger("mirofish.local_graph")

# 角色设定文档在合并文本中的分节标记，见 api/graph.py 与 persona_synthesizer.py
PERSONA_SECTION_MARKER = "（ProductFish 自动生成） ==="
EXTRACTION_WINDOW_CHARS = 6000
ROSTER_PATTERN = re.compile(r"<!-- PRODUCTFISH_ROSTER (\[.*?\]) -->", re.S)
ROLE_MAPPING_SECONDS = 180
# 角色关键词 → 本体类型名中的关键词，供 LLM 映射失败时兜底
ROLE_HINTS = (
    ("答辩人", "candidate"), ("主席", "chair"), ("方法", "method"), ("计量", "method"),
    ("领域", "domain"), ("相近", "adjacent"), ("实务", "practice"), ("外审", "external"),
    ("盲审", "external"), ("评阅", "external"), ("品牌", "brand"), ("竞品", "competitor"),
    ("测评", "review"), ("博主", "review"),
)
ACTIVITY_LINE = re.compile(r"^\[(?P<ts>[^\]]*)\]\s*\[(?P<where>[^\]]*)\]\s*(?P<name>[^:：]+)[:：]\s*(?P<desc>.+)$")
DOCUMENT_SOURCE = "MiroFish source document chunk"

_lock = threading.RLock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _not_found(what: str) -> NotFoundError:
    return NotFoundError(body={"message": f"{what} not found"})


@dataclass
class Node:
    uuid_: str
    name: str
    labels: List[str]
    summary: str = ""
    attributes: Dict[str, Any] = field(default_factory=dict)
    created_at: Optional[str] = None


@dataclass
class Edge:
    uuid_: str
    name: str
    fact: str
    source_node_uuid: str
    target_node_uuid: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    created_at: Optional[str] = None
    valid_at: Optional[str] = None
    invalid_at: Optional[str] = None
    expired_at: Optional[str] = None
    episodes: List[str] = field(default_factory=list)

    @property
    def fact_type(self) -> str:
        return self.name


@dataclass
class Episode:
    uuid_: str
    content: str
    processed: bool = True
    created_at: Optional[str] = None


@dataclass
class _Page:
    data: List[Any]
    headers: Dict[str, str]


@dataclass
class _SearchResults:
    edges: List[Edge]
    nodes: List[Node]


@dataclass
class _Progress:
    percent_complete: float
    succeeded_items: int


@dataclass
class _Batch:
    batch_id: str
    status: str
    metadata: Dict[str, Any]
    progress: _Progress


@dataclass
class _BatchItem:
    sequence_index: int
    status: str
    episode_uuid: str
    source_uuid: str
    error: Optional[str] = None


@dataclass
class _ListPage:
    items: List[Any] = field(default_factory=list)
    batches: List[Any] = field(default_factory=list)
    next_cursor: Optional[int] = None


class _Store:
    """SQLite 存储，所有表都按 graph_id 隔离。"""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS graphs (graph_id TEXT PRIMARY KEY, name TEXT, ontology TEXT, created_at TEXT);
                CREATE TABLE IF NOT EXISTS nodes (uuid TEXT PRIMARY KEY, graph_id TEXT, name TEXT, labels TEXT,
                    summary TEXT, attributes TEXT, created_at TEXT);
                CREATE TABLE IF NOT EXISTS edges (uuid TEXT PRIMARY KEY, graph_id TEXT, name TEXT, fact TEXT,
                    source TEXT, target TEXT, attributes TEXT, created_at TEXT, valid_at TEXT, episodes TEXT);
                CREATE TABLE IF NOT EXISTS episodes (uuid TEXT PRIMARY KEY, graph_id TEXT, content TEXT,
                    source_description TEXT, metadata TEXT, created_at TEXT, seq INTEGER);
                CREATE TABLE IF NOT EXISTS batches (batch_id TEXT PRIMARY KEY, status TEXT, metadata TEXT, error TEXT);
                CREATE TABLE IF NOT EXISTS batch_items (batch_id TEXT, seq INTEGER, episode_uuid TEXT, graph_id TEXT,
                    status TEXT, PRIMARY KEY (batch_id, seq));
                CREATE INDEX IF NOT EXISTS idx_nodes_graph ON nodes(graph_id);
                CREATE INDEX IF NOT EXISTS idx_edges_graph ON edges(graph_id);
                CREATE INDEX IF NOT EXISTS idx_episodes_graph ON episodes(graph_id);
                """
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def execute(self, sql: str, params: Iterable[Any] = ()) -> List[sqlite3.Row]:
        with _lock, self._connect() as db:
            return db.execute(sql, tuple(params)).fetchall()

    def executemany(self, sql: str, rows: Iterable[Iterable[Any]]) -> None:
        with _lock, self._connect() as db:
            db.executemany(sql, [tuple(r) for r in rows])


def _node(row: sqlite3.Row) -> Node:
    return Node(
        uuid_=row["uuid"],
        name=row["name"],
        labels=json.loads(row["labels"] or "[]"),
        summary=row["summary"] or "",
        attributes=json.loads(row["attributes"] or "{}"),
        created_at=row["created_at"],
    )


def _edge(row: sqlite3.Row) -> Edge:
    return Edge(
        uuid_=row["uuid"],
        name=row["name"],
        fact=row["fact"] or "",
        source_node_uuid=row["source"],
        target_node_uuid=row["target"],
        attributes=json.loads(row["attributes"] or "{}"),
        created_at=row["created_at"],
        valid_at=row["valid_at"],
        episodes=json.loads(row["episodes"] or "[]"),
    )


# ── 检索 ─────────────────────────────────────────────────────────

_TOKEN = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """中文按字二元组（单字作补充），英文数字按词。"""
    tokens: List[str] = []
    for run in _TOKEN.findall((text or "").lower()):
        if run[0].isascii():
            tokens.append(run)
            continue
        tokens.extend(run)
        tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


def bm25_rank(query: str, documents: List[str], limit: int) -> List[int]:
    """返回按 BM25 得分排序的文档下标，只保留得分大于 0 的文档。"""
    query_terms = set(tokenize(query))
    if not query_terms or not documents:
        return []
    docs = [Counter(tokenize(d)) for d in documents]
    lengths = [sum(d.values()) for d in docs]
    avg_len = (sum(lengths) / len(docs)) or 1.0
    df = Counter(term for d in docs for term in query_terms if term in d)
    n = len(docs)
    k1, b = 1.5, 0.75
    scores = []
    for index, (doc, length) in enumerate(zip(docs, lengths)):
        score = 0.0
        for term in query_terms:
            tf = doc.get(term)
            if not tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg_len))
        if score > 0:
            scores.append((score, index))
    scores.sort(reverse=True)
    return [index for _, index in scores[:limit]]


# ── 实体抽取 ─────────────────────────────────────────────────────

EXTRACTION_PROMPT = """你是知识图谱构建助手。根据给定的本体，从文本中抽取实体和关系。

## 本体

实体类型：
{entity_types}

关系类型：
{edge_types}

## 要求

1. 只抽取文本中明确出现、且属于上述实体类型的具名实体；type 必须是上面的实体类型名之一
2. summary 用 2-4 句话概括该实体在文本中的全部信息（身份、观点、关注点、态度等），这是后续生成人设的主要依据
3. attributes 只填写本体中该类型定义过的属性
4. 关系的 source 和 target 必须是本次抽取到的实体名称；type 必须是上面的关系类型名之一；fact 是一句完整描述该关系的话
5. 输出JSON：{{"entities": [{{"name": "", "type": "", "summary": "", "attributes": {{}}}}], "relations": [{{"source": "", "target": "", "type": "", "fact": ""}}]}}

## 文本

{text}"""


def _ontology_text(ontology: Dict[str, Any]) -> tuple[str, str]:
    entity_lines = [
        f"- {e['name']}: {e.get('description', '')}"
        + (f"（属性: {', '.join(e['attributes'])}）" if e.get("attributes") else "")
        for e in ontology.get("entities", [])
    ]
    edge_lines = [
        f"- {e['name']}: {e.get('description', '')}（{', '.join(f'{s}->{t}' for s, t in e.get('source_targets', []))}）"
        for e in ontology.get("edges", [])
    ]
    return "\n".join(entity_lines) or "- Entity", "\n".join(edge_lines) or "- RELATED_TO"


def join_chunks(chunks: List[str], max_overlap: int = 200) -> str:
    """拼回分块文本，去掉相邻块的重叠部分。"""
    if not chunks:
        return ""
    text = chunks[0]
    for chunk in chunks[1:]:
        overlap = next(
            (size for size in range(min(max_overlap, len(text), len(chunk)), 0, -1) if text.endswith(chunk[:size])),
            0,
        )
        text += chunk[overlap:]
    return text


def select_extraction_text(full_text: str, scope: str) -> str:
    """persona 模式只返回自动生成的角色设定一节；找不到时退回全文。"""
    if scope == "all":
        return full_text
    start = full_text.find(PERSONA_SECTION_MARKER)
    if start < 0:
        return full_text
    start = full_text.find("\n", start) + 1
    end = full_text.find("\n=== ", start)
    return full_text[start:end if end > 0 else None].strip() or full_text


ROSTER_KEYS = ('"kind": "', '"relations": ', '"role": "', '"summary": "', '"hint": "')


def strip_roster(text: str) -> str:
    """去掉结构化角色数据：它是给程序读的，分块后可能只剩一截 JSON，不能出现在检索结果里。"""
    cleaned = re.sub(r"<!-- PRODUCTFISH_ROSTER.*?(-->|$)", "", text, flags=re.S)
    if "-->" in cleaned:
        head, tail = cleaned.split("-->", 1)
        if any(key in head for key in ROSTER_KEYS) or head.rstrip().endswith("]"):
            cleaned = tail
    if any(key in cleaned for key in ROSTER_KEYS):
        # 分块落在 JSON 中段时既没有开头也没有结尾标记，整块丢弃
        return ""
    return cleaned.strip()


def parse_roster(text: str) -> Optional[List[Dict[str, Any]]]:
    match = ROSTER_PATTERN.search(text or "")
    if not match:
        return None
    try:
        roster = json.loads(match.group(1))
    except ValueError:
        return None
    return [r for r in roster if isinstance(r, dict) and str(r.get("name", "")).strip()] or None


def heuristic_type(role: str, kind: str, types: List[str]) -> str:
    lowered = {t: t.lower() for t in types}
    for keyword, fragment in ROLE_HINTS:
        if keyword in role:
            match = next((t for t, low in lowered.items() if fragment in low), None)
            if match:
                return match
    fallback = "Organization" if kind == "organization" else "Person"
    return fallback if fallback in types else (types[0] if types else fallback)


ROLE_MAPPING_PROMPT = """把下面每个角色归入最合适的一个实体类型。只能使用给出的类型名。

实体类型：
{types}

角色：
{roles}

输出JSON：{{"mapping": {{"角色": "实体类型名"}}}}"""


def windows(text: str, size: int = EXTRACTION_WINDOW_CHARS) -> List[str]:
    """按段落切成不超过 size 的窗口。"""
    parts, current = [], ""
    for paragraph in text.split("\n"):
        if current and len(current) + len(paragraph) + 1 > size:
            parts.append(current)
            current = ""
        current = f"{current}\n{paragraph}" if current else paragraph
        while len(current) > size:
            parts.append(current[:size])
            current = current[size:]
    if current.strip():
        parts.append(current)
    return parts


# ── 客户端 ───────────────────────────────────────────────────────

class _NodeApi:
    def __init__(self, client: "LocalZep"):
        self._c = client
        self.with_raw_response = self

    def get(self, uuid_: str) -> Node:
        rows = self._c.store.execute("SELECT * FROM nodes WHERE uuid = ?", [uuid_])
        if not rows:
            raise _not_found(f"node {uuid_}")
        return _node(rows[0])

    def get_edges(self, node_uuid: str) -> List[Edge]:
        rows = self._c.store.execute(
            "SELECT * FROM edges WHERE source = ? OR target = ? ORDER BY created_at", [node_uuid, node_uuid]
        )
        return [_edge(r) for r in rows]

    def get_by_graph_id(self, graph_id: str, limit: int = 100, cursor: Optional[str] = None) -> _Page:
        return self._c.page("nodes", _node, graph_id, limit, cursor)


class _EdgeApi:
    def __init__(self, client: "LocalZep"):
        self._c = client
        self.with_raw_response = self

    def get_by_graph_id(self, graph_id: str, limit: int = 100, cursor: Optional[str] = None) -> _Page:
        return self._c.page("edges", _edge, graph_id, limit, cursor)


class _EpisodeApi:
    def __init__(self, client: "LocalZep"):
        self._c = client

    def get(self, uuid_: str) -> Episode:
        rows = self._c.store.execute("SELECT uuid, content, created_at FROM episodes WHERE uuid = ?", [uuid_])
        if not rows:
            raise _not_found(f"episode {uuid_}")
        return Episode(uuid_=rows[0]["uuid"], content=rows[0]["content"], created_at=rows[0]["created_at"])


class _GraphApi:
    def __init__(self, client: "LocalZep"):
        self._c = client
        self.node = _NodeApi(client)
        self.edge = _EdgeApi(client)
        self.episode = _EpisodeApi(client)

    def create(self, graph_id: str, name: str = "", description: str = "") -> Dict[str, str]:
        self._c.store.execute(
            "INSERT OR IGNORE INTO graphs (graph_id, name, ontology, created_at) VALUES (?, ?, ?, ?)",
            [graph_id, name, "{}", _now()],
        )
        return {"graph_id": graph_id}

    def get(self, graph_id: str) -> Dict[str, str]:
        rows = self._c.store.execute("SELECT graph_id, name FROM graphs WHERE graph_id = ?", [graph_id])
        if not rows:
            raise _not_found(f"graph {graph_id}")
        return dict(rows[0])

    def delete(self, graph_id: str) -> None:
        self.get(graph_id)
        for table in ("nodes", "edges", "episodes", "batch_items", "graphs"):
            self._c.store.execute(f"DELETE FROM {table} WHERE graph_id = ?", [graph_id])

    def set_ontology(self, graph_ids: List[str], entities: Dict[str, Any], edges: Optional[Dict[str, Any]] = None) -> None:
        ontology = {
            "entities": [
                {
                    "name": name,
                    "description": (cls.__doc__ or "").strip(),
                    "attributes": list(getattr(cls, "model_fields", {}) or {}),
                }
                for name, cls in (entities or {}).items()
            ],
            "edges": [
                {
                    "name": name,
                    "description": (definition[0].__doc__ or "").strip(),
                    "source_targets": [(st.source, st.target) for st in definition[1]],
                }
                for name, definition in (edges or {}).items()
            ],
        }
        for graph_id in graph_ids:
            self.get(graph_id)
            self._c.store.execute(
                "UPDATE graphs SET ontology = ? WHERE graph_id = ?", [json.dumps(ontology, ensure_ascii=False), graph_id]
            )

    def add(
        self,
        graph_id: str,
        data: str,
        type: str = "text",
        created_at: Optional[str] = None,
        source_description: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Episode:
        self.get(graph_id)
        episode_uuid = self._c.insert_episode(graph_id, data, source_description, metadata, created_at)
        self._c.link_activity(graph_id, data, episode_uuid)
        return Episode(uuid_=episode_uuid, content=data)

    def search(
        self,
        graph_id: str,
        query: str,
        limit: int = 10,
        scope: str = "edges",
        reranker: Optional[str] = None,
    ) -> _SearchResults:
        if scope == "nodes":
            nodes = [_node(r) for r in self._c.store.execute("SELECT * FROM nodes WHERE graph_id = ?", [graph_id])]
            ranked = bm25_rank(query, [f"{n.name} {n.summary}" for n in nodes], limit)
            return _SearchResults(edges=[], nodes=[nodes[i] for i in ranked])

        edges = [_edge(r) for r in self._c.store.execute("SELECT * FROM edges WHERE graph_id = ?", [graph_id])]
        # 原始材料不做实体抽取，作为“原文”事实参与检索
        documents = self._c.store.execute(
            "SELECT uuid, content, created_at FROM episodes WHERE graph_id = ? AND source_description = ? ORDER BY seq",
            [graph_id, DOCUMENT_SOURCE],
        )
        candidates = edges + [
            Edge(uuid_=row["uuid"], name="SOURCE_TEXT", fact=text, source_node_uuid="",
                 target_node_uuid="", created_at=row["created_at"], episodes=[row["uuid"]])
            for row in documents
            if (text := strip_roster(row["content"]))
        ]
        ranked = bm25_rank(query, [f"{e.name} {e.fact}" for e in candidates], limit)
        return _SearchResults(edges=[candidates[i] for i in ranked], nodes=[])


class _BatchApi:
    def __init__(self, client: "LocalZep"):
        self._c = client

    def create(self, metadata: Optional[Dict[str, Any]] = None) -> _Batch:
        batch_id = f"local_batch_{uuid.uuid4().hex[:16]}"
        self._c.store.execute(
            "INSERT INTO batches (batch_id, status, metadata) VALUES (?, ?, ?)",
            [batch_id, "draft", json.dumps(metadata or {}, ensure_ascii=False)],
        )
        return self.get(batch_id)

    def add(self, batch_id: str, items: List[Any]) -> List[_BatchItem]:
        offset = self._c.store.execute("SELECT COUNT(*) AS n FROM batch_items WHERE batch_id = ?", [batch_id])[0]["n"]
        details = []
        for index, item in enumerate(items, start=offset):
            episode_uuid = self._c.insert_episode(
                item.graph_id, item.data, item.source_description or DOCUMENT_SOURCE, item.metadata, None, seq=index
            )
            self._c.store.execute(
                "INSERT INTO batch_items (batch_id, seq, episode_uuid, graph_id, status) VALUES (?, ?, ?, ?, ?)",
                [batch_id, index, episode_uuid, item.graph_id, "pending"],
            )
            details.append(_BatchItem(index, "pending", episode_uuid, episode_uuid))
        return details

    def process(self, batch_id: str) -> _Batch:
        items = self._c.store.execute("SELECT * FROM batch_items WHERE batch_id = ? ORDER BY seq", [batch_id])
        self._c.store.execute("UPDATE batches SET status = 'processing' WHERE batch_id = ?", [batch_id])
        try:
            for graph_id in sorted({row["graph_id"] for row in items}):
                chunks = [
                    r["content"] for r in self._c.store.execute(
                        "SELECT e.content FROM batch_items b JOIN episodes e ON e.uuid = b.episode_uuid "
                        "WHERE b.batch_id = ? AND b.graph_id = ? ORDER BY b.seq",
                        [batch_id, graph_id],
                    )
                ]
                self._c.extract(graph_id, join_chunks(chunks))
        except Exception as error:
            logger.exception("本地图谱实体抽取失败")
            self._c.store.execute(
                "UPDATE batches SET status = 'failed', error = ? WHERE batch_id = ?", [str(error)[:500], batch_id]
            )
            self._c.store.execute("UPDATE batch_items SET status = 'failed' WHERE batch_id = ?", [batch_id])
            return self.get(batch_id)
        self._c.store.execute("UPDATE batch_items SET status = 'succeeded' WHERE batch_id = ?", [batch_id])
        self._c.store.execute("UPDATE batches SET status = 'succeeded' WHERE batch_id = ?", [batch_id])
        return self.get(batch_id)

    def get(self, batch_id: str) -> _Batch:
        rows = self._c.store.execute("SELECT * FROM batches WHERE batch_id = ?", [batch_id])
        if not rows:
            raise _not_found(f"batch {batch_id}")
        counts = Counter(
            r["status"] for r in self._c.store.execute("SELECT status FROM batch_items WHERE batch_id = ?", [batch_id])
        )
        total = sum(counts.values()) or 1
        return _Batch(
            batch_id=batch_id,
            status=rows[0]["status"],
            metadata=json.loads(rows[0]["metadata"] or "{}"),
            progress=_Progress(percent_complete=100 * counts["succeeded"] / total, succeeded_items=counts["succeeded"]),
        )

    def list(self, limit: int = 100, cursor: Optional[int] = None) -> _ListPage:
        rows = self._c.store.execute("SELECT batch_id FROM batches")
        return _ListPage(batches=[self.get(r["batch_id"]) for r in rows])

    def list_items(self, batch_id: str, limit: int = 100, cursor: Optional[int] = None) -> _ListPage:
        error = (self._c.store.execute("SELECT error FROM batches WHERE batch_id = ?", [batch_id]) or [{"error": None}])[0]["error"]
        rows = self._c.store.execute("SELECT * FROM batch_items WHERE batch_id = ? ORDER BY seq", [batch_id])
        return _ListPage(items=[
            _BatchItem(r["seq"], r["status"], r["episode_uuid"], r["episode_uuid"], error if r["status"] == "failed" else None)
            for r in rows
        ])


class LocalZep:
    """Zep Cloud SDK 子集的本地实现。"""

    def __init__(self, path: Optional[str] = None, llm_client: Any = None):
        self.store = _Store(path or os.path.join(Config.UPLOAD_FOLDER, "local_graph", "graph.db"))
        self._llm = llm_client
        # 抽取在进程内同步执行，进程重启后仍处于 processing 的批次已不可能完成
        self.store.execute(
            "UPDATE batch_items SET status = 'failed' WHERE batch_id IN "
            "(SELECT batch_id FROM batches WHERE status = 'processing')"
        )
        self.store.execute(
            "UPDATE batches SET status = 'failed', error = ? WHERE status = 'processing'",
            ["后端重启，实体抽取被中断，请重新构建"],
        )
        self.graph = _GraphApi(self)
        self.batch = _BatchApi(self)

    @property
    def llm(self):
        if self._llm is None:
            from .llm_client import LLMClient
            self._llm = LLMClient()
        return self._llm

    def page(self, table: str, convert, graph_id: str, limit: int, cursor: Optional[str]) -> _Page:
        offset = int(cursor or 0)
        rows = self.store.execute(
            f"SELECT * FROM {table} WHERE graph_id = ? ORDER BY created_at, uuid LIMIT ? OFFSET ?",
            [graph_id, limit + 1, offset],
        )
        headers = {"zep-next-cursor": str(offset + limit)} if len(rows) > limit else {}
        return _Page(data=[convert(r) for r in rows[:limit]], headers=headers)

    def insert_episode(
        self,
        graph_id: str,
        content: str,
        source_description: str,
        metadata: Optional[Dict[str, Any]],
        created_at: Optional[str],
        seq: Optional[int] = None,
    ) -> str:
        episode_uuid = str(uuid.uuid4())
        self.store.execute(
            "INSERT INTO episodes (uuid, graph_id, content, source_description, metadata, created_at, seq) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [episode_uuid, graph_id, content, source_description,
             json.dumps(metadata or {}, ensure_ascii=False), created_at or _now(), seq],
        )
        return episode_uuid

    def ontology(self, graph_id: str) -> Dict[str, Any]:
        rows = self.store.execute("SELECT ontology FROM graphs WHERE graph_id = ?", [graph_id])
        return json.loads(rows[0]["ontology"] or "{}") if rows else {}

    def map_roles(self, roles: List[str], kinds: Dict[str, str], ontology: Dict[str, Any]) -> Dict[str, str]:
        """一次短 LLM 调用把角色映射到本体类型；超时或输出不合规时按关键词兜底。"""
        from .openai_chat_compat import stream_time_limit

        types = [e["name"] for e in ontology.get("entities", [])]
        mapping = {role: heuristic_type(role, kinds.get(role, "person"), types) for role in roles}
        if not types:
            return mapping
        try:
            with stream_time_limit(ROLE_MAPPING_SECONDS):
                result = self.llm.chat_json(
                    messages=[{"role": "user", "content": ROLE_MAPPING_PROMPT.format(
                        types="\n".join(f"- {e['name']}: {e.get('description', '')}" for e in ontology["entities"]),
                        roles="\n".join(f"- {r}" for r in roles),
                    )}],
                    temperature=0.0,
                    max_tokens=None,
                    max_attempts=1,
                )
            mapped = result.get("mapping") if isinstance(result, dict) else None
            for role, entity_type in (mapped or {}).items():
                if role in mapping and entity_type in types:
                    mapping[role] = entity_type
        except Exception as error:
            logger.warning(f"角色类型映射失败，使用关键词兜底: {type(error).__name__}: {str(error)[:120]}")
        return mapping

    def build_from_roster(self, graph_id: str, roster: List[Dict[str, Any]]) -> None:
        """角色设定本身就是结构化数据，直接建实体和关系。"""
        ontology = self.ontology(graph_id)
        roles = sorted({str(r.get("role") or "").strip() for r in roster} - {""})
        kinds = {str(r.get("role") or "").strip(): r.get("kind", "person") for r in roster}
        mapping = self.map_roles(roles, kinds, ontology)
        types = [e["name"] for e in ontology.get("entities", [])]
        edge_types = [e["name"] for e in ontology.get("edges", [])]
        now = _now()
        uuids: Dict[str, str] = {}
        for entry in roster:
            name = str(entry["name"]).strip()
            role = str(entry.get("role") or "").strip()
            entity_type = mapping.get(role) or heuristic_type(role, entry.get("kind", "person"), types)
            uuids[name] = str(uuid.uuid4())
            self.store.execute(
                "INSERT INTO nodes (uuid, graph_id, name, labels, summary, attributes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [uuids[name], graph_id, name, json.dumps(["Entity", entity_type]), entry.get("summary", ""),
                 json.dumps({"role": role}, ensure_ascii=False), now],
            )
        rows = []
        for entry in roster:
            for relation in entry.get("relations") or []:
                source, target = uuids.get(str(entry["name"]).strip()), uuids.get(str(relation.get("target", "")).strip())
                if not source or not target or not relation.get("fact"):
                    continue
                hints = [h for h in str(relation.get("hint", "")).upper().split("|") if h]
                edge_type = next((e for e in edge_types if any(h in e.upper() for h in hints)), None) or \
                    (edge_types[0] if edge_types else "RELATED_TO")
                rows.append([str(uuid.uuid4()), graph_id, edge_type, relation["fact"], source, target, "{}", now, now, "[]"])
        self.store.executemany(
            "INSERT INTO edges (uuid, graph_id, name, fact, source, target, attributes, created_at, valid_at, episodes) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        logger.info(f"本地图谱按角色设定建图: {len(roster)} 个实体, {len(rows)} 条关系, 角色映射 {mapping}")

    def extract(self, graph_id: str, full_text: str) -> None:
        """有结构化角色设定时直接建图；否则用 LLM 按本体抽取实体和关系，同名实体合并。"""
        scope = Config.LOCAL_GRAPH_EXTRACT
        roster = parse_roster(full_text) if scope == "persona" else None
        if roster:
            self.build_from_roster(graph_id, roster)
            return
        text = select_extraction_text(full_text, scope)
        ontology = self.ontology(graph_id)
        entity_text, edge_text = _ontology_text(ontology)
        allowed_types = {e["name"] for e in ontology.get("entities", [])}
        allowed_edges = {e["name"] for e in ontology.get("edges", [])}
        parts = windows(text)
        logger.info(f"本地图谱抽取: graph={graph_id}, 范围={scope}, {len(text)} 字, {len(parts)} 次 LLM 调用")

        entities: Dict[str, Dict[str, Any]] = {}
        relations: List[Dict[str, str]] = []
        for part in parts:
            result = self.llm.chat_json(
                messages=[{"role": "user", "content": EXTRACTION_PROMPT.format(
                    entity_types=entity_text, edge_types=edge_text, text=part
                )}],
                temperature=0.1,
                max_tokens=None,
                max_attempts=2,
            )
            for entity in result.get("entities") or []:
                name = str(entity.get("name", "")).strip()
                entity_type = str(entity.get("type", "")).strip()
                if not name or (allowed_types and entity_type not in allowed_types):
                    continue
                merged = entities.setdefault(name.lower(), {"name": name, "type": entity_type, "summary": "", "attributes": {}})
                summary = str(entity.get("summary", "")).strip()
                if summary and summary not in merged["summary"]:
                    merged["summary"] = f"{merged['summary']} {summary}".strip()
                if isinstance(entity.get("attributes"), dict):
                    merged["attributes"].update({k: v for k, v in entity["attributes"].items() if v not in (None, "")})
            relations.extend(r for r in result.get("relations") or [] if isinstance(r, dict))

        if not entities:
            raise RuntimeError("本地图谱抽取没有得到任何实体，请检查 LLM 输出或本体设置")

        now = _now()
        uuids = {}
        existing = {r["name"].lower(): r["uuid"] for r in self.store.execute(
            "SELECT uuid, name FROM nodes WHERE graph_id = ?", [graph_id])}
        for key, entity in entities.items():
            node_uuid = existing.get(key) or str(uuid.uuid4())
            uuids[key] = node_uuid
            self.store.execute(
                "INSERT OR REPLACE INTO nodes (uuid, graph_id, name, labels, summary, attributes, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [node_uuid, graph_id, entity["name"], json.dumps(["Entity", entity["type"]]),
                 entity["summary"], json.dumps(entity["attributes"], ensure_ascii=False), now],
            )
        rows = []
        for relation in relations:
            source = uuids.get(str(relation.get("source", "")).strip().lower())
            target = uuids.get(str(relation.get("target", "")).strip().lower())
            edge_type = str(relation.get("type", "")).strip() or "RELATED_TO"
            fact = str(relation.get("fact", "")).strip()
            if not source or not target or not fact or (allowed_edges and edge_type not in allowed_edges):
                continue
            rows.append([str(uuid.uuid4()), graph_id, edge_type, fact, source, target, "{}", now, now, "[]"])
        self.store.executemany(
            "INSERT INTO edges (uuid, graph_id, name, fact, source, target, attributes, created_at, valid_at, episodes) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        logger.info(f"本地图谱抽取完成: {len(entities)} 个实体, {len(rows)} 条关系")

    def link_activity(self, graph_id: str, data: str, episode_uuid: str) -> None:
        """把模拟活动逐行挂到发言人实体上，提到的其他实体作为关系目标。"""
        nodes = self.store.execute("SELECT uuid, name FROM nodes WHERE graph_id = ?", [graph_id])
        by_name = {r["name"]: r["uuid"] for r in nodes}
        records: List[Dict[str, str]] = []
        for line in data.splitlines():
            match = ACTIVITY_LINE.match(line.strip())
            if match:
                records.append({**match.groupdict(), "line": line.strip()})
            elif records and line.strip():
                # 帖子正文里的换行属于上一条活动
                records[-1]["desc"] += "\n" + line.strip()
                records[-1]["line"] += "\n" + line.strip()
        rows = []
        for record in records:
            source = by_name.get(record["name"].strip())
            if not source:
                continue
            target = next((uuid_ for name, uuid_ in by_name.items() if name in record["desc"] and uuid_ != source), source)
            rows.append([str(uuid.uuid4()), graph_id, "SIMULATION_ACTIVITY", record["line"], source, target,
                         json.dumps({"where": record["where"]}, ensure_ascii=False), _now(), record["ts"] or _now(),
                         json.dumps([episode_uuid])])
        self.store.executemany(
            "INSERT INTO edges (uuid, graph_id, name, fact, source, target, attributes, created_at, valid_at, episodes) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
