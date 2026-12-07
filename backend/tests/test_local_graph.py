import pytest
from zep_cloud import NotFoundError

from app.config import Config
from app.services.graph_builder import GraphBuilderService
from app.services.zep_entity_reader import ZepEntityReader
from app.services.zep_graph_memory_updater import AgentActivity, ZepGraphMemoryUpdater
from app.services.zep_tools import ZepToolsService
from app.utils.local_graph import (
    bm25_rank,
    join_chunks,
    select_extraction_text,
    tokenize,
    windows,
)
from app.utils.zep import get_zep_client

ONTOLOGY = {
    "entity_types": [
        {"name": "CommitteeChair", "description": "Chair of the committee", "attributes": [
            {"name": "research_area", "type": "text", "description": "research area"}]},
        {"name": "Candidate", "description": "The thesis author", "attributes": []},
        {"name": "Person", "description": "Fallback person", "attributes": []},
    ],
    "edge_types": [
        {"name": "QUESTIONS", "description": "asks a question", "source_targets": [
            {"source": "CommitteeChair", "target": "Candidate"}]},
    ],
}

PERSONA_TEXT = "# 答辩委员会设定\n\n周明是答辩委员会的答辩主席。周明最可能向张同学提出的质疑是内生性。\n"
SOURCE_TEXT = "第五章使用双向固定效应模型。工具变量采用 Lewbel 方法估计。" * 3
FULL_TEXT = (
    f"\n\n=== 答辩委员会设定（ProductFish 自动生成） ===\n{PERSONA_TEXT}"
    f"\n\n=== 论文.txt ===\n{SOURCE_TEXT}"
)


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def chat_json(self, messages, **kwargs):
        self.prompts.append(messages[0]["content"])
        return {
            "entities": [
                {"name": "周明", "type": "CommitteeChair", "summary": "答辩主席，关注内生性。",
                 "attributes": {"research_area": "产业组织"}},
                {"name": "张同学", "type": "Candidate", "summary": "论文作者。"},
                {"name": "某概念", "type": "NotInOntology", "summary": "应被丢弃"},
            ],
            "relations": [
                {"source": "周明", "target": "张同学", "type": "QUESTIONS", "fact": "周明质疑张同学的内生性处理。"},
                {"source": "周明", "target": "不存在", "type": "QUESTIONS", "fact": "应被丢弃"},
            ],
        }


@pytest.fixture
def local_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "GRAPH_BACKEND", "local")
    monkeypatch.setattr(Config, "ZEP_API_KEY", None)
    monkeypatch.setattr(Config, "UPLOAD_FOLDER", str(tmp_path))
    client = get_zep_client()
    client._llm = FakeLLM()
    return client


def _build(chunks):
    builder = GraphBuilderService()
    graph_id = builder.create_graph("测试")
    builder.set_ontology(graph_id, ONTOLOGY)
    submission = builder.add_text_batches(graph_id, chunks)
    builder._wait_for_batch(submission)
    return builder, graph_id


def test_tokenize_and_bm25_handle_chinese():
    assert "内生" in tokenize("内生性检验")
    assert tokenize("Lewbel IV") == ["lewbel", "iv"]
    docs = ["工具变量估计结果", "描述性统计", "内生性与工具变量"]
    assert bm25_rank("工具变量", docs, 5)[:2] == [0, 2] or bm25_rank("工具变量", docs, 5)[:2] == [2, 0]
    assert 1 not in bm25_rank("工具变量", docs, 5)


def test_join_chunks_removes_overlap_and_selects_persona_section():
    assert join_chunks(["abcdef", "defghi", "ghijk"]) == "abcdefghijk"
    assert select_extraction_text(FULL_TEXT, "persona").startswith("# 答辩委员会设定")
    assert "双向固定效应" not in select_extraction_text(FULL_TEXT, "persona")
    assert "双向固定效应" in select_extraction_text(FULL_TEXT, "all")
    assert select_extraction_text("没有角色设定的材料", "persona") == "没有角色设定的材料"


def test_windows_respect_size():
    parts = windows("\n".join(["字" * 40] * 10), size=100)
    assert all(len(p) <= 100 for p in parts)
    assert "".join(parts).replace("\n", "") == "字" * 400


def test_build_extracts_only_persona_and_filters_ontology(local_backend):
    chunks = [FULL_TEXT[i:i + 60] for i in range(0, len(FULL_TEXT), 50)]
    builder, graph_id = _build(chunks)

    assert len(local_backend.llm.prompts) == 1
    assert "双向固定效应" not in local_backend.llm.prompts[0]
    data = builder.get_graph_data(graph_id)
    assert sorted(n["name"] for n in data["nodes"]) == ["周明", "张同学"]
    assert [e["fact"] for e in data["edges"]] == ["周明质疑张同学的内生性处理。"]
    chair = next(n for n in data["nodes"] if n["name"] == "周明")
    assert chair["labels"] == ["Entity", "CommitteeChair"]
    assert chair["attributes"] == {"research_area": "产业组织"}

    entities = ZepEntityReader().filter_defined_entities(graph_id, defined_entity_types=["CommitteeChair"])
    assert [e.name for e in entities.entities] == ["周明"]
    assert entities.entities[0].related_edges


def test_search_covers_source_text_and_activity_memory(local_backend):
    _, graph_id = _build([FULL_TEXT])
    tools = ZepToolsService(llm_client=FakeLLM())

    source_hit = tools.search_graph(graph_id, "工具变量 Lewbel", limit=5)
    assert any("Lewbel" in fact for fact in source_hit.facts)

    updater = ZepGraphMemoryUpdater(graph_id, simulation_id="sim")
    activity = AgentActivity("reddit", 0, "周明", "CREATE_POST", {"content": "请解释反向因果\n第二行"}, 3,
                             "2026-12-07T10:00:00")
    assert updater._send_batch_activities([activity], "reddit") == 1

    hits = tools.search_graph(graph_id, "反向因果", limit=5)
    assert any("第二行" in fact for fact in hits.facts)
    chair = next(n for n in local_backend.graph.node.get_by_graph_id(graph_id).data if n.name == "周明")
    activity_edges = [e for e in local_backend.graph.node.get_edges(node_uuid=chair.uuid_) if e.name == "SIMULATION_ACTIVITY"]
    assert len(activity_edges) == 1


def test_paging_and_delete(local_backend):
    builder, graph_id = _build([FULL_TEXT])
    first = local_backend.graph.node.with_raw_response.get_by_graph_id(graph_id, limit=1)
    assert len(first.data) == 1 and first.headers["zep-next-cursor"] == "1"
    second = local_backend.graph.node.with_raw_response.get_by_graph_id(graph_id, limit=1, cursor="1")
    assert len(second.data) == 1 and second.headers == {}

    builder.delete_graph(graph_id)
    with pytest.raises(NotFoundError):
        local_backend.graph.get(graph_id)
    assert local_backend.graph.node.get_by_graph_id(graph_id).data == []


def test_failed_extraction_fails_the_build(local_backend):
    local_backend._llm.chat_json = lambda messages, **kwargs: {"entities": []}

    with pytest.raises(RuntimeError, match="failed"):
        _build([FULL_TEXT])


def test_local_backend_needs_no_zep_key(local_backend):
    assert Config.graph_configured()
    assert not any("ZEP_API_KEY" in e for e in Config.validate())


def test_orphaned_batches_fail_after_restart(local_backend, tmp_path):
    from app.utils.local_graph import LocalZep

    batch = local_backend.batch.create(metadata={})
    local_backend.store.execute("UPDATE batches SET status = 'processing' WHERE batch_id = ?", [batch.batch_id])

    restarted = LocalZep(path=local_backend.store.path)

    assert restarted.batch.get(batch.batch_id).status == "failed"


def _committee_text():
    from app.services.persona_synthesizer import normalize_committee, render_committee_document

    document = render_committee_document(normalize_committee({
        "thesis_title": "论文",
        "candidate": {"name": "张同学"},
        "members": [
            {"name": "周明", "role": "答辩主席", "likely_challenges": "内生性"},
            {"name": "韩若谷", "role": "方法专家"},
        ],
        "reviewers": [{"name": "林芳", "review_opinion": "识别需加强"}],
    }))
    return f"\n\n=== 答辩委员会设定（ProductFish 自动生成） ===\n{document}\n\n=== 论文.txt ===\n正文"


ROSTER_ONTOLOGY = {
    "entity_types": [{"name": n, "description": n, "attributes": []} for n in
                     ("Candidate", "CommitteeChair", "MethodologyExpert", "ExternalReviewer", "Person", "Organization")],
    "edge_types": [{"name": "QUESTIONS", "description": "", "source_targets": [{"source": "CommitteeChair", "target": "Candidate"}]},
                   {"name": "REVIEWS", "description": "", "source_targets": [{"source": "ExternalReviewer", "target": "Candidate"}]}],
}


def _build_roster(local_backend, text):
    builder = GraphBuilderService()
    graph_id = builder.create_graph("测试")
    builder.set_ontology(graph_id, ROSTER_ONTOLOGY)
    chunks = [text[i:i + 300] for i in range(0, len(text), 250)]
    builder._wait_for_batch(builder.add_text_batches(graph_id, chunks))
    return builder.get_graph_data(graph_id)


def test_roster_builds_entities_without_free_text_extraction(local_backend):
    calls = []

    def chat_json(messages, **kwargs):
        calls.append(messages[0]["content"])
        return {"mapping": {"答辩人": "Candidate", "答辩主席": "CommitteeChair",
                            "方法专家": "MethodologyExpert", "外审专家": "ExternalReviewer"}}

    local_backend._llm.chat_json = chat_json
    data = _build_roster(local_backend, _committee_text())

    assert len(calls) == 1 and "把下面每个角色归入" in calls[0]
    types = {n["name"]: n["labels"][1] for n in data["nodes"]}
    assert types == {"张同学": "Candidate", "周明": "CommitteeChair", "韩若谷": "MethodologyExpert", "林芳": "ExternalReviewer"}
    edges = {(e["source_node_name"], e["name"], e["target_node_name"]) for e in data["edges"]}
    assert edges == {("周明", "QUESTIONS", "张同学"), ("林芳", "REVIEWS", "张同学")}


def test_roster_mapping_falls_back_to_keywords_when_llm_fails(local_backend):
    def chat_json(messages, **kwargs):
        raise TimeoutError("relay stalled")

    local_backend._llm.chat_json = chat_json
    data = _build_roster(local_backend, _committee_text())

    types = {n["name"]: n["labels"][1] for n in data["nodes"]}
    assert types == {"张同学": "Candidate", "周明": "CommitteeChair", "韩若谷": "MethodologyExpert", "林芳": "ExternalReviewer"}


def test_roster_json_never_appears_in_search(local_backend):
    from app.utils.local_graph import strip_roster

    assert strip_roster('正文<!-- PRODUCTFISH_ROSTER [{"name": "周明"') == "正文"
    assert strip_roster('"relations": []}] -->后文') == "后文"
    assert strip_roster("普通文本") == "普通文本"

    local_backend._llm.chat_json = lambda messages, **kwargs: {"mapping": {}}
    data = _build_roster(local_backend, _committee_text())
    graph_id = data["graph_id"]
    hits = local_backend.graph.search(graph_id=graph_id, query="周明 relations summary kind", limit=50)
    assert not any("PRODUCTFISH_ROSTER" in e.fact or '"relations"' in e.fact for e in hits.edges)
