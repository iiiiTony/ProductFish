import io

import pytest

from app import create_app
from app.api import graph as graph_api
from app.models.project import ProjectManager
from app.services.oasis_profile_generator import OasisProfileGenerator
from app.services.persona_synthesizer import (
    PERSONA_DOCUMENT_TITLE,
    PersonaSynthesizer,
    normalize_personas,
    render_persona_document,
)
from app.services.simulation_config_generator import SimulationConfigGenerator
from app.services.zep_entity_reader import EntityNode
from app.utils.llm_client import LLMResponseError


LLM_RESULT = {
    "product_name": "静音耳机X1",
    "brand_account": {"name": "声越官方", "description": "发布方官方账号"},
    "competitors": [{"name": "竞品Y", "description": "同价位竞品"}, {"name": ""}],
    "segments": [
        {"name": "通勤用户", "share": 0.6, "description": "每天坐地铁", "core_needs": "降噪", "pain_points": "续航"},
        {"name": "学生用户", "share": 0.4, "description": "预算有限"},
    ],
    "users": [
        {"name": "张伟", "segment": "通勤用户", "age": 31, "occupation": "程序员", "location": "上海",
         "current_solution": "竞品Y。", "needs": "降噪", "concerns": "价格偏高", "initial_attitude": "观望",
         "channels": "小红书"},
        {"name": "张伟", "segment": "学生用户"},
        {"name": "李娜", "segment": "不存在的分群"},
        {"name": ""},
        "not-a-dict",
    ],
    "reviewers": [{"name": "数码老王", "platform": "B站", "focus": "降噪实测"}, {"name": "李娜"}],
}


class RecordingLLM:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def chat_json(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


def test_normalize_drops_invalid_and_duplicate_entries():
    personas = normalize_personas(LLM_RESULT)

    assert [u["name"] for u in personas["users"]] == ["张伟", "李娜"]
    assert personas["users"][1]["segment"] == "不存在的分群"
    assert [r["name"] for r in personas["reviewers"]] == ["数码老王"]
    assert [c["name"] for c in personas["competitors"]] == ["竞品Y"]


def test_normalize_rejects_result_without_users():
    with pytest.raises(LLMResponseError):
        normalize_personas({"users": [{"name": " "}]})


def test_rendered_document_names_every_entity_with_its_relations():
    document = render_persona_document(normalize_personas(LLM_RESULT))

    assert document.startswith(f"# {PERSONA_DOCUMENT_TITLE}")
    assert "声越官方是「静音耳机X1」的品牌官方账号" in document
    assert "竞品Y是「静音耳机X1」的竞品" in document
    assert "通勤用户，约占目标用户的60%" in document
    assert "张伟属于通勤用户，31岁，程序员，现居上海。张伟目前使用竞品Y。" in document
    assert "张伟对「静音耳机X1」的初始态度是观望。张伟常在小红书讨论产品。" in document
    assert "李娜属于不存在的分群。" in document
    assert "数码老王是活跃在B站的测评者" in document
    assert "。。" not in document


def test_synthesizer_clamps_counts_and_sends_requirement():
    llm = RecordingLLM(LLM_RESULT)

    PersonaSynthesizer(llm_client=llm).synthesize(
        ["产品介绍"], "下周发布，定价899", user_count=500, reviewer_count=-1
    )

    user_message = llm.calls[0]["messages"][1]["content"]
    assert "下周发布，定价899" in user_message
    assert "users 必须正好 60 个" in user_message
    assert "reviewers 必须正好 0 个" in user_message


def test_ontology_api_prepends_persona_document_and_saves_it(tmp_path, monkeypatch):
    seen = {}

    class StubSynthesizer:
        def synthesize(self, **kwargs):
            return "# Personas\n\n张伟属于通勤用户。\n"

    class RecordingGenerator:
        def generate(self, **kwargs):
            seen.update(kwargs)
            return {"entity_types": [], "edge_types": [], "analysis_summary": "ok"}

    monkeypatch.setattr(ProjectManager, "PROJECTS_DIR", str(tmp_path))
    monkeypatch.setattr(graph_api, "PersonaSynthesizer", StubSynthesizer)
    monkeypatch.setattr(graph_api, "OntologyGenerator", RecordingGenerator)

    app = create_app()
    app.config.update(TESTING=True)
    response = app.test_client().post(
        "/api/graph/ontology/generate",
        data={
            "simulation_requirement": "新品发布",
            "files": (io.BytesIO("产品介绍正文".encode("utf-8")), "brief.md"),
        },
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert seen["document_texts"][0].startswith("# Personas")
    assert "产品介绍正文" in seen["document_texts"][1]

    project_id = response.json["data"]["project_id"]
    text = ProjectManager.get_extracted_text(project_id)
    assert text.index("张伟属于通勤用户") < text.index("产品介绍正文")
    generated = [f for f in response.json["data"]["files"] if f.get("generated")]
    assert generated[0]["filename"] == f"{PERSONA_DOCUMENT_TITLE}.md"
    saved = tmp_path / project_id / "files" / generated[0]["filename"]
    assert saved.read_text(encoding="utf-8").startswith("# Personas")


@pytest.mark.parametrize(
    ("entity_type", "individual"),
    [
        ("EarlyAdopter", True),
        ("PriceSensitiveUser", True),
        ("CompetitorUser", True),
        ("TechReviewer", True),
        ("Person", True),
        ("Brand", False),
        ("Competitor", False),
        ("MediaOutlet", False),
        ("Organization", False),
    ],
)
def test_product_entity_types_are_classified(entity_type, individual):
    generator = object.__new__(OasisProfileGenerator)

    assert generator._is_individual_entity(entity_type) is individual


def test_rule_based_profile_for_brand_is_an_institution():
    generator = object.__new__(OasisProfileGenerator)

    profile = generator._generate_profile_rule_based("声越官方", "Brand", "", {})

    assert profile["gender"] == "other"
    assert profile["age"] == 30


def _entity(entity_type):
    return EntityNode(uuid="u", name="n", labels=["Entity", entity_type], summary="", attributes={})


def test_rule_based_activity_for_product_roles():
    generator = object.__new__(SimulationConfigGenerator)

    brand = generator._generate_agent_config_by_rule(_entity("Brand"))
    competitor = generator._generate_agent_config_by_rule(_entity("Competitor"))
    competitor_user = generator._generate_agent_config_by_rule(_entity("CompetitorUser"))
    reviewer = generator._generate_agent_config_by_rule(_entity("TechReviewer"))

    assert brand["stance"] == "supportive" and brand["influence_weight"] == 3.0
    assert competitor["stance"] == "observer"
    assert competitor_user["influence_weight"] == 1.0
    assert reviewer["influence_weight"] == 2.2
