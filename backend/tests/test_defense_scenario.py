import json

import pytest

from app.api import simulation as simulation_api
from app.config import Config
from app.services import report_agent
from app.services.oasis_profile_generator import OasisProfileGenerator
from app.services.ontology_generator import OntologyGenerator
from app.services.persona_synthesizer import (
    DEFENSE_DOCUMENT_TITLE,
    PERSONA_DOCUMENT_TITLE,
    PersonaSynthesizer,
    document_title,
    normalize_committee,
    render_committee_document,
)
from app.services.simulation_config_generator import SimulationConfigGenerator
from app.services.zep_entity_reader import EntityNode
from app.utils.llm_client import LLMResponseError


COMMITTEE = {
    "thesis_title": "示例学位论文",
    "candidate": {"name": "张同学", "description": "硕士研究生"},
    "members": [
        {"name": "周明", "role": "答辩主席", "title": "教授", "research_area": "产业组织",
         "likely_challenges": "第四章机制检验缺少替代解释。", "initial_attitude": "基本认可但有保留"},
        {"name": "张同学", "role": "方法专家"},
        {"name": "陈晓", "role": "方法专家", "style": "追问到底"},
        {"name": ""},
    ],
    "reviewers": [{"name": "陈晓"}, {"name": "林芳", "review_opinion": "内生性讨论不足"}],
}


class RecordingLLM:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def chat_json(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


@pytest.fixture
def defense(monkeypatch):
    monkeypatch.setattr(Config, "SCENARIO", "defense")


def test_normalize_committee_drops_candidate_name_and_duplicates():
    committee = normalize_committee(COMMITTEE)

    assert [m["name"] for m in committee["members"]] == ["周明", "陈晓"]
    assert [r["name"] for r in committee["reviewers"]] == ["林芳"]


def test_normalize_committee_rejects_empty_committee():
    with pytest.raises(LLMResponseError):
        normalize_committee({"members": [{"name": ""}]})


def test_committee_document_states_roles_and_challenges():
    document = render_committee_document(normalize_committee(COMMITTEE))

    assert document.startswith(f"# {DEFENSE_DOCUMENT_TITLE}")
    assert "张同学是《示例学位论文》的作者和答辩人" in document
    assert "周明是答辩委员会的答辩主席，教授。周明的研究方向是产业组织" in document
    assert "周明最可能向张同学提出的质疑是第四章机制检验缺少替代解释。" in document
    assert "林芳的书面评阅意见是内生性讨论不足。" in document
    assert "。。" not in document


def test_synthesizer_uses_committee_prompt_in_defense(defense):
    llm = RecordingLLM(COMMITTEE)

    document = PersonaSynthesizer(llm_client=llm).synthesize(["论文正文"], "预演答辩")

    assert document_title() == DEFENSE_DOCUMENT_TITLE
    assert "虚构的答辩委员会" in llm.calls[0]["messages"][0]["content"]
    assert "members 必须正好 5 个" in llm.calls[0]["messages"][1]["content"]
    assert "周明" in document


def test_product_mode_is_default():
    assert Config.SCENARIO == "product"
    assert document_title() == PERSONA_DOCUMENT_TITLE


def test_ontology_prompt_switches_to_defense(defense):
    llm = RecordingLLM({"entity_types": [], "edge_types": [], "analysis_summary": "ok"})

    OntologyGenerator(llm_client=llm).generate(["论文"], "预演答辩")

    messages = llm.calls[0]["messages"]
    assert "学位论文答辩预演模拟" in messages[0]["content"]
    assert "被引用的学者" in messages[0]["content"]
    assert "答辩委员会设定中的每个角色" in messages[1]["content"]


def test_profile_prompt_switches_to_defense(defense):
    generator = object.__new__(OasisProfileGenerator)

    prompt = generator._build_individual_persona_prompt("周明", "CommitteeChair", "", {}, "")

    assert "答辩预演中的角色人设" in prompt
    assert generator._is_individual_entity("CommitteeChair")
    assert generator._is_individual_entity("Candidate")
    assert "资深教授" in generator._get_system_prompt(True)


def _entity(entity_type):
    return EntityNode(uuid="u", name="n", labels=["Entity", entity_type], summary="", attributes={})


def test_rule_based_activity_for_defense_roles(defense):
    generator = object.__new__(SimulationConfigGenerator)

    chair = generator._generate_agent_config_by_rule(_entity("CommitteeChair"))
    expert = generator._generate_agent_config_by_rule(_entity("MethodologyExpert"))
    candidate = generator._generate_agent_config_by_rule(_entity("Candidate"))

    assert chair["influence_weight"] == 3.0
    assert expert["active_hours"] == list(range(9, 19))
    assert candidate["stance"] == "supportive"


def test_event_prompt_switches_to_defense(defense):
    generator = object.__new__(SimulationConfigGenerator)
    generator.EVENT_CONFIG_CONTEXT_LENGTH = 100
    captured = {}
    generator._call_llm_with_retry = lambda prompt, system_prompt: captured.update(prompt=prompt, system=system_prompt) or {}

    generator._generate_event_config("论文", "预演答辩", [_entity("Candidate")])

    assert "答辩人的论文陈述" in captured["prompt"]
    assert "资深教授" in captured["system"]


def test_defense_report_prompts_format():
    report_agent.DEFENSE_SECTION_SYSTEM_PROMPT_TEMPLATE.format(
        report_title="t", report_summary="s", simulation_requirement="r", section_title="x", tools_description="d"
    )
    report_agent.DEFENSE_PLAN_USER_PROMPT_TEMPLATE.format(
        simulation_requirement=1, total_nodes=1, total_edges=1, entity_types=1, total_entities=1, related_facts_json=1
    )
    assert "产品" not in report_agent.DEFENSE_SECTION_SYSTEM_PROMPT_TEMPLATE
    assert "答辩预演报告" in report_agent.DEFENSE_PLAN_SYSTEM_PROMPT


def _write_sim(tmp_path, monkeypatch, *, twitter, reddit, files):
    monkeypatch.setattr(Config, "OASIS_SIMULATION_DATA_DIR", str(tmp_path))
    sim_dir = tmp_path / "sim_x"
    sim_dir.mkdir()
    (sim_dir / "state.json").write_text(
        json.dumps({"status": "ready", "config_generated": True, "enable_twitter": twitter, "enable_reddit": reddit}),
        encoding="utf-8",
    )
    (sim_dir / "simulation_config.json").write_text("{}", encoding="utf-8")
    for name in files:
        (sim_dir / name).write_text("[]", encoding="utf-8")


def test_reddit_only_simulation_counts_as_prepared(tmp_path, monkeypatch):
    _write_sim(tmp_path, monkeypatch, twitter=False, reddit=True, files=["reddit_profiles.json"])

    prepared, info = simulation_api._check_simulation_prepared("sim_x")

    assert info.get("missing_files") is None
    assert prepared is True


def test_dual_platform_still_requires_both_profiles(tmp_path, monkeypatch):
    _write_sim(tmp_path, monkeypatch, twitter=True, reddit=True, files=["reddit_profiles.json"])

    prepared, info = simulation_api._check_simulation_prepared("sim_x")

    assert prepared is False
    assert info["missing_files"] == ["twitter_profiles.csv"]


def test_interrupted_simulation_still_counts_as_prepared(tmp_path, monkeypatch):
    _write_sim(tmp_path, monkeypatch, twitter=False, reddit=True, files=["reddit_profiles.json"])
    state_file = tmp_path / "sim_x" / "state.json"
    state = json.loads(state_file.read_text(encoding="utf-8"))
    state_file.write_text(json.dumps({**state, "status": "stopping"}), encoding="utf-8")

    prepared, _ = simulation_api._check_simulation_prepared("sim_x")

    assert prepared is True


def test_report_agent_drops_interviews_when_environment_is_down(monkeypatch):
    from app.services import simulation_runner

    monkeypatch.setattr(simulation_runner.SimulationRunner, "check_env_alive", classmethod(lambda cls, sim: False))
    agent = report_agent.ReportAgent("g", "sim", "req", llm_client=object(), zep_tools=object())
    assert "interview_agents" not in agent.tools
    assert "interview_agents" not in agent._get_tools_description()

    monkeypatch.setattr(simulation_runner.SimulationRunner, "check_env_alive", classmethod(lambda cls, sim: True))
    assert "interview_agents" in report_agent.ReportAgent("g", "sim", "req", llm_client=object(), zep_tools=object()).tools
