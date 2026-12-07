"""
目标用户群像生成服务
产品文档通常只描述产品本身，不包含会给出反馈的用户。
本服务根据产品材料和模拟需求，生成一份带有具名代表用户的群像文档，
随原始材料一起写入知识图谱，使后续实体抽取能得到可模拟的用户 Agent。
"""

import json
import logging
from typing import Any, Dict, List, Optional

from ..config import Config
from ..utils.llm_client import LLMClient, LLMResponseError
from ..utils.locale import get_language_instruction

logger = logging.getLogger(__name__)

PERSONA_DOCUMENT_TITLE = "目标用户群像（ProductFish 自动生成）"
DEFENSE_DOCUMENT_TITLE = "答辩委员会设定（ProductFish 自动生成）"


ROSTER_MARKER = "PRODUCTFISH_ROSTER"


def roster_block(entries: List[Dict[str, Any]]) -> str:
    """角色设定的结构化副本，本地图谱据此直接建实体，不必再让 LLM 从文字里抽回来。

    每项: name, role, summary, kind(person/organization), relations[{target, fact, hint}]
    """
    return f"<!-- {ROSTER_MARKER} {json.dumps(entries, ensure_ascii=False)} -->"


def document_title() -> str:
    return DEFENSE_DOCUMENT_TITLE if Config.is_defense() else PERSONA_DOCUMENT_TITLE

MAX_SOURCE_LENGTH = 30000

PERSONA_SYSTEM_PROMPT = """你是一名资深用户研究员和产品经理。你的任务是根据产品材料和模拟需求，设计一组会在产品发布后给出反馈的**目标用户群像**，用于产品发布反馈模拟。

**重要：你必须输出有效的JSON格式数据，不要输出任何其他内容。**

## 设计要求

1. **用户分群**：划分 4-6 个目标用户分群（如早期尝鲜者、重度专业用户、价格敏感用户、竞品老用户、潜在流失用户等），给出每个分群在目标用户中的大致占比（share，0-1 之间，合计约为 1）。
2. **具名代表用户**：按分群占比分配代表用户，每个用户必须有一个真实感的姓名（中文语境用中文姓名），不要用"用户A"之类的代号。
3. **态度要有分布**：用户对产品的初始态度要覆盖热情、谨慎乐观、观望、怀疑、抵触，不要全部是正面态度；至少 1/4 的用户应带有明确顾虑或负面倾向。
4. **贴合材料**：用户的需求、痛点、现有替代方案必须与产品材料和模拟需求相符，不要虚构产品没有的功能。
5. **测评者/KOL**：设计若干会公开测评该产品的科技博主、行业分析师或垂直社区意见领袖。
6. **品牌与竞品**：给出发布产品的品牌官方账号，以及材料中出现或明显相关的竞品（没有就留空数组，不要编造具体公司名）。

## 输出格式

```json
{
    "product_name": "产品名称",
    "brand_account": {"name": "品牌官方账号名称", "description": "账号定位"},
    "competitors": [{"name": "竞品名称", "description": "与本产品的关系"}],
    "segments": [
        {
            "name": "分群名称",
            "share": 0.3,
            "description": "分群特征",
            "core_needs": "核心需求",
            "pain_points": "主要痛点"
        }
    ],
    "users": [
        {
            "name": "姓名",
            "segment": "所属分群名称（必须与 segments 中的 name 一致）",
            "age": 28,
            "occupation": "职业",
            "location": "所在城市",
            "background": "与产品相关的背景经历",
            "current_solution": "目前用什么解决这个需求（竞品/替代方案）",
            "needs": "最在意的需求",
            "concerns": "最大的顾虑",
            "initial_attitude": "热情/谨慎乐观/观望/怀疑/抵触 之一",
            "channels": "常去的讨论渠道"
        }
    ],
    "reviewers": [
        {
            "name": "测评者姓名或账号名",
            "platform": "主要平台",
            "focus": "测评关注点",
            "audience": "受众画像"
        }
    ]
}
```"""


DEFENSE_SYSTEM_PROMPT = """你是一位熟悉研究生培养和学位论文答辩流程的资深教授。你的任务是根据学位论文和模拟需求，设计一个**虚构的答辩委员会**，用于答辩预演模拟。

**重要：你必须输出有效的JSON格式数据，不要输出任何其他内容。**

## 设计要求

1. **委员构成**：按该学科硕士/博士答辩的常见构成设计委员，覆盖答辩主席、计量或研究方法专家、本领域理论专家、相近领域或实务视角专家。
2. **全部虚构**：委员姓名必须是虚构的中文姓名，不得使用论文中出现的作者、被引学者或任何真实存在的知名学者姓名。
3. **关注点必须来自论文**：每位委员最可能提出的质疑，必须针对论文中真实存在的内容（研究设计、识别策略、变量测度、样本、机制检验、稳健性、结论外推、写作规范等），写得具体，指出对应的章节或分析。
4. **态度要有差异**：至少有一位委员偏严格挑剔，至少有一位关注方法细节，不要所有人都认可论文。
5. **外审专家**：设计若干外审（盲审）专家，他们已经书面审阅过论文，会给出评阅意见。

## 输出格式

```json
{
    "thesis_title": "论文题目",
    "candidate": {"name": "答辩人（用论文中的作者姓名，没有则写「答辩人」）", "description": "答辩人与研究简介"},
    "members": [
        {
            "name": "虚构姓名",
            "role": "答辩主席/方法专家/领域专家/实务专家 之一",
            "title": "职称",
            "research_area": "研究方向",
            "focus": "评判论文时最看重什么",
            "likely_challenges": "最可能提出的2-3个具体质疑（指明章节或分析）",
            "style": "提问风格",
            "initial_attitude": "认可/基本认可但有保留/存疑/严格挑剔 之一"
        }
    ],
    "reviewers": [
        {
            "name": "虚构姓名",
            "title": "职称",
            "research_area": "研究方向",
            "review_opinion": "书面评阅的主要意见（具体到章节）"
        }
    ]
}
```"""


class PersonaSynthesizer:
    """根据产品材料生成目标用户群像文档"""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm_client = llm_client or LLMClient()

    def synthesize(
        self,
        document_texts: List[str],
        simulation_requirement: str,
        additional_context: Optional[str] = None,
        user_count: Optional[int] = None,
        reviewer_count: Optional[int] = None,
    ) -> str:
        """生成目标用户群像（答辩场景下为答辩委员会），返回可写入图谱的 Markdown 文档"""
        if Config.is_defense():
            return self._synthesize_committee(document_texts, simulation_requirement, additional_context)
        user_count = max(4, min(user_count or Config.PRODUCT_PERSONA_COUNT, 60))
        reviewer_count = max(0, min(reviewer_count if reviewer_count is not None else Config.PRODUCT_REVIEWER_COUNT, 10))

        source = "\n\n---\n\n".join(document_texts)
        if len(source) > MAX_SOURCE_LENGTH:
            source = source[:MAX_SOURCE_LENGTH] + "\n\n...(产品材料过长，已截断)..."

        user_message = f"""## 模拟需求

{simulation_requirement}

## 产品材料

{source}
"""
        if additional_context:
            user_message += f"\n## 额外说明\n\n{additional_context}\n"
        user_message += f"""
请生成目标用户群像：
- users 必须正好 {user_count} 个，按分群占比分配
- reviewers 必须正好 {reviewer_count} 个
- 所有姓名不能重复
"""

        result = self.llm_client.chat_json(
            messages=[
                {"role": "system", "content": f"{PERSONA_SYSTEM_PROMPT}\n\n{get_language_instruction()}"},
                {"role": "user", "content": user_message},
            ],
            temperature=0.7,
            max_tokens=None,
            max_attempts=2,
        )
        return render_persona_document(normalize_personas(result))

    def _synthesize_committee(
        self,
        document_texts: List[str],
        simulation_requirement: str,
        additional_context: Optional[str],
    ) -> str:
        member_count = max(3, min(Config.DEFENSE_COMMITTEE_SIZE, 9))
        reviewer_count = max(0, min(Config.DEFENSE_REVIEWER_COUNT, 5))

        source = "\n\n---\n\n".join(document_texts)
        if len(source) > MAX_SOURCE_LENGTH:
            source = source[:MAX_SOURCE_LENGTH] + "\n\n...(论文过长，已截断)..."

        user_message = f"""## 模拟需求

{simulation_requirement}

## 学位论文

{source}
"""
        if additional_context:
            user_message += f"\n## 额外说明\n\n{additional_context}\n"
        user_message += f"""
请设计答辩委员会：
- members 必须正好 {member_count} 个，其中第1个是答辩主席
- reviewers 必须正好 {reviewer_count} 个
- 所有姓名不能重复，且都是虚构的
"""

        result = self.llm_client.chat_json(
            messages=[
                {"role": "system", "content": f"{DEFENSE_SYSTEM_PROMPT}\n\n{get_language_instruction()}"},
                {"role": "user", "content": user_message},
            ],
            temperature=0.7,
            max_tokens=None,
            max_attempts=2,
        )
        return render_committee_document(normalize_committee(result))


def normalize_personas(result: Dict[str, Any]) -> Dict[str, Any]:
    """清洗 LLM 返回的群像：去掉无名和重名条目，校正分群引用"""
    if not isinstance(result, dict):
        raise LLMResponseError("Persona synthesis returned a non-object JSON value")

    segments = [s for s in result.get("segments") or [] if isinstance(s, dict) and str(s.get("name", "")).strip()]
    segment_names = {str(s["name"]).strip() for s in segments}

    seen = set()
    users = []
    for user in result.get("users") or []:
        if not isinstance(user, dict):
            continue
        name = str(user.get("name", "")).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        segment = str(user.get("segment", "")).strip()
        users.append({**user, "name": name, "segment": segment if segment in segment_names else (segment or "其他用户")})

    if not users:
        raise LLMResponseError("Persona synthesis returned no usable users")

    reviewers = []
    for reviewer in result.get("reviewers") or []:
        if not isinstance(reviewer, dict):
            continue
        name = str(reviewer.get("name", "")).strip()
        if name and name not in seen:
            seen.add(name)
            reviewers.append({**reviewer, "name": name})

    brand = result.get("brand_account") if isinstance(result.get("brand_account"), dict) else {}
    competitors = [
        c for c in result.get("competitors") or []
        if isinstance(c, dict) and str(c.get("name", "")).strip()
    ]

    logger.info(f"目标用户群像: {len(segments)} 个分群, {len(users)} 个用户, {len(reviewers)} 个测评者")
    return {
        "product_name": str(result.get("product_name") or "该产品").strip(),
        "brand_account": brand,
        "competitors": competitors,
        "segments": segments,
        "users": users,
        "reviewers": reviewers,
    }


def render_persona_document(personas: Dict[str, Any]) -> str:
    """把群像渲染成叙述性文本，便于图谱抽取出用户实体及其与产品、竞品的关系"""
    product = personas["product_name"]
    lines = [
        f"# {PERSONA_DOCUMENT_TITLE}",
        "",
        f"本文档描述「{product}」发布后可能参与讨论和反馈的目标用户、测评者、品牌官方账号与竞品，用于产品发布反馈模拟。",
        "",
    ]

    roster: List[Dict[str, Any]] = []
    brand = personas["brand_account"]
    if brand.get("name"):
        text = f"{brand['name']}是「{product}」的品牌官方账号，负责发布产品信息并回应用户反馈。{_sentence(brand.get('description'))}"
        lines += ["## 品牌官方账号", "", text, ""]
        roster.append({"name": brand["name"], "role": "品牌官方账号", "kind": "organization", "summary": text, "relations": []})

    if personas["competitors"]:
        lines += ["## 竞品", ""]
        for c in personas["competitors"]:
            text = f"{c['name']}是「{product}」的竞品。{_sentence(c.get('description'))}"
            lines.append(f"- {text}")
            roster.append({"name": c["name"], "role": "竞品", "kind": "organization", "summary": text, "relations": (
                [{"target": brand["name"], "fact": text, "hint": "COMPET"}] if brand.get("name") else []
            )})
        lines.append("")

    if personas["segments"]:
        lines += ["## 用户分群", ""]
        for s in personas["segments"]:
            share = s.get("share")
            share_text = f"，约占目标用户的{round(float(share) * 100)}%" if isinstance(share, (int, float)) else ""
            lines.append(
                f"- {s['name']}{share_text}。{_sentence(s.get('description'))}"
                + (f"核心需求：{_sentence(s['core_needs'])}" if s.get("core_needs") else "")
                + (f"主要痛点：{_sentence(s['pain_points'])}" if s.get("pain_points") else "")
            )
        lines.append("")

    lines += ["## 代表用户", ""]
    for u in personas["users"]:
        profile = "，".join(
            str(v) for v in (
                f"{u['age']}岁" if u.get("age") else "",
                u.get("occupation", ""),
                f"现居{u['location']}" if u.get("location") else "",
            ) if v
        )
        name = u["name"]
        sentences = [f"{name}属于{u['segment']}" + (f"，{profile}" if profile else "")]
        for key, prefix, suffix in (
            ("background", "", ""),
            ("current_solution", f"{name}目前使用", ""),
            ("needs", f"{name}最在意", ""),
            ("concerns", f"{name}最大的顾虑是", ""),
            ("initial_attitude", f"{name}对「{product}」的初始态度是", ""),
            ("channels", f"{name}常在", "讨论产品"),
        ):
            if u.get(key):
                sentences.append(prefix + str(u[key]).strip().rstrip("。.") + suffix)
        text = "。".join(sentences) + "。"
        lines += [text, ""]
        relations = [{"target": brand["name"], "fact": text, "hint": "USE|REVIEW|COMMENT"}] if brand.get("name") else []
        roster.append({"name": name, "role": u["segment"], "kind": "person", "summary": text, "relations": relations})

    if personas["reviewers"]:
        lines += ["## 测评者与意见领袖", ""]
        for r in personas["reviewers"]:
            text = (
                f"{r['name']}是活跃在{r.get('platform', '社区')}的测评者，会公开测评「{product}」，"
                f"关注{r.get('focus', '产品体验')}，受众是{r.get('audience', '对该品类感兴趣的用户')}。"
            )
            lines += [text, ""]
            relations = [{"target": brand["name"], "fact": text, "hint": "REVIEW"}] if brand.get("name") else []
            roster.append({"name": r["name"], "role": "测评者", "kind": "person", "summary": text, "relations": relations})

    lines.append(roster_block(roster))
    return "\n".join(lines).strip() + "\n"


def _sentence(text: Any) -> str:
    """把可选的自由文本补成以句号结尾的句子，空值返回空串"""
    text = str(text or "").strip()
    if not text:
        return ""
    return text if text[-1] in "。！？.!?" else text + "。"


def normalize_committee(result: Dict[str, Any]) -> Dict[str, Any]:
    """清洗 LLM 返回的委员会：去掉无名和重名条目"""
    if not isinstance(result, dict):
        raise LLMResponseError("Committee synthesis returned a non-object JSON value")

    candidate = result.get("candidate") if isinstance(result.get("candidate"), dict) else {}
    candidate_name = str(candidate.get("name") or "答辩人").strip()
    seen = {candidate_name}

    def named(items):
        kept = []
        for item in items or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            if name and name not in seen:
                seen.add(name)
                kept.append({**item, "name": name})
        return kept

    members = named(result.get("members"))
    if not members:
        raise LLMResponseError("Committee synthesis returned no usable members")

    logger.info(f"答辩委员会: {len(members)} 位委员")
    return {
        "thesis_title": str(result.get("thesis_title") or "本论文").strip(),
        "candidate": {**candidate, "name": candidate_name},
        "members": members,
        "reviewers": named(result.get("reviewers")),
    }


def render_committee_document(committee: Dict[str, Any]) -> str:
    """把委员会设定渲染成叙述性文本，便于图谱抽取委员实体及其与论文、答辩人的关系"""
    title = committee["thesis_title"]
    candidate = committee["candidate"]["name"]
    candidate_text = f"{candidate}是《{title}》的作者和答辩人，需要在答辩中陈述研究并回答委员的提问。{_sentence(committee['candidate'].get('description'))}"
    roster: List[Dict[str, Any]] = [
        {"name": candidate, "role": "答辩人", "kind": "person", "summary": candidate_text, "relations": []}
    ]
    lines = [
        f"# {DEFENSE_DOCUMENT_TITLE}",
        "",
        f"本文档描述学位论文《{title}》答辩预演中的答辩人、答辩委员会委员与外审专家。委员和外审专家均为虚构人物，仅用于答辩预演模拟。",
        "",
        "## 答辩人",
        "",
        candidate_text,
        "",
        "## 答辩委员会",
        "",
    ]
    for m in committee["members"]:
        name = m["name"]
        sentences = [f"{name}是答辩委员会的{m.get('role') or '委员'}" + (f"，{m['title']}" if m.get("title") else "")]
        for key, prefix in (
            ("research_area", f"{name}的研究方向是"),
            ("focus", f"{name}评判论文时最看重"),
            ("likely_challenges", f"{name}最可能向{candidate}提出的质疑是"),
            ("style", f"{name}的提问风格是"),
            ("initial_attitude", f"{name}对《{title}》的初始态度是"),
        ):
            if m.get(key):
                sentences.append(prefix + str(m[key]).strip().rstrip("。."))
        text = "。".join(sentences) + "。"
        lines += [text, ""]
        relations = [{"target": candidate, "fact": f"{name}向{candidate}提出质疑：{str(m['likely_challenges']).strip()}",
                      "hint": "QUESTION|CHALLENG"}] if m.get("likely_challenges") else []
        roster.append({"name": name, "role": m.get("role") or "委员", "kind": "person", "summary": text, "relations": relations})

    if committee["reviewers"]:
        lines += ["## 外审专家", ""]
        for r in committee["reviewers"]:
            name = r["name"]
            sentences = [f"{name}是《{title}》的外审专家" + (f"，{r['title']}" if r.get("title") else "")]
            if r.get("research_area"):
                sentences.append(f"{name}的研究方向是{str(r['research_area']).strip().rstrip('。.')}")
            if r.get("review_opinion"):
                sentences.append(f"{name}的书面评阅意见是{str(r['review_opinion']).strip().rstrip('。.')}")
            text = "。".join(sentences) + "。"
            lines += [text, ""]
            relations = [{"target": candidate, "fact": f"{name}的书面评阅意见：{str(r['review_opinion']).strip()}",
                          "hint": "REVIEW"}] if r.get("review_opinion") else []
            roster.append({"name": name, "role": "外审专家", "kind": "person", "summary": text, "relations": relations})

    lines.append(roster_block(roster))
    return "\n".join(lines).strip() + "\n"
