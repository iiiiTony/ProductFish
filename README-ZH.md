<div align="center">

# ProductFish

**产品发布反馈模拟 · 学位论文答辩预演**

基于多智能体模拟：上传材料，让 AI 扮演的用户或答辩委员先讨论一遍，提前找出槽点、质疑和薄弱环节。

> **本项目基于原作者 666ghj 的 [MiroFish](https://github.com/666ghj/MiroFish) 修改**，沿用 AGPL-3.0 协议。仿真引擎来自 [OASIS](https://github.com/camel-ai/oasis)。原项目的全部功劳归原作者。

[English](./README.md) | [中文文档](./README-ZH.md)

</div>

## 📸 界面

<div align="center">
<img src="./static/image/productfish/home.png" alt="ProductFish 首页" width="90%"/>
<br/><br/>
<img src="./static/image/productfish/input.png" alt="上传材料与描述场景" width="90%"/>
</div>

## ⚡ 能做什么

| 场景 | 上传什么 | 得到什么 |
|------|---------|---------|
| **产品发布反馈**（默认） | 产品介绍、发布文案、PRD、定价方案 | 自动生成目标用户群像（分群、具名代表用户、测评者、品牌与竞品），模拟社区讨论；报告给出分群反馈、核心好评与槽点、风险和改进建议 |
| **论文答辩预演** | 学位论文（PDF / Word / TXT） | 自动生成**虚构的**答辩委员会和外审专家，委员围绕具体章节提问；报告给出关键问题清单、薄弱环节、委员分歧和回答要点 |

> 模拟用户和委员都是 LLM 扮演的，适合发布或答辩前**发现可能的问题、准备应对**，不能代替真实用户调研、A/B 测试或导师意见。

## 🔄 工作流程

1. **图谱构建**：解析材料，生成角色设定（用户群像或答辩委员会），建立本地图谱与全文检索
2. **环境搭建**：为每个角色生成人设，设定活跃时间、立场和开场帖子
3. **开始模拟**：角色在讨论区发帖、评论、点赞，发言写回图谱作为记忆
4. **报告生成**：ReportAgent 检索模拟记录与原文，撰写报告并附引用
5. **深度互动**：与任意角色对话，或追问 ReportAgent

## 🧭 与原版 MiroFish 的主要区别

- **两种场景**：`PRODUCTFISH_SCENARIO=product`（产品反馈）或 `defense`（答辩预演）；本体、人设、模拟配置、报告和采访提示词均按场景改写
- **自动生成角色**：材料里通常没有“会反馈的人”，先由 LLM 生成角色设定，并以结构化数据直接建图，不再从文字里二次抽取
- **默认不需要 Zep**：`GRAPH_BACKEND=local` 时图谱存本地 SQLite，检索用 BM25，数据不出本机；需要时可切回 Zep Cloud
- **支持 Word（.docx）上传**，表格按行保留
- **适配 OpenAI 兼容中转站**：流式调用、并发上限、429 退避、断流重试、单次调用时限、推理失控中止
- **修复**：模拟时钟从 0 点起导致整段无人发言、单平台模拟不记录动作、中断后无法重启、开场帖重复记录、报告阶段采访必然失败、后端重启后前端一直等待
- **界面**：可收起、拖动调整高度的日志面板；构建失败时显示原因和“重新构建”
- **Docker**：拆成精简的后端镜像和 nginx 前端，只开放一个端口

## 🚀 快速开始（Docker，推荐）

```bash
cp .env.example .env      # 填写 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL_NAME
docker compose up -d --build
```

浏览器打开 `http://localhost:3000`。停止用 `docker compose down`，数据保留在 `backend/uploads`。

- `frontend`：打包后的页面 + nginx，把 `/api` 转发给后端
- `backend`：Python 后端与模拟进程，读取根目录 `.env`
- 首次构建需要安装 torch 等依赖，建议给 Docker 分配 8 GB 内存（x86 机器上 torch 会带 CUDA 库，镜像更大）

## ⚙️ 主要配置（`.env`）

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL_NAME` | — | 任意 OpenAI 兼容接口，地址一般以 `/v1` 结尾 |
| `PRODUCTFISH_SCENARIO` | `product` | `product` 产品发布反馈，`defense` 论文答辩预演 |
| `GRAPH_BACKEND` | `local` | `local` 本地 SQLite；`zep` 使用 Zep Cloud（需填 `ZEP_API_KEY`） |
| `LLM_MAX_CONCURRENCY` | `5` | 同时进行的 LLM 请求数。免费或个人中转账号常限制并发，可设为 `1` |
| `LLM_STREAM` | `true` | 流式调用，避免中转站切断长请求 |
| `LLM_STREAM_MAX_SECONDS` | `900` | 单次调用最长时间，超时或断流自动重试两次 |
| `LLM_MAX_REASONING_CHARS` | `40000` | 推理模型给出正文前的思考上限 |
| `PRODUCT_PERSONA_COUNT` / `PRODUCT_REVIEWER_COUNT` | `24` / `3` | 产品场景生成的代表用户数和测评者数 |
| `DEFENSE_COMMITTEE_SIZE` / `DEFENSE_REVIEWER_COUNT` | `5` / `2` | 答辩场景的委员人数和外审专家人数 |

完整说明见 [`.env.example`](./.env.example)。

## 🛠 源码运行

需要 Node.js 18+、Python 3.11–3.12、[uv](https://docs.astral.sh/uv/)。

```bash
cp .env.example .env
npm run setup:all     # 安装前端与后端依赖
npm run dev           # 前端 http://localhost:3000，后端 http://localhost:5001
```

后端测试：`cd backend && uv run pytest`

## ⚠️ 已知限制

- 免费或限速的模型会让全流程很慢（一次答辩预演约 45 分钟），但会自动重试，不会无限卡住
- 生成报告前需先停止模拟；报告阶段不提供“采访”工具
- 报告引用有时会混入预设的角色设定，或张冠李戴说话人，重要结论请对照右侧的检索出处核对

## 📄 致谢与协议

- 原项目：[MiroFish](https://github.com/666ghj/MiroFish)，作者 666ghj，MiroFish 得到盛大集团的支持与孵化
- 仿真引擎：[OASIS](https://github.com/camel-ai/oasis)，CAMEL-AI 团队
- 本项目遵循 [AGPL-3.0](./LICENSE)，修改内容同样以 AGPL-3.0 开源
