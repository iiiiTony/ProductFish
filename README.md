<div align="center">

# ProductFish

**Product launch feedback simulation · Thesis defense rehearsal**

Multi-agent simulation: upload your documents and let AI-played users or defense committee members discuss them first, so you can spot complaints, challenges and weak points in advance.

> **ProductFish is a modified version of [MiroFish](https://github.com/666ghj/MiroFish) by 666ghj**, released under the same AGPL-3.0 license. The simulation engine is [OASIS](https://github.com/camel-ai/oasis). All credit for the original project goes to its authors.

[English](./README.md) | [中文文档](./README-ZH.md)

</div>

## 📸 Screenshots

<div align="center">
<img src="./static/image/productfish/home.png" alt="ProductFish home" width="90%"/>
<br/><br/>
<img src="./static/image/productfish/input.png" alt="Upload documents and describe the scenario" width="90%"/>
</div>

## ⚡ What it does

| Scenario | Upload | You get |
|----------|--------|---------|
| **Product launch feedback** (default) | Product brief, launch copy, PRD, pricing plan | Generated target personas (segments, named representative users, reviewers, brand and competitors) discussing your launch; a report with segment feedback, key praise and complaints, risks and recommendations |
| **Thesis defense rehearsal** | Thesis (PDF / Word / TXT) | A **fictional** defense committee and external reviewers questioning specific chapters; a report with the key questions, weak points, disagreements and answer outlines |

> Simulated users and reviewers are played by an LLM. Use the results to find likely issues and prepare before a launch or defense. They do not replace real user research, A/B tests or your advisor's feedback.

## 🔄 Workflow

1. **Graph build**: parse documents, generate the cast (personas or committee), build a local graph and full-text index
2. **Environment setup**: generate a persona per agent, plus activity hours, stance and opening posts
3. **Simulation**: agents post, comment and like on a forum; activity is written back as memory
4. **Report**: ReportAgent searches the simulation record and source text and writes a cited report
5. **Interaction**: chat with any agent or ask ReportAgent follow-up questions

## 🧭 Main changes from MiroFish

- **Two scenarios**: `PRODUCTFISH_SCENARIO=product` or `defense`; ontology, persona, config, report and interview prompts are rewritten per scenario
- **Generated cast**: documents rarely contain the people who give feedback, so an LLM generates them first; the structured roster is used directly to build the graph
- **No Zep account needed**: `GRAPH_BACKEND=local` stores the graph in SQLite with BM25 search, keeping data on your machine; Zep Cloud remains optional
- **Word `.docx` upload**, with table rows preserved
- **Robust with OpenAI-compatible relays**: streaming, concurrency cap, 429 backoff, retries on dropped streams, per-call time limit, runaway-reasoning cutoff
- **Fixes**: simulation clock starting at midnight (no agent ever active in short runs), single-platform runs not logging actions, interrupted runs not restartable, duplicated opening posts, report interviews that could never succeed, frontend waiting forever after a backend restart
- **UI**: collapsible, resizable log panels; failed builds show the reason and a retry button
- **Docker**: slim backend image plus an nginx frontend on a single port

## 🚀 Quick start (Docker, recommended)

```bash
cp .env.example .env      # set LLM_API_KEY / LLM_BASE_URL / LLM_MODEL_NAME
docker compose up -d --build
```

Open `http://localhost:3000`. Stop with `docker compose down`; data stays in `backend/uploads`. The first build installs torch and friends; give Docker about 8 GB of memory (on x86 the torch wheel includes CUDA libraries and is much larger).

## ⚙️ Key settings (`.env`)

| Variable | Default | Meaning |
|----------|---------|---------|
| `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL_NAME` | — | Any OpenAI-compatible API; the base URL usually ends with `/v1` |
| `PRODUCTFISH_SCENARIO` | `product` | `product` or `defense` |
| `GRAPH_BACKEND` | `local` | `local` SQLite, or `zep` for Zep Cloud (needs `ZEP_API_KEY`) |
| `LLM_MAX_CONCURRENCY` | `5` | Concurrent LLM requests; set `1` for free or personal relay accounts |
| `LLM_STREAM` | `true` | Stream completions so relays do not drop long requests |
| `LLM_STREAM_MAX_SECONDS` | `900` | Per-call time limit; timeouts and dropped streams are retried twice |
| `LLM_MAX_REASONING_CHARS` | `40000` | Reasoning budget before an answer starts |
| `PRODUCT_PERSONA_COUNT` / `PRODUCT_REVIEWER_COUNT` | `24` / `3` | Personas and reviewers in the product scenario |
| `DEFENSE_COMMITTEE_SIZE` / `DEFENSE_REVIEWER_COUNT` | `5` / `2` | Committee members and external reviewers in the defense scenario |

See [`.env.example`](./.env.example) for all options.

## 🛠 Run from source

Requires Node.js 18+, Python 3.11–3.12 and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env
npm run setup:all
npm run dev           # frontend http://localhost:3000, backend http://localhost:5001
```

Backend tests: `cd backend && uv run pytest`

## ⚠️ Known limitations

- Free or rate-limited models make a full run slow (about 45 minutes for a defense rehearsal), but calls are retried rather than hanging forever
- Stop the simulation before generating a report; the interview tool is unavailable during report generation
- Report quotes can occasionally mix in the pre-generated cast or misattribute a speaker; check important claims against the cited evidence

## 📄 Credits and license

- Original project: [MiroFish](https://github.com/666ghj/MiroFish) by 666ghj, supported and incubated by Shanda Group
- Simulation engine: [OASIS](https://github.com/camel-ai/oasis) by the CAMEL-AI team
- Licensed under [AGPL-3.0](./LICENSE); modifications are released under the same license
