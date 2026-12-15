# Multi-Chat

Local-first multi-agent roundtable discussions for research, product thinking, technical review, and decision support.

Multi-Chat turns one question into a structured AI roundtable: a host creates an agenda, guests prepare from different perspectives, the discussion streams in real time, the user can ask follow-up questions, and the session can be exported as a report.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green?logo=fastapi)
![Vue](https://img.shields.io/badge/Vue_3-CDN-brightgreen?logo=vue.js)
![License](https://img.shields.io/badge/License-MIT-black)

## What It Does

- Runs multi-agent discussions with a configurable host and role-based guests. Each seat can use a different model or account.
- Supports OpenAI, DeepSeek, Claude, Gemini, Ollama, and other OpenAI-compatible providers through one model adapter.
- Generates a discussion agenda from the user's topic before guests speak.
- Streams guest responses in real time through the meeting interface.
- Supports audience Q&A after the agenda, with the host assigning guests to answer.
- Uses Tavily web search optionally during guest preparation and host answers.
- Adds optional vector memory for richer awareness of prior viewpoints and emotional tone.
- Saves meeting history locally and exports summaries or full conversation logs.

## Why This Project Exists

Most chat tools optimize for one assistant answering one user. Multi-Chat explores a different workflow: several AI participants can reason from different stances, challenge each other, and help the user compare trade-offs before making a decision.

Useful scenarios include:

- product planning and feature review
- research question exploration
- strategy debates and red-team thinking
- architecture or implementation review
- writing, brainstorming, and critique sessions
- personal decision support with multiple perspectives

## Project Status

Multi-Chat is an early-stage open source project, but the core workflow is already usable:

1. configure one or more model providers
2. create a meeting topic
3. choose host style and guest roles
4. generate and revise the agenda
5. run the streamed discussion
6. ask follow-up questions
7. export the session report

The current priority is to make the project easier to install, test, extend, and maintain in the open.

## Quick Start

### Docker Compose

The easiest way to run Multi-Chat locally is Docker Compose:

```bash
docker compose up --build
```

Then open:

- Frontend: `http://localhost:8080`
- Backend health check: `http://localhost:8001/health`

The backend stores meeting history in a Docker volume named `multi-agent-chat_backend-data`, so local history survives container restarts.

To stop the app:

```bash
docker compose down
```

### Prerequisites

- Python 3.11+
- A modern browser such as Chrome, Edge, or Safari
- At least one API key for an OpenAI-compatible model provider, or a local Ollama model

### Meeting credentials and backups

The backend keeps provider and search keys encrypted separately from meeting history. On first startup after upgrading, it migrates existing records in one database transaction. The encryption key defaults to a file beside the SQLite database (for example, `/data/meetings.db.key` in Docker). Set `MULTI_CHAT_KEY_FILE` to choose another persistent, backend-only path. Back up this key securely along with the database to retain the ability to resume meetings. Backups made before the migration may contain plaintext credentials.

### Start Backend

```bash
cd backend
pip install -r requirements.txt
python -m uvicorn main_v2:app --host 127.0.0.1 --port 8001
```

### Open Frontend

From the repository root, use a second terminal to run `python -m http.server 8080 --bind 127.0.0.1 --directory frontend`. Open [Multi-Chat](http://localhost:8080/). Choose **Example** for a read-only replay that needs no model or API key. Vue loads from the pinned CDN on first use.

The browser stores model profiles (including API keys), saved roles and bookmarks locally. Use a trusted browser and keep using the same address. A directly opened HTML file and the localhost site use separate browser storage.

### Configure Models

Open **Settings → Models** in the top-right corner. Give the connection a unique display name, test it and save. Repeat **Add model** for each connection. There is no fixed profile count in the application. Connection tests send a short request to the selected service.

On the setup screen, choose a model beside each name. **Distribute** cycles through the saved profiles in order, starting with the host. **Apply to all** assigns one connection to the whole panel. Individual choices can still be changed. The name beside a speech identifies the connection used for that turn. Resuming a saved meeting keeps its original connections.

| Field | Example |
| --- | --- |
| Platform | OpenAI, DeepSeek, Claude, Gemini, Ollama |
| Base URL | `https://api.deepseek.com/v1` |
| API Key | provider API key |
| Model Name | `deepseek-chat`, `gpt-4o`, `llama3` |

For local Ollama models, no API key is required. Set the base URL to `http://localhost:11434/v1`.

### Optional Web Search

Enter a Tavily API key under **Settings → Web Search**. When enabled, guests can search for supporting material during preparation, and the host can search when answering follow-up questions.

### Optional Vector Memory

Configure an embedding provider under **Settings → Vector Memory**.

| Platform | Base URL | Model | Dimensions |
| --- | --- | --- | --- |
| Alibaba DashScope | `dashscope.aliyuncs.com/compatible-mode/v1` | `text-embedding-v4` | 1024 |
| OpenAI | `api.openai.com/v1` | `text-embedding-3-small` | 1536 |
| Tencent HunYuan | `api.hunyuan.cloud.tencent.com/v1` | `hunyuan-embedding` | 1024 |
| Custom | manual entry | manual entry | custom |

Without an embedding provider, the system falls back to in-memory context and the main discussion flow still works.

## How To Use

1. Configure at least one model provider.
2. Enter a topic or choose a sample question on the home page.
3. Select **Set up**. Choose the host style, edit guests and assign a model to each participant.
4. Attach materials if needed and select **Start meeting**.
5. Review or revise the generated agenda.
6. Let guests prepare and speak turn by turn.
7. During a section or free discussion, choose **Follow up**, **Challenge**, or **Ask for evidence** below a completed speech. Select a guest and submit the question. Paused meetings queue questions until resumed.
8. Ask final audience questions, then generate and download the summary. If generation fails, the discussion stays available for another attempt.

### Live follow-ups

An answer takes an extra turn after the current speech. Guests keep their scheduled turns. Click a quote or a notebook excerpt to revisit the original speech. **Save** bookmarks a speech in the current browser. If the page closes during an answer, open the meeting in history and choose **Resume** to resume pending questions.

The setup screen previews PDF, DOCX, UTF-8 text and Markdown attachments before creating a meeting. It shows how many characters were read and flags the 8,000-character limit per file. Retry or remove any failed attachment before starting.

Run the backend regression suite from the `backend` directory with `python -m unittest discover -s tests`. The tests use temporary databases and simulated model responses.

Run the profile tests from the repository root with `node --test tests/model-profiles.test.js` (Node 22 or later). The frontend itself needs no build step.

## Architecture

```text
multi-agent-chat/
├── backend/
│   ├── main_v2.py             # FastAPI entry point
│   ├── core/
│   │   ├── db.py              # SQLite persistence
│   │   ├── meeting_engine.py  # agenda, speech, Q&A, session flow
│   │   └── model_adapter.py   # unified OpenAI-compatible model adapter
│   ├── models/
│   │   └── schemas.py         # data models
│   └── utils/
│       ├── prompts.py         # host and guest prompt templates
│       ├── search_tool.py     # Tavily web search
│       └── vector_memory.py   # optional vector memory
├── frontend/
│   ├── index.html             # Vue 3 screens and dialogs
│   ├── app.js                 # session state, streaming and meeting controls
│   ├── model-profiles.js      # stable model assignment for each seat
│   ├── roles.js               # local role library and roster
│   ├── art.js, components.js  # illustrations, portraits, icons and seating
│   ├── studio.css, controls.css
│   ├── example.js, i18n.js
│   └── locales/
│       ├── en.json
│       └── zh.json
└── README.md
```

## Tech Stack

| Layer | Technology |
| --- | --- |
| Backend | Python, FastAPI, SSE, WebSocket, SQLite |
| Frontend | Vue 3 CDN, HTML, CSS |
| AI Providers | OpenAI-compatible chat completions |
| Search | Tavily API, optional |
| Memory | ChromaDB/vector embeddings, optional |

## Roadmap

- Add GitHub Actions for linting and test verification.
- Add issue templates and contribution guidance.
- Expand browser regression coverage.
- Add a demo video or screenshots for the main workflow.
- Harden secret handling and document local security practices.

## Contributing

Issues, ideas, and pull requests are welcome. The most useful contributions right now are:

- installation fixes across macOS, Windows, and Linux
- model provider compatibility improvements
- clearer onboarding documentation
- tests for backend meeting behavior
- frontend maintainability improvements
- examples of practical roundtable workflows

## License

MIT License. See [LICENSE](LICENSE).
