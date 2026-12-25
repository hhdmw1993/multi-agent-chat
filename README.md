# Multi-Chat

**Stop asking one AI. Let several challenge each other.**

Multi-Chat lets you test a decision at an AI roundtable. Give each guest a role and a model, then pick a claim and ask another guest to challenge it. See where they disagree and what to verify before you act.

English · [简体中文](README.zh-CN.md) · [**Try online**](https://hhdmw1993.github.io/multi-agent-chat/try.html?lang=en) · [Website](https://hhdmw1993.github.io/multi-agent-chat/) · [Watch the 40-second demo](https://hhdmw1993.github.io/multi-agent-chat/#demo)

**Try a scripted roundtable in English or Chinese.** Explore [opening a coffee shop](https://hhdmw1993.github.io/multi-agent-chat/try.html?lang=en&case=coffee), [teaching critical thinking](https://hhdmw1993.github.io/multi-agent-chat/try.html?lang=en&case=education) or [changing careers](https://hhdmw1993.github.io/multi-agent-chat/try.html?lang=en&case=career). No installation or API key required.

[![Multi-Chat. Watch the 40-second coffee shop demo in English.](docs/media/multi-chat-cover.jpg)](https://hhdmw1993.github.io/multi-agent-chat/#demo)

[**Quick start**](#quick-start) · [Configure models](#configure-models) · [Run a meeting](#run-a-meeting) · [Architecture](#architecture) · [Download MP4 · 9.9 MB](docs/media/multi-chat.mp4?raw=true)

> **“I have 100,000 yuan. Should I open a coffee shop?”**
>
> A founder sees potential customers in the morning rush. A finance expert points out that rent is due from day one. **How many commuters would come back for a second cup?** The marketer suggests a five-day pop-up with stamp cards to find out before signing a lease.
>
> The video uses scripted responses. To ask your own questions, run Multi-Chat locally and connect your models. You can export both the notes and the full discussion.

## Quick start

### Docker Compose

```bash
git clone https://github.com/hhdmw1993/multi-agent-chat.git
cd multi-agent-chat
docker compose up --build
```

Open [Multi-Chat](http://localhost:8080/) and select **EN** in the top right for English. The browser loads Vue from a pinned CDN URL.

- **Replay an example.** The same three discussions are available under **Example meetings** in the local app.
- **Start a live discussion.** [Connect a model](#configure-models) in **Settings**, then enter a question and select **Set up**. One model is enough to get started.

Check [backend health](http://localhost:8001/health) if the interface cannot connect. Run `docker compose down` to stop both services. The `backend-data` volume keeps meeting history across restarts.

### Run without Docker

Use Python 3.11+ and a modern browser. From the repository root, start the backend in a Python virtual environment.

```bash
cd backend
python -m pip install -r requirements.txt
python -m uvicorn main_v2:app --host 127.0.0.1 --port 8001
```

In a second terminal, serve the frontend from the repository root, then open [Multi-Chat](http://localhost:8080/). No frontend build is required.

```bash
python -m http.server 8080 --bind 127.0.0.1 --directory frontend
```

## Configure models

Open **Settings → Models**. Give the connection a unique display name, choose a provider, then enter the model ID, base URL and API key if required. Select **Test** and **Save**. Testing sends a short request to the provider. Use **Add model** for additional models or accounts.

| Connection | Provider in the UI | Example model ID | Base URL |
| --- | --- | --- | --- |
| Local Ollama | `ollama` | `llama3` | `http://localhost:11434/v1` |
| OpenAI | `openai` | `gpt-4o-mini` | `https://api.openai.com/v1` |
| DeepSeek | OpenAI compatible | `deepseek-chat` | `https://api.deepseek.com/v1` |

For Ollama, choose a model installed locally and leave the API key blank. Other connections require a key and an OpenAI-compatible chat completions endpoint. The backend appends `/chat/completions` to the base URL. If the backend runs in Docker, use an address it can reach from inside the container.

### Assign models to participants

| On the setup screen | What happens |
| --- | --- |
| Choose a model beside a name | Only that participant changes models. |
| **Distribute** | The host gets the first saved profile. Guests take the remaining profiles in order, cycling back to the first as needed. |
| **Apply to all** | Everyone uses the selected profile. You can still change one person’s model afterward. |

The connection label appears next to each speaker. When a meeting resumes, it uses the original connections.

## Run a meeting

1. **Set the topic.** Enter a question or pick a prompt. Attach a PDF, DOCX, UTF-8 text file or Markdown file if needed. The preview shows how much text was read and flags the 8,000-character limit per file.
2. **Invite the panel.** Select **Set up**, choose a host style, edit the guest roles and assign models. Select **Start meeting**.
3. **Review the agenda.** Ask the host for changes or select **Confirm and start**. Guests prepare and their answers stream into the discussion.
4. **Follow up on a claim.** Select **Follow up** on a completed reply. Write a question or choose **Challenge** or **Ask for evidence**. Pick who should respond. The answer takes an extra turn after the current speaker.
5. **Keep the result.** Ask final questions during Q&A, then select **End and summarize**. Choose **Export notes** or **Transcript** to download a text file. If the summary fails, the discussion stays available for another attempt.

Select a quote or notebook excerpt to jump back to the original reply. **Save** bookmarks a reply in the current browser. Paused meetings queue questions until the discussion resumes. If the tab closes, reopen the meeting in **History** and select **Resume**.

## Optional services

### Web search

Enter a Tavily API key under **Settings → Web Search**. Guests can search during preparation, and the host can search when answering follow-up questions.

### Vector memory

Configure an embedding provider under **Settings → Vector Memory**.

| Platform | Base URL | Model | Dimensions |
| --- | --- | --- | --- |
| Alibaba DashScope | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `text-embedding-v4` | 1024 |
| OpenAI | `https://api.openai.com/v1` | `text-embedding-3-small` | 1536 |
| Tencent HunYuan | `https://api.hunyuan.cloud.tencent.com/v1` | `hunyuan-embedding` | 1024 |
| Custom | manual entry | manual entry | custom |

Without an embedding provider, the system falls back to in-memory context and the main discussion flow still works.

## Local data and backups

The browser stores model profiles (including API keys), saved roles and bookmarks locally. Use a trusted browser and the same site address each time. Remote models, search and embedding services receive the data sent to them during a meeting.

The backend keeps provider and search keys encrypted separately from meeting history. On first startup after upgrading, it migrates existing records in one database transaction. The encryption key defaults to a file beside the SQLite database (for example, `/data/meetings.db.key` in Docker). Set `MULTI_CHAT_KEY_FILE` to choose another persistent, backend-only path. Back up this key securely along with the database to retain the ability to resume meetings. Backups made before the migration may contain plaintext credentials.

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
├── docs/media/               # English walkthrough and cover
├── site/                     # static website, interactive examples and video player
├── scripts/build_site.py     # assembles public files for GitHub Pages
├── README.md
└── README.zh-CN.md
```

## Tech Stack

| Layer | Technology |
| --- | --- |
| Backend | Python, FastAPI, SSE, WebSocket, SQLite |
| Frontend | Vue 3 CDN, HTML, CSS |
| AI Providers | OpenAI-compatible chat completions |
| Search | Tavily API, optional |
| Memory | ChromaDB/vector embeddings, optional |

## Tests

Run the backend regression suite from the `backend` directory with `python -m unittest discover -s tests`. The tests use temporary databases and simulated model responses.

From the repository root, run `node --test tests/*.test.js` (Node 22 or later) for model assignments and `python -m unittest discover -s tests` for the static site and README links.

To preview the website, run `python scripts/build_site.py _site` with a new output directory, then `python -m http.server 8081 --bind 127.0.0.1 --directory _site`. Open [the preview](http://127.0.0.1:8081/). GitHub Actions runs the checks on pull requests to `main` and publishes only the assembled static files after the checks pass on `main`.

## Roadmap

- Add issue templates and contribution guidance.
- Expand browser regression coverage.
- Harden secret handling and document local security practices.

## Contributing

Issues, ideas and pull requests are welcome. These are good places to start.

- installation fixes across macOS, Windows, and Linux
- model provider compatibility improvements
- clearer onboarding documentation
- tests for backend meeting behavior
- frontend maintainability improvements
- examples of practical roundtable workflows

## License

MIT License. See [LICENSE](LICENSE).
