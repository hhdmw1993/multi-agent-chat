# OpenAI Codex for Open Source Application Draft

## Repository

https://github.com/hhdmw1993/multi-agent-chat

## Suggested GitHub Description

Local-first multi-agent roundtable discussion system with FastAPI, Vue, multi-model support, web search, memory, and exportable reports.

## Why This Repository Qualifies

Multi-Chat is an early-stage open source project that explores a practical multi-agent workflow: instead of a single assistant producing a single answer, several AI guests can discuss one topic from different roles and stances while a host manages the agenda, turn-taking, Q&A, and final report. The project is useful for product planning, research exploration, architecture review, strategy debates, writing critique, and decision support where comparing multiple perspectives matters.

The repository already contains a usable local application with a FastAPI backend, Vue frontend, SQLite persistence, real-time streaming, OpenAI-compatible multi-provider support, optional Tavily web search, optional vector memory, local history, and exportable reports. It is intentionally local-first so users can experiment with different providers, including local Ollama models, without depending on a hosted product.

The project is still young, so the main open source need is to make it easier for other developers to install, test, understand, and extend. Codex support would help turn the current working prototype into a more maintainable open source tool with tests, CI, Docker setup, clearer contribution paths, and safer provider configuration.

## How API Credits Would Be Used

API credits would be used directly to improve and maintain Multi-Chat as an open source project. The main use would be testing realistic multi-agent discussions across different model providers and discussion patterns, including agenda generation, guest preparation, streaming responses, audience Q&A, and report generation. These workflows are difficult to validate with mocks alone because the quality of the system depends on real model behavior across multiple turns and roles.

Credits would also support development of regression tests, prompt evaluation cases, provider compatibility checks, and examples that demonstrate practical roundtable workflows. Codex would be used to review and refactor the backend meeting engine, improve error handling around provider configuration and streaming, add GitHub Actions, write tests, improve documentation, and assist with issue triage as users begin trying the project.

The goal is not to subsidize private product usage. The goal is to make a public, local-first multi-agent discussion tool more reliable, easier to contribute to, and safer for developers to run and extend.
