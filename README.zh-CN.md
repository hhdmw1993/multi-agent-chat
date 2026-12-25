# Multi-Chat

**别只问一个 AI，让多个 AI 互相质疑。**

Multi-Chat 是一款帮您发现决策盲点的 AI 圆桌工具。给每位嘉宾分配角色和模型，选中一条建议，请另一位嘉宾反驳或给出依据。顺着分歧，找出做决定前还需要验证的假设。

[English](README.md) · 简体中文 · [**在线体验**](https://hhdmw1993.github.io/multi-agent-chat/try.html?lang=zh) · [项目官网](https://hhdmw1993.github.io/multi-agent-chat/) · [观看 40 秒演示](https://hhdmw1993.github.io/multi-agent-chat/#demo)

**无需安装，无需密钥。** 直接体验[开咖啡店](https://hhdmw1993.github.io/multi-agent-chat/try.html?lang=zh&case=coffee)、[培养批判性思维](https://hhdmw1993.github.io/multi-agent-chat/try.html?lang=zh&case=education)或[转行做产品经理](https://hhdmw1993.github.io/multi-agent-chat/try.html?lang=zh&case=career)。三个案例均为中英文预设回放，不调用模型。

[![Multi-Chat，点击观看 40 秒咖啡店案例英文演示。](docs/media/multi-chat-cover.jpg)](https://hhdmw1993.github.io/multi-agent-chat/#demo)

[**快速开始**](#快速开始) · [配置模型](#配置模型) · [主持一场会谈](#主持一场会谈) · [数据与备份](#数据与备份) · [下载 MP4 · 9.9 MB](docs/media/multi-chat.mp4?raw=true)

> **“我有 10 万元，值得开一家咖啡店吗？”**
>
> 创业者看好车站的早高峰客流，财务嘉宾担心从第一天就要付租金。**路过的人多，回头客就一定多吗？** 营销嘉宾建议先在早高峰试卖五个工作日，用集点卡统计回头客，再决定要不要签租约。
>
> 视频使用英文界面和预设回答。想讨论自己的问题，请在本机运行 Multi-Chat 并接入模型。会后可导出纪要和讨论全文。

## 快速开始

### 使用 Docker Compose

安装 Git 和 Docker Compose 后，在终端运行以下命令。

```bash
git clone https://github.com/hhdmw1993/multi-agent-chat.git
cd multi-agent-chat
docker compose up --build
```

打开 [Multi-Chat](http://localhost:8080/)。浏览器需要从 CDN 加载指定版本的 Vue。

- **回看示例**。本机版首页的「示例会谈」也提供相同的三个案例。
- **开始自己的会谈**。在「模型设置」中[配置模型](#配置模型)，输入议题，点击「筹备圆桌」。只配置一个模型也能开会。

如果页面连不上服务，请检查[后端状态](http://localhost:8001/health)。使用 `docker compose down` 停止服务，历史会谈保留在 `backend-data` 数据卷中。

### 不使用 Docker

准备 Python 3.11 或更高版本和现代浏览器。请在 Python 虚拟环境中运行后端。从仓库根目录执行以下命令。

```bash
cd backend
python -m pip install -r requirements.txt
python -m uvicorn main_v2:app --host 127.0.0.1 --port 8001
```

另开一个终端，从仓库根目录启动前端。无需构建，启动后打开 [Multi-Chat](http://localhost:8080/)。

```bash
python -m http.server 8080 --bind 127.0.0.1 --directory frontend
```

## 配置模型

打开「模型设置」中的「模型管理」，为每个连接取一个便于区分的名称。选择平台，填写模型名称、Base URL 和所需的 API Key。点击「测试连接」会向服务商发出一次简短请求。确认后点击「保存」。如需使用多个模型或账号，继续点击「添加模型」。

| 连接示例 | 平台 | 模型名称示例 | Base URL |
| --- | --- | --- | --- |
| 本地 Ollama | `ollama` | `llama3` | `http://localhost:11434/v1` |
| OpenAI | `openai` | `gpt-4o-mini` | `https://api.openai.com/v1` |
| DeepSeek | OpenAI 兼容 | `deepseek-chat` | `https://api.deepseek.com/v1` |

Ollama 的模型名称要与本机已下载的模型一致，API Key 可以留空。其他连接需要密钥和兼容 OpenAI 的接口。后端会在 Base URL 后追加 `/chat/completions`。如果后端运行在 Docker 中，请填写容器可以访问的地址。容器内的 `localhost` 指向容器自身。

### 给每位参会者分配模型

| 在筹备页操作 | 分配方式 |
| --- | --- |
| 点击姓名旁的模型选择框 | 只修改这位参会者的模型。 |
| 点击「轮流分配」 | 主持人用第一个已保存的连接，嘉宾依次使用后续连接，用完后从头循环。 |
| 选择「全员使用…」 | 所有人先用同一个连接，之后仍可单独修改。 |

发言人旁边会显示连接名称。继续历史会谈时沿用原有连接。

## 主持一场会谈

1. **确定议题**。输入问题或选用提示。可附上 PDF、DOCX、UTF-8 文本或 Markdown 文件。预览会显示已读取的字数，每个文件最多读取 8,000 个字符。
2. **邀请嘉宾**。点击「筹备圆桌」，选择主持风格，编辑嘉宾角色，分配模型，再点击「开始会谈」。
3. **审阅议程**。可以先请主持人修改议程。点击「确认议程，开始讨论」后，嘉宾会准备材料，发言逐步显示在会谈中。
4. **追问具体观点**。在一段已完成的发言下点击「追问」，输入问题，或选择「请人反驳」「要求依据」，再指定回答者。当前发言结束后会安排回应。
5. **保存结果**。在问答环节补充最后的问题，再点击「结束并生成纪要」。通过「导出纪要」或「导出全文」下载文本文件。生成纪要失败时，已有讨论仍会保留，可以重试。

点击引用或笔记摘录可回到原发言。「收藏」会将标记保存在当前浏览器。暂停时提交的问题会排队等待。关闭页面后，可从「会谈记录」重新打开未结束的会谈，点击「继续会谈」。

## 可选服务

在「模型设置」的「联网搜索」中填写 Tavily API Key，嘉宾准备材料时和主持人回答追问时可以检索网页。

在「向量记忆」中可以配置向量模型。未配置时，系统使用内存中的上下文，仍可正常讨论。

| 平台 | Base URL | 模型 | 维度 |
| --- | --- | --- | --- |
| 阿里百炼 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `text-embedding-v4` | 1024 |
| OpenAI | `https://api.openai.com/v1` | `text-embedding-3-small` | 1536 |
| 腾讯混元 | `https://api.hunyuan.cloud.tencent.com/v1` | `hunyuan-embedding` | 1024 |
| 自定义 | 手动填写 | 手动填写 | 自定义 |

## 数据与备份

模型配置（含 API Key）、自定义角色和收藏保存在浏览器本地。请使用可信的浏览器，并用同一地址访问。使用远程模型、联网搜索或向量服务时，服务商会收到请求中包含的数据。

后端将服务商凭据与会谈记录分开保存，对凭据加密。升级后首次启动时，会在一次数据库事务中迁移旧记录。加密密钥文件默认与 SQLite 数据库放在一起，Docker 中的路径为 `/data/meetings.db.key`。可通过 `MULTI_CHAT_KEY_FILE` 指定仅后端可访问的持久化路径。

**升级前请备份数据库，已有密钥文件也要一起安全备份。** 恢复会谈需要对应的密钥。迁移前的旧备份中可能含有明文凭据。

## 项目结构与测试

- [backend](backend/) 使用 FastAPI 和 SQLite，通过 SSE 和 WebSocket 传输会谈内容。在该目录运行 `python -m unittest discover -s tests` 验证后端。测试使用临时数据库和模拟回答。
- [frontend](frontend/) 使用 Vue 3。在仓库根目录使用 Node.js 22 或更新版本运行 `node --test tests/*.test.js` 验证模型分配。
- [site](site/) 是静态官网。在仓库根目录运行 `python -m unittest discover -s tests` 检查页面资源、演示入口和中英文文档。使用 `python scripts/build_site.py _site` 将公开文件复制到新目录，再运行 `python -m http.server 8081 --bind 127.0.0.1 --directory _site` 即可[预览官网](http://127.0.0.1:8081/)。

GitHub Actions 会检查发往 `main` 的拉取请求。合并后，主分支通过检查才会发布静态官网。

欢迎通过 [Issues](https://github.com/hhdmw1993/multi-agent-chat/issues) 提交使用反馈，或通过拉取请求改进项目。项目使用 [MIT 许可证](LICENSE)。
