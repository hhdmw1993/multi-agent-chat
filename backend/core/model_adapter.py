"""模型适配器 - 统一封装多平台 LLM 调用，支持流式/非流式"""
import asyncio
import json
from contextlib import AsyncExitStack
import httpx
from typing import AsyncGenerator, List, Dict


# ── 超时配置（秒）──
FIRST_TOKEN_TIMEOUT = 30   # 首个token必须在30秒内到达
INTER_TOKEN_TIMEOUT = 90   # 连续两个token间隔不超过90秒
CONNECT_TIMEOUT = 15       # 连接超时
TOTAL_TIMEOUT = 300        # 总时长上限（5分钟）


def model_base_url(config: dict) -> str:
    base = (config.get("baseUrl") or "").strip().rstrip("/")
    if not base:
        if config.get("platform") == "ollama":
            return "http://localhost:11434/v1"
        if config.get("platform") in (None, "", "openai"):
            return "https://api.openai.com/v1"
        raise ValueError("请填写模型服务地址")
    try:
        url = httpx.URL(base)
    except httpx.InvalidURL as exc:
        raise ValueError("模型服务地址无效") from exc
    if (url.scheme not in ("http", "https") or not url.host or url.userinfo
            or url.query or url.fragment or any(c.isspace() for c in base)):
        raise ValueError("请填写 HTTP 或 HTTPS 模型服务地址，避免在地址中包含凭据或查询参数")
    return base


def validate_model_config(config: dict) -> None:
    if not isinstance(config, dict) or any(
        value is not None and not isinstance(value, str)
        for value in (config.get(k) for k in ("platform", "model", "baseUrl", "apiKey"))
    ):
        raise ValueError("模型配置格式有误")
    if not (config.get("model") or "").strip():
        raise ValueError("请先选择模型")
    if config.get("platform") != "ollama" and not (config.get("apiKey") or "").strip():
        raise ValueError("请填写 API Key")
    model_base_url(config)


async def stream_chat(
    model_config: dict,
    messages: List[Dict],
    temperature: float = 0.7,
) -> AsyncGenerator[str, None]:
    """
    统一流式调用入口（含首token/间token超时保护）
    
    超时策略：
    - 首token：30秒内必须有输出，否则中断并抛异常
    - 间token：连续两个token间隔不超过90秒
    - 总时长：不超过5分钟
    
    model_config: {model, baseUrl, apiKey, platform}
    """
    base_url = model_base_url(model_config)
    api_key = (model_config.get("apiKey") or "").strip()
    model = (model_config.get("model") or "").strip()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {"model": model, "messages": messages, "temperature": temperature, "stream": True}

    async with httpx.AsyncClient(timeout=httpx.Timeout(
        connect=CONNECT_TIMEOUT, read=TOTAL_TIMEOUT,
        write=TOTAL_TIMEOUT, pool=TOTAL_TIMEOUT
    )) as client:
        loop = asyncio.get_running_loop()
        total_deadline = loop.time() + TOTAL_TIMEOUT
        deadline = loop.time() + FIRST_TOKEN_TIMEOUT
        async with AsyncExitStack() as stack:
            stream = client.stream("POST", f"{base_url}/chat/completions",
                                   headers=headers, json=payload)
            try:
                resp = await asyncio.wait_for(stack.enter_async_context(stream),
                                              min(deadline, total_deadline) - loop.time())
            except asyncio.TimeoutError as exc:
                raise TimeoutError(f"首token超时({FIRST_TOKEN_TIMEOUT}s)：模型{model}无响应") from exc
            if resp.status_code != 200:
                raise httpx.HTTPStatusError(f"模型服务返回 HTTP {resp.status_code}",
                                            request=resp.request, response=resp)

            got_first_token = False
            completed = False
            lines = resp.aiter_lines().__aiter__()
            while True:
                try:
                    line = await asyncio.wait_for(lines.__anext__(), min(deadline, total_deadline) - loop.time())
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError as exc:
                    if total_deadline <= deadline:
                        raise TimeoutError(f"模型请求超过总时限({TOTAL_TIMEOUT}s)") from exc
                    reason = "间token超时" if got_first_token else "首token超时"
                    raise TimeoutError(f"{reason}：模型{model}无响应") from exc

                if line.startswith("event:") and line[6:].strip() == "error":
                    raise ValueError("模型服务返回流式错误")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data:
                    continue
                if data == "[DONE]":
                    completed = True
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise ValueError("模型响应格式不完整") from exc
                if not isinstance(obj, dict) or obj.get("error") is not None:
                    raise ValueError("模型服务返回流式错误")
                choices = obj.get("choices")
                if choices == [] or (choices is None and "usage" in obj):
                    continue  # Some providers emit usage in a separate frame.
                if not isinstance(choices, list) or not isinstance(choices[0], dict):
                    raise ValueError("模型响应格式不完整")
                choice = choices[0]
                reason = choice.get("finish_reason")
                if reason == "length":
                    raise ValueError("模型达到输出长度上限，回复不完整")
                if reason not in (None, "", "stop") or choice.get("error") is not None:
                    raise ValueError("模型未正常完成回复")
                if reason == "stop":
                    completed = True
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict) or not isinstance(delta.get("content") or "", str):
                    raise ValueError("模型响应格式不完整")
                token = delta.get("content")
                if token:
                    got_first_token = True
                    deadline = loop.time() + INTER_TOKEN_TIMEOUT
                    yield token

            # 流结束后仍未拿到首token
            if not got_first_token:
                raise TimeoutError(f"首token超时({FIRST_TOKEN_TIMEOUT}s)：流结束但无任何有效数据")
            if not completed:
                raise ValueError("模型响应提前结束，未收到完成标记")


async def complete_chat(
    model_config: dict,
    messages: List[Dict],
    temperature: float = 0.7,
) -> str:
    """非流式调用，返回完整文本"""
    result = []
    async for chunk in stream_chat(model_config, messages, temperature):
        result.append(chunk)
    return "".join(result)
