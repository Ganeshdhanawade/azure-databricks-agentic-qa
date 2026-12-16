"""LLM client. Groq is the model provider everywhere, but the deployed path no longer talks
to Groq directly: it goes through a Unity Gateway model service (resources/ai_gateway.yml),
whose model provider service holds the Groq key, and which adds guardrails/rate limits Groq
doesn't provide. Local dev still calls Groq directly with a raw
`GROQ_API_KEY` from `.env` — guardrail-free by design (see docs/UPGRADE_PLAN.md), since local
is a developer sandbox never exposed to untrusted users.
"""


from __future__ import annotations

from typing import Protocol

from policypilot.config import (
    AI_GATEWAY_MODEL_SERVICE,
    get_settings,
)


class LLMClient(Protocol):
    def complete(self, system: str, messages: list[dict]) -> str: ...


class OllamaLLMClient:
    """Calls Ollama through its OpenAI-compatible API."""

    def __init__(
        self,
        base_url: str,
        username: str,
        password: str,
        model: str = "gpt-oss:20b",
    ):
        import httpx

        timeout = httpx.Timeout(
            connect=15.0,
            read=300.0,
            write=30.0,
            pool=30.0,
        )

        self._client = httpx.Client(
            auth=httpx.BasicAuth(username, password),
            timeout=timeout,
        )
        self._base_url = base_url.rstrip("/")
        self._model = model

    def complete(self, system: str, messages: list[dict]) -> str:
        response = self._client.post(
            f"{self._base_url}/chat/completions",
            json={
                "model": self._model,
                "max_tokens": 1024,
                "messages": [
                    {"role": "system", "content": system},
                    *messages,
                ],
                "stream": False,
                # gpt-oss/qwen3.5 are reasoning models that otherwise spend ~15-20s writing
                # an unsolicited "reasoning" trace before the actual answer, even for a
                # one-line JSON reply — long enough to trip the Unity Gateway's upstream
                # timeout. Disabling it cuts latency drastically with no behavior change
                # the agent relies on (only `content` is ever read, never `reasoning`).
                "think": False,
            },
        )

        response.raise_for_status()
        result = response.json()

        return result["choices"][0]["message"]["content"] or ""


class DatabricksGatewayLLMClient:
    """Calls the configured model through Databricks AI Gateway. Auth is the Databricks
    App's own auto-injected service principal credentials (DATABRICKS_HOST/CLIENT_ID/
    CLIENT_SECRET), picked up automatically by WorkspaceClient's unified auth when
    constructed with no args — there's no static DATABRICKS_TOKEN in a deployed App."""

    def __init__(self, model_service: str = AI_GATEWAY_MODEL_SERVICE):
        from databricks.sdk import WorkspaceClient

        self._client = WorkspaceClient()
        self._model_service = model_service

    def complete(self, system: str, messages: list[dict]) -> str:
        response = self._client.api_client.do(
            "POST",
            "/ai-gateway/mlflow/v1/chat/completions",
            body={
                "model": self._model_service,
                "max_tokens": 1024,
                "messages": [
                    {"role": "system", "content": system},
                    *messages,
                ],
                # See OllamaLLMClient.complete for why: the upstream reasoning model burns
                # ~15-20s on an unsolicited "thinking" trace even for a one-line answer,
                # long enough to trip the Unity Gateway's own upstream timeout (503 "The
                # service at /v1/chat/completions is temporarily unavailable"). Only
                # `content` is ever read below, never a `reasoning` field.
                "think": False,
            },
        )

        return response["choices"][0]["message"]["content"] or ""


def get_llm_client() -> LLMClient:
    settings = get_settings()

    if settings.is_local:
        if not settings.ollama_base_url:
            raise RuntimeError("OLLAMA_BASE_URL is not set.")

        if not settings.ollama_username:
            raise RuntimeError("OLLAMA_USERNAME is not set.")

        if not settings.ollama_password:
            raise RuntimeError("OLLAMA_PASSWORD is not set.")

        return OllamaLLMClient(
            base_url=settings.ollama_base_url,
            username=settings.ollama_username,
            password=settings.ollama_password,
            model=settings.ollama_model,
        )

    return DatabricksGatewayLLMClient()


# from __future__ import annotations

# from typing import Protocol

# from policypilot.config import AI_GATEWAY_MODEL_SERVICE, GROQ_MODEL, get_settings


# class LLMClient(Protocol):
#     def complete(self, system: str, messages: list[dict]) -> str: ...


# class GroqLLMClient:
#     def __init__(self, api_key: str, model: str = GROQ_MODEL):
#         from groq import Groq

#         self._client = Groq(api_key=api_key)
#         self._model = model

#     def complete(self, system: str, messages: list[dict]) -> str:
#         response = self._client.chat.completions.create(
#             model=self._model,
#             max_tokens=1024,
#             messages=[{"role": "system", "content": system}, *messages],
#         )
#         return response.choices[0].message.content or ""


# class DatabricksGatewayLLMClient:
#     """Calls Groq via the Unity Gateway model service instead of Groq directly, through the
#     OpenAI-compatible unified API (POST /ai-gateway/mlflow/v1/chat/completions, with the
#     model service's three-part UC name as `model`). Auth is the Databricks App's own
#     auto-injected service principal credentials (DATABRICKS_HOST/CLIENT_ID/CLIENT_SECRET),
#     picked up by WorkspaceClient's unified auth — the same credentials
#     DatabricksVectorSearchStore already relies on, so there's no new credential to wire up."""

#     def __init__(self, model_service: str = AI_GATEWAY_MODEL_SERVICE):
#         from databricks.sdk import WorkspaceClient

#         self._client = WorkspaceClient()
#         self._model_service = model_service

#     def complete(self, system: str, messages: list[dict]) -> str:
#         response = self._client.api_client.do(
#             "POST",
#             "/ai-gateway/mlflow/v1/chat/completions",
#             body={
#                 "model": self._model_service,
#                 "max_tokens": 1024,
#                 "messages": [{"role": "system", "content": system}, *messages],
#             },
#         )
#         return response["choices"][0]["message"]["content"] or ""


# def get_llm_client() -> LLMClient:
#     settings = get_settings()
#     if settings.is_local:
#         if not settings.groq_api_key:
#             raise RuntimeError(
#                 "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
#             )
#         return GroqLLMClient(api_key=settings.groq_api_key)
#     return DatabricksGatewayLLMClient()
