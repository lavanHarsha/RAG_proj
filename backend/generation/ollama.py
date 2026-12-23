from dataclasses import dataclass

import httpx

from ..config import Settings, load_settings

OLLAMA_URL = "http://127.0.0.1:11434"
TEMPERATURE = 0.1


@dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str
    model: str


@dataclass(frozen=True, slots=True)
class ModelStatus:
    model: str
    ollama_running: bool
    model_downloaded: bool
    detail: str | None = None


class GenerationError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def model_key(name: str) -> str:
    name = name.casefold().removeprefix("registry.ollama.ai/").removeprefix("library/")
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def is_cloud_model(name: str) -> bool:
    stem, _, tag = name.casefold().rsplit("/", 1)[-1].partition(":")
    return stem.endswith("-cloud") or tag == "cloud" or tag.endswith("-cloud")


class OllamaGenerator:
    def __init__(self, settings: Settings, *, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self.transport = transport

    def status(self) -> ModelStatus:
        model = self.settings.ollama_model.strip()
        try:
            with self._client(httpx.Timeout(2.0)) as client:
                self._installed_model(client, model)
        except httpx.RequestError:
            return ModelStatus(model, False, False, "Start Ollama to generate answers.")
        except GenerationError as exc:
            reachable = exc.code in {"model_not_downloaded", "local_model_required"}
            return ModelStatus(model, reachable, False, str(exc))
        if self.settings.llm_provider != "ollama":
            return ModelStatus(model, True, True, "Set LLM_PROVIDER=ollama in .env to generate answers.")
        return ModelStatus(model, True, True)

    def _client(self, timeout: httpx.Timeout) -> httpx.Client:
        return httpx.Client(
            base_url=OLLAMA_URL, timeout=timeout, trust_env=False, follow_redirects=False,
            transport=self.transport,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> GenerationResult:
        settings = self.settings
        if settings.llm_provider != "ollama":
            raise GenerationError("unsupported_provider", "Set LLM_PROVIDER=ollama in .env for local generation.")
        model = settings.ollama_model.strip()
        if not model or is_cloud_model(model):
            raise GenerationError("local_model_required", "Set OLLAMA_MODEL to a downloaded local model in .env.")

        timeout = httpx.Timeout(settings.ollama_timeout_seconds, connect=min(5, settings.ollama_timeout_seconds))
        try:
            with self._client(timeout) as client:
                selected = self._installed_model(client, model)
                response = client.post("/api/chat", json={
                    "model": selected,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "options": {
                        "temperature": TEMPERATURE,
                        "num_ctx": settings.ollama_context_window,
                        "num_predict": settings.ollama_max_output_tokens,
                    },
                })
        except httpx.ConnectError:
            raise GenerationError("ollama_unavailable", f"Could not reach Ollama at {OLLAMA_URL}. Start Ollama and retry.") from None
        except httpx.TimeoutException:
            raise GenerationError(
                "ollama_timeout",
                f"Ollama timed out while using {model!r}. Retry or increase OLLAMA_TIMEOUT_SECONDS in .env.",
            ) from None
        except httpx.RequestError:
            raise GenerationError("ollama_connection_error", "The connection to local Ollama was interrupted. Retry.") from None

        if response.status_code == 404:
            raise self._missing_model(model)
        data = self._read_response(response)
        message = data.get("message")
        reply = message.get("content") if isinstance(message, dict) else None
        reported_model = data.get("model")
        if (
            data.get("done") is not True
            or not isinstance(reported_model, str)
            or not reported_model.strip()
            or not isinstance(reply, str)
            or not reply.strip()
        ):
            raise GenerationError("invalid_ollama_response", "Ollama returned an incomplete generation result.")
        return GenerationResult(text=reply, model=reported_model)

    def _installed_model(self, client: httpx.Client, model: str) -> str:
        listing = self._read_response(client.get("/api/tags")).get("models")
        if not isinstance(listing, list):
            raise GenerationError("invalid_ollama_response", "Ollama returned an invalid model listing.")
        expected = model_key(model)
        for entry in listing:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name") or entry.get("model")
            if isinstance(name, str) and model_key(name) == expected:
                if entry.get("remote_host") or entry.get("remote_model") or is_cloud_model(name):
                    raise GenerationError("local_model_required", "Set OLLAMA_MODEL to a downloaded local model in .env.")
                return name
        raise self._missing_model(model)

    @staticmethod
    def _read_response(response: httpx.Response) -> dict:
        if not response.is_success:
            raise GenerationError("ollama_request_failed", f"Local Ollama returned HTTP {response.status_code}.")
        try:
            data = response.json()
        except ValueError:
            raise GenerationError("invalid_ollama_response", "Local Ollama returned invalid JSON.") from None
        if not isinstance(data, dict):
            raise GenerationError("invalid_ollama_response", "Local Ollama returned an unexpected response.")
        return data

    @staticmethod
    def _missing_model(model: str) -> GenerationError:
        return GenerationError("model_not_downloaded", f"Ollama model {model!r} is missing. Run ollama pull {model!r}.")


def generate(system_prompt: str, user_prompt: str) -> GenerationResult:
    return OllamaGenerator(load_settings()).generate(system_prompt, user_prompt)
