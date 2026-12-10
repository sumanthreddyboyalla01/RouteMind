"""Local Ollama HTTP inference engine implementation."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Callable, Optional

import httpx

from backend.inference.base import (
    BaseInferenceEngine,
    InferenceMetrics,
    InferenceRequest,
    InferenceResponse,
    ModelInfo,
    RunningModelInfo,
    StreamChunk,
)
from backend.inference.exceptions import (
    InferenceError,
    InferenceTimeoutError,
    InvalidInferenceResponseError,
    ModelLoadError,
    ModelNotFoundError,
    RuntimeConnectionError,
)

logger = logging.getLogger(__name__)


def _ns_to_ms(value_ns: Any) -> Optional[float]:
    """Convert an integer/float nanosecond duration to milliseconds, preserving None."""
    if value_ns is None:
        return None
    if isinstance(value_ns, bool):
        return None
    try:
        numeric = float(value_ns)
    except (TypeError, ValueError):
        return None
    if numeric < 0:
        return None
    return numeric / 1_000_000.0


def _compute_tokens_per_second(
    token_count: Optional[int],
    duration_ms: Optional[float],
) -> Optional[float]:
    """Compute tokens/sec safely without treating missing/zero durations as valid."""
    if token_count is None or duration_ms is None or duration_ms <= 0.0:
        return None
    return float(token_count) / (duration_ms / 1000.0)


def _normalize_model_name(name: str) -> str:
    """Normalize Ollama model tags so 'llama3' matches 'llama3:latest' consistently."""
    stripped = name.strip()
    if ":" not in stripped:
        return f"{stripped}:latest"
    return stripped


def parse_ollama_metrics(
    payload: dict[str, Any],
    end_to_end_latency_ms: float,
    time_to_first_token_ms: Optional[float] = None,
    was_model_loaded_before: Optional[bool] = None,
    attempts: int = 1,
    attempt_latency_ms: Optional[float] = None,
) -> InferenceMetrics:
    """Parse Ollama /api/generate timing fields into InferenceMetrics."""
    total_duration_ms = _ns_to_ms(payload.get("total_duration"))
    load_duration_ms = _ns_to_ms(payload.get("load_duration"))
    prompt_eval_duration_ms = _ns_to_ms(payload.get("prompt_eval_duration"))
    eval_duration_ms = _ns_to_ms(payload.get("eval_duration"))

    raw_prompt_count = payload.get("prompt_eval_count")
    prompt_eval_count = int(raw_prompt_count) if raw_prompt_count is not None else None

    raw_eval_count = payload.get("eval_count")
    eval_count = int(raw_eval_count) if raw_eval_count is not None else None

    tokens_per_second = _compute_tokens_per_second(eval_count, eval_duration_ms)
    prompt_tokens_per_second = _compute_tokens_per_second(
        prompt_eval_count, prompt_eval_duration_ms
    )

    is_cold_start: Optional[bool]
    if was_model_loaded_before is not None:
        is_cold_start = not was_model_loaded_before
    elif load_duration_ms is not None:
        is_cold_start = load_duration_ms > 500.0
    else:
        is_cold_start = None

    return InferenceMetrics(
        total_duration_ms=total_duration_ms,
        load_duration_ms=load_duration_ms,
        prompt_eval_count=prompt_eval_count,
        prompt_eval_duration_ms=prompt_eval_duration_ms,
        eval_count=eval_count,
        eval_duration_ms=eval_duration_ms,
        tokens_per_second=tokens_per_second,
        prompt_tokens_per_second=prompt_tokens_per_second,
        end_to_end_latency_ms=end_to_end_latency_ms,
        attempt_latency_ms=(
            attempt_latency_ms if attempt_latency_ms is not None else end_to_end_latency_ms
        ),
        time_to_first_token_ms=time_to_first_token_ms,
        was_model_loaded_before=was_model_loaded_before,
        is_cold_start=is_cold_start,
        attempts=attempts,
    )


class OllamaInferenceEngine(BaseInferenceEngine):
    """HTTP client for local Ollama inference without external API dependencies."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        connect_timeout_s: float = 10.0,
        inference_timeout_s: float = 120.0,
        max_retries: int = 2,
        retry_backoff_s: float = 1.0,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._connect_timeout_s = connect_timeout_s
        self._inference_timeout_s = inference_timeout_s
        self._max_retries = max_retries
        self._retry_backoff_s = retry_backoff_s
        self._cached_version: Optional[str] = None
        self._cancel_event = threading.Event()
        self._active_stream_response: Optional[httpx.Response] = None
        self._stream_lock = threading.Lock()

        timeout = httpx.Timeout(
            connect=connect_timeout_s,
            read=inference_timeout_s,
            write=connect_timeout_s,
            pool=connect_timeout_s,
        )
        is_loopback = any(
            host in self._base_url.lower()
            for host in ("//127.0.0.1", "//localhost", "//[::1]")
        )
        self._client = httpx.Client(
            base_url=self._base_url,
            timeout=timeout,
            transport=transport,
            trust_env=not is_loopback,
        )

    @property
    def runtime_name(self) -> str:
        return "ollama"

    def close(self) -> None:
        self._client.close()

    def _short_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self._connect_timeout_s,
            read=max(self._connect_timeout_s, 10.0),
            write=self._connect_timeout_s,
            pool=self._connect_timeout_s,
        )

    def health_check(self) -> bool:
        try:
            response = self._client.get("/api/tags", timeout=self._short_timeout())
            return response.status_code == 200
        except httpx.HTTPError as exc:
            logger.debug("Ollama health check failed: %s", exc)
            return False

    def get_runtime_version(self) -> Optional[str]:
        if self._cached_version is not None:
            return self._cached_version
        try:
            response = self._client.get("/api/version", timeout=self._short_timeout())
            if response.status_code == 200:
                data = response.json()
                version = data.get("version")
                if isinstance(version, str) and version:
                    self._cached_version = version
                    return version
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Failed to retrieve Ollama version: %s", exc)
        return None

    def list_models(self) -> list[ModelInfo]:
        try:
            response = self._client.get("/api/tags", timeout=self._short_timeout())
            response.raise_for_status()
            payload = response.json()
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError(f"Timed out listing Ollama models: {exc}") from exc
        except httpx.ConnectError as exc:
            raise RuntimeConnectionError(
                f"Cannot connect to Ollama at {self._base_url}: {exc}"
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise InvalidInferenceResponseError(
                f"Failed to parse Ollama /api/tags response: {exc}"
            ) from exc

        models: list[ModelInfo] = []
        for item in payload.get("models", []):
            details = item.get("details") or {}
            models.append(
                ModelInfo(
                    name=item.get("name", ""),
                    size_bytes=item.get("size"),
                    parameter_size=details.get("parameter_size"),
                    quantization_level=details.get("quantization_level"),
                    family=details.get("family"),
                    context_length=details.get("context_length"),
                    capabilities=list(item.get("capabilities") or []),
                    digest=item.get("digest"),
                )
            )
        return models

    def get_running_models(self) -> list[RunningModelInfo]:
        try:
            response = self._client.get("/api/ps", timeout=self._short_timeout())
            response.raise_for_status()
            payload = response.json()
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError(f"Timed out querying running models: {exc}") from exc
        except httpx.ConnectError as exc:
            raise RuntimeConnectionError(
                f"Cannot connect to Ollama at {self._base_url}: {exc}"
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise InvalidInferenceResponseError(
                f"Failed to parse Ollama /api/ps response: {exc}"
            ) from exc

        running: list[RunningModelInfo] = []
        for item in payload.get("models", []):
            running.append(
                RunningModelInfo(
                    name=item.get("name", ""),
                    size_bytes=item.get("size"),
                    size_vram_bytes=item.get("size_vram"),
                    context_length=item.get("context_length"),
                    expires_at=item.get("expires_at"),
                )
            )
        return running

    def is_model_available(self, model_name: str) -> bool:
        target = _normalize_model_name(model_name)
        return any(_normalize_model_name(m.name) == target for m in self.list_models())

    def get_model_info(self, model_name: str) -> Optional[ModelInfo]:
        target = _normalize_model_name(model_name)
        for model in self.list_models():
            if _normalize_model_name(model.name) == target:
                return model
        return None

    def cancel_active_request(self) -> bool:
        """Signal cancellation of the active inference request and close active stream if open."""
        self._cancel_event.set()
        with self._stream_lock:
            resp = self._active_stream_response
            if resp is not None:
                try:
                    resp.close()
                    return True
                except Exception:
                    return False
        return True

    def _is_model_loaded(self, model_name: str) -> Optional[bool]:
        try:
            target = _normalize_model_name(model_name)
            return any(
                _normalize_model_name(m.name) == target
                for m in self.get_running_models()
            )
        except InferenceError as exc:
            logger.debug("Could not inspect running models via /api/ps: %s", exc)
            return None

    def load_model(
        self,
        model_name: str,
        num_ctx: int = 2048,
        keep_alive: str | int = "5m",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_name,
            "prompt": "",
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"num_ctx": num_ctx},
        }
        start_wall = time.perf_counter()
        try:
            response = self._client.post("/api/generate", json=payload)
            if response.status_code == 404:
                raise ModelNotFoundError(
                    f"Model '{model_name}' not found in local Ollama registry."
                )
            response.raise_for_status()
            data = response.json()
            if data.get("error"):
                raise ModelLoadError(f"Ollama load error: {data['error']}")
            wall_ms = (time.perf_counter() - start_wall) * 1000.0
            return {
                "model": model_name,
                "load_duration_ms": _ns_to_ms(data.get("load_duration")),
                "total_duration_ms": _ns_to_ms(data.get("total_duration")),
                "wall_duration_ms": wall_ms,
                "done_reason": data.get("done_reason"),
            }
        except (ModelNotFoundError, ModelLoadError):
            raise
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError(
                f"Timed out loading model '{model_name}': {exc}"
            ) from exc
        except httpx.ConnectError as exc:
            raise RuntimeConnectionError(
                f"Cannot connect to Ollama while loading '{model_name}': {exc}"
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ModelLoadError(f"Failed to load model '{model_name}': {exc}") from exc

    def unload_model(self, model_name: str) -> bool:
        payload: dict[str, Any] = {
            "model": model_name,
            "prompt": "",
            "stream": False,
            "keep_alive": 0,
        }
        try:
            response = self._client.post(
                "/api/generate", json=payload, timeout=self._short_timeout()
            )
            if response.status_code == 404:
                raise ModelNotFoundError(
                    f"Model '{model_name}' not found in local Ollama registry."
                )
            response.raise_for_status()
        except ModelNotFoundError:
            raise
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError(
                f"Timed out unloading model '{model_name}': {exc}"
            ) from exc
        except httpx.ConnectError as exc:
            raise RuntimeConnectionError(
                f"Cannot connect to Ollama while unloading '{model_name}': {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ModelLoadError(f"Failed to unload model '{model_name}': {exc}") from exc

        # Poll /api/ps briefly until Ollama confirms the runner exited
        for _ in range(15):
            loaded = self._is_model_loaded(model_name)
            if loaded is False:
                return True
            if loaded is None:
                logger.warning(
                    "Unable to verify unload of '%s': /api/ps check returned None",
                    model_name,
                )
                return False
            time.sleep(0.2)
        return self._is_model_loaded(model_name) is False

    def _build_generate_payload(self, request: InferenceRequest) -> dict[str, Any]:
        options: dict[str, Any] = {
            "num_ctx": request.generation.num_ctx,
            "num_predict": request.generation.num_predict,
            "temperature": request.generation.temperature,
        }
        if request.generation.top_p is not None:
            options["top_p"] = request.generation.top_p
        if request.generation.seed is not None:
            options["seed"] = request.generation.seed
        if request.generation.stop is not None:
            options["stop"] = request.generation.stop

        payload: dict[str, Any] = {
            "model": request.model,
            "prompt": request.prompt,
            "stream": request.stream,
            "options": options,
        }
        if request.system is not None:
            payload["system"] = request.system
        if request.generation.keep_alive is not None:
            payload["keep_alive"] = request.generation.keep_alive
        if request.generation.think is not None:
            payload["think"] = request.generation.think
        return payload

    def generate(
        self,
        request: InferenceRequest,
        on_chunk: Optional[Callable[[StreamChunk], None]] = None,
    ) -> InferenceResponse:
        self._cancel_event.clear()
        runtime_version = self.get_runtime_version()
        payload = self._build_generate_payload(request)

        last_exc: Optional[Exception] = None
        last_error_type = "InferenceError"
        last_was_loaded_before: Optional[bool] = None
        max_attempts = 1 + self._max_retries
        start_wall = time.perf_counter()

        for attempt in range(1, max_attempts + 1):
            if self._cancel_event.is_set():
                total_elapsed_ms = (time.perf_counter() - start_wall) * 1000.0
                return InferenceResponse(
                    request_id=request.request_id,
                    model=request.model,
                    runtime=self.runtime_name,
                    runtime_version=runtime_version,
                    success=False,
                    error_type="InferenceCancelledError",
                    error_message="Inference request cancelled before attempt",
                    metrics=InferenceMetrics(
                        end_to_end_latency_ms=total_elapsed_ms,
                        was_model_loaded_before=last_was_loaded_before,
                        attempts=attempt - 1,
                    ),
                )

            was_loaded_before = self._is_model_loaded(request.model)
            last_was_loaded_before = was_loaded_before
            attempt_start = time.perf_counter()
            try:
                if request.stream:
                    return self._execute_streaming(
                        request=request,
                        payload=payload,
                        runtime_version=runtime_version,
                        was_loaded_before=was_loaded_before,
                        attempt=attempt,
                        start_wall=start_wall,
                        attempt_start=attempt_start,
                        on_chunk=on_chunk,
                    )
                return self._execute_non_streaming(
                    request=request,
                    payload=payload,
                    runtime_version=runtime_version,
                    was_loaded_before=was_loaded_before,
                    attempt=attempt,
                    start_wall=start_wall,
                    attempt_start=attempt_start,
                )
            except (ModelNotFoundError, InvalidInferenceResponseError) as exc:
                # Non-retryable client/model errors
                elapsed_ms = (time.perf_counter() - start_wall) * 1000.0
                logger.warning(
                    "Non-retryable inference error for model=%s request_id=%s: %s",
                    request.model,
                    request.request_id,
                    exc,
                )
                return InferenceResponse(
                    request_id=request.request_id,
                    model=request.model,
                    runtime=self.runtime_name,
                    runtime_version=runtime_version,
                    success=False,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    metrics=InferenceMetrics(
                        end_to_end_latency_ms=elapsed_ms,
                        was_model_loaded_before=was_loaded_before,
                        attempts=attempt,
                    ),
                )
            except (InferenceTimeoutError, RuntimeConnectionError, InferenceError) as exc:
                last_exc = exc
                last_error_type = type(exc).__name__
                if self._cancel_event.is_set():
                    last_error_type = "InferenceCancelledError"
                    break
                logger.warning(
                    "Inference attempt %d/%d failed for model=%s (%s): %s",
                    attempt,
                    max_attempts,
                    request.model,
                    last_error_type,
                    exc,
                )
                if attempt < max_attempts and self._retry_backoff_s > 0:
                    time.sleep(self._retry_backoff_s * (2 ** (attempt - 1)))

        total_elapsed_ms = (time.perf_counter() - start_wall) * 1000.0
        return InferenceResponse(
            request_id=request.request_id,
            model=request.model,
            runtime=self.runtime_name,
            runtime_version=runtime_version,
            success=False,
            error_type=last_error_type,
            error_message=str(last_exc) if last_exc else "Unknown inference failure",
            metrics=InferenceMetrics(
                end_to_end_latency_ms=total_elapsed_ms,
                was_model_loaded_before=last_was_loaded_before,
                attempts=max_attempts,
            ),
        )

    def _raise_for_status(self, response: httpx.Response, model_name: str) -> None:
        if response.status_code == 404:
            detail = response.text.strip()
            raise ModelNotFoundError(
                f"Model '{model_name}' not found (HTTP 404): {detail}"
            )
        if 400 <= response.status_code < 500:
            raise InvalidInferenceResponseError(
                f"Client error HTTP {response.status_code} from Ollama: {response.text.strip()}"
            )
        if response.status_code >= 500:
            raise InferenceError(
                f"Ollama server error HTTP {response.status_code}: {response.text.strip()}"
            )

    def _execute_non_streaming(
        self,
        request: InferenceRequest,
        payload: dict[str, Any],
        runtime_version: Optional[str],
        was_loaded_before: Optional[bool],
        attempt: int,
        start_wall: float,
        attempt_start: float,
    ) -> InferenceResponse:
        try:
            response = self._client.post("/api/generate", json=payload)
            self._raise_for_status(response, request.model)
            data = response.json()
        except (ModelNotFoundError, InvalidInferenceResponseError, InferenceError):
            raise
        except httpx.ConnectTimeout as exc:
            raise InferenceTimeoutError(
                f"Connection timed out after {self._connect_timeout_s}s: {exc}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError(
                f"Inference timed out after {self._inference_timeout_s}s: {exc}"
            ) from exc
        except httpx.ConnectError as exc:
            raise RuntimeConnectionError(
                f"Cannot connect to Ollama at {self._base_url}: {exc}"
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise InvalidInferenceResponseError(
                f"Malformed response from Ollama: {exc}"
            ) from exc

        now = time.perf_counter()
        attempt_elapsed_ms = (now - attempt_start) * 1000.0
        total_elapsed_ms = (now - start_wall) * 1000.0
        if data.get("error"):
            err_msg = str(data["error"])
            if "not found" in err_msg.lower():
                raise ModelNotFoundError(err_msg)
            raise InferenceError(f"Ollama returned error: {err_msg}")

        if "response" not in data:
            raise InvalidInferenceResponseError(
                "Ollama /api/generate payload missing 'response' field."
            )

        metrics = parse_ollama_metrics(
            payload=data,
            end_to_end_latency_ms=total_elapsed_ms,
            attempt_latency_ms=attempt_elapsed_ms,
            time_to_first_token_ms=None,
            was_model_loaded_before=was_loaded_before,
            attempts=attempt,
        )
        return InferenceResponse(
            request_id=request.request_id,
            model=data.get("model", request.model),
            runtime=self.runtime_name,
            runtime_version=runtime_version,
            success=True,
            text=str(data.get("response", "")),
            thinking_text=data.get("thinking"),
            done_reason=data.get("done_reason"),
            metrics=metrics,
            raw_metadata={
                "created_at": data.get("created_at"),
                "done": data.get("done"),
            },
        )

    def _execute_streaming(
        self,
        request: InferenceRequest,
        payload: dict[str, Any],
        runtime_version: Optional[str],
        was_loaded_before: Optional[bool],
        attempt: int,
        start_wall: float,
        attempt_start: float,
        on_chunk: Optional[Callable[[StreamChunk], None]] = None,
    ) -> InferenceResponse:
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        final_payload: dict[str, Any] = {}
        ttft_ms: Optional[float] = None

        try:
            with self._client.stream("POST", "/api/generate", json=payload) as response:
                with self._stream_lock:
                    self._active_stream_response = response
                try:
                    if response.status_code >= 400:
                        response.read()
                        self._raise_for_status(response, request.model)

                    for line in response.iter_lines():
                        if self._cancel_event.is_set():
                            raise InferenceError("Streaming inference cancelled")
                        if not line:
                            continue
                        try:
                            chunk_data = json.loads(line)
                        except ValueError as exc:
                            raise InvalidInferenceResponseError(
                                f"Malformed NDJSON chunk from Ollama: {exc}"
                            ) from exc

                        if chunk_data.get("error"):
                            err_msg = str(chunk_data["error"])
                            if "not found" in err_msg.lower():
                                raise ModelNotFoundError(err_msg)
                            raise InferenceError(f"Ollama streaming error: {err_msg}")

                        delta_text = str(chunk_data.get("response", ""))
                        delta_thinking = chunk_data.get("thinking")
                        elapsed_now_ms = (time.perf_counter() - attempt_start) * 1000.0

                        if ttft_ms is None and (delta_text or delta_thinking):
                            ttft_ms = elapsed_now_ms

                        if delta_text:
                            text_parts.append(delta_text)
                        if isinstance(delta_thinking, str) and delta_thinking:
                            thinking_parts.append(delta_thinking)

                        is_done = bool(chunk_data.get("done", False))
                        if on_chunk is not None:
                            on_chunk(
                                StreamChunk(
                                    delta_text=delta_text,
                                    delta_thinking=delta_thinking
                                    if isinstance(delta_thinking, str)
                                    else None,
                                    done=is_done,
                                    elapsed_ms=elapsed_now_ms,
                                )
                            )

                        if is_done:
                            final_payload = chunk_data
                            break
                finally:
                    with self._stream_lock:
                        self._active_stream_response = None
        except (ModelNotFoundError, InvalidInferenceResponseError, InferenceError):
            raise
        except httpx.ConnectTimeout as exc:
            raise InferenceTimeoutError(
                f"Streaming connection timed out after {self._connect_timeout_s}s: {exc}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError(
                f"Streaming inference timed out after {self._inference_timeout_s}s: {exc}"
            ) from exc
        except httpx.ConnectError as exc:
            raise RuntimeConnectionError(
                f"Cannot connect to Ollama at {self._base_url}: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise InvalidInferenceResponseError(
                f"HTTP error during Ollama streaming: {exc}"
            ) from exc

        now = time.perf_counter()
        attempt_elapsed_ms = (now - attempt_start) * 1000.0
        total_elapsed_ms = (now - start_wall) * 1000.0
        if not final_payload:
            raise InvalidInferenceResponseError(
                "Ollama stream ended before receiving a final done=true payload."
            )

        metrics = parse_ollama_metrics(
            payload=final_payload,
            end_to_end_latency_ms=total_elapsed_ms,
            attempt_latency_ms=attempt_elapsed_ms,
            time_to_first_token_ms=ttft_ms,
            was_model_loaded_before=was_loaded_before,
            attempts=attempt,
        )
        return InferenceResponse(
            request_id=request.request_id,
            model=final_payload.get("model", request.model),
            runtime=self.runtime_name,
            runtime_version=runtime_version,
            success=True,
            text="".join(text_parts),
            thinking_text="".join(thinking_parts) if thinking_parts else None,
            done_reason=final_payload.get("done_reason"),
            metrics=metrics,
            raw_metadata={
                "created_at": final_payload.get("created_at"),
                "done": final_payload.get("done"),
            },
        )
