"""Provider-independent, privacy-aware model router with deterministic failover.

Design goals:
- Route each AI task (chat, RAG synthesis, RAG helpers, guardrails) through an
  ordered chain of candidates: primary free cloud -> optional secondary free
  cloud -> local Ollama fallback.
- Enforce privacy strictly: when `privacy_scope="private_local_only"` (either
  passed explicitly or inherited from an active `model_privacy_scope` context)
  and `allow_cloud_for_private_docs=False` (default), cloud candidates are
  stripped before any call is attempted.
- Classify failures accurately: fail over on quota/rate-limit (429), timeout,
  temporary service outage (5xx/network), or invalid cloud model/auth; NEVER
  fail over on security rejections (`SecurityViolationError`) or cancellation.
- Apply bounded retries, per-candidate timeouts, and per-provider concurrency
  limits while logging safe, content-free latency and error telemetry.
"""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
import json
import logging
import time
from typing import Any, Callable, Literal
from weakref import WeakKeyDictionary

import httpx
from langchain_core.runnables import Runnable

from app.config import Settings, settings as default_settings
from app.exceptions import AIProviderUnavailableError, AppError


logger = logging.getLogger(__name__)

TaskType = Literal[
    "chat",
    "rag_answer",
    "rag_helper",
    "guardrail_input",
    "guardrail_output",
    "guardrail_ingestion",
]

PrivacyScope = Literal[
    "public_or_shared",
    "private_local_only",
]

# Context-scoped privacy marker. Once an enclosing scope sets this to
# "private_local_only", nested scopes cannot downgrade it back to cloud.
_current_privacy_scope: ContextVar[PrivacyScope | None] = ContextVar(
    "current_model_privacy_scope",
    default=None,
)


def get_current_privacy_scope() -> PrivacyScope | None:
    """Return the active context privacy scope, if one is set."""
    return _current_privacy_scope.get()


def _resolve_strictest_privacy_scope(
    explicit_scope: PrivacyScope,
) -> PrivacyScope:
    """Combine explicit and context privacy scopes without allowing downgrades."""
    context_scope = _current_privacy_scope.get()
    if (
        explicit_scope == "private_local_only"
        or context_scope == "private_local_only"
    ):
        return "private_local_only"
    return "public_or_shared"


@contextmanager
def model_privacy_scope(scope: PrivacyScope) -> Iterator[PrivacyScope]:
    """Bind a privacy scope to the active async execution context.

    Fail-closed nesting rule: if an outer context already marked the operation
    as 'private_local_only', an inner 'public_or_shared' block cannot relax it.
    """
    effective = _resolve_strictest_privacy_scope(scope)
    token = _current_privacy_scope.set(effective)
    try:
        yield effective
    finally:
        _current_privacy_scope.reset(token)


class ErrorCategory(str, Enum):
    """Normalized provider failure classes used for retry and failover decisions."""

    QUOTA_OR_RATE_LIMIT = "quota_or_rate_limit"
    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"
    MODEL_NOT_FOUND = "model_not_found"
    AUTH_ERROR = "auth_error"
    SECURITY_VIOLATION = "security_violation"
    NON_RETRYABLE = "non_retryable"


# Categories that may safely trigger failover to the next candidate in the chain.
FAILOVER_CATEGORIES = frozenset(
    {
        ErrorCategory.QUOTA_OR_RATE_LIMIT,
        ErrorCategory.TIMEOUT,
        ErrorCategory.UNAVAILABLE,
        ErrorCategory.MODEL_NOT_FOUND,
        ErrorCategory.AUTH_ERROR,
    }
)

# Categories worth a single brief retry on the SAME candidate before failing over.
TRANSIENT_RETRY_CATEGORIES = frozenset(
    {
        ErrorCategory.TIMEOUT,
        ErrorCategory.UNAVAILABLE,
    }
)


@dataclass(frozen=True)
class ModelCandidate:
    """Describe one concrete provider/model option in a routing chain."""

    provider: str
    model: str
    is_cloud: bool
    timeout_seconds: float
    temperature: float = 0.0
    max_retries: int = 0


@dataclass(frozen=True)
class AttemptTelemetry:
    """Content-free record of one provider invocation attempt."""

    provider: str
    model: str
    is_cloud: bool
    latency_seconds: float
    succeeded: bool
    error_category: str | None = None
    error_type: str | None = None


@dataclass(frozen=True)
class RouterInvocationResult:
    """Return the model output alongside safe execution telemetry."""

    output: Any
    task: TaskType
    privacy_scope: PrivacyScope
    provider: str
    model: str
    is_cloud: bool
    latency_seconds: float
    fallback_used: bool
    attempts: tuple[AttemptTelemetry, ...]


class AllModelsFailedError(AIProviderUnavailableError):
    """Raised when every permitted candidate in the routing chain fails."""

    def __init__(
        self,
        task: TaskType,
        attempts: list[AttemptTelemetry],
    ) -> None:
        self.task = task
        self.attempts = tuple(attempts)
        super().__init__()


ProviderBuilder = Callable[[ModelCandidate], Runnable]


def classify_provider_error(exc: BaseException) -> ErrorCategory:
    """Classify an exception to decide retry vs. failover vs. immediate abort.

    Security rejections and caller-side programming/validation errors MUST NOT
    be masked by failing over to another model.
    """
    # Never route a security-rejected document/input to another model.
    if isinstance(exc, AppError) and exc.code == "SECURITY_VIOLATION":
        return ErrorCategory.SECURITY_VIOLATION

    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
        return ErrorCategory.TIMEOUT

    if isinstance(exc, (ConnectionError, httpx.ConnectError, httpx.NetworkError)):
        return ErrorCategory.UNAVAILABLE

    # Extract HTTP status code when exposed by httpx or provider SDKs.
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
    if status_code is None:
        raw_code = getattr(exc, "code", None)
        if isinstance(raw_code, int):
            status_code = raw_code

    if status_code == 429:
        return ErrorCategory.QUOTA_OR_RATE_LIMIT
    if status_code in (401, 403):
        return ErrorCategory.AUTH_ERROR
    if status_code == 404:
        return ErrorCategory.MODEL_NOT_FOUND
    if isinstance(status_code, int) and status_code >= 500:
        return ErrorCategory.UNAVAILABLE

    # Fall back to normalized exception class name and safe string matching.
    class_name = type(exc).__name__.lower()
    message = str(exc).lower()
    combined = f"{class_name} {message}"

    if any(
        marker in combined
        for marker in (
            "resourceexhausted",
            "resource_exhausted",
            "ratelimit",
            "rate limit",
            "toomanyrequests",
            "quota",
            "429",
        )
    ):
        return ErrorCategory.QUOTA_OR_RATE_LIMIT

    if any(
        marker in combined
        for marker in ("deadlineexceeded", "timed out", "timeout")
    ):
        return ErrorCategory.TIMEOUT

    if any(
        marker in combined
        for marker in (
            "serviceunavailable",
            "service unavailable",
            "overloaded",
            "temporarily unavailable",
            "bad gateway",
            "gateway timeout",
            "connection refused",
            "connection reset",
            "502",
            "503",
            "504",
        )
    ):
        return ErrorCategory.UNAVAILABLE

    if any(
        marker in combined
        for marker in (
            "notfound",
            "model_not_found",
            "is not found",
            "does not exist",
            "404",
        )
    ):
        return ErrorCategory.MODEL_NOT_FOUND

    if any(
        marker in combined
        for marker in (
            "unauthenticated",
            "permissiondenied",
            "api_key_invalid",
            "invalid api key",
            "api key not valid",
        )
    ):
        return ErrorCategory.AUTH_ERROR

    # Treat local programming/validation bugs as non-retryable so they surface clearly.
    if isinstance(exc, (ValueError, TypeError, KeyError, AttributeError)):
        return ErrorCategory.NON_RETRYABLE

    # Unknown upstream runtime errors fail over conservatively so local fallback works.
    return ErrorCategory.UNAVAILABLE


def _default_temperature_for_task(task: TaskType) -> float:
    """Return a deterministic temperature tailored to each task category."""
    if task == "chat":
        return 0.1
    # Guardrails, RAG synthesis, and structured helpers require deterministic output.
    return 0.0


def _build_gemini_model(
    candidate: ModelCandidate,
    app_settings: Settings,
) -> Runnable:
    """Instantiate a Google Gemini chat model with SDK auto-retries disabled.

    Disabling internal SDK retries (`max_retries=0`) prevents long silent hangs
    on HTTP 429 quota errors so ModelRouter can fail over immediately.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    if not app_settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    return ChatGoogleGenerativeAI(
        model=candidate.model,
        google_api_key=app_settings.gemini_api_key,
        temperature=candidate.temperature,
        max_retries=0,
    )


def _build_ollama_model(
    candidate: ModelCandidate,
    app_settings: Settings,
) -> Runnable:
    """Instantiate a local Ollama chat model."""
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=candidate.model,
        base_url=app_settings.ollama_base_url,
        temperature=candidate.temperature,
    )


class ModelRouter:
    """Route AI tasks across free cloud providers and local Ollama with privacy control."""

    def __init__(
        self,
        app_settings: Settings | None = None,
        *,
        retry_backoff_seconds: float = 0.25,
    ) -> None:
        self.settings = app_settings or default_settings
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._builders: dict[str, ProviderBuilder] = {}
        self._custom_cloud_configs: dict[str, tuple[str, float]] = {}
        # Store per-event-loop semaphores weakly so tests with multiple
        # asyncio.run() loops never hit cross-loop Semaphore errors.
        self._loop_semaphores: WeakKeyDictionary[
            asyncio.AbstractEventLoop, dict[str, asyncio.Semaphore]
        ] = WeakKeyDictionary()

        # Register built-in providers.
        self.register_provider(
            "gemini",
            lambda candidate: _build_gemini_model(candidate, self.settings),
        )
        self.register_provider(
            "ollama",
            lambda candidate: _build_ollama_model(candidate, self.settings),
        )

    def register_provider(
        self,
        provider_name: str,
        builder: ProviderBuilder,
        *,
        default_model: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        """Register or override a provider builder (enables plug-and-play cloud providers)."""
        normalized = provider_name.strip().lower()
        if not normalized:
            raise ValueError("Provider name cannot be empty.")

        self._builders[normalized] = builder
        if default_model is not None:
            self._custom_cloud_configs[normalized] = (
                default_model,
                timeout_seconds or self.settings.cloud_request_timeout_seconds,
            )

    def _get_semaphore(self, provider_name: str, is_cloud: bool) -> asyncio.Semaphore:
        """Return a bounded concurrency semaphore scoped to the running event loop."""
        loop = asyncio.get_running_loop()
        loop_map = self._loop_semaphores.setdefault(loop, {})

        if provider_name not in loop_map:
            limit = (
                self.settings.cloud_max_concurrency
                if is_cloud
                else self.settings.ollama_max_concurrency
            )
            loop_map[provider_name] = asyncio.Semaphore(limit)

        return loop_map[provider_name]

    def _build_cloud_candidate(
        self,
        provider_name: str,
        task: TaskType,
        temperature: float,
    ) -> ModelCandidate | None:
        """Create a cloud candidate only when explicitly configured and registered."""
        if not provider_name or provider_name not in self._builders:
            return None

        if provider_name == "gemini":
            if not (self.settings.gemini_api_key or "").strip():
                return None

            is_guardrail = task in (
                "guardrail_input",
                "guardrail_output",
                "guardrail_ingestion",
            )
            model_name = (
                self.settings.gemini_guardrail_model.strip()
                if is_guardrail and self.settings.gemini_guardrail_model.strip()
                else self.settings.gemini_model.strip()
            )
            if not model_name:
                return None

            return ModelCandidate(
                provider="gemini",
                model=model_name,
                is_cloud=True,
                timeout_seconds=self.settings.cloud_request_timeout_seconds,
                temperature=temperature,
                max_retries=1,
            )

        # Support pluggable secondary cloud providers (e.g., Groq) when registered.
        custom = self._custom_cloud_configs.get(provider_name)
        if custom is None:
            return None

        model_name, timeout_seconds = custom
        return ModelCandidate(
            provider=provider_name,
            model=model_name,
            is_cloud=True,
            timeout_seconds=timeout_seconds,
            temperature=temperature,
            max_retries=1,
        )

    def resolve_candidates(
        self,
        task: TaskType,
        *,
        privacy_scope: PrivacyScope = "public_or_shared",
        force_local: bool = False,
        temperature: float | None = None,
    ) -> list[ModelCandidate]:
        """Build the ordered candidate chain for a task while enforcing privacy rules.

        Order:
        1. Primary configured free cloud provider (if permitted by privacy policy)
        2. Optional secondary configured free cloud provider (if permitted)
        3. Local Ollama model as the deterministic final fallback
        """
        effective_scope = _resolve_strictest_privacy_scope(privacy_scope)
        resolved_temp = (
            _default_temperature_for_task(task)
            if temperature is None
            else temperature
        )

        cloud_allowed = not force_local and (
            effective_scope == "public_or_shared"
            or self.settings.allow_cloud_for_private_docs
        )

        candidates: list[ModelCandidate] = []
        seen_providers: set[str] = set()

        if cloud_allowed:
            for provider_name in (
                self.settings.model_router_primary_cloud,
                self.settings.model_router_secondary_cloud,
            ):
                if not provider_name or provider_name in seen_providers:
                    continue
                candidate = self._build_cloud_candidate(
                    provider_name=provider_name,
                    task=task,
                    temperature=resolved_temp,
                )
                if candidate is not None:
                    candidates.append(candidate)
                    seen_providers.add(provider_name)

        # Local Ollama is always available as the final fallback (and sole path
        # for private_local_only requests when cloud-for-private is disabled).
        if "ollama" in self._builders:
            candidates.append(
                ModelCandidate(
                    provider="ollama",
                    model=self.settings.ollama_model,
                    is_cloud=False,
                    timeout_seconds=self.settings.ollama_request_timeout_seconds,
                    temperature=resolved_temp,
                    max_retries=0,
                )
            )

        return candidates

    def _prepare_runnable(
        self,
        candidate: ModelCandidate,
        *,
        structured_output_schema: type | None = None,
        tools: list | None = None,
    ) -> Runnable:
        """Build the provider runnable and attach structured output or tool bindings."""
        builder = self._builders[candidate.provider]
        runnable = builder(candidate)

        if structured_output_schema is not None:
            return runnable.with_structured_output(structured_output_schema)

        if tools:
            return runnable.bind_tools(tools)

        return runnable

    @staticmethod
    def _log_telemetry(result: RouterInvocationResult) -> None:
        """Log structured, content-free routing metrics without secrets or prompts."""
        payload = {
            "task": result.task,
            "privacy_scope": result.privacy_scope,
            "provider": result.provider,
            "model": result.model,
            "is_cloud": result.is_cloud,
            "latency_seconds": round(result.latency_seconds, 4),
            "fallback_used": result.fallback_used,
            "attempt_count": len(result.attempts),
        }
        logger.info("ModelRouter succeeded: %s", json.dumps(payload, ensure_ascii=True))

    async def ainvoke(
        self,
        task: TaskType,
        messages: Any,
        *,
        privacy_scope: PrivacyScope = "public_or_shared",
        force_local: bool = False,
        structured_output_schema: type | None = None,
        tools: list | None = None,
        temperature: float | None = None,
        config: dict | None = None,
        candidates_override: list[ModelCandidate] | None = None,
    ) -> RouterInvocationResult:
        """Execute a model call with privacy enforcement, retries, and failover.

        Args:
            task: Logical AI workload (chat, rag_answer, rag_helper, guardrail_*).
            messages: Prompt messages accepted by LangChain Runnables.
            privacy_scope: Set to 'private_local_only' to block cloud inference.
            force_local: Always strip cloud candidates even if config permits them.
            structured_output_schema: Optional Pydantic schema for structured output.
            tools: Optional LangChain tools to bind (mutually exclusive with schema).
            temperature: Optional temperature override.
            config: Optional LangChain RunnableConfig dictionary.
            candidates_override: Explicit candidate chain (primarily for testing).

        Raises:
            SecurityViolationError: Propagated immediately without failover.
            AllModelsFailedError: Raised when every permitted candidate fails.
        """
        if structured_output_schema is not None and tools:
            raise ValueError(
                "structured_output_schema and tools cannot be combined in one call."
            )

        effective_scope = _resolve_strictest_privacy_scope(privacy_scope)

        if candidates_override is not None:
            candidates = list(candidates_override)
            # Enforce privacy boundary even when callers pass explicit candidates.
            if force_local or (
                effective_scope == "private_local_only"
                and not self.settings.allow_cloud_for_private_docs
            ):
                candidates = [c for c in candidates if not c.is_cloud]
        else:
            candidates = self.resolve_candidates(
                task=task,
                privacy_scope=effective_scope,
                force_local=force_local,
                temperature=temperature,
            )

        if not candidates:
            raise AllModelsFailedError(task=task, attempts=[])

        attempts: list[AttemptTelemetry] = []

        for candidate_index, candidate in enumerate(candidates):
            total_tries = 1 + max(0, candidate.max_retries)

            for try_number in range(1, total_tries + 1):
                start = time.perf_counter()
                try:
                    runnable = self._prepare_runnable(
                        candidate,
                        structured_output_schema=structured_output_schema,
                        tools=tools,
                    )
                    semaphore = self._get_semaphore(
                        candidate.provider,
                        candidate.is_cloud,
                    )

                    async with semaphore:
                        if config is not None:
                            output = await asyncio.wait_for(
                                runnable.ainvoke(messages, config=config),
                                timeout=candidate.timeout_seconds,
                            )
                        else:
                            output = await asyncio.wait_for(
                                runnable.ainvoke(messages),
                                timeout=candidate.timeout_seconds,
                            )

                    latency = time.perf_counter() - start
                    attempts.append(
                        AttemptTelemetry(
                            provider=candidate.provider,
                            model=candidate.model,
                            is_cloud=candidate.is_cloud,
                            latency_seconds=latency,
                            succeeded=True,
                        )
                    )

                    result = RouterInvocationResult(
                        output=output,
                        task=task,
                        privacy_scope=effective_scope,
                        provider=candidate.provider,
                        model=candidate.model,
                        is_cloud=candidate.is_cloud,
                        latency_seconds=latency,
                        fallback_used=candidate_index > 0,
                        attempts=tuple(attempts),
                    )
                    self._log_telemetry(result)
                    return result

                except asyncio.CancelledError:
                    # Never swallow task cancellation.
                    raise

                except Exception as exc:
                    latency = time.perf_counter() - start
                    category = classify_provider_error(exc)
                    error_type = type(exc).__name__

                    attempts.append(
                        AttemptTelemetry(
                            provider=candidate.provider,
                            model=candidate.model,
                            is_cloud=candidate.is_cloud,
                            latency_seconds=latency,
                            succeeded=False,
                            error_category=category.value,
                            error_type=error_type,
                        )
                    )

                    # Security violations and non-retryable caller bugs MUST abort immediately.
                    if category not in FAILOVER_CATEGORIES:
                        logger.warning(
                            "ModelRouter aborting without failover: task=%s "
                            "provider=%s category=%s error=%s",
                            task,
                            candidate.provider,
                            category.value,
                            error_type,
                        )
                        raise

                    should_retry_same = (
                        category in TRANSIENT_RETRY_CATEGORIES
                        and try_number < total_tries
                    )

                    logger.warning(
                        "ModelRouter candidate failed: task=%s provider=%s "
                        "model=%s try=%d/%d category=%s error=%s latency=%.2fs action=%s",
                        task,
                        candidate.provider,
                        candidate.model,
                        try_number,
                        total_tries,
                        category.value,
                        error_type,
                        latency,
                        "retry" if should_retry_same else "failover",
                    )

                    if should_retry_same:
                        if self.retry_backoff_seconds > 0:
                            await asyncio.sleep(self.retry_backoff_seconds)
                        continue

                    # Move to the next candidate in the chain.
                    break

        raise AllModelsFailedError(task=task, attempts=attempts)


# Shared default router so concurrency semaphores are coordinated across the process.
_default_model_router: ModelRouter | None = None


def get_model_router() -> ModelRouter:
    """Return the shared process-wide ModelRouter backed by app.config.settings."""
    global _default_model_router
    if _default_model_router is None:
        _default_model_router = ModelRouter(app_settings=default_settings)
    return _default_model_router
