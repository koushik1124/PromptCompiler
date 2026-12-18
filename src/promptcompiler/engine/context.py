import asyncio
import inspect
import time
from datetime import UTC, datetime

from ..providers.base import (
    Completion,
    GenerationOptions,
    InvalidRequestError,
    Provider,
    ProviderError,
    Usage,
)
from ..providers.groq import GroqProvider
from .contracts import (
    BudgetConsumption,
    ExecutionBudget,
    ExecutionEvent,
    ExecutionStatus,
    PromptMessage,
)


class ContextExecutionError(Exception):
    def __init__(self, status: ExecutionStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


def estimate_tokens(text: str) -> int:
    """Lightweight deterministic character-based input token estimate (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _now_utc() -> str:
    return datetime.now(UTC).isoformat()


def _unwrap_groq_provider(provider: object) -> GroqProvider | None:
    """Resolve an underlying GroqProvider through wrapper delegates such as Meter."""
    seen: set[int] = set()
    current: object | None = provider
    while current is not None and id(current) not in seen:
        if isinstance(current, GroqProvider):
            return current
        seen.add(id(current))
        current = getattr(current, "delegate", None)
    return None


class ExecutionContext:
    """Bounded execution context enforcing request reservations, deadlines, and usage tracking."""

    def __init__(
        self,
        provider: Provider,
        budget: ExecutionBudget | None = None,
    ) -> None:
        self.provider = provider
        self.budget = budget if budget is not None else ExecutionBudget()
        self._lock = asyncio.Lock()
        self._started_at = time.monotonic()
        self._cancelled_reason: str | None = None
        self._reserved_attempts = 0
        self._actual_attempts = 0
        self._logical_calls = 0
        self._estimated_input_tokens = 0
        self._prompt_tokens_sum = 0
        self._completion_tokens_sum = 0
        self._total_tokens_sum = 0
        self._calls_with_usage = 0
        self._calls_missing_usage = 0
        self._locally_blocked = 0
        self._events: list[ExecutionEvent] = []
        self.local_rejection: dict[str, object] | None = None
        self.last_provider_failure: dict[str, object] | None = None
        self._last_attempt_started_at: float | None = None

    def cancel(self, reason: str = "Cancelled by caller") -> None:
        self._cancelled_reason = reason
        self._events.append(
            ExecutionEvent(
                timestamp_utc=_now_utc(),
                event_type="cancelled",
                stage_id="context",
                detail=reason,
            )
        )

    @property
    def events(self) -> tuple[ExecutionEvent, ...]:
        return tuple(self._events)

    def remaining_attempt_capacity(self) -> int:
        return max(0, self.budget.max_provider_attempts - self._reserved_attempts)

    def snapshot_budget(self) -> BudgetConsumption:
        has_any_usage = self._calls_with_usage > 0
        return BudgetConsumption(
            reserved_requests=self._reserved_attempts,
            actual_provider_attempts=self._actual_attempts,
            logical_calls=self._logical_calls,
            locally_blocked_operations=self._locally_blocked,
            estimated_input_tokens=self._estimated_input_tokens,
            reported_prompt_tokens=self._prompt_tokens_sum if has_any_usage else None,
            reported_completion_tokens=(
                self._completion_tokens_sum if has_any_usage else None
            ),
            reported_total_tokens=self._total_tokens_sum if has_any_usage else None,
            calls_with_usage=self._calls_with_usage,
            calls_missing_usage=self._calls_missing_usage,
        )

    def _check_deadline_locked(self) -> float | None:
        if self.budget.deadline_seconds is None:
            return self.budget.request_timeout_seconds
        elapsed = time.monotonic() - self._started_at
        remaining = self.budget.deadline_seconds - elapsed
        if remaining <= 0:
            raise ContextExecutionError(
                ExecutionStatus.DEADLINE_EXCEEDED,
                f"Execution deadline ({self.budget.deadline_seconds}s) exceeded",
            )
        return min(self.budget.request_timeout_seconds, remaining)

    async def call(
        self,
        stage_id: str,
        messages: tuple[PromptMessage, ...],
        schema: dict[str, object] | None = None,
        *,
        temperature: float | None = None,
        options: GenerationOptions | None = None,
    ) -> tuple[Completion, int]:
        """Reserve capacity and invoke the underlying provider through bounded guards."""
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        user = "\n\n".join(m.content for m in messages if m.role == "user")
        est_input = estimate_tokens(system) + estimate_tokens(user)

        async with self._lock:
            if self._cancelled_reason is not None:
                raise ContextExecutionError(
                    ExecutionStatus.CANCELLED, self._cancelled_reason
                )

            timeout_cap = self._check_deadline_locked()

            if (
                self._estimated_input_tokens + est_input
                > self.budget.max_estimated_input_tokens
            ):
                raise ContextExecutionError(
                    ExecutionStatus.BUDGET_EXHAUSTED,
                    f"Estimated input tokens ({self._estimated_input_tokens + est_input}) "
                    f"exceed max_estimated_input_tokens ({self.budget.max_estimated_input_tokens})",
                )

            if (
                self.budget.max_cumulative_tokens is not None
                and self._calls_with_usage > 0
                and self._total_tokens_sum >= self.budget.max_cumulative_tokens
            ):
                raise ContextExecutionError(
                    ExecutionStatus.BUDGET_EXHAUSTED,
                    f"Cumulative reported tokens ({self._total_tokens_sum}) reached "
                    f"max_cumulative_tokens ({self.budget.max_cumulative_tokens})",
                )

            remaining = self.budget.max_provider_attempts - self._reserved_attempts
            if remaining <= 0:
                raise ContextExecutionError(
                    ExecutionStatus.BUDGET_EXHAUSTED,
                    f"Provider attempt budget exhausted (max_provider_attempts={self.budget.max_provider_attempts})",
                )

            groq_provider = _unwrap_groq_provider(self.provider)
            configured_retries = (
                groq_provider.settings.retries if groq_provider is not None else 0
            )
            effective_retries = min(configured_retries, remaining - 1)
            reserved_for_call = 1 + effective_retries
            if (
                self.budget.min_attempt_spacing_seconds > 0.0
                and self._last_attempt_started_at is not None
            ):
                elapsed_since_last = time.monotonic() - self._last_attempt_started_at
                wait_s = self.budget.min_attempt_spacing_seconds - elapsed_since_last
                if wait_s > 0.0:
                    if timeout_cap is not None and wait_s >= timeout_cap:
                        raise ContextExecutionError(
                            ExecutionStatus.DEADLINE_EXCEEDED,
                            "Insufficient remaining deadline before next paced request attempt",
                        )
                    await asyncio.sleep(wait_s)
                    if self._cancelled_reason is not None:
                        raise ContextExecutionError(
                            ExecutionStatus.CANCELLED, self._cancelled_reason
                        )
                    timeout_cap = self._check_deadline_locked()

            self._last_attempt_started_at = time.monotonic()
            self._reserved_attempts += reserved_for_call
            self._logical_calls += 1
            self._estimated_input_tokens += est_input
            self._events.append(
                ExecutionEvent(
                    timestamp_utc=_now_utc(),
                    event_type="request_reserved",
                    stage_id=stage_id,
                    detail=f"reserved={reserved_for_call}, est_input_tokens={est_input}",
                )
            )

        active_provider: Provider = self.provider
        eff_temp = (
            options.temperature
            if options is not None and options.temperature is not None
            else temperature
        )
        eff_max_out = (
            options.max_output_tokens
            if options is not None and options.max_output_tokens is not None
            else self.budget.max_output_tokens_per_call
        )
        effective_options = GenerationOptions(
            temperature=eff_temp,
            top_p=options.top_p if options is not None else None,
            max_output_tokens=eff_max_out,
            response_format=(options.response_format if options is not None else None),
            model=options.model if options is not None else None,
            timeout_seconds=timeout_cap,
            retries=effective_retries,
        )
        accepts_options = (
            "options" in inspect.signature(active_provider.complete).parameters
        )

        if isinstance(self.provider, GroqProvider) and not accepts_options:
            updates: dict[str, object] = {}
            if effective_retries != self.provider.settings.retries:
                updates["retries"] = effective_retries
            if timeout_cap is not None and timeout_cap < self.provider.settings.timeout:
                updates["timeout"] = timeout_cap
            if eff_temp is not None and eff_temp != self.provider.settings.temperature:
                updates["temperature"] = eff_temp
            if updates:
                active_provider = GroqProvider(
                    self.provider.settings.model_copy(update=updates),
                    transport=self.provider.transport,
                    jitter_fn=self.provider._jitter_fn,
                )

        effective_schema = schema if schema is not None else {}
        pacing_fn = getattr(active_provider, "await_pacing_slot", None)
        if callable(pacing_fn):
            try:
                await pacing_fn()
            except ProviderError as exc:
                async with self._lock:
                    self._reserved_attempts -= reserved_for_call
                    self._locally_blocked += 1
                    self._events.append(
                        ExecutionEvent(
                            timestamp_utc=_now_utc(),
                            event_type="locally_rejected",
                            stage_id=stage_id,
                            detail=f"{type(exc).__name__} (category={exc.category})",
                        )
                    )
                raise ContextExecutionError(
                    ExecutionStatus.BUDGET_EXHAUSTED,
                    str(exc),
                ) from exc
            async with self._lock:
                timeout_cap = self._check_deadline_locked()

        try:
            async with asyncio.timeout(timeout_cap):
                if accepts_options:
                    completion = await active_provider.complete(
                        system,
                        user,
                        effective_schema,
                        options=effective_options,  # type: ignore[call-arg]
                    )
                else:
                    completion = await active_provider.complete(
                        system, user, effective_schema
                    )
        except TimeoutError as exc:
            groq_delegate = _unwrap_groq_provider(active_provider)
            deadline_hit = (
                self.budget.deadline_seconds is not None
                and (time.monotonic() - self._started_at)
                >= self.budget.deadline_seconds
            )
            async with self._lock:
                actual_used = min(reserved_for_call, 1 + effective_retries)
                self._actual_attempts += actual_used
                unused = reserved_for_call - actual_used
                if unused > 0:
                    self._reserved_attempts -= unused
                self._calls_missing_usage += 1
                self.last_provider_failure = {
                    "failed_stage": stage_id,
                    "error_type": "TimeoutError",
                    "category": "deadline_exceeded" if deadline_hit else "timeout",
                    "http_status": None,
                    "provider_code": None,
                    "retry_after_seconds": None,
                    "rate_limit_headers": {},
                    "diagnostic": None,
                    "response_format": effective_options.response_format
                    or (
                        groq_delegate.settings.response_format
                        if groq_delegate is not None
                        else None
                    ),
                    "max_completion_tokens": eff_max_out,
                    "attempts": actual_used,
                }
                self._events.append(
                    ExecutionEvent(
                        timestamp_utc=_now_utc(),
                        event_type="timeout",
                        stage_id=stage_id,
                        detail="Request or execution deadline timed out",
                        attempt=actual_used,
                    )
                )
            raise ContextExecutionError(
                ExecutionStatus.DEADLINE_EXCEEDED
                if deadline_hit
                else ExecutionStatus.PROVIDER_FAILED,
                "Provider call timed out",
            ) from exc
        except asyncio.CancelledError:
            async with self._lock:
                self._actual_attempts += 1
                unused = max(0, reserved_for_call - 1)
                self._reserved_attempts -= unused
                self._cancelled_reason = self._cancelled_reason or "Task cancelled"
                self._events.append(
                    ExecutionEvent(
                        timestamp_utc=_now_utc(),
                        event_type="cancelled",
                        stage_id=stage_id,
                        detail=self._cancelled_reason,
                        attempt=1,
                    )
                )
            raise
        except ProviderError as exc:
            groq_delegate = _unwrap_groq_provider(active_provider)
            eff_resp_format = effective_options.response_format or (
                groq_delegate.settings.response_format
                if groq_delegate is not None
                else None
            )
            self.last_provider_failure = {
                "failed_stage": stage_id,
                "error_type": type(exc).__name__,
                "category": exc.category,
                "http_status": exc.status_code,
                "provider_code": exc.provider_error_code,
                "retry_after_seconds": exc.retry_after_seconds,
                "rate_limit_headers": dict(exc.rate_limit_headers),
                "diagnostic": getattr(exc, "local_diagnostic", None),
                "response_format": eff_resp_format,
                "max_completion_tokens": eff_max_out,
                "attempts": exc.attempts,
            }
            if isinstance(exc, InvalidRequestError) and groq_delegate is not None:
                self.local_rejection = {
                    "failed_stage": stage_id,
                    "http_status": exc.status_code,
                    "provider_code": exc.provider_error_code,
                    "message": exc.local_diagnostic,
                    "response_format": eff_resp_format,
                    "max_completion_tokens": eff_max_out,
                }
            if exc.category == "global_budget_stop":
                async with self._lock:
                    self._reserved_attempts -= reserved_for_call
                    self._locally_blocked += 1
                    self._events.append(
                        ExecutionEvent(
                            timestamp_utc=_now_utc(),
                            event_type="locally_rejected",
                            stage_id=stage_id,
                            detail=f"{type(exc).__name__} (category={exc.category})",
                        )
                    )
                raise ContextExecutionError(
                    ExecutionStatus.BUDGET_EXHAUSTED,
                    str(exc),
                ) from exc
            async with self._lock:
                actual_used = max(1, min(reserved_for_call, exc.attempts))
                self._actual_attempts += actual_used
                unused = reserved_for_call - actual_used
                if unused > 0:
                    self._reserved_attempts -= unused
                self._calls_missing_usage += 1
                self._events.append(
                    ExecutionEvent(
                        timestamp_utc=_now_utc(),
                        event_type="provider_error",
                        stage_id=stage_id,
                        detail=f"{type(exc).__name__} (category={exc.category})",
                        attempt=actual_used,
                    )
                )
            raise ContextExecutionError(
                ExecutionStatus.PROVIDER_FAILED,
                f"Provider failure ({exc.category}): {exc}",
            ) from exc

        async with self._lock:
            actual_used = max(1, completion.attempts)
            self._actual_attempts += actual_used
            unused = reserved_for_call - actual_used
            if unused > 0:
                self._reserved_attempts -= unused

            usage: Usage | None = completion.usage
            if usage is not None and (
                usage.prompt_tokens is not None
                or usage.completion_tokens is not None
                or usage.total_tokens is not None
            ):
                self._calls_with_usage += 1
                if usage.prompt_tokens is not None:
                    self._prompt_tokens_sum += usage.prompt_tokens
                if usage.completion_tokens is not None:
                    self._completion_tokens_sum += usage.completion_tokens
                if usage.total_tokens is not None:
                    self._total_tokens_sum += usage.total_tokens
                elif (
                    usage.prompt_tokens is not None
                    and usage.completion_tokens is not None
                ):
                    self._total_tokens_sum += (
                        usage.prompt_tokens + usage.completion_tokens
                    )
            else:
                self._calls_missing_usage += 1

            self._events.append(
                ExecutionEvent(
                    timestamp_utc=_now_utc(),
                    event_type="response_received",
                    stage_id=stage_id,
                    detail=f"attempts={actual_used}, finish_reason={completion.finish_reason}",
                    attempt=actual_used,
                    usage=usage,
                )
            )
            self._last_attempt_started_at = time.monotonic()
            return completion, est_input
