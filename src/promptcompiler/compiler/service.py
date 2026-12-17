import asyncio
import re
from datetime import UTC, datetime
from typing import Any

from pydantic import Field, ValidationError

from ..analyzer import (
    VERSION,
    PromptVersion,
    build_messages,
    load_prompt,
    parse_extraction,
)
from ..engine.context import (
    ContextExecutionError,
    ExecutionContext,
)
from ..engine.contracts import (
    BudgetConsumption,
    ExampleEntry,
    ExecutionBudget,
    ExecutionEvent,
    IntermediateArtifact,
    PromptMessage,
    StageRecord,
)
from ..pir import PIR, Contract
from ..pir import Request as AnalyzeRequest
from ..providers.base import GenerationOptions, Provider, is_length_truncation
from ..routing.applicability import RoutingConfig
from ..routing.registry import TechniqueRegistry, default_registry
from ..routing.router import AnalysisUsage, RoutingStatus, StrategyPlan, route_strategy
from .compiler import compile_strategy
from .output_validator import FinalOutputValidationReport
from .plan import (
    CompilationStatus,
    CompiledPlan,
    OptimizationReport,
    ServerSecurityLimits,
)
from .runtime import (
    CompiledExecutionResult,
    EventCallback,
    RuntimeStatus,
    StreamProgressEvent,
    execute_compiled_plan,
)
from .validator import validate_compiled_plan

_SECRET_RE = re.compile(
    r"(Bearer\s+[A-Za-z0-9._-]+|gsk_[A-Za-z0-9_-]+|api[_-]?key\s*[:=]\s*\S+)",
    flags=re.IGNORECASE,
)


def sanitize_text(text: str) -> str:
    """Redact credential-like substrings before returning errors or trace details."""
    return _SECRET_RE.sub("[REDACTED]", text)


class SecurityPolicyError(ValueError):
    """Raised when a request violates server-side security or budget ceilings."""


class CompileRequest(Contract):
    pir: PIR
    routing_config: RoutingConfig = RoutingConfig()
    generation_options: GenerationOptions | None = None
    execution_budget: ExecutionBudget | None = None
    provider_name: str = "groq"
    model_id: str | None = None


class CompileResponse(Contract):
    strategy_plan: StrategyPlan
    compiled_plan: CompiledPlan
    compilation_report: OptimizationReport
    budget_estimates: dict[str, Any]
    capability_requirements: tuple[str, ...]
    compilation_status: CompilationStatus
    validation_errors: tuple[str, ...] = ()


class ExecuteRequest(Contract):
    prompt_version: PromptVersion = VERSION
    instruction: str = Field(min_length=1, max_length=12000, pattern=r"\S")
    context: tuple[str, ...] = ()
    supplied_examples: tuple[ExampleEntry, ...] = ()
    routing_config: RoutingConfig = RoutingConfig()
    execution_budget: ExecutionBudget = ExecutionBudget()
    generation_options: GenerationOptions | None = None
    model_id: str | None = None


class ExecutionTrace(Contract):
    stages: tuple[StageRecord, ...] = ()
    artifacts: tuple[IntermediateArtifact, ...] = ()
    events: tuple[ExecutionEvent, ...] = ()
    optimization_report: OptimizationReport | None = None


class ExecuteResponse(Contract):
    prompt_version: PromptVersion
    prompt_sha256: str
    pir: PIR | None = None
    strategy_plan: StrategyPlan | None = None
    compiled_plan: CompiledPlan | None = None
    final_output: str | None = None
    execution_status: RuntimeStatus
    validation_report: FinalOutputValidationReport | None = None
    usage: BudgetConsumption
    trace: ExecutionTrace
    limitations: tuple[str, ...] = ()
    questions: tuple[str, ...] = ()
    failure_reason: str | None = None
    truncated_stage: str | None = None
    finish_reason: str | None = None
    pir_finish_reason: str | None = None
    simulated: bool = False


def _enforce_limits_for_compile(
    req: CompileRequest, limits: ServerSecurityLimits
) -> str:
    if req.provider_name not in ("groq", "fake"):
        raise SecurityPolicyError(
            f"Unsupported provider '{req.provider_name}'. Arbitrary providers are prohibited."
        )
    if req.routing_config.max_execution_stages > limits.max_execution_stages_ceiling:
        raise SecurityPolicyError(
            f"Requested max_execution_stages ({req.routing_config.max_execution_stages}) "
            f"exceeds server ceiling ({limits.max_execution_stages_ceiling})."
        )
    if req.routing_config.max_model_calls > limits.max_provider_attempts_ceiling:
        raise SecurityPolicyError(
            f"Requested max_model_calls ({req.routing_config.max_model_calls}) "
            f"exceeds server ceiling ({limits.max_provider_attempts_ceiling})."
        )
    if req.execution_budget is not None:
        _check_execution_budget(req.execution_budget, limits)

    eff_model = (
        req.model_id
        or (req.generation_options.model if req.generation_options else None)
        or "qwen/qwen3.8-27b"
    )
    if limits.allowed_models and eff_model not in limits.allowed_models:
        raise SecurityPolicyError(
            f"Model '{eff_model}' is not in the server allowed model list."
        )
    return eff_model


def _check_execution_budget(
    budget: ExecutionBudget, limits: ServerSecurityLimits
) -> None:
    if budget.max_provider_attempts > limits.max_provider_attempts_ceiling:
        raise SecurityPolicyError(
            f"Requested max_provider_attempts ({budget.max_provider_attempts}) "
            f"exceeds server ceiling ({limits.max_provider_attempts_ceiling})."
        )
    if (
        budget.deadline_seconds is not None
        and budget.deadline_seconds > limits.max_deadline_seconds_ceiling
    ):
        raise SecurityPolicyError(
            f"Requested deadline_seconds ({budget.deadline_seconds}) "
            f"exceeds server ceiling ({limits.max_deadline_seconds_ceiling})."
        )


def _enforce_limits_for_execute(
    req: ExecuteRequest, provider: Provider, limits: ServerSecurityLimits
) -> str:
    if len(req.instruction) > limits.max_instruction_chars:
        raise SecurityPolicyError(
            f"Instruction length ({len(req.instruction)}) exceeds server limit ({limits.max_instruction_chars})."
        )
    if len(req.context) > limits.max_context_items:
        raise SecurityPolicyError(
            f"Context item count ({len(req.context)}) exceeds server limit ({limits.max_context_items})."
        )
    total_ctx_chars = sum(len(item) for item in req.context)
    if total_ctx_chars > limits.max_context_total_chars:
        raise SecurityPolicyError(
            f"Total context characters ({total_ctx_chars}) exceeds server limit ({limits.max_context_total_chars})."
        )
    if len(req.supplied_examples) > limits.max_supplied_examples:
        raise SecurityPolicyError(
            f"Supplied example count ({len(req.supplied_examples)}) exceeds server limit ({limits.max_supplied_examples})."
        )
    if req.routing_config.max_execution_stages > limits.max_execution_stages_ceiling:
        raise SecurityPolicyError(
            f"Requested max_execution_stages ({req.routing_config.max_execution_stages}) "
            f"exceeds server ceiling ({limits.max_execution_stages_ceiling})."
        )
    if req.routing_config.max_model_calls > limits.max_provider_attempts_ceiling:
        raise SecurityPolicyError(
            f"Requested max_model_calls ({req.routing_config.max_model_calls}) "
            f"exceeds server ceiling ({limits.max_provider_attempts_ceiling})."
        )
    _check_execution_budget(req.execution_budget, limits)

    eff_model = (
        req.model_id
        or (req.generation_options.model if req.generation_options else None)
        or provider.model
    )
    if limits.allowed_models and eff_model not in limits.allowed_models:
        raise SecurityPolicyError(
            f"Model '{eff_model}' is not in the server allowed model list."
        )
    return eff_model


def _map_context_status(status: str) -> RuntimeStatus:
    mapping = {
        "budget_exhausted": RuntimeStatus.BUDGET_EXHAUSTED,
        "deadline_exceeded": RuntimeStatus.DEADLINE_EXCEEDED,
        "cancelled": RuntimeStatus.CANCELLED,
        "provider_failed": RuntimeStatus.PROVIDER_FAILED,
        "validation_failed": RuntimeStatus.VALIDATION_FAILED,
        "unsupported_capability": RuntimeStatus.UNSUPPORTED_CAPABILITY,
        "unmet_prerequisite": RuntimeStatus.INFEASIBLE,
    }
    return mapping.get(status, RuntimeStatus.PROVIDER_FAILED)


async def _emit_service_event(
    callback: EventCallback | None,
    counter: list[int],
    event_type: str,
    detail: str,
    *,
    stage_id: str | None = None,
    data: dict[str, Any] | None = None,
) -> None:
    if callback is None:
        return
    counter[0] += 1
    ev = StreamProgressEvent(
        event_id=f"svc-{counter[0]:04d}",
        event_type=event_type,
        timestamp_utc=datetime.now(UTC).isoformat(),
        stage_id=stage_id,
        detail=sanitize_text(detail),
        data=data or {},
    )
    res = callback(ev)
    if asyncio.iscoroutine(res):
        await res


class PromptCompilerService:
    """End-to-end orchestration service: analyze -> route -> compile -> validate -> execute."""

    def __init__(
        self,
        *,
        server_limits: ServerSecurityLimits | None = None,
        registry: TechniqueRegistry | None = None,
    ) -> None:
        self.server_limits = (
            server_limits if server_limits is not None else ServerSecurityLimits()
        )
        self.registry = registry if registry is not None else default_registry()
        self._semaphore = asyncio.Semaphore(
            self.server_limits.max_concurrent_executions
        )
        self._active_executions = 0
        self._peak_concurrent_executions = 0

    @property
    def peak_concurrent_executions(self) -> int:
        return self._peak_concurrent_executions

    def compile_pir(self, req: CompileRequest) -> CompileResponse:
        """Compile a validated PIR and RoutingConfig without invoking any provider."""
        eff_model = _enforce_limits_for_compile(req, self.server_limits)
        strategy_plan = route_strategy(
            req.pir, req.routing_config, registry=self.registry
        )
        compiled_plan = compile_strategy(
            req.pir,
            strategy_plan,
            generation_options=req.generation_options,
            execution_budget=req.execution_budget,
            provider_name=req.provider_name,
            model_id=eff_model,
            registry=self.registry,
            server_limits=self.server_limits,
        )
        val_errors: tuple[str, ...] = ()
        if compiled_plan.compilation_status == CompilationStatus.COMPILED:
            val_errors = tuple(
                validate_compiled_plan(compiled_plan, server_limits=self.server_limits)
            )
        return CompileResponse(
            strategy_plan=strategy_plan,
            compiled_plan=compiled_plan,
            compilation_report=compiled_plan.optimization_report,
            budget_estimates={
                "estimated_model_calls_min": compiled_plan.estimated_model_calls[0],
                "estimated_model_calls_max": compiled_plan.estimated_model_calls[1],
                "estimated_tokens_min": compiled_plan.estimated_tokens[0],
                "estimated_tokens_max": compiled_plan.estimated_tokens[1],
                "analysis_included_in_budget": compiled_plan.analysis_included_in_budget,
                "max_provider_attempts": compiled_plan.execution_bounds.max_provider_attempts,
                "max_cumulative_tokens": compiled_plan.execution_bounds.max_cumulative_tokens,
            },
            capability_requirements=compiled_plan.required_capabilities,
            compilation_status=compiled_plan.compilation_status,
            validation_errors=val_errors,
        )

    def create_execution_context(
        self, req: ExecuteRequest, provider: Provider
    ) -> ExecutionContext:
        """Validate request limits and build the shared ExecutionContext before execution."""
        _enforce_limits_for_execute(req, provider, self.server_limits)
        return ExecutionContext(provider=provider, budget=req.execution_budget)

    async def execute(
        self,
        req: ExecuteRequest,
        provider: Provider,
        *,
        on_event: EventCallback | None = None,
        ctx: ExecutionContext | None = None,
    ) -> ExecuteResponse:
        """Run the full PromptCompiler pipeline through one shared bounded ExecutionContext."""
        eff_model = _enforce_limits_for_execute(req, provider, self.server_limits)
        shared_ctx = (
            ctx
            if ctx is not None
            else ExecutionContext(provider=provider, budget=req.execution_budget)
        )
        ev_counter = [0]

        async with self._semaphore:
            self._active_executions += 1
            self._peak_concurrent_executions = max(
                self._peak_concurrent_executions, self._active_executions
            )
            try:
                return await self._execute_locked(
                    req=req,
                    provider=provider,
                    eff_model=eff_model,
                    ctx=shared_ctx,
                    ev_counter=ev_counter,
                    on_event=on_event,
                )
            finally:
                self._active_executions -= 1

    async def _execute_locked(
        self,
        *,
        req: ExecuteRequest,
        provider: Provider,
        eff_model: str,
        ctx: ExecutionContext,
        ev_counter: list[int],
        on_event: EventCallback | None,
    ) -> ExecuteResponse:
        simulated = provider.name == "fake"
        await _emit_service_event(
            on_event,
            ev_counter,
            "analysis_started",
            "Starting PIR intent analysis",
        )

        # Stage 1: Analyze raw instruction through the shared ExecutionContext
        analyze_req = AnalyzeRequest(instruction=req.instruction)
        prompt = load_prompt(req.prompt_version)
        sys_msg, user_msg, schema = build_messages(analyze_req, prompt.template)
        analysis_max_out = (
            req.execution_budget.stage_output_limits.pir_analysis
            if req.execution_budget.stage_output_limits is not None
            else req.execution_budget.max_output_tokens_per_call
        )
        analysis_opts = GenerationOptions(
            temperature=0.0,
            max_output_tokens=analysis_max_out,
            response_format="json_object",
            model=eff_model,
            timeout_seconds=req.execution_budget.request_timeout_seconds,
        )
        pir_finish_reason = None
        try:
            completion, _attempts = await ctx.call(
                "pir_analysis",
                (
                    PromptMessage(role="system", content=sys_msg),
                    PromptMessage(role="user", content=user_msg),
                ),
                schema,
                options=analysis_opts,
            )
            pir_finish_reason = completion.finish_reason
            if is_length_truncation(completion.finish_reason):
                reason = (
                    f"Output truncated during stage 'pir_analysis' "
                    f"(finish_reason={completion.finish_reason})."
                )
                await _emit_service_event(
                    on_event,
                    ev_counter,
                    "execution_failed",
                    reason,
                    stage_id="pir_analysis",
                )
                return ExecuteResponse(
                    prompt_version=prompt.version,
                    prompt_sha256=prompt.sha256,
                    execution_status=RuntimeStatus.OUTPUT_TRUNCATED,
                    usage=ctx.snapshot_budget(),
                    trace=ExecutionTrace(events=ctx.events),
                    failure_reason=reason,
                    truncated_stage="pir_analysis",
                    finish_reason=completion.finish_reason,
                    pir_finish_reason=pir_finish_reason,
                    simulated=simulated,
                )
            _, pir = parse_extraction(analyze_req, completion.content)
        except ContextExecutionError as exc:
            status = _map_context_status(exc.status.value)
            reason = sanitize_text(str(exc))
            await _emit_service_event(on_event, ev_counter, "execution_failed", reason)
            return ExecuteResponse(
                prompt_version=prompt.version,
                prompt_sha256=prompt.sha256,
                execution_status=status,
                usage=ctx.snapshot_budget(),
                trace=ExecutionTrace(events=ctx.events),
                failure_reason=reason,
                simulated=simulated,
            )
        except ValidationError as exc:
            reason = f"Analyzer output failed PIR schema validation: {exc.error_count()} error(s)."
            await _emit_service_event(on_event, ev_counter, "execution_failed", reason)
            return ExecuteResponse(
                prompt_version=prompt.version,
                prompt_sha256=prompt.sha256,
                execution_status=RuntimeStatus.VALIDATION_FAILED,
                finish_reason=pir_finish_reason,
                pir_finish_reason=pir_finish_reason,
                usage=ctx.snapshot_budget(),
                trace=ExecutionTrace(events=ctx.events),
                failure_reason=reason,
                simulated=simulated,
            )

        questions = tuple(a.question for a in pir.ambiguities if a.question is not None)
        await _emit_service_event(
            on_event,
            ev_counter,
            "analysis_completed",
            f"PIR validated (category={pir.task_category.value}, complexity={pir.task_complexity.value})",
            data={
                "task_category": pir.task_category.value,
                "task_complexity": pir.task_complexity.value,
                "clarification_required": bool(questions),
            },
        )
        snap_after_analysis = ctx.snapshot_budget()
        await _emit_service_event(
            on_event,
            ev_counter,
            "budget_updated",
            f"attempts={snap_after_analysis.actual_provider_attempts}, est_in={snap_after_analysis.estimated_input_tokens}",
            stage_id="pir_analysis",
            data=snap_after_analysis.model_dump(mode="json"),
        )

        # Stage 2: Route strategy
        usage = completion.usage
        tokens = usage.total_tokens if usage else None
        if (
            tokens is None
            and usage
            and usage.prompt_tokens is not None
            and usage.completion_tokens is not None
        ):
            tokens = usage.prompt_tokens + usage.completion_tokens
        strategy_plan = route_strategy(
            pir,
            req.routing_config,
            registry=self.registry,
            observed_analysis=AnalysisUsage(
                attempts=snap_after_analysis.actual_provider_attempts,
                reported_tokens=tokens,
            ),
        )
        await _emit_service_event(
            on_event,
            ev_counter,
            "strategy_selected",
            f"status={strategy_plan.routing_status.value}, techniques={[t.value for t in strategy_plan.selected_techniques]}",
            data={
                "routing_status": strategy_plan.routing_status.value,
                "selected_techniques": [
                    t.value for t in strategy_plan.selected_techniques
                ],
            },
        )

        # Stage 3: Compile strategy
        compiled_plan = compile_strategy(
            pir,
            strategy_plan,
            generation_options=req.generation_options,
            execution_budget=req.execution_budget,
            provider_name=provider.name,
            model_id=eff_model,
            registry=self.registry,
            server_limits=self.server_limits,
        )
        await _emit_service_event(
            on_event,
            ev_counter,
            "compilation_completed",
            f"status={compiled_plan.compilation_status.value}, stages={len(compiled_plan.stages)}",
            data={
                "plan_id": compiled_plan.plan_id,
                "compilation_status": compiled_plan.compilation_status.value,
                "stage_count": len(compiled_plan.stages),
            },
        )

        # Early exit on clarification, unsupported capability, or infeasible strategy
        if (
            strategy_plan.routing_status == RoutingStatus.CLARIFICATION_REQUIRED
            or compiled_plan.compilation_status
            == CompilationStatus.CLARIFICATION_REQUIRED
        ):
            reason = "Blocking ambiguities or contradictions require user clarification before generation."
            await _emit_service_event(
                on_event, ev_counter, "execution_completed", reason
            )
            return ExecuteResponse(
                prompt_version=prompt.version,
                prompt_sha256=prompt.sha256,
                pir=pir,
                strategy_plan=strategy_plan,
                compiled_plan=compiled_plan,
                execution_status=RuntimeStatus.CLARIFICATION_REQUIRED,
                finish_reason=pir_finish_reason,
                pir_finish_reason=pir_finish_reason,
                usage=ctx.snapshot_budget(),
                trace=ExecutionTrace(
                    events=ctx.events,
                    optimization_report=compiled_plan.optimization_report,
                ),
                limitations=strategy_plan.limitations,
                questions=questions,
                failure_reason=reason,
                simulated=simulated,
            )

        if compiled_plan.compilation_status != CompilationStatus.COMPILED:
            status = (
                RuntimeStatus.UNSUPPORTED_CAPABILITY
                if compiled_plan.unsupported_operations
                else RuntimeStatus.INFEASIBLE
            )
            reason = (
                "; ".join(compiled_plan.infeasibility_reasons)
                or "; ".join(strategy_plan.unmet_prerequisites)
                or "Compiled plan is not executable."
            )
            await _emit_service_event(on_event, ev_counter, "execution_failed", reason)
            return ExecuteResponse(
                prompt_version=prompt.version,
                prompt_sha256=prompt.sha256,
                pir=pir,
                strategy_plan=strategy_plan,
                compiled_plan=compiled_plan,
                execution_status=status,
                finish_reason=pir_finish_reason,
                pir_finish_reason=pir_finish_reason,
                usage=ctx.snapshot_budget(),
                trace=ExecutionTrace(
                    events=ctx.events,
                    optimization_report=compiled_plan.optimization_report,
                ),
                limitations=tuple(
                    dict.fromkeys(
                        strategy_plan.limitations + compiled_plan.compilation_warnings
                    )
                ),
                failure_reason=reason,
                simulated=simulated,
            )

        # Stage 4: Execute compiled DAG via shared ExecutionContext
        exec_res: CompiledExecutionResult = await execute_compiled_plan(
            compiled_plan,
            pir,
            ctx,
            context_items=req.context,
            supplied_examples=req.supplied_examples,
            server_limits=self.server_limits,
            on_event=on_event,
        )
        merged_limitations = tuple(
            dict.fromkeys(strategy_plan.limitations + exec_res.limitations)
        )
        return ExecuteResponse(
            prompt_version=prompt.version,
            prompt_sha256=prompt.sha256,
            pir=pir,
            strategy_plan=strategy_plan,
            compiled_plan=compiled_plan,
            final_output=exec_res.final_output,
            execution_status=exec_res.status,
            validation_report=exec_res.validation_report,
            usage=exec_res.budget,
            trace=ExecutionTrace(
                stages=exec_res.stages,
                artifacts=exec_res.artifacts,
                events=exec_res.events,
                optimization_report=compiled_plan.optimization_report,
            ),
            limitations=merged_limitations,
            questions=questions,
            failure_reason=(
                sanitize_text(exec_res.failure_reason)
                if exec_res.failure_reason
                else None
            ),
            truncated_stage=exec_res.truncated_stage,
            finish_reason=exec_res.finish_reason
            if exec_res.truncated_stage
            else pir_finish_reason,
            pir_finish_reason=pir_finish_reason,
            simulated=simulated,
        )
