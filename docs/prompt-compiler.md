# PromptCompiler Architecture (Milestone 4)

The PromptCompiler transforms a raw user instruction end-to-end into a compiled, budget-bounded prompting DAG, executes it against a provider through a shared execution context, deterministically validates structural constraints on the final answer, and returns a sanitized execution trace.

## End-to-End Pipeline

```text
Raw instruction
  -> ExecutionContext (unified attempt, token-estimate, timeout, cancellation bounds)
  -> Milestone 1 Analyzer (build_messages -> provider call -> Extraction + PIR validation)
  -> Milestone 2 Strategy Router (extract_features -> evaluate_applicability -> route_strategy)
     -> [If CLARIFICATION_REQUIRED or INFEASIBLE] halt before execution
  -> Milestone 4 Compiler (compile_strategy -> validate_compiled_plan)
  -> Milestone 4 Execution Runtime (execute_compiled_plan DAG + dynamic bounds)
  -> Deterministic Final Output Validator (validate_final_output)
  -> ExecuteResponse + OptimizationReport + ExecutionTrace + Limitations
```

## Compiler Pseudocode

```python
def execute_pipeline(request, provider, server_limits):
    enforce_security_limits(request, provider, server_limits)
    async with concurrency_semaphore(server_limits.max_concurrent_executions):
        ctx = ExecutionContext(provider, request.execution_budget)

        # 1. Shared-budget PIR analysis
        sys_msg, user_msg, schema = build_messages(Request(request.instruction))
        raw_pir, _ = await ctx.call(
            "pir_analysis", [sys_msg, user_msg], schema, options=analysis_opts
        )
        _, pir = parse_extraction(request, raw_pir.content)

        # 2. Deterministic strategy selection
        strategy_plan = route_strategy(pir, request.routing_config)

        # 3. Compile DAG + validate model options, runtime capabilities, and graph invariants
        compiled_plan = compile_strategy(
            pir,
            strategy_plan,
            generation_options=request.generation_options,
            execution_budget=request.execution_budget,
            provider_name=provider.name,
            model_id=effective_model,
            server_limits=server_limits,
        )

        if compiled_plan.compilation_status != CompilationStatus.COMPILED:
            return early_non_executable_response(pir, strategy_plan, compiled_plan, ctx)

        # 4. Execute validated DAG stages in dependency order
        result = await execute_compiled_plan(compiled_plan, pir, ctx, ...)
        return build_execute_response(pir, strategy_plan, compiled_plan, result)
```

## Key Components

- `src/promptcompiler/compiler/plan.py`: `CompiledPlan`, `CompiledStage`, `OperationType`, `OptimizationReport`, `ServerSecurityLimits`, `DynamicExpansionSpec`.
- `src/promptcompiler/compiler/capabilities.py`: Runtime capability registry (`RUNTIME_CAPABILITIES`) reconciling router declarations with actual Milestone 4 runtime adapters.
- `src/promptcompiler/compiler/compiler.py`: `compile_strategy()` converting `StrategyPlan` + `PIR` into a validated stage DAG with stage sharing and before/after call accounting.
- `src/promptcompiler/compiler/validator.py`: `validate_compiled_plan()` verifying cycles, missing artifacts, templates, dynamic expansion limits, model profiles, server ceilings, and minimum call budget.
- `src/promptcompiler/compiler/runtime.py`: `execute_compiled_plan()` executing Milestone 3 stage operations in topological dependency order, emitting `StreamProgressEvent` updates.
- `src/promptcompiler/compiler/output_validator.py`: `validate_final_output()` checking syntax, required JSON fields, numeric length/count limits, prohibited literals, and marking semantic constraints `not_verifiable_deterministically`.
- `src/promptcompiler/compiler/service.py`: `PromptCompilerService` enforcing `ServerSecurityLimits`, concurrency semaphore, and unified analysis + execution budgets.

## Security & Operational Boundaries

- Server-enforced budget ceilings, model allowlists, and concurrency limits cannot be overridden by clients.
- `POST /api/v1/compile` operates without provider credentials and makes zero LLM calls.
- Live external web retrieval is not implemented in Milestone 4; mandatory external verification fails explicitly with `UNSUPPORTED_CAPABILITY` / `INFEASIBLE`.
