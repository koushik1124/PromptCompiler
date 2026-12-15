from ..pir import Contract
from ..routing.features import TaskFeatures

RUNTIME_CAPABILITIES: frozenset[str] = frozenset(
    {
        "supplied_context_verification",
        "internal_model_checking",
        "deterministic_output_validation",
    }
)


class RuntimeCapabilityStatus(Contract):
    supported_capabilities: tuple[str, ...]
    external_retrieval_supported: bool = False
    unsupported_requirements: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


def check_runtime_capabilities(
    features: TaskFeatures,
    declared_routing_capabilities: tuple[str, ...] = (),
) -> RuntimeCapabilityStatus:
    """Reconcile router capability declarations with actual Milestone 4 runtime capabilities."""
    unsupported: list[str] = []
    reasons: list[str] = []

    # Any mandatory external capability or live external verification cannot run in M4
    if features.external_verification_required:
        unsupported.append("external_retrieval_verification")
        if declared_routing_capabilities:
            reasons.append(
                "Router declared external capabilities "
                f"{list(declared_routing_capabilities)}, but Milestone 4 runtime implements "
                "no live external retrieval adapter."
            )
        else:
            reasons.append(
                "External evidence verification is required, and no live external retrieval "
                "adapter is implemented in Milestone 4."
            )

    for cap in features.mandatory_required_capabilities:
        if cap not in unsupported:
            unsupported.append(cap)
            reasons.append(
                f"Mandatory external capability '{cap}' is not supported by the runtime capability registry."
            )

    return RuntimeCapabilityStatus(
        supported_capabilities=tuple(sorted(RUNTIME_CAPABILITIES)),
        external_retrieval_supported=False,
        unsupported_requirements=tuple(unsupported),
        reasons=tuple(reasons),
    )
