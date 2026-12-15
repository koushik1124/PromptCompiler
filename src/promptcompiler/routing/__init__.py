"""Adaptive prompting strategy router (Milestone 2)."""

from .applicability import (
    ApplicabilityStatus,
    RoutingConfig,
    TechniqueApplicability,
    evaluate_applicability,
)
from .features import FeatureAssessment, TaskFeatures, extract_features
from .registry import (
    DEFAULT_TECHNIQUES,
    ExecutionKind,
    ImplementationStatus,
    TechniqueDefinition,
    TechniqueId,
    TechniqueRegistry,
    default_registry,
)
from .router import (
    ROUTER_VERSION,
    ExcludedTechnique,
    ProposedStage,
    RoutingStatus,
    StrategyPlan,
    route_strategy,
)

__all__ = [
    "DEFAULT_TECHNIQUES",
    "ROUTER_VERSION",
    "ApplicabilityStatus",
    "ExcludedTechnique",
    "ExecutionKind",
    "FeatureAssessment",
    "ImplementationStatus",
    "ProposedStage",
    "RoutingConfig",
    "RoutingStatus",
    "StrategyPlan",
    "TaskFeatures",
    "TechniqueApplicability",
    "TechniqueDefinition",
    "TechniqueId",
    "TechniqueRegistry",
    "default_registry",
    "evaluate_applicability",
    "extract_features",
    "route_strategy",
]
