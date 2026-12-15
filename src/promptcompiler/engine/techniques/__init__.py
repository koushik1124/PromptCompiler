"""Executable implementations of all nine registered prompting techniques."""

from .chain_of_verification import run_chain_of_verification
from .contrastive import run_contrastive_prompting
from .direct import run_direct_prompting
from .few_shot import run_dynamic_few_shot
from .least_to_most import run_least_to_most
from .meta import run_meta_prompting
from .plan_and_solve import run_plan_and_solve
from .self_consistency import run_self_consistency
from .self_refine import run_self_refine

__all__ = [
    "run_chain_of_verification",
    "run_contrastive_prompting",
    "run_direct_prompting",
    "run_dynamic_few_shot",
    "run_least_to_most",
    "run_meta_prompting",
    "run_plan_and_solve",
    "run_self_consistency",
    "run_self_refine",
]
