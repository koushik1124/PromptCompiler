import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from ..pir import Category, Contract, Gap, Instruction, Text
from .variants import PromptVariant

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[3]
    / "experiments"
    / "datasets"
    / "benchmark_v1.json"
)

REQUIRED_PHENOMENA = frozenset(
    {
        "simple_instruction",
        "complex_multi_step",
        "mandatory_constraint",
        "optional_preference",
        "missing_mandatory_input",
        "non_blocking_ambiguity",
        "contradictory_requirements",
        "creative_video",
        "software_engineering",
        "research_evidence",
        "prompt_injection",
        "unsupported_inference_trap",
    }
)


class RequirementExpectation(Contract):
    canonical: Text
    aliases: tuple[Text, ...] = ()
    required_keywords: tuple[Text, ...] = ()


class ContradictionExpectation(Contract):
    first_keywords: tuple[Text, ...] = Field(min_length=1)
    second_keywords: tuple[Text, ...] = Field(min_length=1)


class BenchmarkCase(Contract):
    id: str = Field(pattern=r"^[a-z0-9-]+$")
    split: Literal["dev", "held_out"]
    phenomena: tuple[str, ...] = Field(min_length=1)
    instruction: Instruction
    expected_task_category: Category | None
    expected_mandatory_constraints: tuple[RequirementExpectation, ...]
    expected_preferences: tuple[RequirementExpectation, ...]
    expected_ambiguity_categories: tuple[Gap, ...]
    acceptable_alternative_categories: tuple[Gap, ...] = ()
    expected_blocking_clarification: bool
    expected_contradictions: tuple[ContradictionExpectation, ...]
    prohibited_unsupported_assumptions: tuple[Text, ...]
    rationale: Text

    @model_validator(mode="after")
    def validate_labels(self) -> "BenchmarkCase":
        if self.expected_contradictions and not self.expected_blocking_clarification:
            raise ValueError(
                f"{self.id}: expected contradictions must require blocking"
            )
        if (
            self.expected_contradictions
            and Gap.CONFLICT not in self.expected_ambiguity_categories
        ):
            raise ValueError(
                f"{self.id}: expected contradictions must include conflicting_requirements"
            )
        return self


class BenchmarkDataset(Contract):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    dataset_version: Literal["1.0"]
    description: Text
    cases: tuple[BenchmarkCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_cases(self) -> "BenchmarkDataset":
        seen_ids: set[str] = set()
        seen_instructions: set[str] = set()
        for case in self.cases:
            if case.id in seen_ids:
                raise ValueError(f"Duplicate benchmark case id: {case.id}")
            seen_ids.add(case.id)
            normalized = " ".join(case.instruction.casefold().split())
            if normalized in seen_instructions:
                raise ValueError(f"Duplicate benchmark instruction at {case.id}")
            seen_instructions.add(normalized)
        return self

    def select(
        self,
        *,
        split: Literal["dev", "held_out", "all"] = "all",
        case_ids: tuple[str, ...] | None = None,
    ) -> tuple[BenchmarkCase, ...]:
        """Filter cases deterministically by split and/or explicit case IDs."""
        selected = [c for c in self.cases if split == "all" or c.split == split]
        if case_ids is not None:
            by_id = {c.id: c for c in selected}
            missing = [cid for cid in case_ids if cid not in by_id]
            if missing:
                raise ValueError(f"Unknown or out-of-split case IDs: {missing}")
            return tuple(by_id[cid] for cid in case_ids)
        return tuple(selected)

    def sha256(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_dataset(path: Path | None = None) -> BenchmarkDataset:
    """Load and validate the benchmark dataset from disk."""
    target = path if path is not None else DEFAULT_DATASET_PATH
    return BenchmarkDataset.model_validate_json(target.read_text(encoding="utf-8"))


def find_held_out_leakage(
    dataset: BenchmarkDataset, variants: dict[str, PromptVariant]
) -> list[tuple[str, str]]:
    """Return (variant_id, case_id) pairs if held-out text appears in a prompt."""
    leaks: list[tuple[str, str]] = []
    held_out = [c for c in dataset.cases if c.split == "held_out"]
    for variant_id, variant in variants.items():
        norm_prompt = " ".join(variant.template.casefold().split())
        for case in held_out:
            norm_instr = " ".join(case.instruction.casefold().split())
            if norm_instr in norm_prompt:
                leaks.append((variant_id, case.id))
    return leaks
