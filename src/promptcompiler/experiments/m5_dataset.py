from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from ..engine.contracts import ExampleEntry
from ..engine.templates import load_contrastive_library, load_example_library
from ..pir import Contract, Instruction, Text
from .dataset import load_dataset as load_m1_dataset

DEFAULT_M5_DATASET_PATH = (
    Path(__file__).resolve().parents[3]
    / "experiments"
    / "datasets"
    / "m5_benchmark_v1.json"
)

REQUIRED_M5_TASK_TYPES = frozenset(
    {
        "simple_translation",
        "constrained_writing",
        "structured_extraction",
        "multi_step_arithmetic",
        "logical_reasoning",
        "software_design",
        "creative_video",
        "supplied_context_verification",
        "ambiguous_requirements",
        "contradictory_requirements",
    }
)


class ObjectiveRule(Contract):
    """Deterministic objective check evaluated on an output string."""

    rule_id: str = Field(pattern=r"^[a-zA-Z0-9._-]+$")
    category: Literal["correctness", "constraint"]
    rule_type: Literal[
        "exact_normalized",
        "numeric_value",
        "json_object",
        "required_json_keys",
        "exact_json_fields",
        "word_count_max",
        "exact_line_count",
        "exact_bullet_count",
        "required_literal",
        "prohibited_literal",
        "markdown_table",
    ]
    description: Text
    expected_text: str | None = None
    expected_number: float | None = None
    numeric_tolerance: float = Field(default=1e-6, ge=0.0)
    required_keys: tuple[str, ...] = ()
    expected_fields: dict[str, Any] = Field(default_factory=dict)
    max_words: int | None = Field(default=None, ge=1)
    exact_count: int | None = Field(default=None, ge=1)
    literal_text: str | None = None
    json_number_field: str | None = None


class HumanRubricCriterion(Contract):
    """Structured human review rubric item with explicit 1-5 scoring anchors."""

    criterion_name: Literal[
        "relevance",
        "completeness",
        "clarity",
        "instruction_adherence",
        "practical_usefulness",
        "creative_quality",
    ]
    description: Text
    anchor_1_poor: Text
    anchor_3_acceptable: Text
    anchor_5_excellent: Text


class M5BenchmarkCase(Contract):
    """Manually authored end-to-end validation benchmark case."""

    id: str = Field(pattern=r"^[a-z0-9-]+$")
    split: Literal["dev", "held_out"]
    task_type: str = Field(min_length=1)
    original_instruction: Instruction
    supplied_context: tuple[str, ...] = ()
    supplied_examples: tuple[ExampleEntry, ...] = ()
    expected_answer: str | None = None
    expected_clarification: bool = False
    expected_contradiction: bool = False
    expected_missing_input: bool = False
    mandatory_constraints: tuple[str, ...] = ()
    objective_rules: tuple[ObjectiveRule, ...] = ()
    human_review_criteria: tuple[HumanRubricCriterion, ...] = Field(min_length=1)
    acceptable_variations: tuple[str, ...] = ()
    known_limitations: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_semantics(self) -> "M5BenchmarkCase":
        if self.expected_contradiction and not self.expected_clarification:
            raise ValueError(
                f"{self.id}: expected_contradiction requires expected_clarification=True"
            )
        if self.expected_missing_input and not self.expected_clarification:
            raise ValueError(
                f"{self.id}: expected_missing_input requires expected_clarification=True"
            )
        return self


class M5BenchmarkDataset(Contract):
    dataset_version: Literal["1.0"] = "1.0"
    description: Text
    cases: tuple[M5BenchmarkCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_dataset(self) -> "M5BenchmarkDataset":
        seen_ids: set[str] = set()
        seen_instr: set[str] = set()
        seen_task_types: set[str] = set()
        has_dev = False
        has_held_out = False

        for c in self.cases:
            if c.id in seen_ids:
                raise ValueError(f"Duplicate case id: {c.id}")
            seen_ids.add(c.id)
            norm = " ".join(c.original_instruction.casefold().split())
            if norm in seen_instr:
                raise ValueError(f"Duplicate normalized instruction in case: {c.id}")
            seen_instr.add(norm)
            seen_task_types.add(c.task_type)
            if c.split == "dev":
                has_dev = True
            else:
                has_held_out = True

        if not (has_dev and has_held_out):
            raise ValueError("M5 dataset must include both 'dev' and 'held_out' splits")

        missing_types = sorted(REQUIRED_M5_TASK_TYPES - seen_task_types)
        if missing_types:
            raise ValueError(
                f"M5 dataset missing required task types: {', '.join(missing_types)}"
            )
        return self


def verify_dataset_isolation(dataset: M5BenchmarkDataset) -> list[str]:
    """Ensure M5 cases do not duplicate M1 benchmark cases or curated few-shot/contrastive libraries."""
    errors: list[str] = []
    m5_instrs = {
        " ".join(c.original_instruction.casefold().split()): c.id for c in dataset.cases
    }

    m1 = load_m1_dataset()
    for c in m1.cases:
        norm = " ".join(c.instruction.casefold().split())
        if norm in m5_instrs:
            errors.append(f"M5 case '{m5_instrs[norm]}' duplicates M1 case '{c.id}'.")

    fs_lib = load_example_library()
    for ex in fs_lib.examples:
        norm = " ".join(ex.input_text.casefold().split())
        if norm in m5_instrs:
            errors.append(
                f"M5 case '{m5_instrs[norm]}' duplicates curated few-shot example '{ex.id}'."
            )

    cp_lib = load_contrastive_library()
    for pair in cp_lib.pairs:
        norm_pos = " ".join(pair.positive_example.casefold().split())
        if norm_pos in m5_instrs:
            errors.append(
                f"M5 case '{m5_instrs[norm_pos]}' duplicates curated contrastive pair '{pair.id}'."
            )

    dev_instrs = {
        " ".join(c.original_instruction.casefold().split())
        for c in dataset.cases
        if c.split == "dev"
    }
    held_instrs = {
        " ".join(c.original_instruction.casefold().split())
        for c in dataset.cases
        if c.split == "held_out"
    }
    overlap = dev_instrs.intersection(held_instrs)
    if overlap:
        errors.append("Overlap detected between M5 dev and held_out instructions.")

    return errors


def load_m5_dataset(path: Path | None = None) -> M5BenchmarkDataset:
    target = path if path is not None else DEFAULT_M5_DATASET_PATH
    dataset = M5BenchmarkDataset.model_validate_json(target.read_text(encoding="utf-8"))
    iso_errors = verify_dataset_isolation(dataset)
    if iso_errors:
        raise ValueError("; ".join(iso_errors))
    return dataset


def select_m5_cases(
    dataset: M5BenchmarkDataset,
    *,
    split: Literal["dev", "held_out", "all"] = "dev",
    case_ids: tuple[str, ...] | None = None,
) -> tuple[M5BenchmarkCase, ...]:
    selected: list[M5BenchmarkCase] = []
    by_id = {c.id: c for c in dataset.cases}
    if case_ids is not None:
        for cid in case_ids:
            if cid not in by_id:
                raise KeyError(f"Unknown M5 benchmark case id: '{cid}'")
            case = by_id[cid]
            if split != "all" and case.split != split:
                raise ValueError(
                    f"Case '{cid}' belongs to split '{case.split}', not '{split}'."
                )
            selected.append(case)
        return tuple(selected)

    for c in dataset.cases:
        if split == "all" or c.split == split:
            selected.append(c)
    return tuple(selected)
