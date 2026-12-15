from importlib.resources import files

from pydantic import Field

from ..pir import Contract
from ..routing.registry import TechniqueId
from .contracts import ExampleEntry


class ContrastivePairEntry(Contract):
    id: str = Field(pattern=r"^[a-zA-Z0-9._-]+$")
    task_category: str = Field(min_length=1)
    boundary_type: str = Field(min_length=1)
    positive_example: str = Field(min_length=1)
    negative_example: str = Field(min_length=1)
    difference_explanation: str = Field(min_length=1)
    provenance: str = Field(min_length=1)
    is_constructed: bool = False


class TechniqueTemplate(Contract):
    template_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    technique_id: TechniqueId
    purpose: str = Field(min_length=1)
    required_inputs: tuple[str, ...]
    output_contract: str = Field(min_length=1)
    prompting_methodology: str = Field(min_length=1)
    failure_modes: tuple[str, ...]
    constraint_preservation_approach: str = Field(min_length=1)
    known_limitations: tuple[str, ...]
    stages: dict[str, str]


class ExampleLibrary(Contract):
    library_id: str
    version: str
    examples: tuple[ExampleEntry, ...]


class ContrastiveLibrary(Contract):
    library_id: str
    version: str
    pairs: tuple[ContrastivePairEntry, ...]


def load_technique_template(
    technique_id: TechniqueId, version: str = "v1"
) -> TechniqueTemplate:
    filename = f"{technique_id.value}-{version}.json"
    raw = (
        files("promptcompiler")
        .joinpath(f"prompts/techniques/{filename}")
        .read_text(encoding="utf-8")
    )
    return TechniqueTemplate.model_validate_json(raw)


def load_example_library(version: str = "v1") -> ExampleLibrary:
    raw = (
        files("promptcompiler")
        .joinpath(f"prompts/techniques/few_shot_library-{version}.json")
        .read_text(encoding="utf-8")
    )
    return ExampleLibrary.model_validate_json(raw)


def load_contrastive_library(version: str = "v1") -> ContrastiveLibrary:
    raw = (
        files("promptcompiler")
        .joinpath(f"prompts/techniques/contrastive_library-{version}.json")
        .read_text(encoding="utf-8")
    )
    return ContrastiveLibrary.model_validate_json(raw)
