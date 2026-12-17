import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..analyzer import load_prompt

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parents[3] / "experiments" / "prompts"


class VariantMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    id: str = Field(pattern=r"\S")
    group: Literal["progressive", "ablation"]
    file: str = Field(pattern=r"\S")
    description: str = Field(pattern=r"\S")
    techniques: tuple[str, ...]
    removed_from_p4: tuple[str, ...]
    overlap_notes: str = Field(pattern=r"\S")


class VariantManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal["1.0"]
    production_baseline: str
    variants: tuple[VariantMetadata, ...]


class PromptVariant(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    metadata: VariantMetadata
    template: str = Field(min_length=1)
    sha256: str

    @property
    def id(self) -> str:
        return self.metadata.id


def load_variants(prompts_dir: Path | None = None) -> dict[str, PromptVariant]:
    """Load and validate all versioned prompt variants from disk."""
    directory = prompts_dir if prompts_dir is not None else DEFAULT_PROMPTS_DIR
    manifest_path = directory / "variants.json"
    manifest = VariantManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    loaded: dict[str, PromptVariant] = {}
    for entry in manifest.variants:
        if entry.id in loaded:
            raise ValueError(f"Duplicate variant id: {entry.id}")
        template_path = directory / entry.file
        template = template_path.read_text(encoding="utf-8")
        digest = hashlib.sha256(template.encode("utf-8")).hexdigest()
        loaded[entry.id] = PromptVariant(
            metadata=entry, template=template, sha256=digest
        )
    if (
        "P4" in loaded
        and loaded["P4"].template != load_prompt(manifest.production_baseline).template
    ):
        raise ValueError(
            f"P4 template diverged from {manifest.production_baseline}.txt"
        )
    return loaded
