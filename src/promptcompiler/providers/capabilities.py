from typing import Literal

from ..pir import Contract
from .base import GenerationOptions

SupportState = Literal["yes", "no", "unknown"]
ResponseFormat = Literal["json_schema", "json_object", "text"]


class ModelCapabilityProfile(Contract):
    """Verified or explicitly unknown model capability profile."""

    provider: str
    model: str
    known: bool
    supported_response_formats: tuple[ResponseFormat, ...]
    structured_output_support: Literal[
        "json_schema_strict", "json_object_only", "text_only", "unknown"
    ]
    supports_temperature: SupportState
    supports_top_p: SupportState
    supports_max_output_tokens: SupportState
    context_window_tokens: int | None = None
    max_output_tokens_limit: int | None = None
    supported_message_roles: tuple[str, ...]
    known_restrictions: tuple[str, ...]


_VERIFIED_PROFILES: dict[tuple[str, str], ModelCapabilityProfile] = {
    ("groq", "qwen/qwen3.8-27b"): ModelCapabilityProfile(
        provider="groq",
        model="qwen/qwen3.8-27b",
        known=True,
        supported_response_formats=("json_object", "text"),
        structured_output_support="json_object_only",
        supports_temperature="yes",
        supports_top_p="unknown",
        supports_max_output_tokens="yes",
        context_window_tokens=None,
        max_output_tokens_limit=None,
        supported_message_roles=("system", "user"),
        known_restrictions=(
            "Observed 8,000 TPM rate-limit bucket during live diagnostic.",
            "Strict json_schema decoding is not assumed verified; json_object verified.",
        ),
    ),
}


def resolve_model_profile(provider_name: str, model_id: str) -> ModelCapabilityProfile:
    """Resolve verified capability profile; unknown attributes remain explicitly unknown."""
    if provider_name == "fake":
        return ModelCapabilityProfile(
            provider="fake",
            model=model_id,
            known=True,
            supported_response_formats=("json_schema", "json_object", "text"),
            structured_output_support="json_schema_strict",
            supports_temperature="yes",
            supports_top_p="yes",
            supports_max_output_tokens="yes",
            context_window_tokens=None,
            max_output_tokens_limit=None,
            supported_message_roles=("system", "user"),
            known_restrictions=("Simulated fixture provider; not a live LLM.",),
        )

    exact = _VERIFIED_PROFILES.get((provider_name, model_id))
    if exact is not None:
        return exact

    return ModelCapabilityProfile(
        provider=provider_name,
        model=model_id,
        known=False,
        supported_response_formats=("json_object", "text"),
        structured_output_support="unknown",
        supports_temperature="unknown",
        supports_top_p="unknown",
        supports_max_output_tokens="unknown",
        context_window_tokens=None,
        max_output_tokens_limit=None,
        supported_message_roles=("system", "user"),
        known_restrictions=(
            (
                "Unverified model capabilities: context window, output limit, and strict "
                "json_schema support are marked unknown."
            ),
        ),
    )


def validate_options_against_profile(
    options: GenerationOptions, profile: ModelCapabilityProfile
) -> list[str]:
    """Validate requested generation options against known capability restrictions."""
    errors: list[str] = []
    if (
        options.response_format is not None
        and options.response_format not in profile.supported_response_formats
    ):
        errors.append(
            f"response_format={options.response_format!r} is not supported by "
            f"{profile.provider}/{profile.model} (supported={profile.supported_response_formats})"
        )
    if options.temperature is not None and profile.supports_temperature == "no":
        errors.append(
            f"temperature is not supported by {profile.provider}/{profile.model}"
        )
    if options.top_p is not None and profile.supports_top_p == "no":
        errors.append(f"top_p is not supported by {profile.provider}/{profile.model}")
    if options.max_output_tokens is not None:
        if profile.supports_max_output_tokens == "no":
            errors.append(
                f"max_output_tokens is not supported by {profile.provider}/{profile.model}"
            )
        elif (
            profile.max_output_tokens_limit is not None
            and options.max_output_tokens > profile.max_output_tokens_limit
        ):
            errors.append(
                f"max_output_tokens={options.max_output_tokens} exceeds model limit "
                f"{profile.max_output_tokens_limit}"
            )
    return errors
