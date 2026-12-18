import type {
  AnalysisSource,
  Category,
  Complexity,
  ConstructionSource,
  EngineerResponse,
} from "../types/api";

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds)) {
    return "Unavailable";
  }
  if (seconds < 0.001) {
    return `${(seconds * 1000).toFixed(2)} ms`;
  }
  if (seconds < 1) {
    return `${Math.round(seconds * 1000)} ms`;
  }
  return `${seconds.toFixed(2)}s`;
}

export function formatTokens(tokens: number | null | undefined): string {
  if (tokens === null || tokens === undefined || Number.isNaN(tokens)) {
    return "Unavailable";
  }
  return `${tokens.toLocaleString()} tokens`;
}

export function formatCategory(category: Category): string {
  const map: Record<Category, string> = {
    writing: "Writing",
    creative_video: "Creative & Video",
    software_engineering: "Software Engineering",
    research: "Research",
    analysis: "Analysis & Extraction",
    other: "General",
    unknown: "Unknown",
  };
  return map[category] ?? category;
}

export function formatComplexity(complexity: Complexity): string {
  return complexity.charAt(0).toUpperCase() + complexity.slice(1);
}

export function formatSourceBadge(
  analysisSource: AnalysisSource,
  constructionSource: ConstructionSource,
): { label: string; title: string; tone: "accent" | "neutral" | "warning" } {
  if (
    analysisSource === "deterministic_fallback" ||
    constructionSource === "deterministic_fallback"
  ) {
    return {
      label: "Local fallback",
      title: "AI engineering failed or was unavailable; constructed locally.",
      tone: "warning",
    };
  }
  if (analysisSource === "llm_analyzer" && constructionSource === "skipped") {
    return {
      label: "Minimal refinement",
      title:
        "Original instruction was already clear; preserved cleanly with 1 AI analysis call.",
      tone: "accent",
    };
  }
  if (
    analysisSource === "llm_analyzer" &&
    constructionSource === "llm_constructor"
  ) {
    return {
      label: "AI engineered",
      title: "Constructed via AI intent analysis and prompt construction.",
      tone: "accent",
    };
  }
  return {
    label: "Local rules",
    title: "Constructed deterministically with 0 model calls.",
    tone: "neutral",
  };
}

export function formatClarificationChipLabel(text: string): string {
  const lower = text.toLowerCase();
  if (lower.includes("request rate") || lower.includes("rps")) {
    return "Peak request rate";
  }
  if (lower.includes("latency") || lower.includes("sla")) {
    return "Target latency / SLA";
  }
  if (lower.includes("stack") || lower.includes("technology")) {
    return "Technology stack";
  }
  if (lower.includes("consistency")) {
    return "Consistency requirements";
  }
  if (lower.includes("camera") || lower.includes("lens")) {
    return "Camera & lens specs";
  }
  if (lower.includes("aspect ratio") || lower.includes("shot timing")) {
    return "Aspect ratio & pacing";
  }
  if (lower.includes("placeholder") || lower.includes("provided")) {
    return "Provide referenced input";
  }
  const clean = text.replace(/[.]+$/, "").trim();
  return clean.length <= 36 ? clean : `${clean.slice(0, 33).trim()}...`;
}

export function isFallbackResponse(res: EngineerResponse | null): boolean {
  if (!res) {
    return false;
  }
  return (
    res.analysis_source === "deterministic_fallback" ||
    res.construction_source === "deterministic_fallback"
  );
}
