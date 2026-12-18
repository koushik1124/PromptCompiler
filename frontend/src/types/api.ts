export type Category =
  | "writing"
  | "creative_video"
  | "software_engineering"
  | "research"
  | "analysis"
  | "other"
  | "unknown";

export type Complexity = "simple" | "moderate" | "complex" | "unknown";

export type TechniqueId =
  | "direct_prompting"
  | "meta_prompting"
  | "dynamic_few_shot"
  | "contrastive_prompting"
  | "least_to_most"
  | "plan_and_solve"
  | "self_consistency"
  | "chain_of_verification"
  | "self_refine";

export type AnalysisSource =
  | "deterministic"
  | "pir"
  | "llm_analyzer"
  | "deterministic_fallback";

export type ConstructionSource =
  | "deterministic"
  | "llm_constructor"
  | "deterministic_fallback"
  | "skipped";

export type ExecutionKind =
  | "single_prompt_transformation"
  | "multi_stage_methodology";

export interface TaskCharacteristics {
  multi_step_reasoning: boolean;
  sequential_dependencies: boolean;
  structured_output: boolean;
  creative_generation: boolean;
  has_negative_constraints: boolean;
  has_examples: boolean;
  needs_verification: boolean;
  needs_external_facts: boolean;
  already_clear_and_effective: boolean;
}

export interface LightweightIntentAnalysis {
  original_prompt: string;
  primary_objective: string;
  task_category: Category;
  task_complexity: Complexity;
  expected_output: string | null;
  available_context: string[];
  essential_constraints: string[];
  missing_information: string[];
  clarification_questions: string[];
  optional_clarifications: string[];
  clarification_required: boolean;
  characteristics: TaskCharacteristics;
  analysis_source: AnalysisSource;
}

export interface ExecutionStrategySpec {
  mode: "single_prompt" | "multi_stage_execution";
  primary_technique: TechniqueId;
  stages: string[];
  expected_provider_calls: [number, number];
  executed: boolean;
  summary: string;
}

export interface EngineeringUsage {
  analysis_calls: number;
  construction_calls: number;
  total_calls: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  analysis_prompt_tokens: number | null;
  analysis_completion_tokens: number | null;
  analysis_total_tokens: number | null;
  construction_prompt_tokens: number | null;
  construction_completion_tokens: number | null;
  construction_total_tokens: number | null;
  calls_with_usage: number;
  calls_missing_usage: number;
}

export interface EngineeringTimings {
  intent_analysis_seconds: number;
  technique_selection_seconds: number;
  prompt_construction_seconds: number;
  provider_request_seconds: number;
  analysis_provider_seconds: number;
  construction_provider_seconds: number;
  total_request_seconds: number;
}

export interface EngineerRequest {
  prompt: string;
  context?: string[];
  preferred_techniques?: TechniqueId[];
  use_llm_analysis: boolean;
  model?: string | null;
}

export interface EngineerResponse {
  original_prompt: string;
  detected_intent: LightweightIntentAnalysis;
  task_category: Category;
  selected_techniques: TechniqueId[];
  selection_reasons: Record<string, string>;
  engineered_prompt: string | null;
  execution_strategy: ExecutionStrategySpec | null;
  expected_provider_calls: [number, number];
  limitations: string[];
  optional_clarifications: string[];
  analysis_source: AnalysisSource;
  construction_source: ConstructionSource;
  engineering_usage: EngineeringUsage;
  timings: EngineeringTimings;
  model?: string | null;
}

export interface UsageSummary {
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  calls_with_usage: number;
  calls_missing_usage: number;
}

export interface MinimalValidationSummary {
  passed: boolean;
  deterministic_failures: string[];
  unverifiable_semantically: string[];
  note: string;
}

export interface BaselineRunResult {
  execution_status: string;
  response: string | null;
  executed_stages: string[];
  provider_calls: number;
  reported_usage: UsageSummary;
  latency_seconds: number;
  error: string | null;
}

export interface RunRequest {
  prompt: string;
  context?: string[];
  engineered_prompt?: string | null;
  selected_techniques?: TechniqueId[];
  detected_intent?: LightweightIntentAnalysis | null;
  model?: string | null;
  temperature?: number | null;
  max_output_tokens?: number | null;
  include_baseline?: boolean;
  max_provider_attempts?: number;
  use_llm_analysis?: boolean;
}

export interface RunResponse {
  original_prompt: string;
  engineered_prompt: string | null;
  detected_intent: LightweightIntentAnalysis;
  selected_techniques: TechniqueId[];
  selection_reasons: Record<string, string>;
  execution_status: string;
  response: string | null;
  executed_stages: string[];
  provider_calls: number;
  reported_usage: UsageSummary;
  engineering_usage: EngineeringUsage;
  latency_seconds: number;
  model: string;
  validation: MinimalValidationSummary | null;
  baseline_comparison: BaselineRunResult | null;
  error: string | null;
  limitations: string[];
}

export interface TechniqueDefinition {
  id: TechniqueId;
  version: string;
  name: string;
  execution_kind: ExecutionKind;
  methodology_description: string;
  applicable_characteristics: string[];
  required_inputs: string[];
  required_capabilities: string[];
  prerequisites: string[];
  incompatible_with: TechniqueId[];
  incompatible_conditions: string[];
  dependencies: TechniqueId[];
  estimated_calls_min: number;
  estimated_calls_max: number;
  estimated_token_overhead_min: number;
  estimated_token_overhead_max: number;
  known_limitations: string[];
  research_references: string[];
  implementation_status: string;
}

export interface TechniquesResponse {
  router_version: string;
  executable: boolean;
  multi_technique_composition_supported: boolean;
  techniques: TechniqueDefinition[];
}

export interface ClarificationReply {
  question: string;
  answer: string;
}

export interface HistoryItem {
  id: string;
  title: string;
  originalPrompt: string;
  contextItems: string[];
  engineeredPrompt: string | null;
  editedPrompt: string | null;
  response: EngineerResponse | null;
  runResult: RunResponse | null;
  bookmarked: boolean;
  mode: "instant" | "smart";
  createdAt: string;
  updatedAt: string;
}

export type ThemeMode = "dark" | "light" | "system";
export type EditorFontSize = "14px" | "15px" | "16px";

export interface UserSettings {
  theme: ThemeMode;
  defaultMode: "instant" | "smart";
  historyEnabled: boolean;
  displayName: string;
  fontSize: EditorFontSize;
  customModel: string;
}
