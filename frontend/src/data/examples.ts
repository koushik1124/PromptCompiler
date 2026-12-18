import type { TechniqueDefinition, TechniqueId } from "../types/api";

export interface StarterExample {
  label: string;
  prompt: string;
  context?: string[];
}

export const STARTER_EXAMPLES: StarterExample[] = [
  {
    label: "Design a fault-tolerant backend.",
    prompt:
      "Design a backend that handles thousands of requests during database outages.",
  },
  {
    label: "Create a cinematic car advertisement.",
    prompt: "Create a cinematic advertisement for a sports car.",
  },
  {
    label: "Extract structured information from text.",
    prompt:
      "Extract vendor_name, invoice_number, and total_eur as a raw JSON object with numeric total_eur and zero markdown fences from this note.",
    context: ["Northwind Freight issued invoice INV-4092 for 1280 EUR."],
  },
  {
    label: "Solve a multi-step reasoning problem.",
    prompt:
      "First compute the subtotal for 3 items at $45 each, then apply a 12% discount to calculate the total.",
  },
  {
    label: "Improve a professional email.",
    prompt:
      "Draft a concise stakeholder update explaining why our API migration moved by one week while preserving confidence and clear next milestones.",
  },
];

export const TECHNIQUE_UI_META: Record<
  TechniqueId,
  {
    displayName: string;
    whenToUse: string;
    example: string;
  }
> = {
  direct_prompting: {
    displayName: "Direct Prompting",
    whenToUse:
      "Clear, self-contained requests like direct translations or crisp factual explanations that need minimal intervention.",
    example: "Translate 'Good morning, how are you?' into Spanish.",
  },
  meta_prompting: {
    displayName: "Meta-Prompting",
    whenToUse:
      "Complex, constraint-heavy instructions that benefit from specialized domain role framing and output discipline.",
    example:
      "Audit a Go concurrency design for race conditions, deadlock risks, and bounded shutdown under 300 words.",
  },
  dynamic_few_shot: {
    displayName: "Dynamic Few-Shot",
    whenToUse:
      "Structured extraction, classification, or formatting tasks with compatible demonstrations showing target structure.",
    example:
      "Extract vendor_name, invoice_number, and total_eur as a raw JSON object from an invoice note.",
  },
  contrastive_prompting: {
    displayName: "Contrastive Prompting",
    whenToUse:
      "Tasks with strict formatting boundaries or exclusions where showing valid vs. disallowed outputs prevents drift.",
    example:
      "Summarize outage notes in 3 bullet points under 45 words without mentioning internal IDs.",
  },
  least_to_most: {
    displayName: "Least-to-Most",
    whenToUse:
      "Sequentially dependent tasks where intermediate outputs feed directly into subsequent reasoning steps.",
    example:
      "First compute the subtotal for 3 items at $45 each, then apply a 12% discount to calculate the total.",
  },
  plan_and_solve: {
    displayName: "Plan-and-Solve",
    whenToUse:
      "Architecture design, rollouts, and multi-constraint planning tasks requiring explicit staging before solution details.",
    example:
      "Design a backend that handles thousands of requests during database outages.",
  },
  self_consistency: {
    displayName: "Self-Consistency",
    whenToUse:
      "Objective arithmetic or logical problems admitting independently comparable reasoning paths and majority voting.",
    example:
      "A train travels 120 km at 60 km/h and returns at 40 km/h. Compute the average speed.",
  },
  chain_of_verification: {
    displayName: "Chain-of-Verification",
    whenToUse:
      "Fact-sensitive or citation-bound prompts requiring claim drafting, independent checks, and discrepancy revision.",
    example:
      "Compare stated service SLA commitments against the supplied incident notes and verify every metric.",
  },
  self_refine: {
    displayName: "Self-Refine",
    whenToUse:
      "Creative direction, storyboards, and editorial writing benefiting from qualitative critique against clear criteria.",
    example: "Create a cinematic advertisement for a sports car.",
  },
};

export const FALLBACK_TECHNIQUES: TechniqueDefinition[] = [
  {
    id: "direct_prompting",
    version: "1.0",
    name: "Direct Prompting",
    execution_kind: "single_prompt_transformation",
    methodology_description:
      "Preserves clear user instructions directly in one focused generation call with explicit constraint framing.",
    applicable_characteristics: ["clear_simple_tasks"],
    required_inputs: ["original_prompt"],
    required_capabilities: [],
    prerequisites: ["Understandable objective"],
    incompatible_with: [],
    incompatible_conditions: ["blocking_ambiguity", "unresolved_contradiction"],
    dependencies: [],
    estimated_calls_min: 1,
    estimated_calls_max: 1,
    estimated_token_overhead_min: 0,
    estimated_token_overhead_max: 120,
    known_limitations: [
      "Does not decompose multi-step dependencies or perform multi-pass critique.",
    ],
    research_references: [],
    implementation_status: "implemented_individual",
  },
  {
    id: "meta_prompting",
    version: "1.0",
    name: "Meta-Prompting",
    execution_kind: "multi_stage_methodology",
    methodology_description:
      "Generates specialized task instructions and role framing inside a protected constraint envelope before execution.",
    applicable_characteristics: ["high_constraint_density", "domain_specialization"],
    required_inputs: ["original_prompt"],
    required_capabilities: [],
    prerequisites: ["Non-trivial constraint or domain requirements"],
    incompatible_with: [],
    incompatible_conditions: [],
    dependencies: [],
    estimated_calls_min: 2,
    estimated_calls_max: 2,
    estimated_token_overhead_min: 200,
    estimated_token_overhead_max: 500,
    known_limitations: [
      "Requires two model calls during full execution (instruction synthesis + execution).",
    ],
    research_references: ["Suzgun & Kalai (2024)"],
    implementation_status: "implemented_individual",
  },
  {
    id: "dynamic_few_shot",
    version: "1.0",
    name: "Dynamic Few-Shot",
    execution_kind: "single_prompt_transformation",
    methodology_description:
      "Selects genuinely task-relevant demonstrations from supplied or curated libraries to demonstrate target output structure.",
    applicable_characteristics: ["structured_extraction", "supplied_examples"],
    required_inputs: ["original_prompt", "relevant_examples"],
    required_capabilities: [],
    prerequisites: ["Task-relevant examples matching target structure"],
    incompatible_with: [],
    incompatible_conditions: ["no_relevant_examples"],
    dependencies: [],
    estimated_calls_min: 1,
    estimated_calls_max: 1,
    estimated_token_overhead_min: 80,
    estimated_token_overhead_max: 350,
    known_limitations: [
      "Only activates when compatible examples exist; unrelated demos are excluded.",
    ],
    research_references: ["Brown et al. (2020)"],
    implementation_status: "implemented_individual",
  },
  {
    id: "contrastive_prompting",
    version: "1.0",
    name: "Contrastive Prompting",
    execution_kind: "single_prompt_transformation",
    methodology_description:
      "Pairs acceptable examples with explicit negative examples to clarify tricky exclusions or format rules.",
    applicable_characteristics: ["negative_constraints", "strict_formatting"],
    required_inputs: ["original_prompt"],
    required_capabilities: [],
    prerequisites: ["Clear distinction between valid and invalid outputs"],
    incompatible_with: [],
    incompatible_conditions: [],
    dependencies: [],
    estimated_calls_min: 1,
    estimated_calls_max: 1,
    estimated_token_overhead_min: 60,
    estimated_token_overhead_max: 240,
    known_limitations: [
      "Focused on boundary adherence rather than multi-step reasoning.",
    ],
    research_references: ["Chia et al. (2023)"],
    implementation_status: "implemented_individual",
  },
  {
    id: "least_to_most",
    version: "1.0",
    name: "Least-to-Most",
    execution_kind: "multi_stage_methodology",
    methodology_description:
      "Decomposes dependent tasks into ordered subproblems and solves each step sequentially while passing intermediate results forward.",
    applicable_characteristics: ["sequential_dependencies"],
    required_inputs: ["original_prompt"],
    required_capabilities: [],
    prerequisites: ["Ordered dependent subproblems"],
    incompatible_with: ["plan_and_solve"],
    incompatible_conditions: ["single_atomic_step"],
    dependencies: [],
    estimated_calls_min: 3,
    estimated_calls_max: 6,
    estimated_token_overhead_min: 300,
    estimated_token_overhead_max: 900,
    known_limitations: [
      "Full execution issues multiple sequential model calls bounded by execution limits.",
    ],
    research_references: ["Zhou et al. (2022)"],
    implementation_status: "implemented_individual",
  },
  {
    id: "plan_and_solve",
    version: "1.0",
    name: "Plan-and-Solve",
    execution_kind: "multi_stage_methodology",
    methodology_description:
      "Constructs a structured plan of inputs, constraints, and ordered steps before generating the full solution.",
    applicable_characteristics: ["planning", "software_architecture", "multi_step"],
    required_inputs: ["original_prompt"],
    required_capabilities: [],
    prerequisites: ["Decomposable planning or engineering design problem"],
    incompatible_with: ["least_to_most"],
    incompatible_conditions: [],
    dependencies: [],
    estimated_calls_min: 2,
    estimated_calls_max: 2,
    estimated_token_overhead_min: 220,
    estimated_token_overhead_max: 600,
    known_limitations: [
      "Adds planning call latency during full downstream execution.",
    ],
    research_references: ["Wang et al. (2023)"],
    implementation_status: "implemented_individual",
  },
  {
    id: "self_consistency",
    version: "1.0",
    name: "Self-Consistency",
    execution_kind: "multi_stage_methodology",
    methodology_description:
      "Generates independent candidate solutions and aggregates answers by consensus for objectively comparable tasks.",
    applicable_characteristics: ["objective_math_or_logic"],
    required_inputs: ["original_prompt"],
    required_capabilities: ["temperature_sampling"],
    prerequisites: ["Objectively comparable scalar or discrete final answer"],
    incompatible_with: [],
    incompatible_conditions: ["open_ended_creative_generation"],
    dependencies: [],
    estimated_calls_min: 3,
    estimated_calls_max: 5,
    estimated_token_overhead_min: 450,
    estimated_token_overhead_max: 1400,
    known_limitations: [
      "Excluded for open-ended creative prompts where majority consensus has no meaning.",
    ],
    research_references: ["Wang et al. (2022)"],
    implementation_status: "implemented_individual",
  },
  {
    id: "chain_of_verification",
    version: "1.0",
    name: "Chain-of-Verification",
    execution_kind: "multi_stage_methodology",
    methodology_description:
      "Drafts initial claims, plans verification questions, answers checks independently, and revises discrepancies.",
    applicable_characteristics: ["verification_required", "factual_claims"],
    required_inputs: ["original_prompt"],
    required_capabilities: [],
    prerequisites: ["Verifiable claims or explicit accuracy requirements"],
    incompatible_with: [],
    incompatible_conditions: [],
    dependencies: [],
    estimated_calls_min: 4,
    estimated_calls_max: 7,
    estimated_token_overhead_min: 500,
    estimated_token_overhead_max: 1600,
    known_limitations: [
      "Model-internal checking cannot verify live external web facts without a retrieval adapter.",
    ],
    research_references: ["Dhuliawala et al. (2023)"],
    implementation_status: "implemented_individual",
  },
  {
    id: "self_refine",
    version: "1.0",
    name: "Self-Refine",
    execution_kind: "multi_stage_methodology",
    methodology_description:
      "Produces an initial draft, evaluates actionable criteria via targeted critique, and refines the output cleanly.",
    applicable_characteristics: ["creative_generation", "qualitative_writing"],
    required_inputs: ["original_prompt"],
    required_capabilities: [],
    prerequisites: ["Clear qualitative or creative refinement criteria"],
    incompatible_with: [],
    incompatible_conditions: [],
    dependencies: [],
    estimated_calls_min: 2,
    estimated_calls_max: 5,
    estimated_token_overhead_min: 280,
    estimated_token_overhead_max: 1100,
    known_limitations: [
      "Refinement iterations are strictly capped during downstream execution.",
    ],
    research_references: ["Madaan et al. (2023)"],
    implementation_status: "implemented_individual",
  },
];

export function formatTechniqueName(id: TechniqueId | string): string {
  if (id in TECHNIQUE_UI_META) {
    return TECHNIQUE_UI_META[id as TechniqueId].displayName;
  }
  return id
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}
