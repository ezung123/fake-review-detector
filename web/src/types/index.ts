export type AuthorshipLabel = "human" | "ai";
export type DeceptionLabel = "genuine" | "deceptive";
export type VerdictType = "genuine_human" | "deceptive_human" | "ai_genuine" | "ai_deceptive";

export interface TokenExplanation {
  token: string;
  weight: number;
  start?: number | null;
  end?: number | null;
}

export interface Explanations {
  authorship: TokenExplanation[];
  deception: TokenExplanation[];
}

export interface AnalyzeResponse {
  cleaned_text?: string | null;
  authorship: {
    ai_probability: number;
    label: AuthorshipLabel;
  };
  deception: {
    deceptive_probability: number;
    label: DeceptionLabel;
  };
  verdict: VerdictType;
  verdict_text?: string;
  explanations: Explanations;
  model_info: {
    mode: "stub" | "classical" | "transformer" | "hybrid" | string;
  };
  warnings: string[];
}

export interface HealthResponse {
  status: "ok";
  mode: "stub" | "classical" | "transformer" | "hybrid";
}

