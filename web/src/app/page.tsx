"use client";

import React, { useEffect, useState } from "react";
import {
  AnalyzeResponse,
  HealthResponse,
  TokenExplanation,
  VerdictType,
} from "../types";

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

const SAMPLE_REVIEWS = [
  {
    label: "Salminen · Human",
    text: "I caught a portion of this movie on TV and it made me curious. I found some time to kill and watched. I was pleasantly surprised to find a good story, good acting, and a bit of a surprise twist towards the end. There were some major production/ storyboard/ screenplay errors. Like when the units go to the field and the whole thing is cut short, it was a surprise, but the execution was forced and it seemed like a story rip-off. That part of the story/ screenplay cheapened the whole film and left me feeling empty, like something was missing. Overall a good film, just a couple of portions felt unfinished.",
  },
  {
    label: "Salminen · AI",
    text: "I love this town!! The characters are well written and you feel the love that each one has for each other. Great job! I look forward to reading the next one in the series!Wow! This is one of those books I can't wait for the next one to come out! I love a book that starts with the most emotional, and heartbreaking, moments. I've read all of the books in the series and I can't wait to see what happens next! I love how this book is different from the other books I have read. I'm not sure how I",
  },
  {
    label: "RAID · AI",
    text: "\"For lovers of old Hollywood and biopics alike, The Aviator is sure to be a treat. Director Martin Scorsese expertly captures the glamour and decadence of 1930s Tinseltown while also delving into the troubled mind of legendary filmmaker Howard Hughes. Leonardo DiCaprio gives another fantastic performance as both actor and producer in this stunning portrayal of one of cinema's most enigmatic figures.\"",
  },
  {
    label: "Ott · Truthful",
    text: "This is a wonderful hotel with all the amenities. Everyone was helpful. The breakfast buffet was wonderful. The bed was 'just like home'. We would definitely stay again. A nice touch was the water bottles left in our car for us to enjoy on our way home. It was little touches like this that make this hotel one of the best.",
  },
  {
    label: "Ott · Deceptive",
    text: "The Hyatt Regency Chicago is one of the most beautiful hotels that I have ever stayed at. I stayed there for 3 days and two nights. My room had an amazing view and was clean and furnished beautifully. The staff was very kind and very helpful. The concierge staff was kind and helped me to find enjoyable things to do in Chicago. Overall, A beautiful hotel in a beautiful city.",
  },
];

const VERDICT_DETAILS: Record<
  VerdictType,
  { title: string; description: string }
> = {
  genuine_human: {
    title: "No AI or deception signal found",
    description:
      "The text displays organic human linguistic variance and non-deceptive phrasing.",
  },
  deceptive_human: {
    title: "Deception signal found; no AI signal",
    description:
      "Human authorship characteristics detected alongside deceptive review signals.",
  },
  ai_genuine: {
    title: "AI-written signal; no deception signal",
    description:
      "Synthetic authorship signals detected, without strong deception indicators.",
  },
  ai_deceptive: {
    title: "AI-written and deception signals found",
    description:
      "Both synthetic authorship signals and deceptive phrasing signals were detected.",
  },
};

const AI_DECEPTION_WARNING = "Deception score not validated for AI-written text";

function formatWeight(weight: number): string {
  if (Object.is(weight, -0) || weight === 0) return "0.0000";
  return `${weight > 0 ? "+" : ""}${weight.toFixed(4)}`;
}

function normalizeWhitespace(s: string): string {
  return s.replace(/\s+/g, " ").trim().toLowerCase();
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function detectGranularity(
  tokens: TokenExplanation[],
  tab: "authorship" | "deception",
  text: string
): "sentence" | "word" {
  if (tab === "deception") return "word";
  const hasSentenceSpan = tokens.some(
    (t) =>
      t.token.endsWith("...") ||
      t.token.trim().split(/\s+/).length > 2 ||
      /[.!?]$/.test(t.token.trim())
  );
  if (hasSentenceSpan) return "sentence";
  const wc = text.trim() ? text.trim().split(/\s+/).length : 0;
  return wc > 60 ? "sentence" : "word";
}

export default function HomePage() {
  const [reviewText, setReviewText] = useState<string>("");
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [activeTab, setActiveTab] = useState<"authorship" | "deception">("authorship");
  const [serverMode, setServerMode] = useState<string>("stub");
  const [apiConnected, setApiConnected] = useState<boolean>(false);

  useEffect(() => {
    async function checkHealth() {
      try {
        const res = await fetch(`${API_BASE_URL}/health`);
        if (res.ok) {
          const data: HealthResponse = await res.json();
          setServerMode(data.mode);
          setApiConnected(true);
        } else {
          setApiConnected(false);
        }
      } catch {
        setApiConnected(false);
        setServerMode("stub");
      }
    }
    checkHealth();
  }, []);

  const charCount = reviewText.length;
  const wordCount = reviewText.trim() ? reviewText.trim().split(/\s+/).length : 0;
  const isTooShort = charCount > 0 && charCount < 20;
  const isTooLong = charCount > 3000;
  const isValidLength = charCount >= 20 && charCount <= 3000;

  async function handleAnalyze() {
    if (!isValidLength || isLoading) return;
    setIsLoading(true);
    setError(null);

    try {
      const response = await fetch(`${API_BASE_URL}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: reviewText }),
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || `Server responded with error ${response.status}`);
      }

      const data: AnalyzeResponse = await response.json();
      setAnalysis(data);
      setServerMode(data.model_info.mode);
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Failed to connect to the backend API.";
      setError(message);
    } finally {
      setIsLoading(false);
    }
  }

  function handleSelectSample(text: string) {
    setReviewText(text);
    setError(null);
  }

  function handleClear() {
    setReviewText("");
    setAnalysis(null);
    setError(null);
  }

  function renderHighlightedText(
    text: string,
    tokens: TokenExplanation[],
    granularity: "sentence" | "word"
  ) {
    if (!tokens || tokens.length === 0) return text;

    const maxAbsWeight = Math.max(
      0.0001,
      ...tokens.map((t) => Math.abs(t.weight))
    );

    const buildSpan = (
      content: string,
      weight: number,
      key: string | number
    ) => {
      const isPositive = weight > 0;
      const isNegative = weight < 0;
      const ratio = Math.min(1, Math.abs(weight) / maxAbsWeight);
      const alpha = (0.14 + 0.34 * ratio).toFixed(2);

      const style: React.CSSProperties = isPositive
        ? {
            backgroundColor: `rgba(217, 107, 82, ${alpha})`,
            borderBottom: "2px solid #D96B52",
          }
        : isNegative
        ? {
            backgroundColor: `rgba(59, 142, 126, ${alpha})`,
            borderBottom: "2px solid #3B8E7E",
          }
        : {
            borderBottom: "1px dashed #73736E",
          };

      const directionLabel =
        activeTab === "authorship"
          ? isPositive
            ? "Pushes toward AI"
            : isNegative
            ? "Pushes toward Human"
            : "Neutral"
          : isPositive
          ? "Pushes toward Deceptive"
          : isNegative
          ? "Pushes toward Genuine"
          : "Neutral";

      return (
        <span
          key={key}
          style={style}
          className="px-0.5 rounded-[3px] text-[#F3F2EE] cursor-help transition-colors"
          title={`${formatWeight(weight)} · ${directionLabel}`}
        >
          {content}
        </span>
      );
    };

    if (granularity === "sentence") {
      // Split preserving whitespace delimiters between sentences
      const parts = text.split(/(?<=[.!?])(\s+)/);
      const sentenceWeights = tokens.map((t) => ({
        prefix: normalizeWhitespace(t.token.replace(/\.\.\.$/, "")),
        weight: t.weight,
      }));

      return parts.map((part, idx) => {
        if (!part || /^\s+$/.test(part)) {
          return <React.Fragment key={idx}>{part}</React.Fragment>;
        }
        const normPart = normalizeWhitespace(part);
        const match = sentenceWeights.find(
          (sw) =>
            sw.prefix.length > 0 &&
            (normPart.startsWith(sw.prefix) || sw.prefix.startsWith(normPart))
        );
        if (match) {
          return buildSpan(part, match.weight, idx);
        }
        return <React.Fragment key={idx}>{part}</React.Fragment>;
      });
    }

    // Word / n-gram highlighting (case-insensitive, whole token boundaries, longest first)
    const tokenMap = new Map<string, number>();
    for (const t of tokens) {
      const norm = normalizeWhitespace(t.token);
      if (norm && !tokenMap.has(norm)) {
        tokenMap.set(norm, t.weight);
      }
    }

    const sortedTokens = Array.from(tokenMap.keys()).sort((a, b) => b.length - a.length);
    if (sortedTokens.length === 0) return text;

    const patternBody = sortedTokens
      .map((tok) => escapeRegExp(tok).replace(/\s+/g, "\\s+"))
      .join("|");
    const regex = new RegExp(`(?<![a-zA-Z0-9])(${patternBody})(?![a-zA-Z0-9])`, "gi");

    const nodes: React.ReactNode[] = [];
    let lastIndex = 0;
    let match: RegExpExecArray | null;
    let keyIdx = 0;

    while ((match = regex.exec(text)) !== null) {
      if (match.index > lastIndex) {
        nodes.push(
          <React.Fragment key={`t-${keyIdx++}`}>
            {text.slice(lastIndex, match.index)}
          </React.Fragment>
        );
      }
      const matchedText = match[0];
      const weight = tokenMap.get(normalizeWhitespace(matchedText));
      if (weight !== undefined) {
        nodes.push(buildSpan(matchedText, weight, `m-${keyIdx++}`));
      } else {
        nodes.push(<React.Fragment key={`u-${keyIdx++}`}>{matchedText}</React.Fragment>);
      }
      lastIndex = match.index + matchedText.length;
    }

    if (lastIndex < text.length) {
      nodes.push(
        <React.Fragment key={`e-${keyIdx++}`}>
          {text.slice(lastIndex)}
        </React.Fragment>
      );
    }

    return nodes;
  }

  const activeTokens =
    analysis === null
      ? []
      : activeTab === "authorship"
      ? analysis.explanations.authorship
      : analysis.explanations.deception;

  const activeGranularity =
    analysis === null ? "word" : detectGranularity(activeTokens, activeTab, reviewText);

  const hasConditionalAiWarning =
    analysis !== null &&
    analysis.authorship.ai_probability >= 0.5 &&
    analysis.warnings.includes(AI_DECEPTION_WARNING);

  const scopeWarnings =
    analysis === null
      ? []
      : analysis.warnings.filter((w) => w !== AI_DECEPTION_WARNING);

  const statusLabel = !apiConnected
    ? "API offline"
    : serverMode === "hybrid"
    ? "Hybrid mode"
    : serverMode === "stub"
    ? "Stub mode"
    : `${serverMode.charAt(0).toUpperCase()}${serverMode.slice(1)} mode`;

  return (
    <div className="min-h-screen bg-[#121311] text-[#F3F2EE] flex flex-col justify-between">
      {/* Stub / Offline Banner */}
      {(serverMode === "stub" || !apiConnected) && (
        <div className="bg-[#191A17] border-b border-[#2A2C27] px-4 py-2 text-xs text-[#A3A39E] flex items-center justify-center gap-2">
          <span className="font-medium text-[#E2A03F]">
            {apiConnected ? "Demo mode (stub)" : "Backend unreachable"}
          </span>
          <span>
            {apiConnected
              ? "Models not loaded; showing deterministic heuristic estimates."
              : "Start FastAPI on port 8000 to run live hybrid inference."}
          </span>
        </div>
      )}

      <main className="max-w-5xl w-full mx-auto px-4 sm:px-6 py-8 space-y-6">
        {/* Left-Aligned Header */}
        <header className="space-y-2 border-b border-[#2A2C27] pb-6">
          <div className="flex flex-wrap items-baseline justify-between gap-4">
            <h1 className="font-serif text-3xl sm:text-4xl font-semibold tracking-tight text-[#F3F2EE]">
              Detection of Fake and AI-Generated Reviews
            </h1>
            <div className="font-mono text-xs text-[#A3A39E] px-2.5 py-1 rounded-md bg-[#191A17] border border-[#2A2C27]">
              {statusLabel}
            </div>
          </div>
          <p className="text-sm sm:text-base text-[#A3A39E] max-w-3xl leading-relaxed">
            Evaluates review text across two independent axes—Authorship (Human vs. AI) and
            Deception (Genuine vs. Deceptive)—using DistilBERT and a name-masked linear classifier.
          </p>
          <p className="text-xs text-[#73736E]">
            All outputs are probabilistic model estimates, not definitive proof.
          </p>
        </header>

        {/* Held-out Test Samples */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-medium text-[#A3A39E]">
              Example from held-out test data
            </h2>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
            {SAMPLE_REVIEWS.map((sample, idx) => {
              const isSelected = reviewText === sample.text;
              return (
                <button
                  key={idx}
                  type="button"
                  onClick={() => handleSelectSample(sample.text)}
                  className={`text-left p-3 rounded-lg border transition-colors ${
                    isSelected
                      ? "bg-[#191A17] border-[#E2A03F]"
                      : "bg-[#191A17] border-[#2A2C27] hover:border-[#73736E]"
                  }`}
                >
                  <div className="text-xs font-semibold text-[#F3F2EE] mb-1">
                    {sample.label}
                  </div>
                  <p className="text-xs text-[#A3A39E] line-clamp-2 leading-relaxed">
                    {sample.text}
                  </p>
                </button>
              );
            })}
          </div>
        </section>

        {/* Input Box */}
        <section className="bg-[#191A17] border border-[#2A2C27] rounded-lg p-4 sm:p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label htmlFor="review-input" className="text-sm font-semibold text-[#F3F2EE]">
              Review text
            </label>
            <div className="flex items-center gap-3 font-mono text-xs text-[#A3A39E]">
              <span>
                {wordCount <= 60 ? "Word occlusion ≤ 60 words" : "Sentence occlusion > 60 words"}
              </span>
              <span className="text-[#73736E]">·</span>
              <span className={isTooShort || isTooLong ? "text-[#D96B52]" : "text-[#A3A39E]"}>
                {wordCount} words · {charCount} / 3000 chars
              </span>
            </div>
          </div>

          <textarea
            id="review-input"
            rows={5}
            spellCheck={false}
            value={reviewText}
            onChange={(e) => setReviewText(e.target.value)}
            placeholder="Paste a hotel, product, or movie review (20 to 3000 characters)..."
            className="w-full bg-[#10110F] border border-[#2A2C27] focus:border-[#E2A03F] focus:outline-none focus:ring-1 focus:ring-[#E2A03F] rounded-md p-4 text-sm text-[#F3F2EE] placeholder-[#73736E] leading-relaxed resize-y"
          />

          {(isTooShort || isTooLong) && (
            <p className="text-xs text-[#D96B52]">
              {isTooShort
                ? "Enter at least 20 characters to run analysis."
                : "Maximum length of 3000 characters exceeded."}
            </p>
          )}

          {error && (
            <div className="p-3 rounded-md bg-[#10110F] border border-[#D96B52] text-xs text-[#D96B52]">
              {error}
            </div>
          )}

          <div className="flex items-center justify-between gap-4">
            <button
              type="button"
              onClick={handleClear}
              disabled={!reviewText && !analysis}
              className="text-xs font-medium text-[#A3A39E] hover:text-[#F3F2EE] disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
            >
              Clear
            </button>
            <button
              type="button"
              onClick={handleAnalyze}
              disabled={!isValidLength || isLoading}
              className={`px-5 py-2.5 rounded-md text-sm font-semibold transition-colors ${
                isValidLength && !isLoading
                  ? "bg-[#E2A03F] text-[#121311] hover:bg-[#eab15b]"
                  : "bg-[#2A2C27] text-[#73736E] cursor-not-allowed"
              }`}
            >
              {isLoading ? "Analyzing..." : "Analyze review"}
            </button>
          </div>
        </section>

        {/* Results */}
        {analysis && (
          <section className="space-y-6">
            {/* Verdict + Labeled 2x2 Matrix */}
            <div className="bg-[#191A17] border border-[#2A2C27] rounded-lg p-6">
              <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
                <div className="space-y-2 max-w-xl">
                  <div className="text-xs font-medium text-[#A3A39E]">
                    Combined assessment
                  </div>
                  <h2 className="font-serif text-2xl sm:text-3xl font-semibold text-[#F3F2EE]">
                    {analysis.verdict_text || VERDICT_DETAILS[analysis.verdict].title}
                  </h2>
                  <p className="text-sm text-[#A3A39E] leading-relaxed">
                    {VERDICT_DETAILS[analysis.verdict].description}
                  </p>
                  <div className="font-mono text-xs text-[#73736E] pt-1">
                    verdict: {analysis.verdict} · mode: {analysis.model_info.mode}
                  </div>
                </div>

                {/* Labeled 2x2 Orthogonal Decision Matrix */}
                <div className="bg-[#10110F] border border-[#2A2C27] rounded-lg p-4 shrink-0">
                  <div className="text-xs font-medium text-[#A3A39E] mb-3">
                    2×2 Orthogonal decision matrix
                  </div>
                  <div className="grid grid-cols-[auto_1fr_1fr] gap-2 items-center font-mono text-xs">
                    <div />
                    <div className="text-center text-[#A3A39E] pb-1">Genuine</div>
                    <div className="text-center text-[#A3A39E] pb-1">Deceptive</div>

                    <div className="text-right text-[#A3A39E] pr-2">Human</div>
                    <div
                      className={`px-3 py-2 rounded-md border text-center ${
                        analysis.verdict === "genuine_human"
                          ? "bg-[#E2A03F]/15 border-[#E2A03F] text-[#E2A03F] font-semibold"
                          : "bg-[#191A17] border-[#2A2C27] text-[#73736E]"
                      }`}
                    >
                      genuine_human
                    </div>
                    <div
                      className={`px-3 py-2 rounded-md border text-center ${
                        analysis.verdict === "deceptive_human"
                          ? "bg-[#E2A03F]/15 border-[#E2A03F] text-[#E2A03F] font-semibold"
                          : "bg-[#191A17] border-[#2A2C27] text-[#73736E]"
                      }`}
                    >
                      deceptive_human
                    </div>

                    <div className="text-right text-[#A3A39E] pr-2">AI</div>
                    <div
                      className={`px-3 py-2 rounded-md border text-center ${
                        analysis.verdict === "ai_genuine"
                          ? "bg-[#E2A03F]/15 border-[#E2A03F] text-[#E2A03F] font-semibold"
                          : "bg-[#191A17] border-[#2A2C27] text-[#73736E]"
                      }`}
                    >
                      ai_genuine
                    </div>
                    <div
                      className={`px-3 py-2 rounded-md border text-center ${
                        analysis.verdict === "ai_deceptive"
                          ? "bg-[#E2A03F]/15 border-[#E2A03F] text-[#E2A03F] font-semibold"
                          : "bg-[#191A17] border-[#2A2C27] text-[#73736E]"
                      }`}
                    >
                      ai_deceptive
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Dual Axis Cards */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {/* Authorship Dimension */}
              <div className="bg-[#191A17] border border-[#2A2C27] rounded-lg p-6 space-y-4">
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <h3 className="text-base font-semibold text-[#F3F2EE]">
                      Authorship dimension
                    </h3>
                    <p className="text-xs text-[#A3A39E]">
                      Human vs. AI-generated (DistilBERT)
                    </p>
                  </div>
                  <span
                    className={`font-mono text-xs px-2.5 py-1 rounded-md border ${
                      analysis.authorship.label === "ai"
                        ? "border-[#D96B52] text-[#D96B52] bg-[#D96B52]/10"
                        : "border-[#3B8E7E] text-[#3B8E7E] bg-[#3B8E7E]/10"
                    }`}
                  >
                    {analysis.authorship.label === "ai" ? "AI" : "Human"}
                  </span>
                </div>

                <div className="space-y-2">
                  <div className="flex items-baseline justify-between text-xs">
                    <span className="text-[#A3A39E]">AI probability</span>
                    <span className="font-mono text-lg font-semibold text-[#F3F2EE]">
                      {(analysis.authorship.ai_probability * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="relative h-2.5 w-full bg-[#10110F] border border-[#2A2C27] rounded-md overflow-hidden">
                    <div
                      className="h-full transition-all duration-300"
                      style={{
                        width: `${Math.min(
                          100,
                          Math.max(0, analysis.authorship.ai_probability * 100)
                        )}%`,
                        backgroundColor:
                          analysis.authorship.ai_probability >= 0.5 ? "#D96B52" : "#3B8E7E",
                      }}
                    />
                    <div
                      className="absolute top-0 bottom-0 left-1/2 w-px bg-[#F3F2EE]/50"
                      title="0.50 decision threshold"
                    />
                  </div>
                  <div className="flex justify-between font-mono text-[11px] text-[#73736E]">
                    <span>0.00 Human</span>
                    <span>0.50</span>
                    <span>1.00 AI</span>
                  </div>
                </div>
              </div>

              {/* Deception Dimension */}
              <div className="bg-[#191A17] border border-[#2A2C27] rounded-lg p-6 space-y-4">
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <h3 className="text-base font-semibold text-[#F3F2EE]">
                      Deception dimension
                    </h3>
                    <p className="text-xs text-[#A3A39E]">
                      Genuine vs. Deceptive (Name-masked LR)
                    </p>
                  </div>
                  <span
                    className={`font-mono text-xs px-2.5 py-1 rounded-md border ${
                      analysis.deception.label === "deceptive"
                        ? "border-[#D96B52] text-[#D96B52] bg-[#D96B52]/10"
                        : "border-[#3B8E7E] text-[#3B8E7E] bg-[#3B8E7E]/10"
                    }`}
                  >
                    {analysis.deception.label === "deceptive" ? "Deceptive" : "Genuine"}
                  </span>
                </div>

                <div className="space-y-2">
                  <div className="flex items-baseline justify-between text-xs">
                    <span className="text-[#A3A39E]">Deceptive probability</span>
                    <span className="font-mono text-lg font-semibold text-[#F3F2EE]">
                      {(analysis.deception.deceptive_probability * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="relative h-2.5 w-full bg-[#10110F] border border-[#2A2C27] rounded-md overflow-hidden">
                    <div
                      className="h-full transition-all duration-300"
                      style={{
                        width: `${Math.min(
                          100,
                          Math.max(0, analysis.deception.deceptive_probability * 100)
                        )}%`,
                        backgroundColor:
                          analysis.deception.deceptive_probability >= 0.5
                            ? "#D96B52"
                            : "#3B8E7E",
                      }}
                    />
                    <div
                      className="absolute top-0 bottom-0 left-1/2 w-px bg-[#F3F2EE]/50"
                      title="0.50 decision threshold"
                    />
                  </div>
                  <div className="flex justify-between font-mono text-[11px] text-[#73736E]">
                    <span>0.00 Genuine</span>
                    <span>0.50</span>
                    <span>1.00 Deceptive</span>
                  </div>
                </div>

                {/* Tiered Conditional Warning inside Deception Card */}
                {hasConditionalAiWarning && (
                  <div className="p-3 rounded-md bg-[#10110F] border border-[#E2A03F] text-xs text-[#E2A03F]">
                    {AI_DECEPTION_WARNING}
                  </div>
                )}
              </div>
            </div>

            {/* Inline Attribution Heatmap & Weights */}
            <div className="bg-[#191A17] border border-[#2A2C27] rounded-lg p-6 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                <div>
                  <h3 className="text-base font-semibold text-[#F3F2EE]">
                    {activeGranularity === "sentence"
                      ? "Sentence-level explanation highlights"
                      : "Word-level explanation highlights"}
                  </h3>
                  <p className="text-xs text-[#A3A39E]">
                    Hover any highlighted span to inspect its exact signed contribution.
                  </p>
                </div>

                <div className="inline-flex bg-[#10110F] p-1 rounded-md border border-[#2A2C27] self-start sm:self-auto">
                  <button
                    type="button"
                    onClick={() => setActiveTab("authorship")}
                    className={`px-3 py-1.5 text-xs font-semibold rounded transition-colors ${
                      activeTab === "authorship"
                        ? "bg-[#E2A03F] text-[#121311]"
                        : "text-[#A3A39E] hover:text-[#F3F2EE]"
                    }`}
                  >
                    Authorship
                  </button>
                  <button
                    type="button"
                    onClick={() => setActiveTab("deception")}
                    className={`px-3 py-1.5 text-xs font-semibold rounded transition-colors ${
                      activeTab === "deception"
                        ? "bg-[#E2A03F] text-[#121311]"
                        : "text-[#A3A39E] hover:text-[#F3F2EE]"
                    }`}
                  >
                    Deception
                  </button>
                </div>
              </div>

              {/* Legend */}
              <div className="flex flex-wrap items-center gap-4 text-xs text-[#A3A39E] bg-[#10110F] px-3 py-2.5 rounded-md border border-[#2A2C27]">
                <span className="inline-flex items-center gap-2">
                  <span
                    className="w-3 h-3 rounded-sm border-b-2 border-[#D96B52]"
                    style={{ backgroundColor: "rgba(217, 107, 82, 0.35)" }}
                  />
                  <span>
                    Positive (&gt; 0): pushes toward{" "}
                    <strong className="text-[#D96B52]">
                      {activeTab === "authorship" ? "AI" : "Deceptive"}
                    </strong>
                  </span>
                </span>
                <span className="inline-flex items-center gap-2">
                  <span
                    className="w-3 h-3 rounded-sm border-b-2 border-[#3B8E7E]"
                    style={{ backgroundColor: "rgba(59, 142, 126, 0.35)" }}
                  />
                  <span>
                    Negative (&lt; 0): pushes toward{" "}
                    <strong className="text-[#3B8E7E]">
                      {activeTab === "authorship" ? "Human" : "Genuine"}
                    </strong>
                  </span>
                </span>
              </div>

              {/* Inline Text Box */}
              <div className="bg-[#10110F] border border-[#2A2C27] rounded-md p-4 text-sm text-[#F3F2EE] leading-relaxed max-h-72 overflow-y-auto">
                {renderHighlightedText(reviewText, activeTokens, activeGranularity)}
              </div>

              {/* Top Attribution List */}
              <div className="space-y-2">
                <div className="text-xs font-medium text-[#A3A39E]">
                  Top feature contributions
                </div>
                <div className="flex flex-wrap gap-2">
                  {activeTokens.map((item, idx) => {
                    const isPos = item.weight > 0;
                    const isNeg = item.weight < 0;
                    return (
                      <span
                        key={idx}
                        className={`inline-flex items-center gap-2 text-xs px-2.5 py-1 rounded-md border ${
                          isPos
                            ? "border-[#D96B52]/50 bg-[#D96B52]/10 text-[#F3F2EE]"
                            : isNeg
                            ? "border-[#3B8E7E]/50 bg-[#3B8E7E]/10 text-[#F3F2EE]"
                            : "border-[#2A2C27] bg-[#10110F] text-[#A3A39E]"
                        }`}
                      >
                        <span className="font-medium">{item.token}</span>
                        <span
                          className={`font-mono text-[11px] ${
                            isPos
                              ? "text-[#D96B52]"
                              : isNeg
                              ? "text-[#3B8E7E]"
                              : "text-[#73736E]"
                          }`}
                        >
                          {formatWeight(item.weight)}
                        </span>
                      </span>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Model Scope & Limitations */}
            {scopeWarnings.length > 0 && (
              <div className="bg-[#191A17] border border-[#2A2C27] rounded-lg p-4 sm:p-6 space-y-2">
                <h3 className="text-sm font-semibold text-[#F3F2EE]">
                  Model scope &amp; limitations
                </h3>
                <ul className="list-disc list-inside space-y-1 text-xs text-[#A3A39E] leading-relaxed">
                  {scopeWarnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </div>
            )}
          </section>
        )}
      </main>

      <footer className="border-t border-[#2A2C27] py-4 px-4 text-center text-xs text-[#73736E]">
        Authorship and Deception are preserved as independent orthogonal outputs.
      </footer>
    </div>
  );
}
