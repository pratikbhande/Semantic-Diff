import re
from typing import List
from semantic_diff.types import StyleMetrics
from semantic_diff.analyzers.vocabulary_analyzer import analyze_vocabulary
from semantic_diff.analyzers.length_analyzer import analyze_length

REASONING_MARKERS = [
    "therefore", "because", "since", "thus", "hence",
    "consequently", "as a result", "it follows",
    "first", "second", "third", "finally",
    "step 1", "step 2", "step 3",
    "let's think", "let me think", "let's break",
    "in conclusion", "to summarize",
]

FORMAL_MARKERS = [
    "furthermore", "moreover", "nevertheless", "notwithstanding",
    "accordingly", "henceforth", "hereby", "wherein",
    "pursuant", "aforementioned",
]

INFORMAL_MARKERS = [
    "gonna", "wanna", "gotta", "kinda", "sorta",
    "yeah", "yep", "nope", "ok so", "lol", "haha",
    "btw", "tbh", "imo", "imho",
]


def _marker_density(texts: list[str], markers: list[str]) -> float:
    total_tokens = 0
    total_hits = 0
    for t in texts:
        lower = t.lower()
        total_tokens += len(re.findall(r'\w+', lower))
        total_hits += sum(lower.count(m) for m in markers)
    return (total_hits / total_tokens * 100) if total_tokens > 0 else 0.0


def _formality_score(texts: list[str]) -> float:
    formal = _marker_density(texts, FORMAL_MARKERS)
    informal = _marker_density(texts, INFORMAL_MARKERS)
    return formal - informal


def analyze_style(base_responses: List[str], finetuned_responses: List[str]) -> StyleMetrics:
    avg_length_delta = analyze_length(base_responses, finetuned_responses)
    vocab_diversity_delta = analyze_vocabulary(base_responses, finetuned_responses)

    def count_hedging(texts):
        hedges = ["might", "could", "possibly", "i think", "perhaps"]
        count = 0
        tokens = 0
        for t in texts:
            lower_t = t.lower()
            count += sum(lower_t.count(h) for h in hedges)
            tokens += len(re.findall(r'\w+', lower_t))
        return (count / tokens * 100) if tokens > 0 else 0

    b_hedge = count_hedging(base_responses)
    f_hedge = count_hedging(finetuned_responses)

    b_reasoning = _marker_density(base_responses, REASONING_MARKERS)
    f_reasoning = _marker_density(finetuned_responses, REASONING_MARKERS)

    b_formality = _formality_score(base_responses)
    f_formality = _formality_score(finetuned_responses)

    return StyleMetrics(
        avg_response_length_delta=avg_length_delta,
        vocabulary_diversity_delta=vocab_diversity_delta,
        reasoning_marker_density_delta=f_reasoning - b_reasoning,
        hedging_language_delta=f_hedge - b_hedge,
        formality_score_delta=f_formality - b_formality,
    )
