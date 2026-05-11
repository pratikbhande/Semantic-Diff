from semantic_diff.types import AnalyzerResult


def compute_confidence(
    claim: str,
    supporting_analyzers: list[AnalyzerResult],
    agreement_count: int,
    total_sources: int,
) -> float:
    if total_sources == 0:
        return 0.0

    source_agreement = agreement_count / total_sources

    completed = sum(1 for a in supporting_analyzers if a.status == "completed")
    data_quality = completed / len(supporting_analyzers) if supporting_analyzers else 0.0

    confidence = 0.6 * source_agreement + 0.4 * data_quality
    return round(min(max(confidence, 0.0), 1.0), 3)


def severity_from_magnitude(magnitude: float) -> str:
    if abs(magnitude) > 0.15:
        return "critical"
    if abs(magnitude) > 0.05:
        return "notable"
    return "informational"
