import structlog
from semantic_diff.types import AnalyzerResult, DimensionScore, Insight
from semantic_diff.insights.rules import ALL_RULES

logger = structlog.get_logger()


class InsightEngine:
    def __init__(self, rules: list | None = None):
        self.rules = rules if rules is not None else ALL_RULES

    def generate(
        self,
        dimension_scores: list[DimensionScore],
        analyzer_results: dict[str, AnalyzerResult],
    ) -> list[Insight]:
        all_insights: list[Insight] = []

        for rule_fn in self.rules:
            try:
                import inspect
                sig = inspect.signature(rule_fn)
                kwargs = {}
                if "dimension_scores" in sig.parameters:
                    kwargs["dimension_scores"] = dimension_scores
                if "analyzer_results" in sig.parameters:
                    kwargs["analyzer_results"] = analyzer_results
                insights = rule_fn(**kwargs)
                all_insights.extend(insights)
            except Exception as e:
                logger.warning("insight_rule_failed", rule=rule_fn.__name__, error=str(e))

        all_insights.sort(key=lambda i: (
            {"critical": 0, "notable": 1, "informational": 2}.get(i.severity, 3),
            -i.confidence,
        ))

        return all_insights
