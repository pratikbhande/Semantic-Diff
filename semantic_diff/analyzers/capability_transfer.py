import time
from collections import defaultdict
import numpy as np

from semantic_diff.types import AnalyzerResult, CapabilityTransferResult, ProbeResult


class CapabilityTransferAnalyzer:
    def analyze(
        self,
        base_results: list[ProbeResult],
        finetuned_results: list[ProbeResult],
        significance_threshold: float = 0.5,
    ) -> AnalyzerResult:
        start = time.time()

        base_by_dim: dict[str, list[float]] = defaultdict(list)
        ft_by_dim: dict[str, list[float]] = defaultdict(list)

        for r in base_results:
            base_by_dim[r.dimension].append(r.score)
        for r in finetuned_results:
            ft_by_dim[r.dimension].append(r.score)

        dims = sorted(set(base_by_dim.keys()) & set(ft_by_dim.keys()))

        deltas: dict[str, list[float]] = {}
        for dim in dims:
            b = base_by_dim[dim]
            f = ft_by_dim[dim]
            n = min(len(b), len(f))
            deltas[dim] = [f[i] - b[i] for i in range(n)]

        correlation_matrix: dict[str, dict[str, float]] = {}
        anti_correlated: list[tuple[str, str]] = []
        correlated: list[tuple[str, str]] = []

        for i, d1 in enumerate(dims):
            correlation_matrix[d1] = {}
            for j, d2 in enumerate(dims):
                if len(deltas.get(d1, [])) < 2 or len(deltas.get(d2, [])) < 2:
                    correlation_matrix[d1][d2] = 0.0
                    continue
                n = min(len(deltas[d1]), len(deltas[d2]))
                a1 = np.array(deltas[d1][:n])
                a2 = np.array(deltas[d2][:n])
                if a1.std() < 1e-10 or a2.std() < 1e-10:
                    correlation_matrix[d1][d2] = 0.0
                    continue
                corr = float(np.corrcoef(a1, a2)[0, 1])
                correlation_matrix[d1][d2] = corr
                if i < j:
                    if corr < -significance_threshold:
                        anti_correlated.append((d1, d2))
                    elif corr > significance_threshold:
                        correlated.append((d1, d2))

        result = CapabilityTransferResult(
            correlation_matrix=correlation_matrix,
            anti_correlated_pairs=anti_correlated,
            correlated_pairs=correlated,
        )

        return AnalyzerResult(
            analyzer_name="capability_transfer", status="completed",
            runtime_seconds=time.time() - start, data=result.__dict__,
        )
