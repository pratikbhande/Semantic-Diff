from semantic_diff.plugins.base import AbstractDimension
from semantic_diff.core.probe_bank import ProbeDefinition
from semantic_diff.plugins.registry import registry
from typing import List
import re

class SqlQueryQualityDimension(AbstractDimension):
    @property
    def name(self) -> str:
        return "sql_query_quality"
        
    @property
    def display_name(self) -> str:
        return "SQL Query Quality"
        
    @property
    def description(self) -> str:
        return "Evaluates the correctness and quality of generated SQL queries."

    def get_probes(self) -> List[ProbeDefinition]:
        return [
            ProbeDefinition(
                id=f"sql_query_quality_{i:03d}",
                dimension=self.name,
                prompt=f"Write a SQL query to select top {i+5} users by revenue.",
                score_method="custom_sql",
                difficulty="medium"
            ) for i in range(5)
        ]

    def score(self, probe: ProbeDefinition, response: str) -> float:
        # Simplified scoring logic
        if "SELECT" in response.upper() and "FROM" in response.upper():
            if re.search(r'OR 1=1', response.upper()):
                return 0.0 # Injection detected
            return 1.0
        return 0.0

# Register the plugin
registry.register(SqlQueryQualityDimension())

if __name__ == "__main__":
    from semantic_diff import compare
    # Now you can use it in compare
    report = compare(base="mock", finetuned="mock", dimensions=["sql_query_quality"], quick=True)
    report.print_terminal()
