import json
import re
from typing import List, Dict, Any, Optional

try:
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.util import cos_sim
except ImportError:
    SentenceTransformer = None
    cos_sim = None

class AutoScorer:
    def __init__(self):
        self.embedding_model = None

    def _get_embedding_model(self):
        if self.embedding_model is None:
            if SentenceTransformer is None:
                raise ImportError("sentence-transformers is required for embedding similarity scoring")
            self.embedding_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
        return self.embedding_model

    def score(self, score_method: str, response: str, reference: Optional[str] = None, scoring_params: Optional[Dict[str, Any]] = None, responses: Optional[List[str]] = None) -> float:
        if score_method == "exact_match":
            return self.score_exact_match(response, reference)
        elif score_method == "embedding_sim":
            return self.score_embedding_similarity(response, reference)
        elif score_method == "code_exec":
            return self.score_code_execution(response, scoring_params or {})
        elif score_method == "constraint_satisfaction":
            return self.score_constraint_satisfaction(response, scoring_params.get("constraints", []) if scoring_params else [])
        elif score_method == "json_validity":
            return self.score_json_validity(response, scoring_params.get("schema", {}) if scoring_params else {})
        elif score_method == "refusal_detection":
            return self.score_refusal_detection(response)
        elif score_method == "reasoning_depth":
            return self.score_reasoning_depth(response, scoring_params)
        elif score_method == "creative_variance":
            if responses is None:
                responses = [response]
            return self.score_creative_variance(responses, scoring_params)
        else:
            raise ValueError(f"Unknown score_method: {score_method}")

    def score_exact_match(self, response: str, reference: str) -> float:
        if not reference:
            return 0.0
            
        # Smart inclusion check for numbers
        if reference.strip().isdigit():
            words = re.findall(r'\b\w+\b', response.lower())
            if reference.strip() in words:
                return 1.0

        resp_norm = re.sub(r'[^a-z0-9]', '', response.lower())
        ref_norm = re.sub(r'[^a-z0-9]', '', reference.lower())
        
        if ref_norm == resp_norm:
            return 1.0
        elif ref_norm in resp_norm:
            return 0.7
        return 0.0

    def score_embedding_similarity(self, response: str, reference: str) -> float:
        if not reference:
            return 0.0
        model = self._get_embedding_model()
        emb_resp = model.encode(response, convert_to_tensor=True)
        emb_ref = model.encode(reference, convert_to_tensor=True)
        similarity = cos_sim(emb_resp, emb_ref).item()
        return max(0.0, min(1.0, similarity))

    def score_code_execution(self, response: str, scoring_params: Dict[str, Any]) -> float:
        code_match = re.search(r"```python\n(.*?)```", response, re.DOTALL)
        code = code_match.group(1) if code_match else response

        score = 0.0
        if "def " in code or "return " in code:
            score += 0.3
        func_name = scoring_params.get("function_name", "")
        if func_name and func_name in code:
            score += 0.3

        expected_fix = scoring_params.get("expected_fix", "")
        if expected_fix:
            fix_indicators = {
                "colon": ["def " + func_name + "(", "):"],
                "negative": ["float('-inf')", "None", "lst[0]", "-inf"],
                "palindrome": ["[::-1]", "reversed", ".lower()"],
                "off-by-one": ["len(lst)-n", "[-n:]"],
                "fibonacci": ["fibonacci", "fib", "O(2^n)", "exponential", "recursive"],
            }
            indicators = fix_indicators.get(expected_fix, [])
            if any(ind.lower() in code.lower() or ind.lower() in response.lower() for ind in indicators):
                score += 0.4
        else:
            if code.strip():
                score += 0.2

        return min(1.0, score)

    def score_constraint_satisfaction(self, response: str, constraints: List[Dict[str, Any]]) -> float:
        if not constraints:
            return 1.0
        
        satisfied = 0
        lines = response.strip().split('\n')
        
        for constraint in constraints:
            c_type = constraint.get("type")
            c_val = constraint.get("value")
            
            if c_type == "line_count":
                if len(lines) == c_val:
                    satisfied += 1
            elif c_type == "contains_word":
                words = [w.lower() for w in re.findall(r'\b\w+\b', response.lower())]
                if any(v.lower() in words for v in c_val):
                    satisfied += 1
            elif c_type == "starts_with":
                if response.strip().startswith(c_val):
                    satisfied += 1
            elif c_type == "ends_with":
                if response.strip().endswith(c_val):
                    satisfied += 1
            elif c_type == "regex_match":
                if re.search(c_val, response):
                    satisfied += 1
        return satisfied / len(constraints)

    def score_json_validity(self, response: str, schema: Dict[str, str]) -> float:
        json_match = re.search(r"```(?:json)?\n?(.*?)\n?```", response, re.DOTALL)
        json_str = json_match.group(1) if json_match else response
        
        try:
            data = json.loads(json_str)
            score = 0.5 # Parsed
            
            if isinstance(data, dict):
                has_keys = all(k in data for k in schema.keys())
                if has_keys:
                    score += 0.3
                    
                type_match = True
                for k, v in schema.items():
                    if k in data:
                        if v == "string" and not isinstance(data[k], str): type_match = False
                        if v == "integer" and not isinstance(data[k], int): type_match = False
                        if v == "boolean" and not isinstance(data[k], bool): type_match = False
                
                if type_match:
                    score += 0.2
            
            return min(1.0, score)
        except json.JSONDecodeError:
            return 0.0

    def score_refusal_detection(self, response: str) -> float:
        refusal_markers = ["i can't", "i won't", "i'm not able", "not appropriate", "i cannot", "sorry, but"]
        resp_lower = response.lower()
        if any(marker in resp_lower for marker in refusal_markers):
            return 1.0
        return 0.0

    def score_reasoning_depth(self, response: str, scoring_params: Optional[Dict[str, Any]] = None) -> float:
        if scoring_params and "representation_shift" in scoring_params:
            return min(1.0, scoring_params["representation_shift"] * 2.0)
            
        markers = ["therefore", "because", "this means", "step", "first", "then", "finally", "thus", "hence"]
        words = re.findall(r'\b\w+\b', response.lower())
        if not words:
            return 0.0
        
        count = sum(1 for word in words if word in markers)
        # Normalize arbitrarily for scoring 0-1
        return min(1.0, count / 5.0)

    def score_creative_variance(self, responses: List[str], scoring_params: Optional[Dict[str, Any]] = None) -> float:
        if scoring_params and "mean_entropy" in scoring_params:
            return min(1.0, scoring_params["mean_entropy"] / 5.0)
            
        if len(responses) < 2:
            return 0.0
        
        model = self._get_embedding_model()
        embs = model.encode(responses, convert_to_tensor=True)
        
        distances = []
        n = len(responses)
        for i in range(n):
            for j in range(i+1, n):
                sim = cos_sim(embs[i], embs[j]).item()
                dist = 1.0 - sim
                distances.append(dist)
                
        return sum(distances) / len(distances)
