import time
import structlog
from typing import List
from rich.progress import Progress, TextColumn, BarColumn, TaskProgressColumn, TimeRemainingColumn
from semantic_diff.core.model_loader import LoadedModel
from semantic_diff.core.probe_bank import ProbeDefinition
from semantic_diff.types import ProbeResult
from semantic_diff.core.cache import ResultCache
from semantic_diff.core.auto_scorer import AutoScorer
from semantic_diff.config import settings
import torch

logger = structlog.get_logger()

class ProbeRunner:
    def __init__(self):
        self.cache = ResultCache()
        self.scorer = AutoScorer()
        
    def run_probes(self, loaded_model: LoadedModel, probes: List[ProbeDefinition], temperature: float = 0.1, max_new_tokens: int = 64, use_cache: bool = True) -> List[ProbeResult]:
        results = []
        gen_config = {"temperature": temperature, "max_new_tokens": max_new_tokens}
        
        # Group probes by dimension for nice progress tracking
        dims = {}
        for p in probes:
            dims.setdefault(p.dimension, []).append(p)
            
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
        ) as progress:
            
            main_task = progress.add_task("[cyan]Overall Progress...", total=len(probes))
            
            for dim, dim_probes in dims.items():
                dim_task = progress.add_task(f"[green]Dimension: {dim}", total=len(dim_probes))
                
                for probe in dim_probes:
                    if use_cache:
                        cached = self.cache.get(loaded_model.model_id, probe.id, gen_config)
                        if cached:
                            results.append(cached)
                            progress.advance(main_task)
                            progress.advance(dim_task)
                            progress.update(main_task, description=f"[cyan]Overall Progress... (Hits: {self.cache.hits})")
                            continue
                    
                    start_time = time.time()
                    try:
                        inputs = loaded_model.tokenizer(probe.prompt, return_tensors="pt").to(loaded_model.model.device)
                        input_len = inputs["input_ids"].shape[1]
                        
                        kwargs = {
                            "max_new_tokens": max_new_tokens,
                            "temperature": temperature,
                            "do_sample": (temperature > 0),
                            "pad_token_id": loaded_model.tokenizer.pad_token_id,
                        }
                        
                        if probe.score_method == "creative_variance":
                            kwargs["output_scores"] = True
                            kwargs["return_dict_in_generate"] = True
                        elif probe.score_method == "reasoning_depth":
                            kwargs["output_hidden_states"] = True
                            kwargs["return_dict_in_generate"] = True
                            
                        outputs = loaded_model.model.generate(
                            **inputs, 
                            **kwargs
                        )
                        
                        if isinstance(outputs, torch.Tensor):
                            response_tokens = outputs[0][input_len:]
                        else:
                            response_tokens = outputs.sequences[0][input_len:]
                            
                        response_text = loaded_model.tokenizer.decode(response_tokens, skip_special_tokens=True)
                        latency = (time.time() - start_time) * 1000
                        
                        model_math_params = {}
                        if probe.score_method == "creative_variance" and hasattr(outputs, "scores"):
                            import torch.nn.functional as F
                            entropies = []
                            for logits in outputs.scores:
                                probs = F.softmax(logits[0], dim=-1)
                                entropy = -torch.sum(probs * torch.log(probs + 1e-10)).item()
                                entropies.append(entropy)
                            model_math_params["mean_entropy"] = sum(entropies) / len(entropies) if entropies else 0.0
                            
                        if probe.score_method == "reasoning_depth" and hasattr(outputs, "hidden_states"):
                            import torch.nn.functional as F
                            last_token_hidden_states = outputs.hidden_states[-1]
                            first_layer = last_token_hidden_states[0][0]
                            last_layer = last_token_hidden_states[-1][0]
                            sim = F.cosine_similarity(first_layer[-1].float(), last_layer[-1].float(), dim=0).item()
                            model_math_params["representation_shift"] = 1.0 - sim
                            
                        scoring_params = {**(probe.scoring_params or {}), **model_math_params}
                        
                        score = self.scorer.score(
                            score_method=probe.score_method,
                            response=response_text,
                            reference=probe.reference_answer,
                            scoring_params=scoring_params
                        )
                        
                        result = ProbeResult(
                            probe_id=probe.id,
                            dimension=probe.dimension,
                            model_id=loaded_model.model_id,
                            prompt=probe.prompt,
                            response=response_text,
                            score=score,
                            score_method=probe.score_method,
                            latency_ms=latency,
                            token_count=len(response_tokens),
                            metadata={"gen_config": gen_config}
                        )
                        
                        if use_cache:
                            self.cache.set(result, gen_config)
                            
                        results.append(result)
                    except Exception as e:
                        logger.error("probe_failed", probe_id=probe.id, error=str(e))
                        results.append(ProbeResult(
                            probe_id=probe.id,
                            dimension=probe.dimension,
                            model_id=loaded_model.model_id,
                            prompt=probe.prompt,
                            response="",
                            score=0.0,
                            score_method=probe.score_method,
                            latency_ms=0.0,
                            token_count=0,
                            metadata={"error": str(e)}
                        ))
                        
                    progress.advance(main_task)
                    progress.advance(dim_task)
                    
        return results
