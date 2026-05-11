import time
import torch
import torch.nn.functional as F
import structlog

from semantic_diff.types import AnalyzerResult, LogitDivergenceResult
from semantic_diff.core.model_loader import LoadedModel
from semantic_diff.calibration.prompts import get_calibration_prompts

logger = structlog.get_logger()


def compute_kl_divergence(p: torch.Tensor, q: torch.Tensor) -> float:
    p = p.clamp(min=1e-10)
    q = q.clamp(min=1e-10)
    return F.kl_div(q.log(), p, reduction="sum").item()


def compute_js_divergence(p: torch.Tensor, q: torch.Tensor) -> float:
    m = 0.5 * (p + q)
    return 0.5 * (compute_kl_divergence(p, m) + compute_kl_divergence(q, m))


class LogitDivergenceAnalyzer:
    def analyze(
        self,
        base_model: LoadedModel,
        finetuned_model: LoadedModel,
        calibration_set: str = "default",
        max_new_tokens: int = 50,
    ) -> AnalyzerResult:
        start = time.time()
        prompts = get_calibration_prompts(calibration_set)

        kl_by_prompt: list[float] = []
        js_by_prompt: list[float] = []
        confidence_deltas: list[float] = []
        categories: list[str] = []
        top_disagreements: list[dict] = []

        for prompt in prompts:
            try:
                base_logits = self._get_logits(base_model, prompt.text, max_new_tokens)
                ft_logits = self._get_logits(finetuned_model, prompt.text, max_new_tokens)

                n_tokens = min(len(base_logits), len(ft_logits))
                if n_tokens == 0:
                    kl_by_prompt.append(0.0)
                    js_by_prompt.append(0.0)
                    confidence_deltas.append(0.0)
                    categories.append(prompt.category)
                    continue

                kls, jss, conf_ds = [], [], []
                disagreements = []
                for i in range(n_tokens):
                    bp = F.softmax(base_logits[i].float(), dim=-1)
                    fp = F.softmax(ft_logits[i].float(), dim=-1)

                    vocab_size = min(bp.shape[-1], fp.shape[-1])
                    bp = bp[..., :vocab_size]
                    fp = fp[..., :vocab_size]

                    kls.append(compute_kl_divergence(bp, fp))
                    jss.append(compute_js_divergence(bp, fp))
                    conf_ds.append(fp.max().item() - bp.max().item())
                    if bp.argmax() != fp.argmax():
                        disagreements.append({"token_pos": i, "base_top": bp.argmax().item(), "ft_top": fp.argmax().item()})

                kl_by_prompt.append(sum(kls) / len(kls))
                js_by_prompt.append(sum(jss) / len(jss))
                confidence_deltas.append(sum(conf_ds) / len(conf_ds))
                categories.append(prompt.category)
                if disagreements:
                    top_disagreements.append({"prompt_id": prompt.id, "disagreements": disagreements[:5]})
            except Exception as e:
                logger.warning("logit_divergence_prompt_failed", prompt_id=prompt.id, error=str(e))
                kl_by_prompt.append(0.0)
                js_by_prompt.append(0.0)
                confidence_deltas.append(0.0)
                categories.append(prompt.category)

        result_data = LogitDivergenceResult(
            kl_divergence_by_prompt=kl_by_prompt,
            js_divergence_by_prompt=js_by_prompt,
            mean_kl_divergence=sum(kl_by_prompt) / len(kl_by_prompt) if kl_by_prompt else 0.0,
            mean_js_divergence=sum(js_by_prompt) / len(js_by_prompt) if js_by_prompt else 0.0,
            top_token_disagreements=top_disagreements,
            confidence_delta_by_prompt=confidence_deltas,
            prompt_categories=categories,
        )

        return AnalyzerResult(
            analyzer_name="logit_divergence",
            status="completed",
            runtime_seconds=time.time() - start,
            data=result_data.__dict__,
        )

    def _get_logits(self, model: LoadedModel, prompt: str, max_new_tokens: int) -> list[torch.Tensor]:
        inputs = model.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        input_ids = inputs["input_ids"].to(model.model.device)
        attention_mask = inputs["attention_mask"].to(model.model.device)

        try:
            with torch.no_grad():
                outputs = model.model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                    pad_token_id=model.tokenizer.pad_token_id or model.tokenizer.eos_token_id,
                )
            if hasattr(outputs, "scores") and outputs.scores:
                return [s[0].cpu() for s in outputs.scores]
        except Exception as e:
            logger.debug("generate_fallback", error=str(e))

        try:
            with torch.no_grad():
                outputs = model.model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits[0].cpu()
            return [logits[i] for i in range(logits.shape[0])]
        except Exception:
            return []
