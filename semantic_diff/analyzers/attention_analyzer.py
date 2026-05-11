import time
import torch
import structlog

from semantic_diff.types import AnalyzerResult, AttentionEntropyResult
from semantic_diff.core.model_loader import LoadedModel
from semantic_diff.calibration.prompts import get_calibration_prompts

logger = structlog.get_logger()


def compute_head_entropy(attention_weights: torch.Tensor) -> float:
    p = attention_weights.float().clamp(min=1e-10)
    return -(p * p.log()).sum().item()


class AttentionEntropyAnalyzer:
    def analyze(
        self,
        base_model: LoadedModel,
        finetuned_model: LoadedModel,
        num_inputs: int = 10,
        calibration_set: str = "default",
    ) -> AnalyzerResult:
        start = time.time()
        prompts = get_calibration_prompts(calibration_set)
        texts = [p.text for p in prompts[:num_inputs]]

        try:
            base_attn = self._collect_attention(base_model, texts)
            ft_attn = self._collect_attention(finetuned_model, texts)
        except Exception as e:
            logger.warning("attention_entropy_failed", error=str(e))
            return AnalyzerResult(
                analyzer_name="attention_entropy", status="skipped",
                runtime_seconds=time.time() - start, data={"error": str(e)},
            )

        if not base_attn or not ft_attn:
            return AnalyzerResult(
                analyzer_name="attention_entropy", status="skipped",
                runtime_seconds=time.time() - start, data={"error": "Could not extract attention weights"},
            )

        n_layers = min(len(base_attn), len(ft_attn))
        n_heads = min(base_attn[0].shape[0], ft_attn[0].shape[0]) if n_layers > 0 else 0

        entropy_by_lh: list[list[float]] = []
        delta_by_lh: list[list[float]] = []
        specialized: list[tuple[int, int]] = []
        generalized: list[tuple[int, int]] = []

        for layer_idx in range(n_layers):
            layer_entropy = []
            layer_delta = []
            for head_idx in range(n_heads):
                b_ent = compute_head_entropy(base_attn[layer_idx][head_idx])
                f_ent = compute_head_entropy(ft_attn[layer_idx][head_idx])
                layer_entropy.append(f_ent)
                d = f_ent - b_ent
                layer_delta.append(d)
                if d < -0.1:
                    specialized.append((layer_idx, head_idx))
                elif d > 0.1:
                    generalized.append((layer_idx, head_idx))
            entropy_by_lh.append(layer_entropy)
            delta_by_lh.append(layer_delta)

        result = AttentionEntropyResult(
            entropy_by_layer_head=entropy_by_lh,
            entropy_delta_by_layer_head=delta_by_lh,
            specialized_heads=specialized,
            generalized_heads=generalized,
        )

        return AnalyzerResult(
            analyzer_name="attention_entropy", status="completed",
            runtime_seconds=time.time() - start, data=result.__dict__,
        )

    def _collect_attention(self, model: LoadedModel, texts: list[str]) -> list[torch.Tensor]:
        all_attns: list[list[torch.Tensor]] = []
        for text in texts:
            inputs = model.tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=False)
            input_ids = inputs["input_ids"].to(model.model.device)
            attention_mask = inputs["attention_mask"].to(model.model.device)

            seq_len = int(attention_mask.sum().item())

            try:
                with torch.no_grad():
                    outputs = model.model(input_ids, attention_mask=attention_mask, output_attentions=True)
                attentions = outputs.attentions
                if attentions is None:
                    continue

                last_real_pos = seq_len - 1
                per_layer = []
                for a in attentions:
                    head_attn = a[0, :, last_real_pos, :seq_len].cpu()
                    per_layer.append(head_attn)
                all_attns.append(per_layer)
            except Exception as e:
                logger.debug("attention_extraction_failed", text=text[:50], error=str(e))
                continue

        if not all_attns:
            return []

        n_layers = len(all_attns[0])
        result = []
        for layer_idx in range(n_layers):
            layer_tensors = [a[layer_idx] for a in all_attns if layer_idx < len(a)]
            if not layer_tensors:
                continue
            max_seq = max(t.shape[-1] for t in layer_tensors)
            padded = []
            for t in layer_tensors:
                if t.shape[-1] < max_seq:
                    pad = torch.zeros(t.shape[0], max_seq - t.shape[-1])
                    t = torch.cat([t, pad], dim=-1)
                padded.append(t)
            avg = torch.stack(padded).mean(dim=0)
            result.append(avg)
        return result
