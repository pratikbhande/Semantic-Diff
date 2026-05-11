import time
import torch
import structlog

from semantic_diff.types import AnalyzerResult, ActivationResult
from semantic_diff.core.model_loader import LoadedModel
from semantic_diff.calibration.prompts import get_calibration_prompts

logger = structlog.get_logger()


def compute_linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    X = X.float()
    Y = Y.float()
    X = X - X.mean(dim=0)
    Y = Y - Y.mean(dim=0)

    hsic_xy = torch.norm(Y.T @ X, p="fro").item() ** 2
    hsic_xx = torch.norm(X.T @ X, p="fro").item() ** 2
    hsic_yy = torch.norm(Y.T @ Y, p="fro").item() ** 2

    denom = (hsic_xx * hsic_yy) ** 0.5
    if denom < 1e-10:
        return 0.0
    return hsic_xy / denom


def _last_real_token_hidden(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    seq_lengths = attention_mask.sum(dim=1) - 1
    batch_idx = torch.arange(hidden_state.shape[0], device=hidden_state.device)
    return hidden_state[batch_idx, seq_lengths.long()].cpu()


class ActivationFingerprinter:
    def analyze(
        self,
        base_model: LoadedModel,
        finetuned_model: LoadedModel,
        num_inputs: int = 50,
        calibration_set: str = "default",
    ) -> AnalyzerResult:
        start = time.time()
        prompts = get_calibration_prompts(calibration_set)
        texts = [p.text for p in prompts[:num_inputs]]

        try:
            base_hidden = self._collect_hidden_states(base_model, texts)
            ft_hidden = self._collect_hidden_states(finetuned_model, texts)
        except Exception as e:
            logger.warning("activation_fingerprinter_failed", error=str(e))
            return AnalyzerResult(
                analyzer_name="activation_fingerprinter", status="skipped",
                runtime_seconds=time.time() - start, data={"error": str(e)},
            )

        if not base_hidden or not ft_hidden:
            return AnalyzerResult(
                analyzer_name="activation_fingerprinter", status="skipped",
                runtime_seconds=time.time() - start, data={"error": "Could not extract hidden states"},
            )

        n_layers = min(len(base_hidden), len(ft_hidden))
        cka_by_layer = []
        drift_mag = []
        drift_dir = []

        for layer_idx in range(n_layers):
            bh = base_hidden[layer_idx]
            fh = ft_hidden[layer_idx]
            n = min(bh.shape[0], fh.shape[0])
            bh, fh = bh[:n], fh[:n]

            cka = compute_linear_cka(bh, fh)
            cka_by_layer.append(cka)

            diff = (fh - bh).mean(dim=0)
            drift_mag.append(torch.norm(diff).item())
            drift_dir.append(diff[:5].tolist())

        result = ActivationResult(
            cka_by_layer=cka_by_layer,
            drift_magnitude_by_layer=drift_mag,
            drift_direction_by_layer=drift_dir,
            num_inputs=len(texts),
        )

        return AnalyzerResult(
            analyzer_name="activation_fingerprinter", status="completed",
            runtime_seconds=time.time() - start, data=result.__dict__,
        )

    def _collect_hidden_states(self, model: LoadedModel, texts: list[str]) -> list[torch.Tensor]:
        all_hidden: list[list[torch.Tensor]] = []
        for text in texts:
            inputs = model.tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=False)
            input_ids = inputs["input_ids"].to(model.model.device)
            attention_mask = inputs["attention_mask"].to(model.model.device)
            try:
                with torch.no_grad():
                    outputs = model.model(input_ids, attention_mask=attention_mask, output_hidden_states=True)
                hidden_states = outputs.hidden_states
                if hidden_states is None:
                    continue
                per_layer = []
                for hs in hidden_states:
                    token_repr = _last_real_token_hidden(hs, attention_mask)
                    per_layer.append(token_repr.squeeze(0))
                all_hidden.append(per_layer)
            except Exception as e:
                logger.debug("hidden_state_extraction_failed", text=text[:50], error=str(e))
                continue

        if not all_hidden:
            return []

        n_layers = len(all_hidden[0])
        result = []
        for layer_idx in range(n_layers):
            layer_tensors = [a[layer_idx] for a in all_hidden if layer_idx < len(a)]
            if not layer_tensors:
                continue
            stacked = torch.stack(layer_tensors)
            result.append(stacked)
        return result
