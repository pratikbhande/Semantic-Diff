import time
import os
import json
from dataclasses import dataclass
from typing import Tuple, Any
import gc
import structlog

logger = structlog.get_logger()


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    model_id: str
    is_adapter: bool
    base_model_id: str
    param_count: int
    load_time_seconds: float
    model_path: str | None = None


def _resolve_hf_cache_path(model_id: str) -> str | None:
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(model_id, local_files_only=True)
        return path
    except Exception:
        pass
    try:
        from transformers.utils import TRANSFORMERS_CACHE
        from pathlib import Path
        cache_dir = Path(TRANSFORMERS_CACHE)
        candidates = [
            cache_dir / f"models--{model_id.replace('/', '--')}",
        ]
        for c in candidates:
            snapshot_dir = c / "snapshots"
            if snapshot_dir.exists():
                snapshots = sorted(snapshot_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
                if snapshots:
                    return str(snapshots[0])
    except Exception:
        pass
    return None


class ModelLoader:
    def load(self, model_spec: str, device: str = "cpu") -> LoadedModel:
        start_time = time.time()

        if model_spec == "mock":
            from tests.fixtures.mock_model import MockModel, MockTokenizer
            model = MockModel()
            tokenizer = MockTokenizer()
            return LoadedModel(
                model=model,
                tokenizer=tokenizer,
                model_id="mock",
                is_adapter=False,
                base_model_id="mock",
                param_count=sum(p.numel() for p in model.parameters()),
                load_time_seconds=time.time() - start_time,
                model_path=None,
            )

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        is_adapter = False
        base_model_id = model_spec
        adapter_path = None
        model_path = model_spec if os.path.isdir(model_spec) else None

        if os.path.exists(model_spec) and os.path.exists(os.path.join(model_spec, "adapter_config.json")):
            is_adapter = True
            adapter_path = model_spec
            with open(os.path.join(model_spec, "adapter_config.json")) as f:
                adapter_config = json.load(f)
            base_model_id = adapter_config.get("base_model_name_or_path")
            if not base_model_id:
                raise ValueError(f"Could not find base_model_name_or_path in {model_spec}/adapter_config.json")

        load_kwargs = {"low_cpu_mem_usage": True}

        if device == "cpu":
            load_kwargs["device_map"] = "cpu"
            load_kwargs["torch_dtype"] = torch.float32
        elif device in ("cuda", "auto"):
            load_kwargs["device_map"] = "auto"
            load_kwargs["torch_dtype"] = torch.float16
            if _has_bitsandbytes():
                from transformers import BitsAndBytesConfig
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
        else:
            load_kwargs["device_map"] = device
            load_kwargs["torch_dtype"] = torch.float16

        logger.info("loading_model", model_id=base_model_id, device=device)
        model = AutoModelForCausalLM.from_pretrained(base_model_id, **load_kwargs)

        tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        if not tokenizer.pad_token:
            tokenizer.pad_token = tokenizer.eos_token
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        if is_adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path)
            logger.info("loaded_adapter", adapter_path=adapter_path)

        param_count = sum(p.numel() for p in model.parameters())

        if model_path is None:
            model_path = _resolve_hf_cache_path(base_model_id)

        logger.info("model_loaded", model_id=model_spec, params=param_count,
                     device=str(model.device), time=f"{time.time() - start_time:.1f}s")

        return LoadedModel(
            model=model,
            tokenizer=tokenizer,
            model_id=model_spec,
            is_adapter=is_adapter,
            base_model_id=base_model_id,
            param_count=param_count,
            load_time_seconds=time.time() - start_time,
            model_path=model_path,
        )

    def load_pair(self, base_spec: str, finetuned_spec: str, device: str = "cpu") -> Tuple[LoadedModel, LoadedModel]:
        base_model = self.load(base_spec, device=device)
        finetuned_model = self.load(finetuned_spec, device=device)
        return base_model, finetuned_model


def _has_bitsandbytes() -> bool:
    try:
        import bitsandbytes
        return True
    except ImportError:
        return False
