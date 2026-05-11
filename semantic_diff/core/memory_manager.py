from dataclasses import dataclass
from enum import Enum

import psutil


class MemoryStrategy(Enum):
    DUAL_LOAD = "dual"
    SEQUENTIAL = "sequential"
    STREAM = "stream"
    ADAPTER_ONLY = "adapter"


@dataclass
class SystemMemoryInfo:
    ram_gb: float
    vram_gb: float
    has_cuda: bool
    has_mps: bool


class MemoryManager:
    def detect(self) -> SystemMemoryInfo:
        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        vram_gb = 0.0
        has_cuda = False
        has_mps = False
        try:
            import torch
            if torch.cuda.is_available():
                has_cuda = True
                vram_gb = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                has_mps = True
        except ImportError:
            pass
        return SystemMemoryInfo(ram_gb=ram_gb, vram_gb=vram_gb, has_cuda=has_cuda, has_mps=has_mps)

    def select_strategy(
        self,
        model_size_gb: float,
        is_adapter: bool,
        force_strategy: str | None = None,
    ) -> MemoryStrategy:
        if force_strategy:
            return MemoryStrategy(force_strategy)

        if is_adapter:
            return MemoryStrategy.ADAPTER_ONLY

        info = self.detect()
        available = info.vram_gb if info.has_cuda else info.ram_gb

        if 2 * model_size_gb < 0.6 * available:
            return MemoryStrategy.DUAL_LOAD
        elif model_size_gb < 0.7 * available:
            return MemoryStrategy.SEQUENTIAL
        else:
            return MemoryStrategy.STREAM
