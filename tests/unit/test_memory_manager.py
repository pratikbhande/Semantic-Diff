from semantic_diff.core.memory_manager import MemoryManager, MemoryStrategy


def test_strategy_enum():
    assert MemoryStrategy.DUAL_LOAD.value == "dual"
    assert MemoryStrategy.SEQUENTIAL.value == "sequential"
    assert MemoryStrategy.STREAM.value == "stream"
    assert MemoryStrategy.ADAPTER_ONLY.value == "adapter"


def test_detect_available_memory():
    mm = MemoryManager()
    info = mm.detect()
    assert info.ram_gb > 0
    assert isinstance(info.vram_gb, float)


def test_select_strategy_small_model():
    mm = MemoryManager()
    strategy = mm.select_strategy(model_size_gb=0.001, is_adapter=False, force_strategy=None)
    assert strategy == MemoryStrategy.DUAL_LOAD


def test_select_strategy_adapter():
    mm = MemoryManager()
    strategy = mm.select_strategy(model_size_gb=0.001, is_adapter=True, force_strategy=None)
    assert strategy == MemoryStrategy.ADAPTER_ONLY


def test_force_strategy():
    mm = MemoryManager()
    strategy = mm.select_strategy(model_size_gb=100.0, is_adapter=False, force_strategy="sequential")
    assert strategy == MemoryStrategy.SEQUENTIAL
