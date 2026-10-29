from pathlib import Path


def test_gpu_memory_wait_is_cross_platform():
    source = Path("cuosqp/gpu/memory.cu").read_text(encoding="utf-8")

    assert "nanosleep" not in source
    assert "sleep_for" in source
