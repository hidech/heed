"""Tests for the NVIDIA/CUDA path: compute-type pick and measured tier costs.

Runs anywhere (no GPU needed): `python packages/transcription/test_cuda_policy.py` or pytest.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import engines  # noqa: E402
from capability import Capabilities  # noqa: E402
import policy  # noqa: E402

TURING_ALL = {"float32", "int8", "int8_float32", "int8_float16", "float16", "int16"}
PASCAL = {"float32", "int8", "int8_float32"}


def test_no_tensor_core_gpus_get_int8_float16():
    for name in ["NVIDIA GeForce GTX 1650", "GeForce GTX 1660 SUPER", "NVIDIA GeForce MX450"]:
        assert engines.cuda_compute_type(name, TURING_ALL) == "int8_float16", name


def test_tensor_core_gpus_keep_float16():
    for name in ["NVIDIA GeForce RTX 2080", "NVIDIA GeForce RTX 4090", "Tesla T4", "NVIDIA A100"]:
        assert engines.cuda_compute_type(name, TURING_ALL) == "float16", name


def test_pre_volta_without_float16_falls_back():
    assert engines.cuda_compute_type("NVIDIA GeForce GTX 1080", PASCAL) == "int8"


def test_env_override_wins():
    os.environ["HEED_CUDA_COMPUTE_TYPE"] = "float32"
    try:
        assert engines.cuda_compute_type("NVIDIA GeForce GTX 1650", TURING_ALL) == "float32"
    finally:
        del os.environ["HEED_CUDA_COMPUTE_TYPE"]


def _gtx1650(small_rtf):
    return Capabilities(
        os="linux", arch="x86_64", cpu_count=12, total_ram_mb=16000, accelerator="cuda",
        gpu_name="NVIDIA GeForce GTX 1650", total_vram_mb=3900, engine="ctranslate2",
        bench_model="small", rtf=small_rtf, bench_ms=1000, measured=True, fingerprint="t",
    )


def test_cuda_estimates_match_measured_gtx1650():
    caps = _gtx1650(18.4)  # measured small, int8_float16
    measured = {"tiny": 58.3, "base": 44.2, "medium": 7.2, "large-v3": 4.7}
    for tier, real in measured.items():
        est = caps.estimated_rtf(tier)
        assert abs(est - real) / real < 0.05, (tier, est, real)


def test_gtx1650_plan_runs_small_final_and_live():
    p = policy.plan(_gtx1650(18.4))
    assert (p.final_model, p.live_model) == ("small", "small"), p.reason


if __name__ == "__main__":
    n = 0
    for k, fn in sorted(globals().items()):
        if k.startswith("test_") and callable(fn):
            fn()
            n += 1
            print(f"ok  {k}")
    print(f"{n} passed")
