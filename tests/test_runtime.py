"""Behavioral tests for src/runtime.py.

Device-policy tests replace ``torch.cuda.is_available`` so they run on any
machine; they test the selection policy only and are NOT evidence that GPU
computation works. Process-global state (RNGs, threads, determinism) is
restored after every test. No dataset is used.
"""

from __future__ import annotations

import copy
import os
import random
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import MAX_RANDOM_SEED, ConfigurationError, load_config  # noqa: E402
from src.runtime import (  # noqa: E402
    CUBLAS_ENV_VAR,
    GPU_NOT_AVAILABLE,
    GPU_NOT_QUERIED,
    RuntimeConfigurationError,
    configure_runtime,
    query_gpu_diagnostics,
    resolve_device,
    set_random_seed,
)

# Deliberately different from the configured thread count, so changes are visible.
SENTINEL_THREADS = 3


@pytest.fixture(autouse=True)
def restore_process_state():
    """Isolate tests from each other: restore RNG, thread and determinism state."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    threads = torch.get_num_threads()
    determinism_mode = torch.get_deterministic_debug_mode()
    yield
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch_state)
    if cuda_states is not None:
        torch.cuda.set_rng_state_all(cuda_states)
    torch.set_num_threads(threads)
    torch.set_deterministic_debug_mode(determinism_mode)


@pytest.fixture
def cpu_config() -> dict:
    config = load_config()
    config["runtime"]["device"] = "cpu"
    return config


def fake_cuda(monkeypatch, available: bool) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)


def snapshot_state() -> tuple:
    return (
        random.getstate(),
        np.random.get_state()[1].tolist(),
        np.random.get_state()[2],
        torch.get_rng_state().tolist(),
        torch.get_num_threads(),
        torch.get_deterministic_debug_mode(),
    )


def run_isolated(script: str) -> subprocess.CompletedProcess:
    """Run code in a fresh interpreter with the project root on sys.path."""
    prelude = f"import sys\nsys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
    return subprocess.run(
        [sys.executable, "-c", prelude + textwrap.dedent(script)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


# ---------------------------------------------------------------------------
# Import behavior
# ---------------------------------------------------------------------------


def test_import_has_no_runtime_side_effects():
    result = run_isolated(
        f"""
        import random
        import numpy as np
        import torch

        torch.set_num_threads({SENTINEL_THREADS})
        before = (random.getstate(), np.random.get_state()[1].tolist(), torch.get_rng_state().tolist(),
                  torch.initial_seed(), torch.get_deterministic_debug_mode())

        import src.runtime  # noqa: F401

        after = (random.getstate(), np.random.get_state()[1].tolist(), torch.get_rng_state().tolist(),
                 torch.initial_seed(), torch.get_deterministic_debug_mode())
        assert before == after, "import changed RNG or determinism state"
        assert torch.get_num_threads() == {SENTINEL_THREADS}, "import changed the thread count"
        assert not torch.cuda.is_initialized(), "import created a CUDA context"
        print("OK")
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# Device resolution (availability is mocked)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("policy", "cuda_available", "expected"),
    [
        ("auto", True, "cuda"),
        ("auto", False, "cpu"),
        ("cpu", True, "cpu"),
        ("cpu", False, "cpu"),
        ("cuda", True, "cuda"),
    ],
)
def test_device_policy(monkeypatch, policy, cuda_available, expected):
    fake_cuda(monkeypatch, cuda_available)
    assert resolve_device(policy) == torch.device(expected)


@pytest.mark.parametrize(
    ("build_cuda_version", "cause"),
    [(None, "CPU-only build"), ("12.6", "built for CUDA 12.6")],
)
def test_explicit_cuda_without_cuda_raises_actionable_error(monkeypatch, build_cuda_version, cause):
    fake_cuda(monkeypatch, False)
    monkeypatch.setattr(torch.version, "cuda", build_cuda_version)

    with pytest.raises(RuntimeConfigurationError) as error:
        resolve_device("cuda")

    message = str(error.value)
    assert "CUDA is not available" in message
    assert cause in message
    assert "'auto' or 'cpu'" in message and "No silent CPU fallback" in message


@pytest.mark.parametrize("policy", ["gpu", "CUDA", "cuda:0", "mps", "", None, 0, torch.device("cpu")])
def test_unknown_device_policy_is_rejected(policy):
    with pytest.raises(RuntimeConfigurationError, match="Unknown device policy"):
        resolve_device(policy)


def test_docker_accelerator_variable_does_not_select_the_device(monkeypatch):
    fake_cuda(monkeypatch, False)
    monkeypatch.setenv("DL_LABS_ACCELERATOR", "cuda")
    assert resolve_device("auto") == torch.device("cpu")


# ---------------------------------------------------------------------------
# CPU isolation and optional GPU diagnostics (GPU queries are simulated)
# ---------------------------------------------------------------------------

# Queries that initialize PyTorch's CUDA state: never needed for a CPU selection.
METADATA_QUERIES = {
    "current_device": (torch.cuda, "current_device"),
    "get_device_properties": (torch.cuda, "get_device_properties"),
    "get_device_capability": (torch.cuda, "get_device_capability"),
    "cudnn_version": (torch.backends.cudnn, "version"),
}
OTHER_QUERIES = {
    "is_available": (torch.cuda, "is_available"),
    "device_count": (torch.cuda, "device_count"),
    "cudnn_is_available": (torch.backends.cudnn, "is_available"),
}
MOCK_GPU_REPORT = {
    "cuda_available": True,
    "cuda_device_count": 1,
    "gpu_name": "Mock GPU",
    "gpu_memory": "6.00 GiB",
    "compute_capability": "8.9",
    "cudnn_version": "91002",
}
PER_GPU_FIELDS = ("gpu_name", "gpu_memory", "compute_capability", "cudnn_version")


def mock_gpu(monkeypatch, available: bool = True) -> None:
    fake_cuda(monkeypatch, available)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda index: SimpleNamespace(name="Mock GPU", total_memory=6 * 1024**3),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (8, 9))
    monkeypatch.setattr(torch.backends.cudnn, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 91002)


def make_query_fail(monkeypatch, query: tuple, error: BaseException) -> None:
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(*query, fail)


def forbid_metadata_queries(monkeypatch) -> None:
    # AssertionError is not a GPU error, so a call would propagate and fail the test.
    for query in METADATA_QUERIES.values():
        make_query_fail(monkeypatch, query, AssertionError("metadata must not be queried"))


def test_selected_cuda_reports_gpu_details_without_warnings(monkeypatch):
    mock_gpu(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert query_gpu_diagnostics(torch.device("cuda")) == MOCK_GPU_REPORT


def test_cpu_selection_never_queries_per_gpu_metadata(monkeypatch):
    mock_gpu(monkeypatch)
    forbid_metadata_queries(monkeypatch)

    report = query_gpu_diagnostics(torch.device("cpu"))

    assert report["cuda_available"] is True  # availability stays distinct from the selection
    assert report["cuda_device_count"] == 1
    assert {report[field] for field in PER_GPU_FIELDS} == {GPU_NOT_QUERIED}


def test_diagnostics_without_cuda(monkeypatch):
    mock_gpu(monkeypatch, available=False)
    forbid_metadata_queries(monkeypatch)

    report = query_gpu_diagnostics(torch.device("cpu"))

    assert report["cuda_available"] is False and report["cuda_device_count"] == 0
    assert {report[field] for field in PER_GPU_FIELDS} == {GPU_NOT_AVAILABLE}


@pytest.mark.parametrize(
    "error",
    [RuntimeError("broken driver"), torch.cuda.DeferredCudaCallError("deferred CUDA failure")],
    ids=["runtime-error", "deferred-cuda-error"],
)
def test_explicit_cpu_works_when_every_gpu_query_fails(monkeypatch, cpu_config, error):
    for query in [*METADATA_QUERIES.values(), *OTHER_QUERIES.values()]:
        make_query_fail(monkeypatch, query, error)

    device = configure_runtime(cpu_config)
    with pytest.warns(RuntimeWarning, match="Optional GPU diagnostic 'CUDA availability' failed"):
        report = query_gpu_diagnostics(device)

    assert device == resolve_device("cpu") == torch.device("cpu")
    assert report["cuda_available"] is None  # unknown is not reported as False
    assert report["cuda_device_count"] == GPU_NOT_AVAILABLE
    assert {report[field] for field in PER_GPU_FIELDS} == {GPU_NOT_AVAILABLE}


def test_device_count_failure_does_not_affect_cpu_selection(monkeypatch):
    mock_gpu(monkeypatch)
    make_query_fail(monkeypatch, OTHER_QUERIES["device_count"], RuntimeError("NVML failure"))

    with pytest.warns(RuntimeWarning, match="'CUDA device count' failed.*NVML failure"):
        report = query_gpu_diagnostics(torch.device("cpu"))

    assert report["cuda_device_count"] == GPU_NOT_AVAILABLE and report["cuda_available"] is True


@pytest.mark.parametrize(
    ("failing_query", "unavailable_fields"),
    [
        ("current_device", {"gpu_name", "gpu_memory", "compute_capability"}),
        ("get_device_properties", {"gpu_name", "gpu_memory"}),
        ("get_device_capability", {"compute_capability"}),
        ("cudnn_version", {"cudnn_version"}),
    ],
)
@pytest.mark.parametrize("error_type", [RuntimeError, torch.cuda.DeferredCudaCallError])
def test_metadata_failure_with_cuda_selected_only_hides_that_information(
    monkeypatch, failing_query, unavailable_fields, error_type
):
    mock_gpu(monkeypatch)
    make_query_fail(monkeypatch, METADATA_QUERIES[failing_query], error_type("simulated failure"))
    device = torch.device("cuda")

    with pytest.warns(RuntimeWarning, match="Optional GPU diagnostic .* failed"):
        report = query_gpu_diagnostics(device)

    expected = {**MOCK_GPU_REPORT, **dict.fromkeys(unavailable_fields, GPU_NOT_AVAILABLE)}
    assert report == expected
    assert device == torch.device("cuda")  # no fallback decision is made here


@pytest.mark.parametrize("error_type", [TypeError, AttributeError, ValueError, AssertionError, KeyError])
@pytest.mark.parametrize("failing_query", ["is_available", "get_device_properties"])
def test_programming_errors_are_not_hidden(monkeypatch, failing_query, error_type):
    mock_gpu(monkeypatch)
    query = {**METADATA_QUERIES, **OTHER_QUERIES}[failing_query]
    make_query_fail(monkeypatch, query, error_type("bug"))

    with pytest.raises(error_type, match="bug"):
        query_gpu_diagnostics(torch.device("cuda"))


def test_cpu_runtime_never_initializes_cuda():
    # No mocks: meaningful on a CUDA machine, where metadata queries would initialize CUDA.
    result = run_isolated(
        """
        import torch
        from src.config_loader import load_config
        from src.runtime import configure_runtime, query_gpu_diagnostics

        config = load_config()
        config["runtime"]["device"] = "cpu"
        device = configure_runtime(config)
        query_gpu_diagnostics(device)
        product = torch.ones(2, 2, device=device) @ torch.ones(2, 2, device=device)
        assert device.type == "cpu" and product.device.type == "cpu"
        assert not torch.cuda.is_initialized(), "a CPU run initialized CUDA"
        print("OK")
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# Random seed management
# ---------------------------------------------------------------------------

DRAWS = {
    "python": lambda: [random.random() for _ in range(5)],
    "numpy": lambda: np.random.rand(5).tolist(),
    "torch-cpu": lambda: torch.rand(5).tolist(),
}


@pytest.mark.parametrize("draw", DRAWS.values(), ids=DRAWS.keys())
def test_same_seed_repeats_and_different_seed_changes_the_sequence(draw):
    set_random_seed(42)
    first = draw()
    advanced = draw()  # the generator state moves on
    set_random_seed(42)
    repeated = draw()
    set_random_seed(43)
    other = draw()

    assert first == repeated
    assert first != advanced
    assert first != other


@pytest.mark.parametrize("seed", [0, 42, MAX_RANDOM_SEED])
def test_seed_range_boundaries_are_accepted(seed):
    set_random_seed(seed)
    assert torch.initial_seed() == seed


@pytest.mark.parametrize("seed", [-1, MAX_RANDOM_SEED + 1, True, False, 4.2, 42.0, "42", None, np.int64(42)])
def test_invalid_seed_is_rejected_without_changing_state(seed):
    set_random_seed(7)
    before = snapshot_state()

    with pytest.raises(RuntimeConfigurationError, match="Invalid random seed"):
        set_random_seed(seed)

    assert snapshot_state() == before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a real CUDA device")
def test_seed_also_covers_the_cuda_generator():
    # A fresh process: the first seed is applied before CUDA is initialized.
    result = run_isolated(
        """
        import torch
        from src.runtime import set_random_seed

        assert not torch.cuda.is_initialized()
        set_random_seed(42)
        first = torch.rand(5, device="cuda")
        set_random_seed(42)
        repeated = torch.rand(5, device="cuda")
        set_random_seed(43)
        other = torch.rand(5, device="cuda")
        assert torch.equal(first, repeated)
        assert not torch.equal(first, other)
        print("OK")
        """
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# Runtime configuration
# ---------------------------------------------------------------------------


def test_configure_runtime_applies_settings_and_returns_device(cpu_config):
    torch.set_num_threads(SENTINEL_THREADS)
    snapshot = copy.deepcopy(cpu_config)

    device = configure_runtime(cpu_config)

    assert device == torch.device("cpu")
    assert cpu_config == snapshot, "configuration must not be modified"
    assert torch.get_num_threads() == cpu_config["runtime"]["num_threads"]
    assert torch.initial_seed() == cpu_config["random_seed"]
    assert not torch.are_deterministic_algorithms_enabled()


def test_configure_runtime_seeds_all_generators(cpu_config):
    configure_runtime(cpu_config)
    after_configure = [draw() for draw in DRAWS.values()]
    set_random_seed(cpu_config["random_seed"])
    assert [draw() for draw in DRAWS.values()] == after_configure


def test_thread_count_follows_the_configuration(cpu_config):
    cpu_config["runtime"]["num_threads"] = 1
    configure_runtime(cpu_config)
    assert torch.get_num_threads() == 1


@pytest.mark.parametrize("deterministic", [True, False])
def test_deterministic_policy_is_applied_in_both_directions(cpu_config, deterministic):
    torch.use_deterministic_algorithms(not deterministic)
    cpu_config["runtime"]["deterministic"] = deterministic

    configure_runtime(cpu_config)

    assert torch.are_deterministic_algorithms_enabled() is deterministic


@pytest.mark.parametrize(
    ("device_policy", "deterministic", "env_value", "expect_warning"),
    [
        ("cuda", True, None, True),
        ("cuda", True, ":0:0", True),
        ("cuda", True, ":4096:8", False),
        ("cuda", True, ":16:8", False),
        ("cuda", False, None, False),
        ("cpu", True, None, False),
    ],
)
def test_cublas_prerequisite_warning(monkeypatch, cpu_config, device_policy, deterministic, env_value, expect_warning):
    fake_cuda(monkeypatch, True)  # policy only; no CUDA computation happens here
    if env_value is None:
        monkeypatch.delenv(CUBLAS_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(CUBLAS_ENV_VAR, env_value)
    cpu_config["runtime"].update(device=device_policy, deterministic=deterministic)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        device = configure_runtime(cpu_config)

    assert device == torch.device(device_policy)
    assert any(CUBLAS_ENV_VAR in str(w.message) for w in caught) is expect_warning
    assert os.environ.get(CUBLAS_ENV_VAR) == env_value, "the module must not set environment variables"


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("runtime", "device", "gpu"),
        ("runtime", "num_threads", 0),
        ("runtime", "deterministic", "false"),
        (None, "random_seed", -1),
        (None, "random_seed", True),
    ],
)
def test_invalid_configuration_is_rejected_without_changing_state(cpu_config, section, key, value):
    target = cpu_config if section is None else cpu_config[section]
    target[key] = value
    torch.set_num_threads(SENTINEL_THREADS)
    torch.use_deterministic_algorithms(True)
    before = snapshot_state()

    with pytest.raises(ConfigurationError, match=key):
        configure_runtime(cpu_config)

    assert snapshot_state() == before


def test_unavailable_explicit_cuda_raises_before_any_runtime_change(monkeypatch, cpu_config):
    fake_cuda(monkeypatch, False)
    cpu_config["runtime"]["device"] = "cuda"
    torch.set_num_threads(SENTINEL_THREADS)
    torch.use_deterministic_algorithms(True)
    before = snapshot_state()

    with pytest.raises(RuntimeConfigurationError, match="CUDA is not available"):
        configure_runtime(cpu_config)

    assert snapshot_state() == before
