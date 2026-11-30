"""Runtime initialization for dl-labs: device selection, random seeds and PyTorch settings.

Importing this module has no side effects: it does not seed random number
generators, change thread or determinism settings, or create a CUDA context.
State changes happen only when ``set_random_seed()`` or ``configure_runtime()``
are called. Those changes are intentional and affect the whole Python process.

Typical use::

    from src.config_loader import load_config
    from src.runtime import configure_runtime

    config = load_config()
    device = configure_runtime(config)
"""

from __future__ import annotations

import os
import random
import warnings
from typing import Any, Callable

import numpy as np
import torch

from src.config_loader import MAX_RANDOM_SEED, SUPPORTED_DEVICES, validate_config

# NVIDIA cuBLAS workspace settings used for bit-wise reproducibility when several
# CUDA streams run concurrently. The variable must be set before the Python or
# Jupyter process starts; this module only reads it and never sets it.
CUBLAS_ENV_VAR = "CUBLAS_WORKSPACE_CONFIG"
CUBLAS_DETERMINISTIC_VALUES = (":4096:8", ":16:8")

# Display values used by query_gpu_diagnostics().
GPU_NOT_AVAILABLE = "Not available"
GPU_NOT_QUERIED = "Not queried (CPU selected)"

# Errors a CUDA query raises because of the GPU, driver or CUDA libraries.
# DeferredCudaCallError is not a subclass of RuntimeError.
_GPU_QUERY_ERRORS = (RuntimeError, torch.cuda.DeferredCudaCallError)


class RuntimeConfigurationError(RuntimeError):
    """Raised when the requested runtime settings cannot be applied."""


def resolve_device(device_policy: str) -> torch.device:
    """Turn a device policy into the device to execute on.

    * ``auto``: CUDA when available, otherwise CPU.
    * ``cpu``: always CPU, even when CUDA is available.
    * ``cuda``: CUDA is required; there is no silent CPU fallback.

    This checks availability only; it does not prove that GPU computation works.
    The Docker variable ``DL_LABS_ACCELERATOR`` describes the installed PyTorch
    build and is deliberately ignored here.

    Raises:
        RuntimeConfigurationError: For an unknown policy, or for ``cuda`` when
            CUDA is not available.
    """
    if not isinstance(device_policy, str) or device_policy not in SUPPORTED_DEVICES:
        raise RuntimeConfigurationError(
            f"Unknown device policy {device_policy!r}. Supported: {', '.join(SUPPORTED_DEVICES)}."
        )
    if device_policy == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if device_policy == "auto":
        return torch.device("cpu")
    raise RuntimeConfigurationError(_cuda_unavailable_message())


def _cuda_unavailable_message() -> str:
    if torch.version.cuda is None:
        cause = (
            f"The installed PyTorch ({torch.__version__}) is a CPU-only build. Install the CUDA "
            "profile (uv sync --locked --extra cuda) or use the dl-lab-cuda Docker service."
        )
    else:
        cause = (
            f"The installed PyTorch ({torch.__version__}) is built for CUDA {torch.version.cuda}, "
            "but no usable GPU was found. Check the NVIDIA GPU and driver (nvidia-smi); in Docker, "
            "use the dl-lab-cuda service so that the GPU is passed through."
        )
    return (
        "runtime.device is 'cuda' but CUDA is not available.\n"
        f"{cause}\n"
        "To run on CPU instead, set runtime.device to 'auto' or 'cpu' in config/settings.yaml. "
        "No silent CPU fallback is applied for 'cuda'."
    )


def _optional_gpu_query(label: str, query: Callable[[], Any]) -> Any:
    """Run one informational GPU query; on a GPU error, warn and return None."""
    try:
        return query()
    except _GPU_QUERY_ERRORS as error:
        detail = (str(error).strip().splitlines() or ["no message"])[0]
        warnings.warn(
            f"Optional GPU diagnostic '{label}' failed and is reported as not available: "
            f"{type(error).__name__}: {detail}",
            RuntimeWarning,
            stacklevel=3,
        )
        return None


def query_gpu_diagnostics(device: torch.device) -> dict[str, Any]:
    """Collect optional GPU information for display, given the already selected device.

    The result is informational only: it never selects or changes the device and
    it is not evidence that GPU computation works.

    * CUDA availability and the device count are queried for every selection.
    * Per-GPU details (name, memory, compute capability, cuDNN version) are
      queried only when ``device`` is CUDA, because those queries initialize
      PyTorch's CUDA state. With a CPU selection they are ``GPU_NOT_QUERIED``.
    * A query that fails with a GPU error is reported as ``GPU_NOT_AVAILABLE``
      with a ``RuntimeWarning``. Other exceptions (programming errors) propagate.
      Failures of real computation are not handled here.

    Returns:
        A dictionary with ``cuda_available`` (``True``, ``False``, or ``None`` if
        it could not be queried), ``cuda_device_count``, ``gpu_name``,
        ``gpu_memory``, ``compute_capability`` and ``cudnn_version``.
    """
    report: dict[str, Any] = {
        "cuda_available": None,
        "cuda_device_count": GPU_NOT_AVAILABLE,
        "gpu_name": GPU_NOT_AVAILABLE,
        "gpu_memory": GPU_NOT_AVAILABLE,
        "compute_capability": GPU_NOT_AVAILABLE,
        "cudnn_version": GPU_NOT_AVAILABLE,
    }
    available = _optional_gpu_query("CUDA availability", torch.cuda.is_available)
    report["cuda_available"] = available
    if available is False:
        report["cuda_device_count"] = 0
    if available is not True:
        return report

    count = _optional_gpu_query("CUDA device count", torch.cuda.device_count)
    if count is not None:
        report["cuda_device_count"] = count
    if device.type != "cuda":
        for field in ("gpu_name", "gpu_memory", "compute_capability", "cudnn_version"):
            report[field] = GPU_NOT_QUERIED
        return report

    index = _optional_gpu_query("current CUDA device", torch.cuda.current_device)
    if index is not None:
        properties = _optional_gpu_query("GPU properties", lambda: torch.cuda.get_device_properties(index))
        if properties is not None:
            report["gpu_name"] = properties.name
            report["gpu_memory"] = f"{properties.total_memory / 1024**3:.2f} GiB"
        capability = _optional_gpu_query("compute capability", lambda: torch.cuda.get_device_capability(index))
        if capability is not None:
            report["compute_capability"] = ".".join(map(str, capability))
    cudnn_version = _optional_gpu_query(
        "cuDNN version",
        lambda: torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    )
    if cudnn_version is not None:
        report["cudnn_version"] = str(cudnn_version)
    return report


def set_random_seed(seed: int) -> None:
    """Seed the global random number generators of Python, NumPy and PyTorch.

    ``torch.manual_seed`` covers the CPU generator and every CUDA device (applied
    when CUDA is first used), so no separate CUDA seeding call is needed.

    Not covered: independent generators such as ``np.random.default_rng()`` or
    ``torch.Generator()``, which need their own explicit seed, and
    ``PYTHONHASHSEED``, which cannot change in an already running interpreter.
    A seed alone does not guarantee identical results across hardware, platforms
    or library versions.

    Raises:
        RuntimeConfigurationError: If ``seed`` is not an ``int`` between 0 and
            ``2**32 - 1``. Booleans are rejected.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_RANDOM_SEED:
        raise RuntimeConfigurationError(
            f"Invalid random seed {seed!r}: expected an integer between 0 and {MAX_RANDOM_SEED}."
        )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _check_deterministic_prerequisites(deterministic: bool, device: torch.device) -> None:
    """Warn about reproducibility conditions that cannot be fixed from inside the process."""
    if not deterministic or device.type != "cuda":
        return
    if os.environ.get(CUBLAS_ENV_VAR) not in CUBLAS_DETERMINISTIC_VALUES:
        warnings.warn(
            f"Deterministic algorithms are requested on CUDA, but {CUBLAS_ENV_VAR} is not set to "
            f"one of {', '.join(CUBLAS_DETERMINISTIC_VALUES)}. NVIDIA does not guarantee bit-wise "
            "reproducible cuBLAS results when several CUDA streams are active. To follow that "
            "guidance, set the variable before starting Python or JupyterLab. Setting it after "
            "CUDA has been used in this process is not a reliable fix.",
            RuntimeWarning,
            stacklevel=3,
        )


def configure_runtime(config: dict[str, Any]) -> torch.device:
    """Apply the runtime settings of a configuration and return the selected device.

    Steps, in order: validate the configuration, resolve the device, check
    deterministic prerequisites, set the PyTorch intra-op CPU thread count, apply
    the deterministic algorithm policy and seed the random number generators.
    Errors in the first two steps leave the process state unchanged.

    ``deterministic: true`` makes PyTorch use deterministic algorithms, and an
    operation without one raises ``RuntimeError`` when it runs. ``false`` does
    not enforce them; it does not make operations nondeterministic. Deterministic
    algorithms may be slower and depend on the operation, platform and version.

    Only PyTorch intra-op threads are configured. OpenMP/BLAS variables,
    Scikit-learn thread pools, inter-op threads and DataLoader workers are not
    managed here. Call this before running computations. The configuration
    dictionary is not modified.

    Raises:
        ConfigurationError: If the configuration is invalid.
        RuntimeConfigurationError: If the requested device is not available.
    """
    validate_config(config)
    runtime = config["runtime"]
    device = resolve_device(runtime["device"])
    _check_deterministic_prerequisites(runtime["deterministic"], device)
    torch.set_num_threads(runtime["num_threads"])
    torch.use_deterministic_algorithms(runtime["deterministic"])
    set_random_seed(config["random_seed"])
    return device
