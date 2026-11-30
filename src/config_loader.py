"""Load, validate and resolve the central dl-labs configuration.

The configuration lives in ``config/settings.yaml`` and is the single source of
truth for project settings. This module only reads and checks that file:

* it never imports PyTorch, sets random seeds, configures logging, reads
  datasets, or creates files and directories;
* every ``load_config()`` call returns a new, independent dictionary.

Typical use from a notebook or module::

    from src.config_loader import load_config, resolve_project_path

    config = load_config()
    dataset_path = resolve_project_path(config["data"]["ecommerce_shipping"])
"""

from __future__ import annotations

import math
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable

import yaml

DEFAULT_CONFIG_RELATIVE_PATH = Path("config") / "settings.yaml"

# Largest seed accepted by every library we seed (Python, NumPy, PyTorch).
MAX_RANDOM_SEED = 2**32 - 1

SUPPORTED_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
SUPPORTED_DEVICES = ("auto", "cpu", "cuda")
SUPPORTED_DTYPES = ("float32",)
SUPPORTED_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision")

# Datasets that must be registered under the top-level ``data`` section.
REQUIRED_DATASETS = ("ecommerce_shipping",)

# Tolerance for "train + validation + test ratios sum to 1".
SPLIT_RATIO_SUM_TOLERANCE = 1e-6


class ConfigurationError(ValueError):
    """Raised when the configuration file or one of its values is invalid."""


# ---------------------------------------------------------------------------
# Project root and paths
# ---------------------------------------------------------------------------


def get_project_root() -> Path:
    """Return the absolute project root directory.

    The root is derived from this file's location (``<root>/src/config_loader.py``),
    so it does not depend on the current working directory or on marker files
    such as ``.git`` or ``pyproject.toml``. Locally this is the repository
    directory; in Docker it is ``/app``.
    """
    return Path(__file__).resolve().parent.parent


def _check_relative_path(value: Any, key_path: str) -> PurePosixPath:
    """Validate a project-relative path purely syntactically.

    Both Windows and POSIX syntax are checked on every platform, so a Windows
    absolute path is rejected on Linux and a POSIX absolute path on Windows.
    """
    if isinstance(value, Path):
        value = value.as_posix()
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(
            f"Invalid configuration: {key_path} must be a non-empty relative path string."
        )
    if value.startswith(("\\\\", "//")):
        raise ConfigurationError(
            f"Invalid configuration: {key_path} must not be a UNC/network path: {value!r}."
        )
    windows_path = PureWindowsPath(value)
    if windows_path.drive or windows_path.root or PurePosixPath(value).is_absolute():
        raise ConfigurationError(
            f"Invalid configuration: {key_path} must be relative to the project root, "
            f"not absolute or drive-based: {value!r}."
        )
    if "\\" in value:
        raise ConfigurationError(
            f"Invalid configuration: {key_path} must use forward slashes: {value!r}."
        )
    path = PurePosixPath(value)
    if ".." in path.parts:
        raise ConfigurationError(
            f"Invalid configuration: {key_path} must not contain '..': {value!r}."
        )
    return path


def resolve_project_path(relative_path: str | Path) -> Path:
    """Resolve a project-relative path to an absolute path inside the project root.

    The path does not need to exist, and nothing is created. Absolute paths,
    UNC paths, drive-based paths, ``..`` segments and symlinks that resolve
    outside the project root raise ``ConfigurationError``.
    """
    relative = _check_relative_path(relative_path, "path")
    root = get_project_root()
    resolved = (root / Path(*relative.parts)).resolve()
    if not resolved.is_relative_to(root):
        raise ConfigurationError(
            f"Invalid configuration: path {str(relative_path)!r} resolves outside the "
            f"project root ({resolved})."
        )
    return resolved


# ---------------------------------------------------------------------------
# YAML loading
# ---------------------------------------------------------------------------


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys.

    PyYAML silently keeps the last value of a duplicated key. A subclass is used
    so the global ``yaml.SafeLoader`` behavior stays unchanged.
    """

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node, deep=True)
            try:
                is_duplicate = key in seen
            except TypeError:
                continue  # unhashable key: the base constructor reports it
            if is_duplicate:
                raise ConfigurationError(
                    f"Invalid configuration: duplicate key {key!r} "
                    f"at line {key_node.start_mark.line + 1}."
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Read, parse and validate the configuration file.

    Args:
        config_path: Path to a YAML file. Defaults to ``config/settings.yaml``
            under the project root.

    Returns:
        A new dictionary with the validated configuration.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ConfigurationError: If the YAML is invalid or a value fails validation.
    """
    path = Path(config_path) if config_path is not None else get_project_root() / DEFAULT_CONFIG_RELATIVE_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    text = path.read_text(encoding="utf-8-sig")
    try:
        config = yaml.load(text, Loader=_UniqueKeySafeLoader)  # noqa: S506 - safe subclass
    except yaml.YAMLError as error:
        raise ConfigurationError(f"Invalid YAML in configuration file {path}:\n{error}") from error

    if config is None:
        raise ConfigurationError(f"Configuration file is empty: {path}")
    if not isinstance(config, dict):
        raise ConfigurationError(
            f"Invalid configuration: the root of {path} must be a mapping, "
            f"got {type(config).__name__}."
        )

    validate_config(config)
    return config


# ---------------------------------------------------------------------------
# Value checks
# ---------------------------------------------------------------------------


def _fail(key_path: str, requirement: str) -> None:
    raise ConfigurationError(f"Invalid configuration: {key_path} {requirement}.")


def _section(config: dict[str, Any], key_path: str, required: tuple[str, ...]) -> None:
    """Check that ``config`` is a mapping with exactly the ``required`` keys."""
    if not isinstance(config, dict):
        _fail(key_path, "must be a mapping")
    prefix = f"{key_path}." if key_path else ""
    missing = [key for key in required if key not in config]
    if missing:
        raise ConfigurationError(
            "Invalid configuration: missing required key(s): "
            + ", ".join(prefix + key for key in missing)
            + "."
        )
    unknown = [str(key) for key in config if key not in required]
    if unknown:
        raise ConfigurationError(
            "Invalid configuration: unknown key(s): "
            + ", ".join(prefix + key for key in unknown)
            + "."
        )


def _is_int(value: Any) -> bool:
    # bool is a subclass of int; True/False are not accepted as numbers.
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (_is_int(value) or isinstance(value, float)) and math.isfinite(value)


def _check_positive_int(value: Any, key_path: str) -> None:
    if not _is_int(value) or value <= 0:
        _fail(key_path, "must be a positive integer")


def _check_non_negative_int(value: Any, key_path: str) -> None:
    if not _is_int(value) or value < 0:
        _fail(key_path, "must be a non-negative integer")


def _check_non_empty_str(value: Any, key_path: str) -> None:
    if not isinstance(value, str) or not value.strip():
        _fail(key_path, "must be a non-empty string")


def _check_bool(value: Any, key_path: str) -> None:
    if not isinstance(value, bool):
        _fail(key_path, "must be a boolean (true or false)")


def _check_choice(value: Any, key_path: str, choices: tuple[Any, ...]) -> None:
    if isinstance(value, bool) or value not in choices:
        _fail(key_path, "must be one of: " + ", ".join(map(str, choices)))


def _check_ratio(value: Any, key_path: str) -> None:
    """A finite number strictly between 0 and 1."""
    if not _is_finite_number(value) or not 0 < value < 1:
        _fail(key_path, "must be a finite number between 0 and 1 (exclusive)")


# ---------------------------------------------------------------------------
# Section validators
# ---------------------------------------------------------------------------


def _validate_global(config: dict[str, Any]) -> None:
    _check_non_empty_str(config["project_name"], "project_name")
    seed = config["random_seed"]
    if not _is_int(seed) or not 0 <= seed <= MAX_RANDOM_SEED:
        _fail("random_seed", f"must be an integer between 0 and {MAX_RANDOM_SEED}")
    _check_relative_path(config["dataset_dir"], "dataset_dir")
    _check_relative_path(config["lab_dir"], "lab_dir")
    _check_choice(config["log_level"], "log_level", SUPPORTED_LOG_LEVELS)


def _validate_runtime(runtime: Any) -> None:
    _section(runtime, "runtime", ("device", "deterministic", "dtype", "num_threads", "num_workers"))
    _check_choice(runtime["device"], "runtime.device", SUPPORTED_DEVICES)
    _check_bool(runtime["deterministic"], "runtime.deterministic")
    _check_choice(runtime["dtype"], "runtime.dtype", SUPPORTED_DTYPES)
    _check_positive_int(runtime["num_threads"], "runtime.num_threads")
    _check_non_negative_int(runtime["num_workers"], "runtime.num_workers")


def _validate_data(data: Any, dataset_dir: str) -> None:
    if not isinstance(data, dict) or not data:
        _fail("data", "must be a non-empty mapping of dataset names to paths")
    missing = [name for name in REQUIRED_DATASETS if name not in data]
    if missing:
        raise ConfigurationError(
            "Invalid configuration: missing required key(s): "
            + ", ".join(f"data.{name}" for name in missing)
            + "."
        )
    dataset_root = PurePosixPath(dataset_dir).parts
    for name, value in data.items():
        key_path = f"data.{name}"
        parts = _check_relative_path(value, key_path).parts
        if parts[: len(dataset_root)] != dataset_root or len(parts) <= len(dataset_root):
            _fail(key_path, f"must be a file path under dataset_dir ({dataset_dir!r})")


def _validate_lab01(lab: Any) -> None:
    _section(lab, "lab01", ("target", "positive_class", "split", "model", "training", "evaluation"))
    _check_non_empty_str(lab["target"], "lab01.target")
    if not _is_int(lab["positive_class"]) or lab["positive_class"] != 1:
        _fail("lab01.positive_class", "must be 1 (Late Delivery) for the current target contract")

    split = lab["split"]
    ratio_keys = ("train_ratio", "validation_ratio", "test_ratio")
    _section(split, "lab01.split", ("strategy", *ratio_keys))
    _check_choice(split["strategy"], "lab01.split.strategy", ("stratified",))
    for key in ratio_keys:
        _check_ratio(split[key], f"lab01.split.{key}")
    total = sum(split[key] for key in ratio_keys)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=SPLIT_RATIO_SUM_TOLERANCE):
        _fail("lab01.split", f"ratios must sum to 1.0 (got {total})")

    model = lab["model"]
    _section(model, "lab01.model", ("hidden_layers", "activation", "output_units"))
    hidden = model["hidden_layers"]
    if not isinstance(hidden, list) or not hidden or not all(_is_int(n) and n > 0 for n in hidden):
        _fail("lab01.model.hidden_layers", "must be a non-empty list of positive integers")
    _check_choice(model["activation"], "lab01.model.activation", ("relu",))
    if not _is_int(model["output_units"]) or model["output_units"] != 1:
        _fail("lab01.model.output_units", "must be 1 (a single logit for binary classification)")

    training = lab["training"]
    _section(training, "lab01.training", ("epochs", "batch_size", "learning_rate", "optimizer", "loss_function"))
    _check_positive_int(training["epochs"], "lab01.training.epochs")
    _check_positive_int(training["batch_size"], "lab01.training.batch_size")
    if not _is_finite_number(training["learning_rate"]) or training["learning_rate"] <= 0:
        _fail("lab01.training.learning_rate", "must be a positive finite number (e.g. 0.01 or 1.0e-2)")
    _check_choice(training["optimizer"], "lab01.training.optimizer", ("sgd",))
    _check_choice(training["loss_function"], "lab01.training.loss_function", ("bce_with_logits",))

    evaluation = lab["evaluation"]
    _section(
        evaluation,
        "lab01.evaluation",
        ("decision_threshold", "primary_metric", "metrics", "protect_test_set"),
    )
    _check_ratio(evaluation["decision_threshold"], "lab01.evaluation.decision_threshold")
    metrics = evaluation["metrics"]
    if (
        not isinstance(metrics, list)
        or not metrics
        or not all(isinstance(m, str) and m in SUPPORTED_METRICS for m in metrics)
    ):
        _fail("lab01.evaluation.metrics", "must be a non-empty list of: " + ", ".join(SUPPORTED_METRICS))
    if len(set(metrics)) != len(metrics):
        _fail("lab01.evaluation.metrics", "must not contain duplicate metric names")
    _check_choice(evaluation["primary_metric"], "lab01.evaluation.primary_metric", SUPPORTED_METRICS)
    if evaluation["primary_metric"] not in metrics:
        _fail("lab01.evaluation.primary_metric", "must be included in lab01.evaluation.metrics")
    _check_bool(evaluation["protect_test_set"], "lab01.evaluation.protect_test_set")
    if evaluation["protect_test_set"] is not True:
        _fail("lab01.evaluation.protect_test_set", "must be true under the current experiment policy")


# LAB-specific validators. A new LAB adds one function and one entry here.
LAB_VALIDATORS: dict[str, Callable[[Any], None]] = {
    "lab01": _validate_lab01,
}

GLOBAL_KEYS = ("project_name", "random_seed", "dataset_dir", "lab_dir", "log_level", "runtime", "data")


def validate_config(config: dict[str, Any]) -> None:
    """Validate a configuration dictionary in place, without modifying it.

    Global, runtime, dataset and LAB sections are checked by separate functions.
    Unknown keys are rejected so typos never fall back to silent defaults.

    Raises:
        ConfigurationError: Naming the full key path of the first invalid value.
    """
    _section(config, "", (*GLOBAL_KEYS, *LAB_VALIDATORS))
    _validate_global(config)
    _validate_runtime(config["runtime"])
    _validate_data(config["data"], config["dataset_dir"])
    for lab_name, validate_lab in LAB_VALIDATORS.items():
        validate_lab(config[lab_name])
