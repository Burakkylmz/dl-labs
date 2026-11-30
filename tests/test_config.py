"""Behavioral tests for src/config_loader.py.

These tests need neither a dataset, a GPU, nor PyTorch. Negative cases write
their own YAML files to a temporary directory; the repository's
config/settings.yaml is only read, never modified.
"""

from __future__ import annotations

import copy
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config_loader  # noqa: E402
from src.config_loader import (  # noqa: E402
    ConfigurationError,
    get_project_root,
    load_config,
    resolve_project_path,
    validate_config,
)

SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"


@pytest.fixture
def valid_config() -> dict:
    """A fresh, valid configuration dictionary to mutate in a test."""
    return load_config()


def write_yaml(directory: Path, text: str) -> Path:
    path = directory / "settings.yaml"
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def set_key(config: dict, dotted_key: str, value) -> None:
    *parents, last = dotted_key.split(".")
    node = config
    for key in parents:
        node = node[key]
    node[last] = value


def delete_key(config: dict, dotted_key: str) -> None:
    *parents, last = dotted_key.split(".")
    node = config
    for key in parents:
        node = node[key]
    del node[last]


# ---------------------------------------------------------------------------
# Positive tests
# ---------------------------------------------------------------------------


def test_default_configuration_loads_with_expected_values():
    config = load_config()

    assert config["project_name"] == "dl-labs"
    assert config["random_seed"] == 42
    assert config["runtime"]["device"] == "auto"
    assert config["runtime"]["dtype"] == "float32"
    assert config["data"]["ecommerce_shipping"] == "data/ecommerce_shipping/Train.csv"
    assert config["lab01"]["target"] == "Reached.on.Time_Y.N"
    assert config["lab01"]["positive_class"] == 1
    assert config["lab01"]["model"]["output_units"] == 1
    assert config["lab01"]["evaluation"]["protect_test_set"] is True


def test_project_root_is_discovered_from_module_location():
    root = get_project_root()

    assert root.is_absolute()
    assert root == PROJECT_ROOT
    assert (root / "config" / "settings.yaml").is_file()
    assert (root / "src" / "config_loader.py").is_file()


def test_relative_dataset_path_resolves_under_project_root(valid_config):
    resolved = resolve_project_path(valid_config["data"]["ecommerce_shipping"])

    assert resolved == PROJECT_ROOT / "data" / "ecommerce_shipping" / "Train.csv"
    assert resolved.is_absolute()


def test_missing_dataset_file_does_not_block_loading(tmp_path, monkeypatch):
    # A fake project root without any dataset: loading and resolving still work.
    fake_root = tmp_path / "project"
    (fake_root / "config").mkdir(parents=True)
    (fake_root / "config" / "settings.yaml").write_text(
        SETTINGS_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )
    monkeypatch.setattr(config_loader, "get_project_root", lambda: fake_root.resolve())

    config = load_config()
    dataset_path = resolve_project_path(config["data"]["ecommerce_shipping"])

    assert not dataset_path.exists()
    assert not (fake_root / "data").exists(), "resolving a path must not create directories"


def test_valid_custom_configuration_file(tmp_path):
    config = yaml.safe_load(SETTINGS_PATH.read_text(encoding="utf-8"))
    config["random_seed"] = 7
    config["runtime"]["device"] = "cpu"
    custom_path = tmp_path / "custom.yaml"
    custom_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    loaded = load_config(custom_path)

    assert loaded["random_seed"] == 7
    assert loaded["runtime"]["device"] == "cpu"


def test_each_load_returns_an_independent_dictionary():
    first = load_config()
    second = load_config()
    first["runtime"]["device"] = "cuda"
    first["lab01"]["model"]["hidden_layers"].append(4)

    assert second["runtime"]["device"] == "auto"
    assert second["lab01"]["model"]["hidden_layers"] == [16, 8]
    assert load_config()["lab01"]["model"]["hidden_layers"] == [16, 8]


def test_validate_config_does_not_modify_its_input(valid_config):
    snapshot = copy.deepcopy(valid_config)
    validate_config(valid_config)
    assert valid_config == snapshot


@pytest.mark.parametrize("cwd", ["root", "labs", "labs/lab01", "src", "outside"])
def test_loading_is_independent_of_working_directory(cwd, tmp_path):
    working_dir = tmp_path if cwd == "outside" else PROJECT_ROOT / ("" if cwd == "root" else cwd)
    if not working_dir.is_dir():
        pytest.skip(f"{working_dir} does not exist in this environment")
    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(PROJECT_ROOT)!r})
        from src.config_loader import get_project_root, load_config, resolve_project_path
        config = load_config()
        print(get_project_root())
        print(resolve_project_path(config["data"]["ecommerce_shipping"]))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=working_dir,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    root_line, dataset_line = result.stdout.splitlines()

    assert Path(root_line) == PROJECT_ROOT
    assert Path(dataset_line) == PROJECT_ROOT / "data" / "ecommerce_shipping" / "Train.csv"


def test_loading_has_no_side_effects():
    # Run in a clean interpreter so modules imported by pytest do not interfere.
    script = textwrap.dedent(
        f"""
        import logging, os, random, sys
        sys.path.insert(0, {str(PROJECT_ROOT)!r})
        state = random.getstate()
        handlers = list(logging.getLogger().handlers)
        level = logging.getLogger().level
        files = sorted(os.listdir({str(PROJECT_ROOT)!r}))
        from src.config_loader import load_config, resolve_project_path
        config = load_config()
        resolve_project_path(config["data"]["ecommerce_shipping"])
        assert random.getstate() == state, "random state changed"
        assert logging.getLogger().handlers == handlers, "logging handlers changed"
        assert logging.getLogger().level == level, "logging level changed"
        assert sorted(os.listdir({str(PROJECT_ROOT)!r})) == files, "files created in project root"
        heavy = [m for m in ("torch", "numpy", "pandas") if m in sys.modules]
        assert not heavy, f"config loader imported {{heavy}}"
        print("OK")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# Negative tests: file and YAML level
# ---------------------------------------------------------------------------


def test_missing_configuration_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        load_config(tmp_path / "does_not_exist.yaml")


@pytest.mark.parametrize("text", ["", "   \n", "# only a comment\n"])
def test_empty_yaml_is_rejected(tmp_path, text):
    with pytest.raises(ConfigurationError, match="empty"):
        load_config(write_yaml(tmp_path, text))


def test_malformed_yaml_is_rejected(tmp_path):
    path = write_yaml(tmp_path, "project_name: dl-labs\nruntime: [cpu\n")
    with pytest.raises(ConfigurationError, match="Invalid YAML"):
        load_config(path)


@pytest.mark.parametrize(
    "text",
    [
        "project_name: !!python/object/apply:os.system ['echo unsafe']\n",
        "project_name: !!python/name:os.system\n",
    ],
)
def test_unsafe_yaml_tags_are_rejected(tmp_path, text):
    with pytest.raises(ConfigurationError, match="Invalid YAML"):
        load_config(write_yaml(tmp_path, text))


@pytest.mark.parametrize(
    "text",
    [
        "random_seed: 42\nrandom_seed: 7\n",
        "runtime:\n  device: cpu\n  device: cuda\n",
        "dataset_integrity:\n  ecommerce_shipping:\n    algorithm: sha256\n    algorithm: sha256\n",
    ],
)
def test_duplicate_yaml_keys_are_rejected(tmp_path, text):
    with pytest.raises(ConfigurationError, match="duplicate key"):
        load_config(write_yaml(tmp_path, text))


def test_duplicate_key_rejection_does_not_change_global_loader():
    assert yaml.safe_load("a: 1\na: 2\n") == {"a": 2}


@pytest.mark.parametrize("text", ["- a\n- b\n", "just a string\n", "42\n"])
def test_non_mapping_root_is_rejected(tmp_path, text):
    with pytest.raises(ConfigurationError, match="must be a mapping"):
        load_config(write_yaml(tmp_path, text))


# ---------------------------------------------------------------------------
# Negative tests: validation rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    [
        "project_name",
        "runtime",
        "data",
        "lab01",
        "runtime.device",
        "lab01.features",
        "lab01.features.excluded",
        "lab01.split.test_ratio",
        "lab01.training.epochs",
        "dataset_integrity",
        "dataset_integrity.ecommerce_shipping.algorithm",
        "dataset_integrity.ecommerce_shipping.expected_hash",
    ],
)
def test_missing_required_key_is_reported_with_full_path(valid_config, key):
    delete_key(valid_config, key)
    with pytest.raises(ConfigurationError, match=f"missing required key\\(s\\): {key}"):
        validate_config(valid_config)


def test_unknown_key_is_rejected(valid_config):
    valid_config["lab01"]["training"]["batch_szie"] = 32
    with pytest.raises(ConfigurationError, match="unknown key\\(s\\): lab01.training.batch_szie"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("project_name", ""),
        ("random_seed", -1),
        ("random_seed", 2**32),
        ("random_seed", "42"),
        ("random_seed", 4.2),
        ("log_level", "info"),
        ("runtime.device", "gpu"),
        ("runtime.device", "CUDA"),
        ("runtime.deterministic", "false"),
        ("runtime.dtype", "float16"),
        ("runtime.num_threads", 0),
        ("runtime.num_workers", -1),
        ("lab01.target", ""),
        ("lab01.positive_class", 0),
        ("lab01.split.strategy", "random"),
        ("lab01.model.hidden_layers", []),
        ("lab01.model.hidden_layers", [16, 0]),
        ("lab01.model.hidden_layers", [16, 8.5]),
        ("lab01.model.activation", "sigmoid"),
        ("lab01.model.output_units", 2),
        ("lab01.training.epochs", 0),
        ("lab01.training.batch_size", 0),
        ("lab01.training.batch_size", -64),
        ("lab01.training.batch_size", 64.0),
        ("lab01.training.learning_rate", 0),
        ("lab01.training.learning_rate", -0.01),
        ("lab01.training.learning_rate", "1e-2"),
        ("lab01.training.optimizer", "adam"),
        ("lab01.training.loss_function", "bce"),
        ("lab01.evaluation.decision_threshold", 0),
        ("lab01.evaluation.decision_threshold", 1.5),
        ("lab01.evaluation.primary_metric", "log_loss"),
        ("lab01.evaluation.metrics", []),
        ("lab01.evaluation.metrics", ["accuracy", "roc_auc", "accuracy"]),
        ("lab01.evaluation.metrics", ["accuracy", "mse", "roc_auc"]),
        ("lab01.evaluation.protect_test_set", False),
    ],
)
def test_invalid_values_are_rejected(valid_config, key, value):
    set_key(valid_config, key, value)
    with pytest.raises(ConfigurationError, match="Invalid configuration: " + re.escape(key)):
        validate_config(valid_config)


def test_primary_metric_must_be_listed_in_metrics(valid_config):
    valid_config["lab01"]["evaluation"]["metrics"] = ["accuracy", "f1"]
    with pytest.raises(ConfigurationError, match="primary_metric must be included"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "key",
    [
        "random_seed",
        "runtime.num_threads",
        "runtime.num_workers",
        "lab01.positive_class",
        "lab01.model.output_units",
        "lab01.training.epochs",
        "lab01.training.batch_size",
        "lab01.training.learning_rate",
        "lab01.split.train_ratio",
    ],
)
@pytest.mark.parametrize("flag", [True, False])
def test_boolean_is_not_accepted_as_a_number(valid_config, key, flag):
    set_key(valid_config, key, flag)
    with pytest.raises(ConfigurationError, match=key):
        validate_config(valid_config)


def test_boolean_is_not_accepted_in_hidden_layers(valid_config):
    valid_config["lab01"]["model"]["hidden_layers"] = [16, True]
    with pytest.raises(ConfigurationError, match="lab01.model.hidden_layers"):
        validate_config(valid_config)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    "key",
    ["lab01.training.learning_rate", "lab01.evaluation.decision_threshold", "lab01.split.validation_ratio"],
)
def test_nan_and_infinity_are_rejected(valid_config, key, value):
    set_key(valid_config, key, value)
    with pytest.raises(ConfigurationError, match=key):
        validate_config(valid_config)


def test_nan_written_in_yaml_is_rejected(tmp_path):
    text = SETTINGS_PATH.read_text(encoding="utf-8").replace("learning_rate: 0.01", "learning_rate: .nan")
    with pytest.raises(ConfigurationError, match="lab01.training.learning_rate"):
        load_config(write_yaml(tmp_path, text))


@pytest.mark.parametrize(
    "ratios",
    [
        (0.70, 0.20, 0.20),  # sums to 1.1
        (0.60, 0.15, 0.15),  # sums to 0.9
        (1.0, 0.0, 0.0),  # boundary values
        (0.80, -0.05, 0.25),  # negative ratio
        (0.70, "0.15", 0.15),  # string instead of number
    ],
)
def test_invalid_split_ratios_are_rejected(valid_config, ratios):
    split = valid_config["lab01"]["split"]
    split["train_ratio"], split["validation_ratio"], split["test_ratio"] = ratios
    with pytest.raises(ConfigurationError, match="lab01.split"):
        validate_config(valid_config)


def test_split_ratio_sum_uses_a_tolerance(valid_config):
    split = valid_config["lab01"]["split"]
    split["train_ratio"], split["validation_ratio"], split["test_ratio"] = 0.7, 0.2, 0.1
    assert 0.7 + 0.2 + 0.1 != 1.0  # floating-point sum is not exactly 1
    validate_config(valid_config)


# ---------------------------------------------------------------------------
# Dataset integrity metadata
# ---------------------------------------------------------------------------

VALIDATED_SHA256 = "dcdc3fd8f0507ec400174ef70d88d634321cc2ce8f4ea11bf4e8c847fdd325b3"


def test_default_dataset_integrity_configuration(valid_config):
    assert valid_config["dataset_integrity"] == {
        "ecommerce_shipping": {"algorithm": "sha256", "expected_hash": VALIDATED_SHA256}
    }


def test_integrity_validation_checks_metadata_only(valid_config):
    # A well-formed hash that matches no file is accepted: configuration loading
    # never reads or hashes datasets.
    valid_config["dataset_integrity"]["ecommerce_shipping"]["expected_hash"] = "0" * 64
    validate_config(valid_config)


def test_missing_required_dataset_integrity_entry(valid_config):
    valid_config["data"]["other"] = "data/other/file.csv"
    valid_config["dataset_integrity"] = {"other": {"algorithm": "sha256", "expected_hash": "a" * 64}}
    with pytest.raises(ConfigurationError, match="missing required key\\(s\\): dataset_integrity.ecommerce_shipping"):
        validate_config(valid_config)


def test_integrity_entry_for_unregistered_dataset_is_rejected(valid_config):
    valid_config["dataset_integrity"]["shipments"] = {"algorithm": "sha256", "expected_hash": "a" * 64}
    with pytest.raises(ConfigurationError, match="unknown key\\(s\\): dataset_integrity.shipments"):
        validate_config(valid_config)


def test_unknown_key_inside_integrity_entry_is_rejected(valid_config):
    valid_config["dataset_integrity"]["ecommerce_shipping"]["expected_size"] = 440462
    with pytest.raises(ConfigurationError, match="unknown key\\(s\\): dataset_integrity.ecommerce_shipping.expected_size"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dataset_integrity", []),
        ("dataset_integrity", {}),
        ("dataset_integrity.ecommerce_shipping", "sha256"),
    ],
)
def test_integrity_sections_must_be_mappings(valid_config, key, value):
    set_key(valid_config, key, value)
    with pytest.raises(ConfigurationError, match=re.escape(f"Invalid configuration: {key} must be")):
        validate_config(valid_config)


@pytest.mark.parametrize("algorithm", ["md5", "sha1", "SHA256", "", None])
def test_invalid_hash_algorithm_is_rejected(valid_config, algorithm):
    valid_config["dataset_integrity"]["ecommerce_shipping"]["algorithm"] = algorithm
    with pytest.raises(ConfigurationError, match="dataset_integrity.ecommerce_shipping.algorithm must be one of"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    "value",
    [
        VALIDATED_SHA256[:-1],  # 63 characters
        VALIDATED_SHA256 + "0",  # 65 characters
        "",
        "g" + VALIDATED_SHA256[1:],  # non-hexadecimal character
        VALIDATED_SHA256.upper(),  # uppercase representation
        VALIDATED_SHA256 + "\n",  # trailing newline
        " " + VALIDATED_SHA256[1:],
        None,
        12345,
        int(VALIDATED_SHA256, 16),
        [VALIDATED_SHA256],
        True,
    ],
)
def test_invalid_expected_hash_is_rejected(valid_config, value):
    valid_config["dataset_integrity"]["ecommerce_shipping"]["expected_hash"] = value
    with pytest.raises(ConfigurationError, match="expected_hash must be a string of exactly 64 lowercase"):
        validate_config(valid_config)


# ---------------------------------------------------------------------------
# LAB01 feature contract
# ---------------------------------------------------------------------------


def test_default_feature_selection_matches_the_approved_contract(valid_config):
    features = valid_config["lab01"]["features"]
    assert features["categorical"] == ["Warehouse_block", "Mode_of_Shipment", "Product_importance"]
    assert features["numerical"] == ["Cost_of_the_Product", "Prior_purchases", "Discount_offered", "Weight_in_gms"]
    assert features["excluded"] == ["ID", "Customer_care_calls", "Customer_rating", "Gender"]
    assert valid_config["lab01"]["target"] not in features["excluded"]


def test_yaml_controls_feature_order(valid_config):
    for names in valid_config["lab01"]["features"].values():
        names.reverse()
    validate_config(valid_config)  # order is free; membership is fixed


def _move(features: dict, name: str, source: str, destination: str) -> None:
    features[source].remove(name)
    features[destination].append(name)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda f: f.update(categorical=[]), "lab01.features.categorical must not be empty"),
        (lambda f: f.update(numerical=[]), "lab01.features.numerical must not be empty"),
        (lambda f: f.update(excluded="ID"), "lab01.features.excluded must be a list"),
        (lambda f: f["categorical"].append(""), "lab01.features.categorical must be a list of non-empty"),
        (lambda f: f["numerical"].append(7), "lab01.features.numerical must be a list of non-empty"),
        (lambda f: f["categorical"].append("Warehouse_block"), "repeat 'Warehouse_block' \\(listed twice\\)"),
        (lambda f: f["numerical"].append("Warehouse_block"), "in both lab01.features.categorical and"),
        (lambda f: f["excluded"].append("Discount_offered"), "in both lab01.features.numerical and"),
        (lambda f: f["numerical"].append("Reached.on.Time_Y.N"), "must not contain the target column"),
        (lambda f: f["excluded"].append("Reached.on.Time_Y.N"), "must not contain the target column"),
        (lambda f: f["categorical"].append("Carrier"), "'Carrier', which is not a column"),
        (lambda f: f["categorical"].append("warehouse_block"), "'warehouse_block', which is not a column"),
        (lambda f: _move(f, "ID", "excluded", "numerical"), "must not contain 'ID' \\(schema type: identifier\\)"),
        (lambda f: _move(f, "Gender", "excluded", "numerical"), "must not contain 'Gender' \\(schema type"),
        (lambda f: _move(f, "Weight_in_gms", "numerical", "categorical"), "must not contain 'Weight_in_gms'"),
        (lambda f: f["excluded"].remove("Gender"), "unassigned: Gender"),
        (lambda f: f.update(extra=["ID"]), "unknown key\\(s\\): lab01.features.extra"),
    ],
)
def test_invalid_feature_selection_is_rejected(valid_config, mutate, message):
    mutate(valid_config["lab01"]["features"])
    with pytest.raises(ConfigurationError, match=message):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("column", "destination"),
    [("Gender", "categorical"), ("Customer_rating", "numerical"), ("Customer_care_calls", "numerical")],
)
def test_excluded_column_cannot_be_moved_into_selected_features(valid_config, column, destination):
    # Schema-compatible moves, so only the LAB01 policy can reject them.
    _move(valid_config["lab01"]["features"], column, "excluded", destination)
    expected = (
        f"lab01.features.{destination} violates the approved LAB01 feature contract "
        f"(not allowed here: {column})"
    )
    with pytest.raises(ConfigurationError, match=re.escape(expected)):
        validate_config(valid_config)


@pytest.mark.parametrize("destination", ["categorical", "numerical"])
def test_identifier_cannot_be_moved_into_selected_features(valid_config, destination):
    _move(valid_config["lab01"]["features"], "ID", "excluded", destination)
    with pytest.raises(ConfigurationError, match="must not contain 'ID'"):
        validate_config(valid_config)


@pytest.mark.parametrize("list_name", ["categorical", "numerical", "excluded"])
def test_target_cannot_appear_in_any_feature_list(valid_config, list_name):
    valid_config["lab01"]["features"][list_name].append("Reached.on.Time_Y.N")
    with pytest.raises(ConfigurationError, match=f"lab01.features.{list_name} must not contain the target"):
        validate_config(valid_config)


@pytest.mark.parametrize(
    ("column", "source"),
    [("Product_importance", "categorical"), ("Weight_in_gms", "numerical")],
)
def test_approved_feature_cannot_be_dropped_through_yaml(valid_config, column, source):
    _move(valid_config["lab01"]["features"], column, source, "excluded")
    with pytest.raises(ConfigurationError, match=f"lab01.features.{source} violates .*missing: {column}"):
        validate_config(valid_config)


def test_contract_violation_in_a_yaml_file_is_rejected_on_load(tmp_path):
    config = yaml.safe_load(SETTINGS_PATH.read_text(encoding="utf-8"))
    _move(config["lab01"]["features"], "Gender", "excluded", "categorical")
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="approved LAB01 feature contract"):
        load_config(path)


def test_target_must_be_the_schema_target_column(valid_config):
    valid_config["lab01"]["target"] = "Customer_rating"
    with pytest.raises(ConfigurationError, match="lab01.target must be the binary target column"):
        validate_config(valid_config)


# ---------------------------------------------------------------------------
# Negative tests: path security
# ---------------------------------------------------------------------------

INVALID_PATHS = [
    "",
    "   ",
    "C:\\data\\Train.csv",  # absolute Windows path
    "C:/data/Train.csv",  # absolute Windows path, forward slashes
    "C:data\\Train.csv",  # drive-relative Windows path
    "\\data\\Train.csv",  # root-relative Windows path
    "\\\\server\\share\\Train.csv",  # UNC path
    "//server/share/Train.csv",  # UNC path, forward slashes
    "/etc/passwd",  # absolute POSIX path
    "../outside.csv",  # traversal
    "data/../../outside.csv",  # traversal
    "data\\ecommerce_shipping\\Train.csv",  # backslashes are not portable
]


@pytest.mark.parametrize("path", INVALID_PATHS)
def test_invalid_paths_are_rejected_by_resolver(path):
    with pytest.raises(ConfigurationError):
        resolve_project_path(path)


@pytest.mark.parametrize("path", INVALID_PATHS)
def test_invalid_dataset_paths_are_rejected_by_validation(valid_config, path):
    valid_config["data"]["ecommerce_shipping"] = path
    with pytest.raises(ConfigurationError, match="data.ecommerce_shipping"):
        validate_config(valid_config)


@pytest.mark.parametrize("key", ["dataset_dir", "lab_dir"])
@pytest.mark.parametrize("path", ["/data", "C:\\data", "../data", ""])
def test_invalid_directory_paths_are_rejected(valid_config, key, path):
    valid_config[key] = path
    with pytest.raises(ConfigurationError, match=key):
        validate_config(valid_config)


@pytest.mark.parametrize("path", ["labs/Train.csv", "data", "Train.csv"])
def test_dataset_path_must_be_a_file_under_dataset_dir(valid_config, path):
    valid_config["data"]["ecommerce_shipping"] = path
    with pytest.raises(ConfigurationError, match="under dataset_dir"):
        validate_config(valid_config)


def test_symlink_escaping_project_root_is_rejected(tmp_path, monkeypatch):
    fake_root = (tmp_path / "project").resolve()
    outside = (tmp_path / "outside").resolve()
    (fake_root / "data").mkdir(parents=True)
    outside.mkdir()
    try:
        os.symlink(outside, fake_root / "data" / "linked", target_is_directory=True)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"symlinks are not supported here: {error}")
    monkeypatch.setattr(config_loader, "get_project_root", lambda: fake_root)

    assert resolve_project_path("data/Train.csv") == fake_root / "data" / "Train.csv"
    with pytest.raises(ConfigurationError, match="outside the project root"):
        resolve_project_path("data/linked/Train.csv")
