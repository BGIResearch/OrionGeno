"""Small CLI and environment parsing helpers shared by OrionGeno commands."""

from __future__ import annotations

import argparse
import logging
import os
import sys

AUTO_VALUE = "auto"
AUTO_VALUES = {AUTO_VALUE}


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in ("true", "1", "t", "y", "yes"):
        return True
    if normalized in ("false", "0", "f", "n", "no"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def score_threshold(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("The transcript score threshold must be between 0 and 1.")
    return value


def _gene_filter_mode(value):
    if value not in ("none", "learned"):
        raise argparse.ArgumentTypeError("Gene filter mode must be none or learned.")
    return value


def add_gene_filter_arguments(parser, default_mode):
    parser.add_argument(
        "--gene-filter-mode", type=_gene_filter_mode, choices=("none", "learned"),
        default=env_str("ORIONGENO_GENE_FILTER_MODE", default_mode).lower(),
        help="Both modes score coding transcripts. None keeps candidates and learned applies a cutoff. "
             "Learned reuses existing scored annotations.",
    )
    parser.add_argument(
        "--gene-filter-threshold", type=score_threshold,
        default=os.environ.get("ORIONGENO_GENE_FILTER_THRESHOLD") or None,
        help="Learned score cutoff (inclusive, 0 to 1). Only learned removes candidates.",
    )


def is_auto(value):
    return isinstance(value, str) and value.strip().lower() in AUTO_VALUES


def _parse_auto_int(value, *, minimum):
    if is_auto(value):
        return AUTO_VALUE
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        qualifier = "positive" if minimum > 0 else "non-negative"
        raise argparse.ArgumentTypeError(
            f"Expected {qualifier} integer or 'auto', got {value!r}."
        ) from exc
    if parsed < minimum:
        qualifier = "positive" if minimum > 0 else "non-negative"
        raise argparse.ArgumentTypeError(
            f"Expected {qualifier} integer or 'auto', got {value!r}."
        )
    return parsed


def auto_positive_int(value):
    return _parse_auto_int(value, minimum=1)


def auto_nonnegative_int(value):
    return _parse_auto_int(value, minimum=0)


def env_str(name, default=""):
    return os.environ.get(name, default)


def env_auto_positive_int(name, default=AUTO_VALUE):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return auto_positive_int(value)


def env_auto_nonnegative_int(name, default=AUTO_VALUE):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return auto_nonnegative_int(value)


def env_int(name, default):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be an integer, got {value!r}.") from exc


def env_bool(name, default):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return str_to_bool(value)


def check_file_exists(file_path):
    if not os.path.exists(file_path):
        logging.error("File does not exist: %s", file_path)
        sys.exit(1)
