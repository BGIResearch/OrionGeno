"""Select exactly one repeat output head without changing public flag meanings."""
from __future__ import annotations

import json
import math
from pathlib import Path


REPEAT_HEADS = ("repeat", "hite_repeat")
BINARY_REPEAT_CLASS_NAMES = ("BACKGROUND", "REPEAT")
HITE_REPEAT_CLASS_NAMES = (
    "BACKGROUND", "LTR/Copia", "LTR/Gypsy", "LTR/Other", "DIRS", "PLE",
    "LINE", "SINE", "TIR", "Crypton", "Helitron", "Maverick/Polinton", "Unknown",
)
DEFAULT_REPEAT_DECODER = "viterbi"
DEFAULT_REPEAT_SWITCH_PENALTY = 2.0


def repeat_decoder_options(args):
    """Resolve one repeat decoding policy for sessions, workers and caches."""
    mode = getattr(args, "repeat_decoder", DEFAULT_REPEAT_DECODER)
    penalty = float(getattr(args, "repeat_switch_penalty", DEFAULT_REPEAT_SWITCH_PENALTY))
    if mode not in {"argmax", "viterbi"}:
        raise ValueError("repeat_decoder must be argmax or viterbi.")
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("repeat_switch_penalty must be finite and non-negative.")
    return {"mode": mode, "switch_penalty": penalty}


def add_repeat_decoder_arguments(parser):
    parser.add_argument(
        "--repeat-decoder", choices=("viterbi", "argmax"),
        default=DEFAULT_REPEAT_DECODER,
        help="Repeat decoding: Viterbi continuity (default), or raw binary argmax / HiTE per-class thresholding.",
    )
    parser.add_argument(
        "--repeat-switch-penalty", type=float, default=DEFAULT_REPEAT_SWITCH_PENALTY,
        help="Non-negative state-switch cost for repeat Viterbi; HiTE uses independent binary paths per class (default 2).",
    )


def validate_repeat_output_options(args):
    if bool(getattr(args, "output_repeat", False)) and bool(getattr(args, "output_hite_repeat", False)):
        raise ValueError("--output-repeat and --output-hite-repeat are mutually exclusive; enable only one.")
    repeat_decoder_options(args)


def repeat_output_requested(args):
    return bool(getattr(args, "output_repeat", False) or getattr(args, "output_hite_repeat", False))


def selected_repeat_head(args):
    validate_repeat_output_options(args)
    return "hite_repeat" if bool(getattr(args, "output_hite_repeat", False)) else "repeat"


def get_repeat_class_names(checkpoint, head="repeat"):
    """Read the selected checkpoint ontology without loading model weights."""
    if head not in REPEAT_HEADS:
        raise ValueError(f"Unknown repeat head: {head!r}")
    config_path = Path(checkpoint) / "config.json"
    if not config_path.is_file():
        if head == "repeat":
            return BINARY_REPEAT_CLASS_NAMES
        raise ValueError(f"HiTE output requires checkpoint metadata: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    settings = config.get("settings") or {}
    names = settings.get(head + "_label_names")
    count = settings.get(head + "_label_count", 2 if head == "repeat" else None)
    if head == "repeat" and names is None:
        names = BINARY_REPEAT_CLASS_NAMES
    if not isinstance(names, (list, tuple)) or not names:
        raise ValueError(f"Checkpoint is missing {head}_label_names; cannot export unnamed classes.")
    if count is None or int(count) != len(names) or len(names) < 2:
        raise ValueError(f"Checkpoint {head} label count and class names do not match.")
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(set(names)) != len(names):
        raise ValueError(f"Checkpoint {head} class names must be unique, nonempty strings.")
    if head == "repeat" and int(count) != 2:
        raise ValueError("--output-repeat requires the binary repeat head with 2 labels.")
    if head == "hite_repeat":
        if int(count) != len(HITE_REPEAT_CLASS_NAMES) or tuple(names) != HITE_REPEAT_CLASS_NAMES:
            raise ValueError("--output-hite-repeat requires the exact 13-class HiTE ontology.")
        if settings.get("hite_repeat_target_mode") != "multilabel":
            raise ValueError("--output-hite-repeat requires hite_repeat_target_mode='multilabel'.")
    return tuple(names)


def repeat_output_path(output_base, head="repeat"):
    from .gff_outputs import repeat_output_path as output_path
    return output_path(output_base, head)
