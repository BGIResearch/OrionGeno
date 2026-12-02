"""Read inference defaults and verify weights in a Hugging Face checkpoint directory."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath

from .gene_tracks import configured_gene_tracks

INFERENCE_DEFAULT_ENV = {
    "length": "ORIONGENO_SEQ_LEN",
    "flank": "ORIONGENO_FLANK_SIZE",
    "batch-size": "ORIONGENO_BATCH_SIZE",
    "hmm-decode-batch": "ORIONGENO_HMM_DECODE_BATCH",
    "hmm-parallel-factor": "ORIONGENO_HMM_PARALLEL_FACTOR",
    "window-sizing": "ORIONGENO_WINDOW_SIZING",
    "gene-filter-mode": "ORIONGENO_GENE_FILTER_MODE",
    "output-gene": "ORIONGENO_OUTPUT_GENE",
    "output-repeat": "ORIONGENO_OUTPUT_REPEAT",
    "output-hite-repeat": "ORIONGENO_OUTPUT_HITE_REPEAT",
    "repeat-decoder": "ORIONGENO_REPEAT_DECODER",
    "repeat-switch-penalty": "ORIONGENO_REPEAT_SWITCH_PENALTY",
    "genetic-code": "ORIONGENO_GENETIC_CODE",
    "gene-tracks": "ORIONGENO_GENE_TRACKS",
    "gene-filter-threshold": "ORIONGENO_GENE_FILTER_THRESHOLD",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_file(root, name):
    p = PurePosixPath(name)
    if not name or p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
        raise ValueError(f"Checkpoint asset must be a relative path: {name!r}")
    resolved = Path(root).joinpath(*p.parts)
    if not resolved.is_file() or not resolved.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError(f"Missing checkpoint asset or asset outside its root: {name}")
    return resolved


def checkpoint_gene_tracks(checkpoint):
    path = Path(checkpoint) / "config.json"
    if not path.is_file():
        return ["anno1"]
    config = json.loads(path.read_text(encoding="utf-8"))
    return configured_gene_tracks(config.get("settings") or {})


def checkpoint_sha256(checkpoint):
    """Hash Hugging Face weights, including the file map for sharded models."""
    root = Path(checkpoint).resolve()
    if not (root / "config.json").is_file():
        raise ValueError("Checkpoint requires config.json")
    weights = None
    for name, index in [
        ("model.safetensors", False),
        ("model.safetensors.index.json", True),
        ("pytorch_model.bin", False),
        ("pytorch_model.bin.index.json", True),
    ]:
        path = root / name
        if not path.is_file():
            continue
        weights = [name]
        if index:
            mapping = json.loads(path.read_text()).get("weight_map")
            if (
                not isinstance(mapping, dict)
                or not mapping
                or any(not isinstance(v, str) or v == name for v in mapping.values())
            ):
                raise ValueError(f"Invalid weight index: {name}")
            weights += sorted(set(mapping.values()))
        break
    if not weights:
        raise ValueError("No supported PyTorch or safetensors weights found")
    digests = {name: sha256(relative_file(root, name)) for name in weights}
    return (
        next(iter(digests.values()))
        if len(weights) == 1
        else hashlib.sha256(
            json.dumps(digests, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )


def _option(argv, name, default=None):
    for i, arg in enumerate(argv):
        if arg == name:
            if i + 1 >= len(argv):
                raise ValueError(f"{name} needs a value")
            return argv[i + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return default


def _with_defaults(argv, defaults):
    if not isinstance(defaults, dict):
        raise ValueError("inference_defaults must be an object")
    argv = list(argv)
    for name, value in defaults.items():
        if name not in INFERENCE_DEFAULT_ENV:
            raise ValueError(f"Unsupported checkpoint inference option: {name}")
        if value is None or not isinstance(value, (str, int, float, bool)):
            raise ValueError("Inference defaults must contain scalar values")
    for name, env_name in INFERENCE_DEFAULT_ENV.items():
        env_value = os.environ.get(env_name)
        if name not in defaults and (env_value is None or not env_value.strip()):
            continue
        if _option(argv, "--" + name) is None:
            value = env_value if env_value is not None and env_value.strip() else defaults[name]
            argv += ["--" + name, str(value)]
    return argv


def prepare_checkpoint_args(argv):
    """Apply optional release defaults from an ordinary checkpoint directory."""
    checkpoint = _option(argv, "--checkpoint", os.environ.get("ORIONGENO_CHECKPOINT", ""))
    if checkpoint and Path(checkpoint).is_file():
        raise ValueError("--checkpoint requires a lineage directory containing config.json and model weights")
    config = Path(checkpoint) / "config.json" if checkpoint else None
    if config is None or not config.is_file():
        return argv
    settings = json.loads(config.read_text(encoding="utf-8-sig")).get("settings") or {}
    argv = _with_defaults(argv, settings.get("inference_defaults", {}))
    descriptor = Path(checkpoint) / "filter/filter.json"
    if descriptor.is_file():
        spec = json.loads(descriptor.read_text(encoding="utf-8-sig"))
        gene = _option(argv, "--output-gene", "true").lower() not in {"0", "false", "no"}
        if gene and spec.get("required", False) and not spec.get("enabled", True):
            raise ValueError("This model requires its learned gene filter.")
    return argv
