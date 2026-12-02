"""Saved gene-track order also defines decoder/checkpoint parameter order."""
import json
import os
import re


def select_gene_tracks(selection, available=None):
    if selection in (None, "all", "both"):
        if available is None:
            raise ValueError("Resolve all gene tracks from H5 metadata before building the model.")
        return list(available)
    if isinstance(selection, str):
        selection = selection.split(",")
    if not isinstance(selection, (list, tuple)) or not selection:
        raise ValueError("gene_tracks must be a nonempty list of annoN names, or all.")
    tracks = list(selection)
    if any(not isinstance(t, str) or not re.fullmatch(r"anno[1-9][0-9]*", t) for t in tracks):
        raise ValueError("Gene track names must be anno1, anno2, ..., annoN.")
    if len(set(tracks)) != len(tracks):
        raise ValueError("Gene tracks must be unique.")
    if available is not None and not set(tracks) <= set(available):
        raise ValueError(f"Requested gene tracks {tracks} are unavailable; available: {list(available)}.")
    return tracks


def configured_gene_tracks(settings):
    tracks = settings.get("gene_tracks")
    if tracks is None:
        return ["anno1", "anno2"] if settings.get("dual_gene_decoder", False) else ["anno1"]
    return select_gene_tracks(tracks)


def select_prediction_gene_tracks(selection, available):
    """Select the saved tracks to decode and output in one prediction."""
    if selection in (None, "default", "both"):
        return list(available[:2])
    if selection == "all":
        return list(available[:5])
    tracks = select_gene_tracks(selection, available)
    if len(tracks) > 5:
        raise ValueError("Prediction supports at most five gene tracks.")
    return tracks


def track_module_name(base, index):
    return base if index == 0 else f"{base}{index + 1}"


def prediction_track_paths(output, tracks):
    """Primary and secondary files in the selected decoder order."""
    output = os.path.abspath(output)
    plain = output[:-3] if output.lower().endswith('.gz') else output
    stem, ext = os.path.splitext(plain)
    overrides = json.loads(os.environ.get('ORIONGENO_GENE_TRACK_OUTPUTS', '{}'))
    paths = [output]
    for index, track in enumerate(tracks[1:]):
        default = stem + '.' + track + ext + output[len(plain):]
        override = overrides.get(track) or (os.environ.get('ORIONGENO_DUAL_GENE_OUTPUT') if index == 0 else None)
        paths.append(os.path.abspath(override or default))
    if len(set(paths)) != len(paths):
        raise ValueError('Each selected gene track requires a distinct output path.')
    return paths
