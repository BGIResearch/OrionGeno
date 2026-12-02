"""Optional per-base coding-probability export for gene confidence filtering.

Used by the embedded learned filter or when ORIONGENO_V3_PROB_DIR is set. The HMM runs inside get_prediction_outputs, so the
runner only sees decoded labels; the predictor computes the coding probability from the same gene-head
probabilities the HMM receives (prediction_annotator: non-pipelined and pipelined paths), carries it as an extra
"coding" output (also through the multi-GPU window pool), and the runner hands its flank-trimmed rows to this
exporter just before create_gene_annotation. Nothing that feeds the decoder is changed.

Coding probability = sum of gene-head probabilities of labels 4-14, exactly the labels GENE_20_TO_FEATURE maps to
the coding feature (exon phases 0-2, START, coding exon-to-intron 0-2, coding intron-to-exon 0-2, STOP). float32.

Per (original sequence, strand): <dir>/tracks/<safe name>.<plus|minus>.npz with name, strand, length and either
  coding (float32 [length], NaN where no prediction covered the base), or, with ORIONGENO_V3_PROB_CROP_BP=N > 0,
  win_start/win_len/win_coding: only windows within N bases of any decoded CDS on that strand (exact values).
Strand and chunk handling follow the chunker (minus-strand chunks reversed in chunk and base order; gene labels are
gene-relative); packed pseudo-sequences are unpacked by segment and never across spacers. A sequence re-predicted
in the packed-scaffold recheck pass overwrites its file, matching the prediction kept in the final annotation.
Unsupported (refused, not silently approximated): compact window layouts (window_sizing != legacy) and flank 0
(boundary re-prediction would decode from a second model pass whose probabilities are not exported)."""
import json
import os
import re
import time
import threading
from contextlib import contextmanager
from .data_processing.bounded_storage import BLOCK, MEMORY_MAP_THRESHOLD_BYTES, Store, Track

import numpy as np

ENV_VAR = "ORIONGENO_V3_PROB_DIR"
CROP_VAR = "ORIONGENO_V3_PROB_CROP_BP"
TEMP_VAR = "ORIONGENO_V3_PROB_TEMPORARY"
N_LABELS = 20
CODING_LABELS = list(range(4, 15))


def export_enabled():
    return bool(os.environ.get(ENV_VAR, "").strip()
                or os.environ.get("ORIONGENO_GENE_FILTER_MODE") == "learned")


def scoring_requested(args):
    """Gene prediction always collects coding probabilities for transcript scoring."""
    return args.output_gene


@contextmanager
def capture_for_filter(args):
    # Workers inherit the selected CLI mode before the probability buffer exists.
    key = "ORIONGENO_GENE_FILTER_MODE"
    previous = os.environ.get(key)
    os.environ[key] = "learned" if scoring_requested(args) else "none"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


class CodingProbBuffer:
    """Store cropped probability windows in one scratch stream per track."""

    def __init__(self, stream):
        self.stream = stream
        self.index = {}

    def store(self, key, probabilities, windows):
        offset = self.stream.seek(0, os.SEEK_END)
        for start, end in windows:
            for offset_in_window in range(start - 1, end, BLOCK):
                probabilities[offset_in_window:min(end, offset_in_window + BLOCK)].tofile(self.stream)
        self.index[key] = (offset, len(probabilities), windows)

    def read(self, name, strand):
        offset, length, windows = self.index[name, strand]
        count = sum(end - start + 1 for start, end in windows)
        if length * 4 > MEMORY_MAP_THRESHOLD_BYTES:
            if os.fstat(self.stream.fileno()).st_size < offset + 4 * count:
                raise ValueError("Incomplete coding probabilities")
            store = Store.__new__(Store)
            store.file, store.lock = self.stream, threading.RLock()
            return Track(length, store, offset, windows)
        self.stream.seek(offset)
        values = np.fromfile(self.stream, dtype=np.float32, count=count)
        if len(values) != count:
            raise ValueError(f"Incomplete coding probabilities for {name} {strand}")
        probabilities = np.full(length, np.nan, dtype=np.float32)
        i = 0
        for start, end in windows:
            n = end - start + 1
            probabilities[start - 1:end] = values[i:i + n]
            i += n
        return probabilities


class CodingProbExporterV3:
    def __init__(self, out_dir, source_lengths, run_label, crop_bp=0, *, buffer=None):
        self.buffer = buffer
        if buffer is None:
            self.out_dir = os.path.abspath(out_dir)
            self.track_dir = os.path.join(self.out_dir, "tracks")
            os.makedirs(self.track_dir, exist_ok=True)
        elif not crop_bp:
            raise ValueError("The internal probability buffer needs cropped windows")
        self.lengths = dict(source_lengths)
        self.run_label = run_label
        self.crop_bp = int(crop_bp or 0)
        # The embedded filter reads these temporary files once before deleting them.
        self.save_npz = np.savez if os.environ.get(TEMP_VAR) == "1" else np.savez_compressed
        self.tracks, self.touched, self.log, self.seconds = {}, set(), {}, 0.0

    @classmethod
    def from_env(cls, output_path, source_lengths):
        out_dir = os.environ.get(ENV_VAR, "").strip()
        if not out_dir:
            return None
        crop = int(os.environ.get(CROP_VAR, "0") or 0)
        return cls(out_dir, source_lengths, os.path.basename(os.path.abspath(output_path)), crop)

    @staticmethod
    def check_context(context):
        if getattr(context, "window_sizing", "legacy") != "legacy":
            raise ValueError("coding-probability export supports window_sizing=legacy only")
        if int(getattr(context, "flank_size", 0)) <= 0:
            raise ValueError("coding-probability export requires flank_size > 0 (no boundary re-prediction)")

    @staticmethod
    def coding(probs):
        """[..., 20] gene-head probabilities (numpy or torch) -> float32 [...] coding probability."""
        if hasattr(probs, "detach"):
            probs = probs.detach()
            if probs.shape[-1] != N_LABELS:
                raise ValueError(f"expected {N_LABELS} gene labels, got shape {tuple(probs.shape)}")
            return probs[..., CODING_LABELS[0]:CODING_LABELS[-1] + 1].float().sum(-1).cpu().numpy()
        probs = np.asarray(probs)
        if probs.shape[-1] != N_LABELS:
            raise ValueError(f"expected {N_LABELS} gene labels, got shape {probs.shape}")
        return probs[..., CODING_LABELS].astype(np.float32).sum(-1)

    @staticmethod
    def _pieces(seq_name, start, end, mapper):
        """(original name, original 1-based start, offset into the interval, length) for an inference interval."""
        segs = (getattr(mapper, "segments_by_packed", None) or {}).get(seq_name)
        if not segs:
            return [(seq_name, start, 0, end - start + 1)]
        out = []
        for s in segs:
            lo, hi = max(start, s.packed_start), min(end, s.packed_end)
            if lo <= hi:
                out.append((s.original_name, lo - s.packed_start + 1, lo - start, hi - lo + 1))
        return out

    def _track(self, name, strand):
        key = (name, strand)
        if key not in self.tracks:
            length = int(self.lengths[name])
            self.tracks[key] = (Track(length) if self.buffer is not None and length * 4 > MEMORY_MAP_THRESHOLD_BYTES
                                else np.full(length, np.nan, dtype=np.float32))
            self.log[f"{name}\t{strand}"] = {"length": int(self.lengths[name]), "overwritten_bases": 0}
        return self.tracks[key]

    def add_coding(self, coding_rows, coords, strand, inference_lengths, coordinate_mapper):
        """Flank-trimmed coding-probability rows [chunks, bases], aligned with the labels handed to
        create_gene_annotation (decoder orientation; coords as the runner holds them)."""
        t0 = time.time()
        cod = np.asarray(coding_rows, dtype=np.float32)
        if cod.ndim != 2:
            raise ValueError(f"expected [chunks, bases] coding rows, got shape {cod.shape}")
        chunk_coords = list(coords)
        if strand == "-":
            cod = cod[::-1, ::-1]
            chunk_coords = chunk_coords[::-1]
        for row, c in zip(cod, chunk_coords):
            seq_name, start, end = c[0], int(c[2]), int(c[3])
            seq_len = inference_lengths.get(seq_name)
            valid_start = max(1, start) if seq_len is not None else start
            valid_end = min(end, int(seq_len)) if seq_len is not None else end
            if valid_end < valid_start:
                continue
            row = row[valid_start - start:valid_start - start + (valid_end - valid_start + 1)]
            for name, ostart, off, n in self._pieces(seq_name, valid_start, valid_end, coordinate_mapper):
                tr = self._track(name, strand)
                lo = ostart - 1
                self.log[f"{name}\t{strand}"]["overwritten_bases"] += int((~np.isnan(tr[lo:lo + n])).sum())
                tr[lo:lo + n] = row[off:off + n]
                self.touched.add((name, strand))
        self.seconds += time.time() - t0

    def remove_sequences(self, seq_names):
        removed = set(seq_names)
        for key in [k for k in self.tracks if k[0] in removed]:
            self.tracks.pop(key, None)
            self.touched.discard(key)
        if self.buffer is not None:
            for key in [k for k in self.buffer.index if k[0] in removed]:
                del self.buffer.index[key]

    def _crop_windows(self, annotation, inference_lengths, coordinate_mapper):
        wins = {}
        for tx in getattr(annotation, "transcripts", {}).values():
            for a, b in tx.get_type_coords("CDS", False):
                lo = max(1, int(a) - self.crop_bp)
                hi = min(int(inference_lengths.get(tx.chr, self.lengths.get(tx.chr, int(b) + self.crop_bp))),
                         int(b) + self.crop_bp)
                for name, ostart, _, n in self._pieces(tx.chr, lo, hi, coordinate_mapper):
                    wins.setdefault((name, tx.strand), []).append((ostart, ostart + n - 1))
        merged = {}
        for key, iv in wins.items():
            out = []
            for s, e in sorted(iv):
                if out and s <= out[-1][1] + 1:
                    out[-1][1] = max(out[-1][1], e)
                else:
                    out.append([s, e])
            merged[key] = out
        return merged

    def flush(self, annotation=None, inference_lengths=None, coordinate_mapper=None):
        """Save every sequence touched since the last flush (call after both strands of a group are decoded)."""
        t0 = time.time()
        if self.crop_bp and annotation is None:
            raise ValueError("crop mode needs the decoded annotation at flush time")
        crop = self._crop_windows(annotation, inference_lengths or {}, coordinate_mapper) if self.crop_bp else None
        for name, strand in sorted(self.touched):
            tr = self.tracks.pop((name, strand))
            if self.buffer is not None:
                self.buffer.store((name, strand), tr, crop.get((name, strand), []))
                continue
            tag = "plus" if strand == "+" else "minus"
            path = os.path.join(self.track_dir, f"{safe_name(name)}.{tag}.npz")
            arrays = {"name": np.array(name), "strand": np.array(strand), "length": np.array(len(tr))}
            if crop is None:
                arrays["coding"] = tr
                covered, stored = int((~np.isnan(tr)).sum()), len(tr)
            else:
                w = crop.get((name, strand), [])
                arrays["win_start"] = np.array([s for s, _ in w], np.int64)
                arrays["win_len"] = np.array([e - s + 1 for s, e in w], np.int64)
                arrays["win_coding"] = np.concatenate([tr[s - 1:e] for s, e in w]) if w else np.zeros(0, np.float32)
                covered, stored = int((~np.isnan(arrays["win_coding"])).sum()), int(arrays["win_coding"].size)
            self.save_npz(path + ".tmp.npz", **arrays)
            os.replace(path + ".tmp.npz", path)
            self.log[f"{name}\t{strand}"].update(file=os.path.basename(path), covered=covered, stored_bases=stored,
                                                 crop_bp=self.crop_bp, bytes=os.path.getsize(path))
        self.touched.clear()
        self.seconds += time.time() - t0

    def finish(self, annotation=None, inference_lengths=None, coordinate_mapper=None):
        self.flush(annotation, inference_lengths, coordinate_mapper)
        if self.buffer is not None:
            return
        files = {}
        for key, entry in self.log.items():
            files.setdefault(entry.get("file"), []).append(key)
        manifest = {"run": self.run_label, "n_labels": N_LABELS, "coding_labels": CODING_LABELS,
                    "crop_bp": self.crop_bp, "export_seconds": round(self.seconds, 1), "sequences": self.log,
                    "file_name_collisions": {f: k for f, k in files.items() if f and len(k) > 1}}
        path = os.path.join(self.out_dir, f"manifest.{safe_name(self.run_label)}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=1)
        return path
