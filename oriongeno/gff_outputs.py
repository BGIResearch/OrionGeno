"""Gene filtering and GFF-oriented annotation output helpers."""

from __future__ import annotations

import copy
import logging
import os

import numpy as np

from .constants import DEFAULT_GENE_FILTER_MODE
from .annotation_io import format_gff3_attributes, open_annotation_text


def annotation_output_is_gff(output_path):
    path_text = os.fspath(output_path).lower()
    if path_text.endswith(".gz"):
        path_text = path_text[:-3]
    return os.path.splitext(path_text)[1] in {".gff", ".gff3"}


def annotation_output_format(output_path):
    return "GFF" if annotation_output_is_gff(output_path) else "GTF"


def repeat_output_path(output_base, repeat_head="repeat"):
    """Return the user-facing repeat annotation path beside the requested output."""
    if repeat_head not in {"repeat", "hite_repeat"}:
        raise ValueError(f"Unknown repeat head: {repeat_head!r}")
    path = os.fspath(output_base)
    compression = ".gz" if path.lower().endswith(".gz") else ""
    root, ext = os.path.splitext(path[:-3] if compression else path)
    if ext:
        return f"{root}.{repeat_head}{ext}{compression}"
    return f"{root}.{repeat_head}.gff{compression}"


def _reset_transcript_lines(transcript):
    transcript.transcript_lines = {}
    transcript.start = -1
    transcript.end = -1
    transcript.cds_len = -1
    transcript.cds_coords = {}
    transcript.source_method = ""


def _clip_annotation_line_to_bounds(line, seq_len):
    clipped = list(line)
    start = int(clipped[3])
    end = int(clipped[4])
    if end < 1 or start > seq_len:
        return None
    clipped[3] = max(1, start)
    clipped[4] = min(seq_len, end)
    if clipped[3] > clipped[4]:
        return None
    return clipped


def _clip_transcripts_to_bounds(transcripts, genome_seq_dict):
    regenerated_features = {"gene", "transcript", "intron", "start_codon", "stop_codon"}
    removed_transcripts = []
    removed_features = 0
    clipped_features = 0

    for transcript_id, transcript in list(transcripts.items()):
        seq_len = genome_seq_dict.get(transcript.chr)
        if seq_len is None:
            continue

        original_lines = transcript.transcript_lines
        _reset_transcript_lines(transcript)
        for feature_type, lines in original_lines.items():
            if feature_type in regenerated_features:
                continue
            for line in lines:
                clipped = _clip_annotation_line_to_bounds(line, int(seq_len))
                if clipped is None:
                    removed_features += 1
                    continue
                if clipped[3] != int(line[3]) or clipped[4] != int(line[4]):
                    clipped_features += 1
                transcript.add_line(clipped)

        if "CDS" not in transcript.transcript_lines and "exon" not in transcript.transcript_lines:
            removed_transcripts.append(transcript_id)
            continue
        transcript.check_splits()
        transcript.redo_phase()

    for transcript_id in removed_transcripts:
        transcripts.pop(transcript_id, None)

    return {
        "clipped_features": clipped_features,
        "removed_features": removed_features,
        "removed_transcripts": len(removed_transcripts),
    }


def _write_prediction_gff(transcripts, output_path, id_prefix, genome_seq_dict=None, genome=None, genetic_code=1,
                          learned_filter=None, gene_filter_mode="learned", gene_filter_threshold=None):
    from .genome_annotation import Anno
    from .prediction_format import annotation_prediction_rows, write_prediction_annotation

    annotation = Anno("", "oriongeno")
    # Clipping replaces these dictionaries and copies each retained row itself.
    copy_memo = {id(tx.transcript_lines): tx.transcript_lines for tx in transcripts.values()
                 if genome_seq_dict is not None and tx.chr in genome_seq_dict}
    annotation.add_transcripts(copy.deepcopy(transcripts, memo=copy_memo))
    if genome_seq_dict is not None:
        clip_stats = _clip_transcripts_to_bounds(annotation.transcripts, genome_seq_dict)
        if any(clip_stats.values()):
            logging.info(
                "Adjusted out-of-bound annotation coordinates: %s clipped features, "
                "%s removed features, %s removed transcripts.",
                clip_stats["clipped_features"],
                clip_stats["removed_features"],
                clip_stats["removed_transcripts"],
            )
    annotation.norm_tx_format()
    annotation.find_genes()
    annotation.rename_tx_ids(id_prefix)
    options = dict(genome=genome, gene_prefix=f"{id_prefix}_OG" if id_prefix else "OG", genetic_code=genetic_code)
    if learned_filter is None:
        write_prediction_annotation(annotation, output_path, **options)
    else:
        from .gene_filter.scoring import score_prediction_rows

        probabilities, assets, spec = learned_filter
        rows = annotation_prediction_rows(annotation, **options)
        score_prediction_rows(rows, genome, probabilities, output_path, assets, spec,
                              mode=gene_filter_mode, threshold=gene_filter_threshold)
    return annotation


class RepeatGffWriter:
    """Collect raw repeat-head labels and write positive runs as annotation rows."""

    def __init__(
        self,
        output_base,
        id_prefix="",
        coordinate_mapper=None,
        repeat_head="repeat",
        class_names=None,
    ):
        self.output_path = repeat_output_path(output_base, repeat_head)
        self.repeat_head = repeat_head
        self.class_names = tuple(class_names) if class_names is not None else ("BACKGROUND", "REPEAT")
        if repeat_head == "hite_repeat" and class_names is None:
            raise ValueError("HiTE output requires checkpoint class names.")
        if len(self.class_names) < 2 or (repeat_head == "repeat" and len(self.class_names) != 2):
            raise ValueError("Repeat output class names do not match the selected head.")
        if repeat_head == "hite_repeat":
            from .repeat_modes import HITE_REPEAT_CLASS_NAMES
            if self.class_names != HITE_REPEAT_CLASS_NAMES:
                raise ValueError("HiTE output requires the canonical 13-class multilabel ontology.")
        self.id_prefix = id_prefix
        self.coordinate_mapper = coordinate_mapper
        self.records = []
        self._last_by_key = {}
        self.recheck_sequences = set()

    def _append_interval(self, seq_name, strand, start, end, class_id=1):
        if end < start:
            return
        key = (seq_name, strand, class_id) if self.repeat_head == "hite_repeat" else (seq_name, strand)
        last = self._last_by_key.get(key)
        if last is not None and start <= last["end"] + 1 and end >= last["start"] - 1:
            last["start"] = min(last["start"], start)
            last["end"] = max(last["end"], end)
            return
        record = {
            "seq_name": seq_name,
            "strand": strand,
            "start": start,
            "end": end,
        }
        if self.repeat_head == "hite_repeat":
            record["class_id"] = int(class_id)
        self.records.append(record)
        self._last_by_key[key] = record

    def add_predictions(self, repeat_labels, coords, strand, genome_seq_dict):
        labels = [np.asarray(row) for row in repeat_labels]
        chunk_coords = list(coords)
        if len(labels) != len(chunk_coords):
            raise ValueError("Repeat chunks and source coordinates must have the same count.")
        if strand == "-":
            # Reverse rows and sequence positions, keeping the class axis fixed.
            labels = [row[::-1] for row in reversed(labels)]
            chunk_coords = chunk_coords[::-1]

        for chunk_labels, coord in zip(labels, chunk_coords):
            seq_name = coord[0]
            start = int(coord[2])
            end = int(coord[3])
            seq_len = genome_seq_dict.get(seq_name)
            if seq_len is None:
                valid_start = start
                valid_end = end
            else:
                valid_start = max(1, start)
                valid_end = min(end, int(seq_len))
            if valid_end < valid_start:
                continue

            label_start = valid_start - start
            label_end = label_start + (valid_end - valid_start + 1)
            valid_labels = np.asarray(chunk_labels[label_start:label_end])
            if valid_labels.size == 0:
                continue

            if self.repeat_head == "hite_repeat":
                if (valid_labels.ndim != 2 or valid_labels.shape[1] != len(self.class_names)
                        or not (np.issubdtype(valid_labels.dtype, np.integer) or valid_labels.dtype == np.bool_)
                        or not np.all((valid_labels == 0) | (valid_labels == 1))):
                    raise ValueError("HiTE predictions must be 13-channel binary multi-hot labels.")
                # Every foreground channel owns its own intervals. Overlap is retained.
                masks = [(class_id, valid_labels[:, class_id].astype(bool))
                         for class_id in range(1, len(self.class_names))]
            else:
                if valid_labels.ndim != 1:
                    raise ValueError("Binary repeat predictions must have one label per base.")
                masks = [(1, valid_labels == 1)]
            for class_id, positive in masks:
                if not positive.any():
                    continue
                padded = np.pad(positive.astype(np.int8), (1, 1))
                changes = np.diff(padded)
                run_starts, run_ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1) - 1
                for run_start, run_end in zip(run_starts, run_ends):
                    interval_start = valid_start + int(run_start)
                    interval_end = valid_start + int(run_end)
                    if self.coordinate_mapper is not None:
                        mapped = self.coordinate_mapper.map_interval(seq_name, interval_start, interval_end)
                        if mapped is None:
                            self.recheck_sequences.update(self.coordinate_mapper.source_names_for_interval(
                                seq_name, interval_start, interval_end))
                            continue
                        self._append_interval(mapped.seq_name, strand, mapped.start, mapped.end, class_id)
                        continue
                    self._append_interval(seq_name, strand, interval_start, interval_end, class_id)

    def remove_sequences(self, seq_names):
        remove = set(seq_names)
        if not remove:
            return
        self.records = [
            record for record in self.records if record["seq_name"] not in remove
        ]
        self._last_by_key = {}
        for record in self.records:
            key = (record["seq_name"], record["strand"])
            if self.repeat_head == "hite_repeat":
                key += (record["class_id"],)
            self._last_by_key[key] = record

    def consume_recheck_sequences(self):
        seq_names = sorted(self.recheck_sequences)
        self.recheck_sequences.clear()
        return seq_names

    def write(self):
        output_dir = os.path.dirname(os.path.abspath(self.output_path))
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        sorted_records = sorted(
            self.records,
            key=lambda record: (
                record["seq_name"],
                record["start"],
                record["end"],
                record["strand"],
                record.get("class_id", 1),
            ),
        )
        with open_annotation_text(self.output_path, "w") as file_obj:
            if annotation_output_is_gff(self.output_path):
                file_obj.write("##gff-version 3\n")
            for index, record in enumerate(sorted_records, start=1):
                repeat_id = f"{self.id_prefix}r{index}" if self.id_prefix else f"r{index}"
                if annotation_output_is_gff(self.output_path):
                    items = [("ID", repeat_id)]
                    if self.repeat_head == "hite_repeat":
                        class_id = record["class_id"]
                        items.extend([("Name", self.class_names[class_id]),
                                      ("Class", self.class_names[class_id]), ("class_id", class_id)])
                    attributes = format_gff3_attributes(items)
                else:
                    attributes = f'repeat_id "{repeat_id}";'
                    if self.repeat_head == "hite_repeat":
                        name = self.class_names[record["class_id"]].replace("\\", "\\\\").replace('"', '\\"')
                        attributes += f' repeat_class "{name}"; class_id "{record["class_id"]}";'
                fields = [
                    record["seq_name"],
                    "OrionGeno",
                    "repeat_region",
                    str(record["start"]),
                    str(record["end"]),
                    ".",
                    record["strand"],
                    ".",
                    attributes,
                ]
                file_obj.write("\t".join(fields) + "\n")
        logging.info("Repeat %s records: %s", annotation_output_format(self.output_path), len(sorted_records))
        logging.info("Repeat %s output: %s", annotation_output_format(self.output_path), self.output_path)
        return self.output_path


def filter_and_write_outputs(
    annotation,
    genome,
    genome_seq_dict,
    output_path,
    id_prefix,
    gene_filter_mode=DEFAULT_GENE_FILTER_MODE,
    genetic_code=1,
    learned_filter=None,
    gene_filter_threshold=None,
):
    mode = (gene_filter_mode or DEFAULT_GENE_FILTER_MODE).lower()
    if (mode == "learned" or gene_filter_threshold is not None) and learned_filter is None:
        raise ValueError("Learned gene filtering requires the model filter and coding probabilities")
    transcripts = annotation.transcripts
    if mode not in {"none", "learned"}:
        raise ValueError(f"Unsupported gene_filter_mode: {mode!r}")
    logging.info("Gene %s output (%s filter): processing %s transcripts for %s.",
                 annotation_output_format(output_path), mode, len(transcripts), output_path)
    return _write_prediction_gff(
        transcripts, output_path, id_prefix, genome_seq_dict=genome_seq_dict, genome=genome,
        genetic_code=genetic_code, learned_filter=learned_filter, gene_filter_mode=mode,
        gene_filter_threshold=gene_filter_threshold,
    )
