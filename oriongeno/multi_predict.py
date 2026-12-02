"""Window-level single-node prediction and persistent whole-record multi-node tasks."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from collections import deque
from pathlib import Path
from urllib.parse import unquote

from .annotation_io import (
    format_gff3_attributes,
    format_parsed_gff3_attributes,
    open_annotation_text,
)

from .cli_config import (
    add_gene_filter_arguments,
    auto_nonnegative_int,
    auto_positive_int,
    env_auto_nonnegative_int,
    env_auto_positive_int,
    env_bool,
    env_int,
    env_str,
    is_auto,
    str_to_bool,
)
from .constants import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_FLANK_SIZE,
    DEFAULT_FRAGMENTED_RECORD_THRESHOLD,
    DEFAULT_GENE_FILTER_MODE,
    DEFAULT_HMM_DECODE_BATCH,
    DEFAULT_PACK_SPACER_LEN,
    DEFAULT_PACK_TARGET_SIZE,
    DEFAULT_SEQUENCE_LENGTH,
)
from .data_processing.fasta_io import count_fasta_records, load_genome
from .data_processing.fragmented import prepare_inference_genome
from .data_processing.sequence_planning import compute_parallel_factor, sequence_window_cost
from .fasta_io import open_fasta_text
from .gff_outputs import (
    annotation_output_format,
    annotation_output_is_gff,
)
from .repeat_modes import (
    add_repeat_decoder_arguments,
    repeat_output_path,
    repeat_output_requested,
    selected_repeat_head,
    validate_repeat_output_options,
)
from .genome_annotation import (
    format_gtf_attributes,
    parse_gtf_attributes,
)
from .prediction_format import normalize_prediction_file
from . import multi_distributed as distributed
from .multi_distributed import (
    assigned_stage_shards, create_stage_manifest, manifest_output_paths,
    resolve_distributed_args,
)

# Public helpers retained for callers of the original distributed API.
__all__ = ["assigned_stage_shards", "create_stage_manifest", "manifest_output_paths",
           "resolve_distributed_args", "run_multi_prediction", "build_multi_parser"]

KEEP_TEMP_FASTA = env_bool("ORIONGENO_KEEP_TEMP_FASTA", False)
WORK_DIR_MARKER = ".oriongeno-multi-work-dir"
WORK_DIR_MARKER_CONTENT = "oriongeno-multi-v1\n"
LEGACY_WORK_DIR_ENTRIES = frozenset(
    {
        "merged.clean.gff",
        "merged.clean.repeat.gff",
        "merged.clean.hite_repeat.gff",
        "merged.gff",
        "merged.repeat.gff",
        "merged.hite_repeat.gff",
        "packed_input.fasta",
        "recheck",
        "recheck_input.fasta",
        "gene_recheck",
        "gene_recheck_input.fasta",
        "repeat_recheck",
        "repeat_recheck_input.fasta",
        "shard",
    }
)


def _auto_device_list():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible and visible.lower() not in {"none", "nodevfiles", "-1"}:
        devices = [item.strip() for item in visible.split(",") if item.strip()]
        if devices:
            return devices
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ["0"]
    devices = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return devices or ["0"]


def parse_device_list(value):
    if is_auto(value):
        return _auto_device_list()
    devices = [item.strip() for item in str(value or "").split(",") if item.strip()]
    if not devices:
        raise ValueError("--devices must contain at least one GPU id.")
    return devices


def validate_multi_args(args):
    """Validate multi-GPU arguments and return the requested devices."""
    try:
        validate_repeat_output_options(args)
        devices = parse_device_list(args.devices)
    except ValueError as error:
        logging.error(str(error))
        sys.exit(1)

    if not args.genome:
        logging.error("--genome or ORIONGENO_GENOME is required.")
        sys.exit(1)
    if not args.output:
        logging.error("--output or ORIONGENO_OUT is required.")
        sys.exit(1)
    if not args.checkpoint:
        logging.error("--checkpoint or ORIONGENO_CHECKPOINT is required.")
        sys.exit(1)
    if not args.output_gene and not repeat_output_requested(args):
        logging.error(
            "At least one of --output-gene, --output-repeat or --output-hite-repeat must be True."
        )
        sys.exit(1)
    distributed.validate_distributed_args(args, devices)
    if getattr(args, 'num_nodes', 1) > 1 and args.output_gene:
        from .coding_prob_export import scoring_requested
        if scoring_requested(args):
            raise ValueError('Embedded filtering currently supports one host.')
        from .checkpoint import checkpoint_gene_tracks
        from .gene_tracks import select_prediction_gene_tracks
        tracks = select_prediction_gene_tracks(getattr(args, 'gene_tracks', None), checkpoint_gene_tracks(args.checkpoint))
        if len(tracks) > 1:
            raise ValueError('Multiple gene tracks currently require single-host window scheduling.')
    return devices


def shard_dir_for_output(output_path):
    output_abs = os.path.abspath(output_path)
    root, _ = os.path.splitext(output_abs)
    return f"{root}.records"


def _path_is_within(path, directory):
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


def _validated_work_dir(work_dir, output_path):
    raw_work_dir = Path(os.path.abspath(os.path.expanduser(os.fspath(work_dir))))
    if raw_work_dir.is_symlink():
        raise RuntimeError(f"Refusing to use a symlink as --work-dir: {raw_work_dir}")

    resolved_work_dir = raw_work_dir.resolve()
    resolved_output = Path(output_path).expanduser().resolve()
    repo_root = Path(__file__).resolve().parent.parent
    current_dir = Path.cwd().resolve()
    dangerous_roots = {
        Path(resolved_work_dir.anchor),
        Path.home().resolve(),
        repo_root,
        current_dir,
    }
    if resolved_work_dir in dangerous_roots:
        raise RuntimeError(f"Refusing to use protected directory as --work-dir: {resolved_work_dir}")
    if _path_is_within(repo_root, resolved_work_dir) or _path_is_within(
        current_dir,
        resolved_work_dir,
    ):
        raise RuntimeError(
            f"Refusing to use a parent of the project or current directory as --work-dir: "
            f"{resolved_work_dir}"
        )
    if _path_is_within(resolved_output, resolved_work_dir):
        raise RuntimeError(
            f"Final output must be outside --work-dir because successful runs remove it: "
            f"{resolved_output}"
        )
    return resolved_work_dir


def _work_dir_marker_path(work_dir):
    return Path(work_dir) / WORK_DIR_MARKER


def _has_valid_work_dir_marker(work_dir):
    marker_path = _work_dir_marker_path(work_dir)
    if not marker_path.is_file():
        return False
    try:
        return marker_path.read_text(encoding="utf-8") == WORK_DIR_MARKER_CONTENT
    except OSError:
        return False


def _is_safe_legacy_work_dir(work_dir):
    entries = {entry.name for entry in Path(work_dir).iterdir()}
    return entries <= LEGACY_WORK_DIR_ENTRIES


def _mark_work_dir(work_dir):
    _work_dir_marker_path(work_dir).write_text(
        WORK_DIR_MARKER_CONTENT,
        encoding="utf-8",
    )


def prepare_work_dir(work_dir, output_path, keep_work_dir):
    """Create a dedicated work directory, safely replacing prior run data."""
    work_path = _validated_work_dir(work_dir, output_path)
    if work_path.exists():
        if not work_path.is_dir():
            raise RuntimeError(f"--work-dir exists but is not a directory: {work_path}")
        if not _has_valid_work_dir_marker(work_path) and not _is_safe_legacy_work_dir(
            work_path
        ):
            unknown_entries = sorted(
                entry.name
                for entry in work_path.iterdir()
                if entry.name not in LEGACY_WORK_DIR_ENTRIES
            )
            raise RuntimeError(
                "Refusing to delete or reuse an unrecognized --work-dir. "
                f"Unknown entries: {unknown_entries[:5]}"
            )
        if not keep_work_dir:
            shutil.rmtree(work_path)

    work_path.mkdir(parents=True, exist_ok=True)
    _mark_work_dir(work_path)
    return os.fspath(work_path)


def cleanup_work_dir(work_dir, output_path):
    """Remove a work directory only when this tool has marked it as owned."""
    work_path = _validated_work_dir(work_dir, output_path)
    if not work_path.exists():
        return
    if not _has_valid_work_dir_marker(work_path):
        logging.warning(
            "Work directory marker is missing or invalid; refusing automatic cleanup: %s",
            work_path,
        )
        return
    shutil.rmtree(work_path)


def fasta_opener(path, mode="rt"):
    return open_fasta_text(path, mode)


def iter_fasta_records(path):
    name = ""
    lines = []
    with fasta_opener(path, "rt") as file_obj:
        for line in file_obj:
            if line.startswith(">"):
                if name:
                    yield name, lines
                name = line[1:].strip().split()[0]
                lines = [line]
            else:
                lines.append(line)
    if name:
        yield name, lines


def write_fasta_record(file_obj, lines):
    for line in lines:
        file_obj.write(line)
        if not line.endswith("\n"):
            file_obj.write("\n")


def split_fasta_by_record(genome_path, shard_dir, num_shards):
    """Split FASTA by whole record using greedy base-count balancing."""
    os.makedirs(shard_dir, exist_ok=True)
    shard_paths = [os.path.join(shard_dir, f"input_{index}.fasta") for index in range(num_shards)]
    shard_handles = []
    shard_bases = [0] * num_shards
    shard_records = [0] * num_shards

    try:
        for path in shard_paths:
            shard_handles.append(open(path, "w", encoding="utf-8"))
        for _, lines in iter_fasta_records(genome_path):
            bases = sum(len(line.strip()) for line in lines[1:])
            shard_index = min(range(num_shards), key=lambda index: (shard_bases[index], shard_records[index], index))
            write_fasta_record(shard_handles[shard_index], lines)
            shard_bases[shard_index] += bases
            shard_records[shard_index] += 1
    finally:
        for handle in shard_handles:
            handle.close()

    logging.info(
        "Split %s FASTA records across %s device shards.",
        sum(shard_records),
        num_shards,
    )
    for index, path in enumerate(shard_paths):
        logging.info(
            "Shard %s: records=%s bases=%s path=%s",
            index,
            shard_records[index],
            shard_bases[index],
            path,
        )
    return shard_paths


def write_fasta_records(genome, output_path, names=None):
    from Bio import SeqIO

    selected = list(genome.values()) if names is None else [genome[name] for name in names if name in genome]
    output_dir = os.path.dirname(os.path.abspath(output_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file_obj:
        SeqIO.write(selected, file_obj, "fasta")
    return output_path


def remove_temp_fasta(path, reason):
    """Remove a generated FASTA once downstream shard FASTAs exist."""
    if KEEP_TEMP_FASTA:
        logging.info("Keeping temporary FASTA because ORIONGENO_KEEP_TEMP_FASTA is set: %s", path)
        return
    try:
        os.remove(path)
        logging.info("Removed temporary FASTA after %s: %s", reason, path)
    except FileNotFoundError:
        return


def prepare_multi_input(args, work_dir):
    assembly_mode = env_str("ORIONGENO_ASSEMBLY_MODE", "auto")
    fragmented_threshold = env_int(
        "ORIONGENO_FRAGMENTED_RECORD_THRESHOLD",
        DEFAULT_FRAGMENTED_RECORD_THRESHOLD,
    )
    if assembly_mode == "native":
        logging.info("Multi-GPU assembly mode: native")
        return os.path.abspath(args.genome), None, None

    record_count = count_fasta_records(args.genome)
    if assembly_mode == "auto" and record_count <= fragmented_threshold:
        logging.info(
            "Multi-GPU global packing skipped: records=%s threshold=%s.",
            record_count,
            fragmented_threshold,
        )
        return os.path.abspath(args.genome), None, None

    genome = load_genome(args.genome)
    inference_genome, coordinate_mapper = prepare_inference_genome(
        genome,
        assembly_mode=assembly_mode,
        seq_len=args.seq_len,
        flank_size=args.flank_size,
        min_seq_len=0,
        fragmented_record_threshold=fragmented_threshold,
        pack_threshold=0,
        pack_spacer_len=env_int("ORIONGENO_PACK_SPACER_LEN", DEFAULT_PACK_SPACER_LEN),
        pack_target_size=env_int("ORIONGENO_PACK_TARGET_SIZE", DEFAULT_PACK_TARGET_SIZE),
    )
    if not coordinate_mapper.has_packing:
        logging.info("Multi-GPU global packing not needed after genome inspection.")
        return os.path.abspath(args.genome), None, genome

    packed_fasta = os.path.join(work_dir, "packed_input.fasta")
    write_fasta_records(inference_genome, packed_fasta)
    logging.info(
        "Multi-GPU global packing enabled: %s input records -> %s inference records; packed FASTA=%s",
        coordinate_mapper.summary.get("kept_sequences"),
        coordinate_mapper.summary.get("inference_sequences"),
        packed_fasta,
    )
    return packed_fasta, coordinate_mapper, genome


def _attributes_are_gff3(attributes):
    first_item = str(attributes).strip().split(";", 1)[0].strip()
    if not first_item:
        return False
    equal_index = first_item.find("=")
    space_index = first_item.find(" ")
    return equal_index >= 0 and (space_index < 0 or equal_index < space_index)


def _prefix_identifier(value, prefix):
    if not value:
        return value
    return ",".join(
        part if part.startswith(f"{prefix}.") else f"{prefix}.{part}"
        for part in str(value).split(",")
        if part
    )


def _format_attributes_like(original_attributes, parsed):
    if _attributes_are_gff3(original_attributes):
        return format_parsed_gff3_attributes(parsed.items())
    gene_id = parsed.pop("gene_id", "")
    transcript_id = parsed.pop("transcript_id", "")
    extra = [f'{key} "{value}";' for key, value in parsed.items()]
    return format_gtf_attributes(gene_id, transcript_id, extra)


def prefix_annotation_attributes(attributes, prefix):
    parsed = parse_gtf_attributes(attributes)
    if _attributes_are_gff3(attributes):
        for key in ("ID", "Parent"):
            if key in parsed:
                parsed[key] = _prefix_identifier(parsed[key], prefix)
        return format_parsed_gff3_attributes(parsed.items())

    if parsed.get("gene_id"):
        parsed["gene_id"] = f"{prefix}.{parsed['gene_id']}"
    if parsed.get("transcript_id"):
        parsed["transcript_id"] = f"{prefix}.{parsed['transcript_id']}"
    return _format_attributes_like(attributes, parsed)


def prefix_repeat_attributes(attributes, prefix):
    parsed = parse_gtf_attributes(attributes)
    if _attributes_are_gff3(attributes):
        repeat_id = parsed.get("ID", "")
        parsed["ID"] = f"{prefix}.{repeat_id}" if repeat_id else prefix
        return format_parsed_gff3_attributes(parsed.items())

    repeat_id = parsed.get("repeat_id", "")
    if repeat_id:
        parsed["repeat_id"] = f"{prefix}.{repeat_id}"
    else:
        parsed = {"repeat_id": prefix, **parsed}
    return " ".join(f'{key} "{value}";' for key, value in parsed.items())


def _parent_values(value):
    return [part for part in str(value or "").split(",") if part]


def normalize_gene_gff_ids(input_path, output_path):
    """Apply the same evidence-style schema and OG IDs as single-GPU output."""
    normalize_prediction_file(input_path, output_path)
    logging.info("Normalized final gene annotation: %s", output_path)


def normalize_repeat_gff_ids(input_path, output_path):
    """Write a temporary repeat annotation file with clean sequential repeat IDs."""
    repeat_ids = OrderedDict()
    records = []
    with open_annotation_text(input_path) as in_obj:
        for line in in_obj:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9:
                raise ValueError(f"Expected nine annotation columns in {input_path}")
            records.append(fields)
    records.sort(key=lambda fields: (fields[0], int(fields[3]), int(fields[4]), fields[6]))

    output_dir = os.path.dirname(os.path.abspath(output_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    is_gff = annotation_output_is_gff(output_path)
    with open_annotation_text(output_path, "w") as out_obj:
        if is_gff:
            out_obj.write("##gff-version 3\n")
        for fields in records:
            parsed = parse_gtf_attributes(fields[8])
            if _attributes_are_gff3(fields[8]):
                old_repeat_id = parsed.pop("ID", "")
                extras = {key: unquote(value) for key, value in parsed.items()}
            else:
                old_repeat_id = parsed.pop("repeat_id", "")
                extras = parsed
            if old_repeat_id not in repeat_ids:
                repeat_ids[old_repeat_id] = f"r{len(repeat_ids) + 1}"
            repeat_id = repeat_ids[old_repeat_id]
            if is_gff:
                fields[8] = format_gff3_attributes([("ID", repeat_id), *extras.items()])
            else:
                # Persistent workers emit GFF3 shards. Publish the same GTF
                # class schema as RepeatGffWriter after decoding GFF3 values.
                class_name = extras.pop("Class", None)
                if class_name is not None or "class_id" in extras:
                    name = extras.pop("Name", None)
                    if class_name is None:
                        class_name = name
                    if class_name is not None:
                        extras = {"repeat_class": class_name, **extras}
                attributes = []
                for key, value in {"repeat_id": repeat_id, **extras}.items():
                    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
                    attributes.append(f'{key} "{escaped}";')
                fields[8] = " ".join(attributes)
            out_obj.write("\t".join(fields) + "\n")
    logging.info("Normalized final repeat annotation IDs: %s repeats -> %s", len(repeat_ids), output_path)


def remap_annotation_fields(fields, coordinate_mapper):
    if coordinate_mapper is None or not coordinate_mapper.has_packing:
        return list(fields), set()
    sources = coordinate_mapper.source_names_for_interval(fields[0], fields[3], fields[4])
    mapped = coordinate_mapper.map_interval(fields[0], fields[3], fields[4])
    if mapped is None:
        return None, sources
    mapped_fields = list(fields)
    mapped_fields[0] = mapped.seq_name
    mapped_fields[3] = str(mapped.start)
    mapped_fields[4] = str(mapped.end)
    return mapped_fields, sources


def iter_gene_groups(input_path):
    groups = OrderedDict()
    transcript_to_gene = {}
    with open_annotation_text(input_path) as in_obj:
        for line_number, line in enumerate(in_obj, start=1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9:
                raise ValueError(f"Expected nine annotation columns at {input_path}:{line_number}")
            parsed = parse_gtf_attributes(fields[8])
            if _attributes_are_gff3(fields[8]):
                if fields[2] == "gene":
                    gene_id = parsed.get("ID", f"__nogene__{line_number}")
                elif fields[2] in {"mRNA", "transcript"}:
                    parents = _parent_values(parsed.get("Parent", ""))
                    gene_id = parents[0] if parents else f"__nogene__{line_number}"
                    transcript_id = parsed.get("ID", "")
                    if transcript_id and gene_id:
                        transcript_to_gene[transcript_id] = gene_id
                else:
                    parents = _parent_values(parsed.get("Parent", ""))
                    parent_id = parents[0] if parents else ""
                    gene_id = transcript_to_gene.get(parent_id, parent_id or f"__nogene__{line_number}")
            else:
                gene_id = parsed.get("gene_id", f"__nogene__{line_number}")
            groups.setdefault(gene_id, []).append(fields)
    return groups.values()


def merge_gene_gff_files(
    input_paths,
    output_path,
    coordinate_mapper=None,
    drop_sequences=None,
    prefix_base="part",
    append=False,
):
    output_dir = os.path.dirname(os.path.abspath(output_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    drop_sequences = set(drop_sequences or [])
    recheck_sequences = set()
    written = 0
    mode = "a" if append else "w"
    with open_annotation_text(output_path, mode) as out_obj:
        if not append and annotation_output_is_gff(output_path):
            out_obj.write("##gff-version 3\n")
        for shard_index, input_path in enumerate(input_paths):
            if not os.path.exists(input_path):
                continue
            prefix = f"{prefix_base}{shard_index}"
            for group in iter_gene_groups(input_path):
                mapped_group = []
                touched_sources = set()
                mapped_seq_names = set()
                invalid = False
                for fields in group:
                    if len(fields) != 9:
                        mapped_group.append(fields)
                        continue
                    mapped_fields, sources = remap_annotation_fields(fields, coordinate_mapper)
                    touched_sources.update(sources)
                    if mapped_fields is None:
                        invalid = True
                        continue
                    mapped_seq_names.add(mapped_fields[0])
                    mapped_group.append(mapped_fields)

                if invalid or len(mapped_seq_names) > 1:
                    recheck_sequences.update(touched_sources)
                    continue
                if mapped_seq_names & drop_sequences:
                    continue

                for fields in mapped_group:
                    if len(fields) == 9:
                        fields[8] = prefix_annotation_attributes(fields[8], prefix)
                        out_obj.write("\t".join(fields) + "\n")
                    else:
                        out_obj.write("\t".join(fields) + "\n")
                    written += 1
    logging.info("Merged gene annotation records: %s -> %s", written, output_path)
    return recheck_sequences


def merge_repeat_gff_files(
    input_paths,
    output_path,
    coordinate_mapper=None,
    drop_sequences=None,
    prefix_base="part",
    append=False,
):
    output_dir = os.path.dirname(os.path.abspath(output_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    drop_sequences = set(drop_sequences or [])
    recheck_sequences = set()
    written = 0
    mode = "a" if append else "w"
    with open_annotation_text(output_path, mode) as out_obj:
        if not append and annotation_output_is_gff(output_path):
            out_obj.write("##gff-version 3\n")
        for shard_index, input_path in enumerate(input_paths):
            if not os.path.exists(input_path):
                continue
            prefix = f"{prefix_base}{shard_index}"
            with open_annotation_text(input_path) as in_obj:
                for line in in_obj:
                    if not line.strip() or line.startswith("#"):
                        continue
                    fields = line.rstrip("\n").split("\t")
                    if len(fields) == 9:
                        mapped_fields, sources = remap_annotation_fields(fields, coordinate_mapper)
                        if mapped_fields is None:
                            recheck_sequences.update(sources)
                            continue
                        fields = mapped_fields
                        if fields[0] in drop_sequences:
                            continue
                        fields[8] = prefix_repeat_attributes(fields[8], prefix)
                        out_obj.write("\t".join(fields) + "\n")
                    else:
                        out_obj.write(line)
                    written += 1
    logging.info("Merged repeat annotation records: %s -> %s", written, output_path)
    return recheck_sequences


def build_prediction_args(args):
    """Forward public options to the shared prediction and annotation runner."""
    command = [
        "--genome",
        os.path.abspath(args.genome),
        "--output",
        os.path.abspath(args.output),
        "--checkpoint",
        os.path.abspath(args.checkpoint),
        "--length",
        str(args.seq_len),
        "--flank",
        str(args.flank_size),
        "--batch-size",
        str(args.batch_size),
        "--output-gene",
        str(args.output_gene),
        "--output-repeat",
        str(args.output_repeat),
        "--output-hite-repeat",
        str(getattr(args, "output_hite_repeat", False)),
        "--repeat-decoder",
        getattr(args, "repeat_decoder", "viterbi"),
        "--repeat-switch-penalty",
        str(getattr(args, "repeat_switch_penalty", 2.0)),
        "--gene-filter-mode",
        args.gene_filter_mode,
    ]
    if getattr(args, "gene_filter_threshold", None) is not None:
        command.extend(["--gene-filter-threshold", str(args.gene_filter_threshold)])
    command.extend(["--genetic-code", str(getattr(args, "genetic_code", 1)),
                    '--gene-tracks', getattr(args, 'gene_tracks', 'default')])
    if getattr(args, "hmm_parallel_factor", 0):
        command.extend(["--hmm-parallel-factor", str(args.hmm_parallel_factor)])
    if getattr(args, "hmm_decode_batch", None) is not None:
        command.extend(["--hmm-decode-batch", str(args.hmm_decode_batch)])
    if hasattr(args, "profile_hmm"):
        command.extend(["--profile-hmm", str(args.profile_hmm)])
    if getattr(args, "window_sizing", "legacy") != "legacy":
        command.extend(["--window-sizing", args.window_sizing])
    return command


def build_shard_command(args, shard_genome, shard_output):
    """Build the single-GPU prediction command for one FASTA shard."""
    command = [
        sys.executable,
        str(Path(__file__).resolve().parent.parent / "main.py"),
        "--genome",
        os.path.abspath(shard_genome),
        "--output",
        os.path.abspath(shard_output),
        "--checkpoint",
        os.path.abspath(args.checkpoint),
        "--length",
        str(args.seq_len),
        "--flank",
        str(args.flank_size),
        "--batch-size",
        str(args.batch_size),
        "--output-gene",
        str(args.output_gene),
        "--output-repeat",
        str(args.output_repeat),
        "--output-hite-repeat",
        str(getattr(args, "output_hite_repeat", False)),
        "--repeat-decoder",
        getattr(args, "repeat_decoder", "viterbi"),
        "--repeat-switch-penalty",
        str(getattr(args, "repeat_switch_penalty", 2.0)),
        "--gene-filter-mode",
        args.gene_filter_mode,
    ]
    if getattr(args, "gene_filter_threshold", None) is not None:
        command.extend(["--gene-filter-threshold", str(args.gene_filter_threshold)])
    command.extend(["--genetic-code", str(getattr(args, "genetic_code", 1)),
                    '--gene-tracks', getattr(args, 'gene_tracks', 'default')])
    if getattr(args, "hmm_parallel_factor", 0):
        command.extend(["--hmm-parallel-factor", str(args.hmm_parallel_factor)])
    if getattr(args, "hmm_decode_batch", 0):
        command.extend(["--hmm-decode-batch", str(args.hmm_decode_batch)])
    if getattr(args, "profile_hmm", False):
        command.extend(["--profile-hmm", str(args.profile_hmm)])
    if getattr(args, "window_sizing", "legacy") != "legacy":
        command.extend(["--window-sizing", args.window_sizing])
    return command


def launch_shard(args, device, shard_index, shard_genome, shard_output, shard_log, env_overrides=None):
    command = build_shard_command(args, shard_genome, shard_output)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    if env_overrides:
        env.update(env_overrides)
    log_obj = open(shard_log, "w", encoding="utf-8")
    try:
        process = subprocess.Popen(
            command,
            cwd=str(Path(__file__).resolve().parent.parent),
            env=env,
            stdout=log_obj,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except Exception:
        log_obj.close()
        raise
    logging.info("Launched shard %s on GPU %s; log=%s", shard_index, device, shard_log)
    return {"index": shard_index, "device": device, "process": process, "log_obj": log_obj, "log": shard_log}


def wait_for_shards(active):
    """Wait for shard subprocesses, stopping the run if any shard fails."""
    failed = []
    while active:
        time.sleep(1)
        for item in list(active):
            return_code = item["process"].poll()
            if return_code is None:
                continue
            item["log_obj"].close()
            active.remove(item)
            if return_code != 0:
                failed.append(item)
                logging.error(
                    "Shard %s failed on GPU %s with exit code %s. Log: %s",
                    item["index"],
                    item["device"],
                    return_code,
                    item["log"],
                )
            else:
                logging.info("Shard %s finished on GPU %s.", item["index"], item["device"])

        if failed:
            for item in active:
                item["process"].terminate()
            deadline = time.time() + 30
            for item in active:
                remaining = max(0, deadline - time.time())
                try:
                    item["process"].wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    item["process"].kill()
                    item["process"].wait()
                item["log_obj"].close()
            raise RuntimeError("One or more OrionGeno shard processes failed.")


def plan_sequence_tasks(args, input_fasta, task_dir, output_prefix):
    """Keep record boundaries and stable IDs; schedule by model-window work."""
    os.makedirs(task_dir, exist_ok=True)
    parallel_factor = getattr(args, "hmm_parallel_factor", 0) or compute_parallel_factor(
        args.seq_len + 2 * args.flank_size, args.seq_len,
    )
    tasks = []
    for index, (name, lines) in enumerate(iter_fasta_records(input_fasta)):
        bases = sum(len(line.strip()) for line in lines[1:])
        fasta = os.path.join(task_dir, f"input_{index}.fasta")
        with open(fasta, "w", encoding="utf-8") as handle:
            write_fasta_record(handle, lines)
        tasks.append({
            "index": index, "name": name, "bases": bases,
            "cost": sequence_window_cost(bases, args.seq_len, args.flank_size, parallel_factor),
            "genome": os.path.abspath(fasta),
            "output": os.path.abspath(os.path.join(task_dir, f"{output_prefix}_{index}.gff")),
            "done": os.path.abspath(os.path.join(task_dir, f"task_{index}.done.json")),
        })
    if not tasks:
        raise RuntimeError("No FASTA records available for multi-GPU prediction.")
    return sorted(tasks, key=lambda task: (-task["cost"], task["index"]))


def launch_sequence_worker(device, config_path, log_path):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    # The parent owns the global packing map and performs coordinate recovery.
    env["ORIONGENO_ASSEMBLY_MODE"] = "native"
    log_obj = open(log_path, "w", encoding="utf-8")
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "oriongeno.multi_worker", config_path],
            cwd=str(Path(__file__).resolve().parent.parent), env=env,
            stdin=subprocess.PIPE, stdout=log_obj, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8",
        )
    except BaseException:
        log_obj.close()
        raise
    return {"device": device, "process": process, "log_obj": log_obj,
            "log": log_path, "task": None}


def stop_sequence_workers(workers):
    """Reap every started child on success, startup failure or interruption."""
    for worker in workers:
        if worker["process"].poll() is None:
            worker["process"].terminate()
    deadline = time.monotonic() + 30
    for worker in workers:
        process = worker["process"]
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        finally:
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
            worker["log_obj"].close()


def run_shards(args, devices, input_fasta, work_dir, output_prefix, remove_input_after_split=False):
    task_dir = os.path.abspath(os.path.join(work_dir, output_prefix))
    tasks = plan_sequence_tasks(args, input_fasta, task_dir, output_prefix)
    # --keep-work-dir may reuse this directory. Old completion markers or
    # products cannot count as successful work in the new run.
    for task in tasks:
        for path in (
            task["done"], task["output"],
            repeat_output_path(task["output"], selected_repeat_head(args)),
        ):
            Path(path).unlink(missing_ok=True)
    if remove_input_after_split:
        remove_temp_fasta(input_fasta, f"creating {output_prefix} task FASTA files")
    with open(os.path.join(task_dir, "task_plan.json"), "w", encoding="utf-8") as handle:
        json.dump(tasks, handle, indent=2)
    if distributed.is_distributed_run(args):
        return distributed.run_controller_stage(args, devices, tasks, task_dir, output_prefix)
    return run_sequence_tasks(args, devices, tasks, task_dir)


def run_sequence_tasks(args, devices, tasks, task_dir, *, worker_prefix="worker", check_status=None):
    """Run a prepared set of whole-record tasks with one persistent worker per GPU."""
    if not tasks:
        return []
    config_path = os.path.join(task_dir, f"{worker_prefix}_config.json")
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(build_shard_command(args, tasks[0]["genome"], tasks[0]["output"])[2:], handle)

    pending = deque(tasks)
    workers = []
    try:
        for index, device in enumerate(devices[:len(tasks)]):
            workers.append(launch_sequence_worker(
                device, config_path, os.path.join(task_dir, f"{worker_prefix}_{index}.log"),
            ))
        active = list(workers)
        while active:
            if check_status is not None:
                check_status()
            for worker in list(active):
                process, task = worker["process"], worker["task"]
                return_code = process.poll()
                if return_code is not None:
                    if return_code != 0 or task is not None or not worker.get("stopping"):
                        raise RuntimeError(
                            f"GPU {worker['device']} worker exited unexpectedly ({return_code}); "
                            f"task={task and task['name']}; log={worker['log']}"
                        )
                    active.remove(worker)
                    continue
                if task is not None and os.path.exists(task["done"]):
                    with open(task["done"], encoding="utf-8") as handle:
                        result = json.load(handle)
                    if result["index"] != task["index"]:
                        raise RuntimeError(f"Mismatched task completion: {task['done']}")
                    logging.info("GPU %s completed %s in %.2fs", worker["device"],
                                 task["name"], result["seconds"])
                    worker["task"] = None
                if worker["task"] is None and not worker.get("stopping"):
                    if pending:
                        task = pending.popleft()
                        worker["task"] = task
                        process.stdin.write(json.dumps(task) + "\n")
                        process.stdin.flush()
                        logging.info("GPU %s claimed %s: bases=%s window_work=%s",
                                     worker["device"], task["name"], task["bases"], task["cost"])
                    else:
                        process.stdin.close()
                        worker["stopping"] = True
            if active:
                time.sleep(0.1)
    finally:
        stop_sequence_workers(workers)
    # Completion order must not change ID assignment or merge precedence.
    return [task["output"] for task in sorted(tasks, key=lambda task: task["index"])]




def _final_staging_path(work_dir, output_path, product):
    """Match both syntax and compression to the public destination before rename."""
    suffix = ".gff3" if annotation_output_is_gff(output_path) else ".gtf"
    if os.fspath(output_path).lower().endswith(".gz"):
        suffix += ".gz"
    return os.path.join(work_dir, f"merged.clean.{product}{suffix}")


def run_multi_prediction(args):
    from .gene_filter.refilter import reuse_prediction
    if str(getattr(args, 'num_nodes', 1)) == '1' and reuse_prediction(args, run_multi_prediction, 'output'):
        return
    from .genetic_code import genetic_code_id
    args.genetic_code = genetic_code_id(getattr(args, "genetic_code", 1))
    devices = validate_multi_args(args)

    if not distributed.is_distributed_run(args):
        from .window_pool import run_window_prediction

        # Preserve callers that construct the legacy namespace directly.
        if not hasattr(args, "window_task_size"):
            args.window_task_size = 32
        return run_window_prediction(args, devices)

    output_path = os.path.abspath(args.output)
    repeat_head = selected_repeat_head(args)
    output_repeat = repeat_output_requested(args)
    repeat_path = repeat_output_path(output_path, repeat_head)
    requested_work_dir = args.work_dir or shard_dir_for_output(output_path)
    if distributed.is_distributed_run(args) and args.node_rank != 0:
        return distributed.run_distributed_worker(
            args, devices, os.fspath(_validated_work_dir(requested_work_dir, output_path)),
        )
    work_dir = prepare_work_dir(
        requested_work_dir,
        output_path,
        args.keep_work_dir,
    )

    staged_output_path = os.path.join(work_dir, "merged.gff")
    staged_repeat_path = repeat_output_path(staged_output_path, repeat_head)

    success = False
    try:
        if distributed.is_distributed_run(args):
            distributed.start_controller(args, devices, work_dir)
        input_fasta, coordinate_mapper, original_genome = prepare_multi_input(args, work_dir)
        shard_outputs = run_shards(
            args,
            devices,
            input_fasta,
            work_dir,
            "shard",
            remove_input_after_split=coordinate_mapper is not None and coordinate_mapper.has_packing,
        )

        gene_recheck_sequences = set()
        repeat_recheck_sequences = set()
        audit_outputs = list(shard_outputs)
        if args.output_gene:
            gene_recheck_sequences.update(
                merge_gene_gff_files(
                    shard_outputs,
                    staged_output_path,
                    coordinate_mapper=coordinate_mapper,
                )
            )
        if output_repeat:
            repeat_recheck_sequences.update(
                merge_repeat_gff_files(
                    [repeat_output_path(path, repeat_head) for path in shard_outputs],
                    staged_repeat_path,
                    coordinate_mapper=coordinate_mapper,
                )
            )

        for product, sequences in (
            ("gene", gene_recheck_sequences), ("repeat", repeat_recheck_sequences),
        ):
            if not sequences:
                continue
            if original_genome is None:
                logging.warning(
                    "Detected cross-N %s shard predictions, but original genome records are unavailable for re-prediction.",
                    product,
                )
                continue
            recheck_sequences = sorted(sequences)
            logging.info(
                "Re-predicting %s original scaffolds for %s shard predictions that crossed N spacers.",
                len(recheck_sequences), product,
            )
            stage = f"{product}_recheck"
            retry_fasta = os.path.join(work_dir, f"{stage}_input.fasta")
            write_fasta_records(original_genome, retry_fasta, recheck_sequences)
            retry_outputs = run_shards(
                args,
                devices,
                retry_fasta,
                work_dir,
                stage,
                remove_input_after_split=True,
            )
            if product == "gene":
                audit_outputs.extend(retry_outputs)
                merge_gene_gff_files(
                    shard_outputs,
                    staged_output_path,
                    coordinate_mapper=coordinate_mapper,
                    drop_sequences=recheck_sequences,
                )
                merge_gene_gff_files(
                    retry_outputs,
                    staged_output_path,
                    prefix_base="recheck",
                    append=True,
                )
            else:
                merge_repeat_gff_files(
                    [repeat_output_path(path, repeat_head) for path in shard_outputs],
                    staged_repeat_path,
                    coordinate_mapper=coordinate_mapper,
                    drop_sequences=recheck_sequences,
                )
                merge_repeat_gff_files(
                    [repeat_output_path(path, repeat_head) for path in retry_outputs],
                    staged_repeat_path,
                    prefix_base="recheck",
                    append=True,
                )
        if output_repeat:
            os.makedirs(os.path.dirname(repeat_path) or ".", exist_ok=True)
            normalized_repeat_path = _final_staging_path(work_dir, repeat_path, repeat_head)
            normalize_repeat_gff_ids(staged_repeat_path, normalized_repeat_path)
            os.replace(normalized_repeat_path, repeat_path)
            logging.info("Final repeat %s output: %s", annotation_output_format(repeat_path), repeat_path)
        if args.output_gene:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path + ".hmm_boundaries.jsonl", "w", encoding="utf-8") as audit:
                for task_output in audit_outputs:
                    source = task_output + ".hmm_boundaries.jsonl"
                    if os.path.exists(source):
                        with open(source, encoding="utf-8") as handle:
                            for line in handle:
                                row = json.loads(line)
                                row["task"] = os.path.basename(task_output)
                                row["coordinate_space"] = "task_input"
                                audit.write(json.dumps(row) + "\n")
            normalized_output_path = _final_staging_path(work_dir, output_path, "gene")
            normalize_gene_gff_ids(staged_output_path, normalized_output_path)
            os.replace(normalized_output_path, output_path)
            logging.info("Final gene %s output: %s", annotation_output_format(output_path), output_path)
        if distributed.is_distributed_run(args):
            distributed.finish_controller(args)
        success = True
    except BaseException as error:
        if distributed.is_distributed_run(args):
            distributed.report_failure(args, error)
        raise
    finally:
        if success and not args.keep_work_dir and os.path.exists(work_dir):
            cleanup_work_dir(work_dir, output_path)
        elif not success:
            logging.error("Multi-GPU run did not complete; keeping work directory for recovery: %s", work_dir)


def build_multi_parser(prog="main.py multi"):
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Run OrionGeno with window-level single-node or whole-record multi-node scheduling.",
    )
    parser.add_argument("--window-task-size", type=int, default=32,
                        help="Maximum windows per worker job on one node; "
                        "short waves are balanced across devices.")
    parser.add_argument("--window-sizing", choices=("legacy", "compact-short", "compact"),
                        default="legacy", help="Optional N-padding reduction; may change predictions.")
    parser.add_argument("--genome", default=env_str("ORIONGENO_GENOME", ""))
    parser.add_argument("--output", default=env_str("ORIONGENO_OUT", ""))
    parser.add_argument("--checkpoint", default=env_str("ORIONGENO_CHECKPOINT", ""))
    from .genetic_code import add_genetic_code_argument
    add_genetic_code_argument(parser)
    parser.add_argument(
        "--devices",
        default=env_str("ORIONGENO_DEVICES", "auto"),
        help="Comma-separated GPU IDs, or 'auto' to use CUDA_VISIBLE_DEVICES/nvidia-smi.",
    )
    parser.add_argument(
        "--length",
        dest="seq_len",
        type=int,
        default=env_int("ORIONGENO_SEQ_LEN", DEFAULT_SEQUENCE_LENGTH),
    )
    parser.add_argument(
        "--flank",
        dest="flank_size",
        type=int,
        default=env_int("ORIONGENO_FLANK_SIZE", DEFAULT_FLANK_SIZE),
    )
    parser.add_argument(
        "--batch-size",
        type=auto_positive_int,
        default=env_auto_positive_int("ORIONGENO_BATCH_SIZE", DEFAULT_BATCH_SIZE),
        help="Model-forward batch size per GPU. Use 'auto' to estimate once inside each persistent worker.",
    )
    parser.add_argument(
        "--hmm-parallel-factor",
        type=int,
        default=env_int("ORIONGENO_HMM_PARALLEL_FACTOR", 0),
        help="Override the HMM chunk-parallel factor. Use 0 to choose it automatically.",
    )
    parser.add_argument(
        "--hmm-decode-batch",
        type=auto_nonnegative_int,
        default=env_auto_nonnegative_int(
            "ORIONGENO_HMM_DECODE_BATCH",
            DEFAULT_HMM_DECODE_BATCH,
        ),
        help=(
            "HMM Viterbi decode batch size, decoupled from --batch-size. Larger "
            "values improve CPU Viterbi batch-level parallelism and amortize "
            "per-step CUDA kernel-launch overhead on the GPU fallback path; "
            "CUDA OOM is handled by halving and retrying. "
            "Use 'auto' for a conservative tuned value; use 0 to reuse the "
            "model-forward batch size (legacy behavior)."
        ),
    )
    parser.add_argument(
        "--profile-hmm",
        type=str_to_bool,
        default=env_bool("ORIONGENO_PROFILE_HMM", False),
        help="Print per-batch HMM timing breakdowns.",
    )
    parser.add_argument('--gene-tracks', default=env_str('ORIONGENO_GENE_TRACKS', 'default'),
                        help='First two saved tracks by default; use all (up to five), or a list such as anno1,anno3.')
    parser.add_argument("--output-gene", type=str_to_bool, default=env_bool("ORIONGENO_OUTPUT_GENE", True))
    parser.add_argument(
        "--output-repeat", type=str_to_bool,
        default=env_bool("ORIONGENO_OUTPUT_REPEAT", False),
        help="Write binary repeat annotations; mutually exclusive with --output-hite-repeat.",
    )
    parser.add_argument(
        "--output-hite-repeat", type=str_to_bool,
        default=env_bool("ORIONGENO_OUTPUT_HITE_REPEAT", False),
        help="Write HiTE repeat classes; mutually exclusive with --output-repeat.",
    )
    add_repeat_decoder_arguments(parser)
    add_gene_filter_arguments(parser, DEFAULT_GENE_FILTER_MODE)
    parser.add_argument("--work-dir", default="")
    parser.add_argument("--keep-work-dir", action="store_true")
    distributed.add_distributed_arguments(parser)
    return parser
