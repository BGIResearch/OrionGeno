"""Filter existing OrionGeno transcript annotations without running prediction."""
import csv
import json
import logging
import os
from contextlib import ExitStack
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

from ..annotation_io import open_annotation_text
from . import annotation


def filtered_path(output):
    path = Path(output)
    plain = path.with_suffix('') if path.suffix.lower() == '.gz' else path
    return plain.with_name(plain.stem + '.filtered' + plain.suffix + path.name[len(plain.name):])


def _probability(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise ValueError(f'Expected a finite learned score or threshold in [0, 1], got {value!r}')
    return number


def _audit_scores(path):
    audit = Path(str(path) + '.filter_scores.tsv')
    scores = {}
    if not audit.is_file():
        return scores, False
    with audit.open(newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        by_gene = 'transcript_id' not in (reader.fieldnames or ())
        column = 'gene_id' if by_gene else 'transcript_id'
        for row in reader:
            key = (row['chrom'], row['strand'], row[column])
            if key in scores:
                raise ValueError(f'Duplicate score for {key} in {audit}')
            scores[key] = _probability(row['score'])
    return scores, by_gene


def _read_candidates(source, *, merge_input=False):
    from ..genome_annotation import gtf_rows_to_gff3_rows

    if source.stat().st_size == 0 and not Path(str(source) + '.filter.json').is_file():
        raise ValueError(f'Empty annotation without a completed scoring report: {source}')
    with open_annotation_text(source) as handle:
        rows = [line.rstrip('\r\n').split('\t') for line in handle if line.strip() and not line.startswith('#')]
    if any(len(row) != 9 for row in rows):
        raise ValueError(f'Malformed annotation in {source}')
    if not source.name.lower().removesuffix('.gz').endswith(('.gff', '.gff3')):
        rows = list(gtf_rows_to_gff3_rows(rows))
    genes, txs, _, problems = annotation.read_rows(rows, source=source)
    if problems:
        raise ValueError(f'Invalid annotation in {source}: {problems}')

    audit, by_gene = _audit_scores(source)
    scores = {}
    saved_thresholds = set()
    for row in rows:
        if row[2] not in ('transcript', 'mRNA'):
            continue
        attrs = annotation.attrs(row[8], False)
        key = (row[0], row[6], attrs['ID'])
        if not txs[key]['chain']:
            continue
        if 'learned_threshold' in attrs:
            saved_thresholds.add(_probability(attrs['learned_threshold']))
        gene = txs[key]['gene']
        precise = audit.get(gene if by_gene else key)
        if by_gene and precise is not None and sum(bool(txs[t]['chain']) for t in genes[gene]['tx']) != 1:
            precise = None  # Legacy gene-level TSV cannot distinguish sibling isoforms.
        attribute = attrs.get('learned_score')
        value = precise
        if merge_input and row[5] != '.':
            value = _probability(row[5])
        elif attribute is not None:
            value = _probability(attribute)
            if precise is not None and float(f'{precise:.4f}') != value:
                raise ValueError(f'Annotation and score table disagree for {key} in {source}')
        elif (merge_input or row[1] == 'OrionGeno') and row[5] != '.':
            value = _probability(row[5])  # Previous OrionGeno output used column 6.
            if precise is not None and precise != value:
                raise ValueError(f'Annotation and score table disagree for {key} in {source}')
        elif precise is None:
            raise ValueError(f'No transcript-level learned score for {key} in {source}')
        if key in scores:
            raise ValueError(f'Duplicate transcript {key} in {source}')
        scores[key] = precise if precise is not None else value
    return rows, genes, txs, scores, saved_thresholds


def _filter_file(source, dest, threshold):
    from ..prediction_format import write_formatted_rows
    from .scoring import _scored_rows

    rows, genes, txs, scores, saved_thresholds = _read_candidates(source)
    report = Path(str(source) + '.filter.json')
    if threshold is None and report.is_file():
        data = json.loads(report.read_text())
        threshold = data.get('default_threshold', data.get('threshold'))
    if threshold is None:
        if len(saved_thresholds) != 1:
            raise ValueError('Supply --gene-filter-threshold or the model checkpoint for this annotation.')
        threshold = saved_thresholds.pop()
    threshold = _probability(threshold)
    rejected = {key for key, score in scores.items() if score < threshold}
    write_formatted_rows(_scored_rows(rows, genes, txs, scores, rejected, threshold), dest)
    logging.info('Learned threshold %s retained %d/%d coding transcripts from %s',
                 threshold, len(scores)-len(rejected), len(scores), source)


def filter_existing_outputs(outputs, threshold):
    """Validate every selected track before publishing its filtered sibling."""
    with ExitStack() as scratch:
        pending = []
        sources = {Path(path).resolve() for path in outputs}
        if any(filtered_path(path).resolve() in sources for path in outputs):
            raise ValueError('A filtered output would overwrite a selected source annotation')
        for output in outputs:
            source = Path(output)
            target = filtered_path(source)
            directory = scratch.enter_context(TemporaryDirectory(dir=target.parent, prefix='.oriongeno-filter-'))
            staged = Path(directory)/target.name
            _filter_file(source, staged, threshold)
            pending.append((staged, target))
        for staged, target in pending:
            os.replace(staged, target)
            logging.info('Filtered annotation: %s', target)


def reuse_prediction(args, predict, output_arg):
    """Return True after handling a learned request using one or more existing tracks."""
    if getattr(args, 'gene_filter_mode', None) != 'learned' or not args.output_gene:
        return False
    output = getattr(args, output_arg, None)
    if not output:
        return False
    from ..checkpoint import checkpoint_gene_tracks
    from ..gene_tracks import prediction_track_paths, select_gene_tracks, select_prediction_gene_tracks
    from ..repeat_modes import repeat_output_path, repeat_output_requested, selected_repeat_head

    checkpoint = getattr(args, 'checkpoint', '') or ''
    selection = getattr(args, 'gene_tracks', None)
    if checkpoint:
        tracks = select_prediction_gene_tracks(selection, checkpoint_gene_tracks(checkpoint))
    elif selection not in (None, 'default', 'both', 'all'):
        tracks = select_gene_tracks(selection)
    else:
        tracks = ['anno1']
        available = ['anno1', 'anno2', 'anno3', 'anno4', 'anno5'] if selection == 'all' else ['anno1', 'anno2']
        for track, path in zip(available[1:], prediction_track_paths(output, available)[1:]):
            if Path(path).is_file():
                tracks.append(track)
    paths = prediction_track_paths(output, tracks)
    existing = [path for path in paths if Path(path).is_file()]
    if not existing:
        return False
    repeat_head = selected_repeat_head(args)
    if any(str(filtered_path(path)) in paths for path in existing):
        raise ValueError('A filtered output would overwrite a selected source annotation')
    limit = getattr(args, 'gene_filter_threshold', None)
    descriptor = Path(checkpoint)/'filter/filter.json' if checkpoint else None
    if limit is None and descriptor is not None and descriptor.is_file():
        limit = json.loads(descriptor.read_text(encoding='utf-8-sig')).get('threshold')
    filter_existing_outputs(existing, limit)
    for track, path in zip(tracks, paths):
        if path not in existing:
            child = copy(args)
            child.gene_tracks = track
            child.output_repeat = child.output_hite_repeat = False
            setattr(child, output_arg, path)
            predict(child)
    if repeat_output_requested(args) and not Path(repeat_output_path(output, repeat_head)).is_file():
        child = copy(args)
        child.output_gene = False
        predict(child)
    return True
