"""Reference-free 59-feature scoring for the embedded XGB-XT gene filter."""

from collections import defaultdict
import csv
import gzip
import json
import time
import os
import logging
from pathlib import Path
from urllib.parse import unquote


from . import annotation as X, context as B, features as F, features_extra as E


def build_examples(genome, prediction, tracks, repairs):
    genes, txs, _, problems = X.read_annotation(prediction, gtf=False)

    def load_track(chrom, strand):
        return B.track(
            Path(tracks) / "tracks" / f"{B.safe(chrom)}.{'plus' if strand == '+' else 'minus'}.npz"
        )

    return _build_examples(
        genes, txs, problems, lambda names: B.read_genome(genome, names), load_track, repairs
    )


def _build_examples(genes, txs, problems, load_sequences, load_track, repairs):
    import numpy as np

    if problems:
        raise ValueError(f"Prediction parsing failed: {problems}")
    coding = {key: tx["chain"] for key, tx in txs.items() if tx["chain"]}
    seqs = load_sequences({k[0] for k in coding})
    regions, _, _ = B.repaired_regions(repairs, set(seqs))
    by_strand = defaultdict(list)
    for key in coding:
        by_strand[key[0], key[1]].append(key)
    probs_cat = []
    exons_cat = []
    metadata = []
    chains = []
    seq_off = [0]
    ex_off = [0]
    for (chrom, strand), keys in sorted(by_strand.items()):
        cod = load_track(chrom, strand)
        length = len(cod)
        if length != len(seqs[chrom]):
            raise ValueError(f"Probability/sequence length mismatch for {chrom}")
        orient = (
            (lambda iv: [(x - 1, y - 1) for x, y in iv])
            if strand == "+"
            else (lambda iv: [(length - y, length - x) for x, y in reversed(iv)])
        )
        tr = cod if strand == "+" else cod[::-1].copy()
        oriented = {key: orient(coding[key]) for key in keys}
        seq = seqs[chrom]
        for key in sorted(keys, key=lambda k: coding[k][0]):
            ex = oriented[key]
            wins = B.gene_windows(ex, length, B.RADIUS)
            starts = []
            cum = 0
            for a, b in wins:
                starts.append((a, cum))
                cum += b - a
            pos = np.concatenate(
                [
                    np.arange(a, b + 1, dtype=np.int64) + [c - w for w, c in starts if w <= a][-1]
                    for a, b in ex
                ]
            )
            gp = np.concatenate([tr[a:b] for a, b in wins])
            if not np.isfinite(gp).all():
                raise ValueError(f"Missing coding probabilities for {chrom} {strand} {key[2]}")
            probs_cat.append(gp)
            exons_cat.append(pos)
            seq_off.append(seq_off[-1] + cum)
            ex_off.append(ex_off[-1] + len(pos))
            chain = coding[key]
            cds = "".join(seq[a - 1 : b] for a, b in chain)
            oriented_cds = cds.upper() if strand == "+" else cds.upper().translate(B.COMP)[::-1]
            lo, hi = chain[0][0], chain[-1][1]
            utr = any(
                not (hi < a or lo > b) and st in (None, strand)
                for a, b, st in regions.get(chrom, ())
            )
            chains.append(chain)
            metadata.append(
                dict(
                    chrom=chrom,
                    strand=strand,
                    id=key[2],
                    gene_id=txs[key]["gene"][2],
                    rule_keep=int(B.splice_rule_keep(chain, strand, seq)),
                    cds_bases=sum(b - a + 1 for a, b in chain),
                    exons=len(chain),
                    single_exon=int(len(chain) == 1),
                    start=lo,
                    end=hi,
                    masked_fraction=round(sum(c.islower() for c in cds) / max(1, len(cds)), 4),
                    utr_repair_region=int(utr),
                    flags=B.coding_flags(oriented_cds),
                )
            )
    arrays = (
        np.concatenate(probs_cat) if probs_cat else np.zeros(0, np.float32),
        np.array(seq_off, np.int64),
        np.concatenate(exons_cat) if exons_cat else np.zeros(0, np.int32),
        np.array(ex_off, np.int64),
    )
    return metadata, chains, seqs, arrays, len(genes)


def extract_features(genome, prediction, tracks, prior_file):
    examples = build_examples(genome, prediction, tracks, str(prediction) + ".utr_repairs.jsonl")
    return _feature_matrix(examples, prior_file)


def _feature_matrix(examples, prior_file):
    import numpy as np

    genes, chains, seqs, arrays, total = examples
    names = F.NAMES + E.NAMES
    if not genes:
        return np.zeros((0, len(names)), np.float32), genes, names, total
    with np.load(prior_file, allow_pickle=False) as data:
        prior = {key: data[key] for key in data.files}
    from .parallel import feature_workers, compute_parallel

    workers = feature_workers(len(genes))
    if workers > 1:
        matrix = compute_parallel(genes, chains, seqs, arrays, prior, workers)
    else:
        core = F.compute(genes, chains, seqs, arrays, prior)
        extra = E.compute(genes, chains, seqs, arrays, prior)
        matrix = np.concatenate([core, extra], axis=1)
    if matrix.shape != (len(genes), len(names)) or np.isinf(matrix).any():
        raise ValueError("Invalid filter features")
    return matrix, genes, names, total


def filter_rows(prediction, keep):
    """Filter whole gene hierarchies while retaining each kept coordinate and phase."""
    import re

    rows = []
    allowed = set()
    pending = []
    with open(prediction) as source:
        for line in source:
            if line.startswith("#") or not line.strip():
                rows.append((line, None, None))
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) != 9:
                raise ValueError("Invalid prediction GFF3")
            attrs = {
                k: unquote(v) for k, v in (s.split("=", 1) for s in f[8].split(";") if "=" in s)
            }
            ident = attrs.get("ID")
            parents = attrs.get("Parent", "").split(",") if attrs.get("Parent") else []
            if f[2] == "gene":
                if keep.get(ident, True):
                    allowed.add(ident)
            elif ident:
                pending.append((ident, parents))
            rows.append((line, f, (ident, parents)))
    while pending:
        new = [
            (ident, parents) for ident, parents in pending if not any(p in allowed for p in parents)
        ]
        for ident, parents in pending:
            if any(p in allowed for p in parents):
                allowed.add(ident)
        if len(new) == len(pending):
            break
        pending = new
    output = []
    for line, f, relation in rows:
        if f is None:
            output.append(line)
            continue
        ident, parents = relation
        if f[2] == "gene":
            retain = ident in allowed
        else:
            retain = any(p in allowed for p in parents) if parents else ident in allowed
        if not retain:
            continue
        retained = [p for p in parents if p in allowed]
        if retained and len(retained) != len(parents):
            f[8] = re.sub(
                r"(^|;)Parent=[^;]*", lambda m: m.group(1) + "Parent=" + ",".join(retained), f[8]
            )
            line = "\t".join(f) + "\n"
        output.append(line)
    return output


def write_filtered(prediction, output, keep):
    lines = filter_rows(prediction, keep)
    path = Path(output)
    plain = str(path).lower().removesuffix(".gz")
    if not plain.endswith((".gff", ".gff3")):
        from ..genome_annotation import gff3_rows_to_gtf_rows

        rows = (
            line.rstrip("\n").split("\t")
            for line in lines
            if not line.startswith("#") and line.strip()
        )
        lines = ["\t".join(map(str, row)) + "\n" for row in gff3_rows_to_gtf_rows(rows)]
    with gzip.open(path, "wt") if str(path).endswith(".gz") else path.open("w") as handle:
        handle.writelines(lines)


def check_dependencies():
    try:
        from importlib import import_module

        import_module("scipy")
        import_module("xgboost")
    except ImportError as exc:
        raise SystemExit(
            "The embedded filter needs numpy, scipy and xgboost. Install them in the prediction environment."
        ) from exc


def load_embedded_filter(checkpoint):
    from ..checkpoint import checkpoint_sha256, sha256

    assets = Path(checkpoint).resolve() / "filter"
    descriptor = assets / "filter.json"
    if not descriptor.is_file():
        raise ValueError(
            "Learned filtering requires filter/filter.json in the checkpoint directory."
        )
    spec = json.loads(descriptor.read_text(encoding="utf-8-sig"))
    if spec.get("checkpoint_sha256") != checkpoint_sha256(checkpoint):
        raise ValueError(
            "The learned filter metadata does not match the selected checkpoint weights."
        )
    for name, key in (("model.json", "model_sha256"), ("priors.npz", "priors_sha256")):
        path = assets / name
        if not path.is_file() or sha256(path) != spec.get(key):
            raise ValueError(f"Learned filter asset checksum mismatch: {name}")
    if (spec.get("precision_validation") or {}).get("status") == "EXPERIMENTAL":
        logging.warning(
            "This BF16/filter pair is experimental; its filter was validated with the source FP32 weights."
        )
    if not spec.get("enabled", True) or spec.get("kind") != "xgb_xt59_v1":
        raise ValueError("The model package does not contain a supported learned gene filter")
    if not all((assets / name).is_file() for name in ("model.json", "priors.npz")):
        raise ValueError("The learned gene filter assets are incomplete")
    check_dependencies()
    return assets, spec


def score_prediction(genome, prediction, tracks, output, assets, spec):
    from ..annotation_io import open_annotation_text

    with open_annotation_text(prediction) as handle:
        rows = [
            line.rstrip("\r\n").split("\t")
            for line in handle
            if line.strip() and not line.startswith("#")
        ]

    def load_track(chrom, strand):
        suffix = "plus" if strand == "+" else "minus"
        return B.track(Path(tracks) / "tracks" / f"{B.safe(chrom)}.{suffix}.npz")

    _score_rows(
        rows,
        lambda names: B.read_genome(genome, names),
        load_track,
        output,
        assets,
        spec,
        "learned",
        spec["threshold"],
        str(prediction) + ".utr_repairs.jsonl",
    )


def score_prediction_rows(
    rows, genome, probabilities, output, assets, spec, *, mode="learned", threshold=None
):
    """Write confidence on coding transcript rows and optionally apply an inclusive cutoff."""

    def load_sequences(names):
        from ..data_processing.bounded_storage import SequenceData, SequenceText

        return {
            name: (
                SequenceText(genome[name].seq)
                if isinstance(getattr(genome[name].seq, "_data", None), SequenceData)
                else str(genome[name].seq)
            )
            for name in names
        }

    _score_rows(
        rows if isinstance(rows, list) else list(rows),
        load_sequences,
        probabilities.read,
        output,
        assets,
        spec,
        mode,
        threshold,
        str(output) + ".utr_repairs.jsonl",
    )


def _score_rows(rows, load_sequences, load_track, output, assets, spec, mode, threshold, repairs):
    import numpy as np
    import xgboost as xgb

    genes, txs, _, problems = X.read_rows(rows)
    examples = _build_examples(genes, txs, problems, load_sequences, load_track, repairs)
    matrix, metadata, names, _ = _feature_matrix(examples, assets / "priors.npz")
    if names != spec["features"]:
        raise ValueError("Filter feature schema mismatch")
    booster = xgb.Booster()
    booster.load_model(assets / "model.json")
    values = booster.predict(xgb.DMatrix(matrix)) if len(matrix) else []
    if len(values) != len(metadata) or not np.isfinite(values).all():
        raise ValueError("Invalid transcript scores")
    scores = {(m["chrom"], m["strand"], m["id"]): float(v) for m, v in zip(metadata, values)}
    publish_candidates(output, rows, genes, txs, scores, spec)
    if mode == "learned":
        from .refilter import filter_existing_outputs

        filter_existing_outputs([output], spec["threshold"] if threshold is None else threshold)


def publish_candidates(output, rows, genes, txs, scores, spec):
    from tempfile import TemporaryDirectory
    from ..prediction_format import write_formatted_rows

    output = Path(output)
    default_threshold = spec["threshold"]
    with TemporaryDirectory(dir=output.parent, prefix=".oriongeno-score-") as temporary:
        staged = Path(temporary) / output.name
        write_formatted_rows(
            _scored_rows(rows, genes, txs, scores, set(), default_threshold), staged
        )
        with open(str(staged) + ".filter_scores.tsv", "w", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["gene_id", "chrom", "strand", "score", "keep", "transcript_id"])
            for (chrom, strand, tid), value in scores.items():
                gene = txs[chrom, strand, tid]["gene"][2]
                writer.writerow([gene, chrom, strand, value, 1, tid])
        coding_gene_count = len({txs[key]["gene"] for key in scores})
        result = dict(
            status="PASS",
            model=spec["name"],
            threshold=None,
            default_threshold=default_threshold,
            scored_transcripts=len(scores),
            kept_coding_transcripts=len(scores),
            removed_coding_transcripts=0,
            unscored_transcripts=len(txs) - len(scores),
            scored_genes=coding_gene_count,
            kept_coding_genes=coding_gene_count,
            removed_coding_genes=0,
            noncoding_genes_passed_through=len(genes) - coding_gene_count,
            reference_not_used=True,
            finished=time.time(),
        )
        Path(str(staged) + ".filter.json").write_text(json.dumps(result, indent=2) + "\n")
        for suffix in (".filter_scores.tsv", ".filter.json", ""):
            os.replace(str(staged) + suffix, str(output) + suffix)
    print(json.dumps(result), flush=True)


def _scored_rows(rows, genes, txs, scores, rejected, threshold):
    from ..annotation_io import parse_attributes, format_parsed_gff3_attributes

    affected = {txs[key]["gene"] for key in rejected}
    for original in rows:
        row = list(original)
        # The merge tool labels secondary prediction tracks as Evidence internally.
        row[1] = "OrionGeno"
        attrs = parse_attributes(row[8])
        key = (row[0], row[6], unquote(attrs.get("ID", "")))
        if row[2] in ("mRNA", "transcript"):
            if key in rejected:
                continue
            row[5] = "."
            if key in scores:
                attrs["learned_score"] = f"{scores[key]:.4f}"
                attrs["learned_threshold"] = f"{threshold:.4f}"
                row[8] = format_parsed_gff3_attributes(attrs.items())
        elif row[2] == "gene" and key in affected:
            kept = [t for t in genes[key]["tx"] if t not in rejected]
            if not kept:
                continue
            row[3] = str(min(txs[t]["span"][0] for t in kept))
            row[4] = str(max(txs[t]["span"][1] for t in kept))
            if "gene_biotype" in attrs and not any(t in scores for t in kept):
                attrs["gene_biotype"] = "unclassified"
                row[8] = format_parsed_gff3_attributes(attrs.items())
        elif rejected and "Parent" in attrs:
            parents = attrs["Parent"].split(",")
            kept = [p for p in parents if (row[0], row[6], unquote(p)) not in rejected]
            if not kept:
                continue
            if kept != parents:
                attrs["Parent"] = ",".join(kept)
                row[8] = format_parsed_gff3_attributes(attrs.items())
        yield row
