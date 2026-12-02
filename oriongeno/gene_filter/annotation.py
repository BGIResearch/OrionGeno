"""Read gene hierarchies and coding intervals from prediction annotations."""

import collections
import gzip
import hashlib
import re
from pathlib import Path
from urllib.parse import unquote

KINDS = {"gene", "mRNA", "transcript", "CDS", "stop_codon", "start_codon", "exon"}


def opener(path):
    return gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb")


def attrs(text, gtf):
    if gtf:
        return dict(re.findall(r'(\w+)\s+"([^"]*)"', text))
    return {k: unquote(v) for k, v in (x.split("=", 1) for x in text.split(";") if "=" in x)}


def union(intervals):
    out = []
    for lo, hi in sorted(intervals):
        if lo > hi:
            raise ValueError("Invalid genomic interval")
        if out and lo <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(hi, out[-1][1]))
        else:
            out.append((lo, hi))
    return tuple(out)


def new_tx():
    return {"CDS": [], "stop_codon": [], "start_codon": [], "exon": []}


def read_annotation(path, gtf):
    """Genes and transcripts on every sequence. Returns genes, txs, provenance, problems."""
    digest = hashlib.sha256()
    def rows():
        with opener(path) as handle:
            for raw in handle:
                digest.update(raw)
                if raw.startswith(b"#") or not raw.strip():
                    continue
                yield raw.decode().rstrip("\n").split("\t")
    genes, txs, counts, problems = read_rows(rows(), gtf, source=path)
    prov = {"path": str(path), "sha256": digest.hexdigest(), "bytes": Path(path).stat().st_size,
            "feature_counts": dict(counts), "genes": len(genes), "transcripts": len(txs)}
    return genes, txs, prov, problems


def read_rows(rows, gtf=False, source="prediction"):
    genes, txs = {}, {}
    counts, problems = collections.Counter(), collections.Counter()
    for row in rows:
        if len(row) != 9:
            raise ValueError(f"Malformed annotation row in {source}")
        chrom, _, kind, lo, hi, _, strand, _, text = row
        counts[kind] += 1
        if kind not in KINDS:
            continue
        a = attrs(text, gtf)
        iv = (int(lo), int(hi))
        if strand not in {"+", "-"} or iv[0] > iv[1]:
            problems["bad_strand_or_coords"] += 1
            continue
        if kind == "gene":
            gid = a.get("gene_id") if gtf else a.get("ID")
            key = (chrom, strand, gid)
            if not gid:
                problems["gene_without_id"] += 1
                continue
            if key in genes:
                problems["duplicate_gene_row"] += 1
                old = genes[key]["span"]
                genes[key]["span"] = (min(old[0], iv[0]), max(old[1], iv[1]))
                continue
            genes[key] = {"span": iv, "attrs": a, "tx": []}
        elif kind in {"mRNA", "transcript"}:
            gid = a.get("gene_id") if gtf else a.get("Parent")
            tid = a.get("transcript_id") if gtf else a.get("ID")
            if not tid:
                problems["transcript_without_id"] += 1
                continue
            tx = txs.setdefault((chrom, strand, tid), new_tx())
            tx["gene"] = (chrom, strand, gid)
            tx["span"] = iv
        else:
            tids = [a.get("transcript_id")] if gtf else a.get("Parent", "").split(",")
            for tid in tids:
                if not tid:
                    problems[f"{kind}_without_transcript"] += 1
                    continue
                tx = txs.setdefault((chrom, strand, tid), new_tx())
                tx[kind].append(iv)
                if kind == "CDS" and a.get("partial") == "true":
                    tx["cds_partial"] = True
                if gtf and a.get("gene_id"):
                    tx["gene"] = (chrom, strand, a["gene_id"])
    for key, tx in list(txs.items()):
        if tx.get("gene") not in genes:
            problems["transcript_with_unknown_gene"] += 1
            del txs[key]
            continue
        tx["chain"] = union(tx["CDS"] + tx["stop_codon"]) if tx["CDS"] else ()
        genes[tx["gene"]]["tx"].append(key)
    return genes, txs, counts, dict(problems)
