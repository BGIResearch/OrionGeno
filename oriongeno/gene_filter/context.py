"""Read coding probability tracks and derive per-gene sequence context."""

import collections
import gzip
import json
import re
from pathlib import Path
import numpy as np
from .windows import gene_windows as gene_windows
RADIUS = 512
CANONICAL = {('GT', 'AG'), ('GC', 'AG'), ('AT', 'AC')}
COMP = str.maketrans('ACGTNacgtn', 'TGCANtgcan')

def safe(name):
    return re.sub('[^A-Za-z0-9._-]', '_', name)

def read_genome(path, names):
    """Sequences in `names`, case preserved (lowercase = soft-masked)."""
    seqs, name, buf = ({}, None, [])
    with gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path) as fh:
        for line in fh:
            if line.startswith('>'):
                if name in names:
                    seqs[name] = ''.join(buf)
                name, buf = (line[1:].split()[0], [])
            elif name in names:
                buf.append(line.strip())
    if name in names:
        seqs[name] = ''.join(buf)
    return seqs

def splice_rule_keep(chain, strand, seq):
    """Check whether all introns use GT-AG, GC-AG or AT-AC."""
    for (_, b1), (a2, _) in zip(chain, chain[1:]):
        end = min(a2 - 1, len(seq))
        if end - b1 < 4:
            return False
        donor = seq[b1:b1 + 2].upper()
        acceptor = seq[end - 2:end].upper()
        if strand == '-':
            donor, acceptor = acceptor.translate(COMP)[::-1], donor.translate(COMP)[::-1]
        if (donor, acceptor) not in CANONICAL:
            return False
    return True
STOPS = {'TAA', 'TAG', 'TGA'}

def coding_flags(cds):
    """Flags of a stop-inclusive CDS (already in transcript orientation, uppercase); empty list = well formed."""
    flags = []
    if len(cds) % 3:
        flags.append('cds_not_multiple_of_3')
    if cds[:3] != 'ATG':
        flags.append('no_atg_start')
    codons = [cds[i:i + 3] for i in range(0, len(cds) - len(cds) % 3, 3)]
    if not codons or codons[-1] not in STOPS:
        flags.append('no_terminal_stop')
    if any((c in STOPS for c in codons[:-1])):
        flags.append('internal_stop')
    return flags

def track(path):
    z = np.load(path)
    if 'coding' in z:
        return z['coding'].astype(np.float32)
    cod = np.full(int(z['length']), np.nan, np.float32)
    win_coding = z['win_coding']
    off = 0
    for s, n in zip(z['win_start'], z['win_len']):
        cod[s - 1:s - 1 + n] = win_coding[off:off + n]
        off += n
    return cod

def repaired_regions(audit_path, genome_names):
    """Regions changed by UTR joint repair, by sequence: (start, end, strand or None). Records whose sequence is not a
    genome sequence (packed inference coordinates) cannot be placed and are counted instead."""
    regions, unplaced, n = (collections.defaultdict(list), 0, collections.Counter())
    if audit_path and Path(audit_path).exists():
        with open(audit_path) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                n[r.get('status', 'unknown')] += 1
                if r.get('status') != 'repaired':
                    continue
                seq = r.get('sequence')
                if seq not in genome_names:
                    unplaced += 1
                    continue
                regions[seq].append((int(r['decode_start']), int(r['decode_end']), r.get('strand')))
    return (regions, unplaced, dict(n))
