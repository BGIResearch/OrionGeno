"""Compute 48 coding, splice and genomic context features."""

import bisect
import collections
from pathlib import Path
import numpy as np
from . import annotation as X
from .windows import gene_windows
RADIUS = 512
COMP = str.maketrans('ACGTNacgtn', 'TGCANtgcan')
ENC = np.full(256, 255, np.uint8)
for _i, _b in enumerate('ACGT'):
    ENC[ord(_b)] = ENC[ord(_b.lower())] = _i
POW6 = 4 ** np.arange(5, -1, -1)
CANON = {('GT', 'AG'), ('GC', 'AG'), ('AT', 'AC')}
STOPS = {'TAA': 0, 'TAG': 1, 'TGA': 2}
NAMES = ['a1_cds_mean', 'a1_cds_min', 'a1_cds_p10', 'a1_cds_frac_below_0.5', 'a1_exon_mean_min', 'a1_exon_mean_max', 'a1_exon_mean_std', 'a1_first_exon_mean', 'a1_last_exon_mean', 'a1_junction_sharpness_min', 'a1_junction_sharpness_mean', 'a1_intron_leak_max', 'a1_intron_stored_fraction', 'a1_upstream_leak_max', 'a1_downstream_leak_max', 'a2_donor_min', 'a2_donor_mean', 'a2_acceptor_min', 'a2_acceptor_mean', 'a2_noncanonical_introns', 'a2_kozak', 'a2_start_is_atg', 'a2_stop_type', 'a2_hexamer_llr', 'a2_cds_len', 'a2_protein_len', 'a2_exons', 'a2_single_exon', 'a2_intron_len_ll_min', 'a2_intron_len_ll_mean', 'a2_exon_len_ll_min', 'a2_exon_len_ll_mean', 'a2_cds_len_mod3_ok', 'a2_cds_gc', 'a2_gc3', 'a2_malformed_flags', 'a3_masked_fraction', 'a3_masked_exon_max', 'a3_log10_gap_distance', 'a3_log10_end_distance', 'a3_log10_seq_len', 'a3_log10_same_strand_distance', 'a3_log10_opposite_strand_distance', 'a3_antisense_cds_overlap_bp', 'a3_nested_in_intron', 'a3_genes_within_100kb', 'a3_splice_rule_keep', 'a3_utr_repair_region']

def enc(s):
    return ENC[np.frombuffer(s.encode(), np.uint8)]

def pooled_priors(stats_dir):
    files = {p.stem: np.load(p) for p in Path(stats_dir).glob('*.npz')}
    if not files:
        raise ValueError('Statistics directory contains no count files')
    use = sorted(files)
    tot = {k: sum((files[s][k] for s in use)) for k in ('donor', 'acceptor', 'kozak', 'hex_cds', 'hex_bg', 'bases', 'intron_len', 'exon_len')}
    bg = tot['bases'] / tot['bases'].sum()
    lp = lambda c: np.log((c + 0.5) / (c.sum(1, keepdims=True) + 2.0)) - np.log(bg)[None, :]
    hex_llr = np.log((tot['hex_cds'] + 1) / (tot['hex_cds'].sum() + 4096)) - np.log((tot['hex_bg'] + 1) / (tot['hex_bg'].sum() + 4096))
    edges = files[use[0]]['edges']
    dens = lambda h: np.log((h + 1) / (h.sum() + len(h)) / np.diff(edges))
    return {'donor': lp(tot['donor']), 'acceptor': lp(tot['acceptor']), 'kozak': lp(tot['kozak']), 'hex': hex_llr, 'intron_ll': dens(tot['intron_len']), 'exon_ll': dens(tot['exon_len']), 'edges': edges, 'source_species': np.array(use)}

def pwm_score(m, s):
    e = enc(s)
    if len(e) != m.shape[0] or (e > 3).any():
        return np.nan
    return float(m[np.arange(len(e)), e].sum())

def len_ll(st, key, L):
    b = np.clip(np.searchsorted(st['edges'], np.log10(max(L, 1)), side='right') - 1, 0, len(st[key]) - 1)
    return float(st[key][b])

def moving_max(v, w=50):
    if len(v) == 0:
        return np.nan
    if len(v) <= w:
        return float(np.mean(v))
    c = np.concatenate([[0.0], np.cumsum(v, dtype=np.float64)])
    return float(((c[w:] - c[:-w]) / w).max())

def runs(mask):
    """Start/end (exclusive) of True runs."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return (np.flatnonzero(d == 1), np.flatnonzero(d == -1))

def seg_max(coords, values, lo, hi):
    """Max 50-bp moving average over stored bases with lo <= coord <= hi (contiguous runs only); stored count."""
    a, b = (np.searchsorted(coords, lo, 'left'), np.searchsorted(coords, hi, 'right'))
    if b <= a:
        return (np.nan, 0)
    c, v = (coords[a:b], values[a:b])
    brk = np.flatnonzero(np.diff(c) != 1) + 1
    best = max((moving_max(x) for x in np.split(v, brk)))
    return (best, b - a)

def compute(genes, chains, seqs, arrays, st, indices=None):
    probs, seq_off, ex_pos, ex_off = arrays
    gaps = {}
    for chrom in seqs:
        if hasattr(seqs[chrom], "gap_intervals"):
            gaps[chrom] = seqs[chrom].gap_intervals()
            continue
        arr = np.frombuffer(seqs[chrom].encode(), np.uint8)
        s_, e_ = runs((arr == 78) | (arr == 110))
        keep = e_ - s_ >= 10
        gaps[chrom] = (s_[keep] + 1, e_[keep])
    # The trained context features count loci. Sibling isoforms must not become neighbors.
    loci = collections.defaultdict(list)
    for i, g in enumerate(genes):
        loci[g['chrom'], g['strand'], g.get('gene_id', g['id'])].append(i)
    by_chrom = collections.defaultdict(list)
    representative = {}
    for (chrom, _, _), members in loci.items():
        ref = max(members, key=lambda i: (sum(b-a+1 for a,b in chains[i]), chains[i]))
        by_chrom[chrom].append(ref)
        representative.update((i, ref) for i in members)
    for v in by_chrom.values():
        v.sort(key=lambda i: genes[i]['start'])
    starts = {c: [genes[i]['start'] for i in v] for c, v in by_chrom.items()}
    maxspan = max((g['end'] - g['start'] for g in genes))
    strand_idx = {}
    for chrom, members in by_chrom.items():
        for strand in '+-':
            neighbors = [genes[i] for i in members if genes[i]['strand'] == strand]
            strand_idx[chrom, strand] = (sorted(g['start'] for g in neighbors),
                                         sorted(g['end'] for g in neighbors))

    def nearest(chrom, strand, lo, hi, own=None):
        starts, ends = strand_idx[chrom, strand]
        before = bisect.bisect_left(ends, lo)
        after = bisect.bisect_right(starts, hi)
        own_overlaps = own is not None and own['start'] <= hi and own['end'] >= lo
        if after - before > int(own_overlaps):
            return 0.0
        left, right = before - 1, after
        if own is not None:
            if left >= 0 and ends[left] == own['end']:
                left -= 1
            if right < len(starts) and starts[right] == own['start']:
                right += 1
        distances = []
        if left >= 0:
            distances.append(lo - ends[left])
        if right < len(starts):
            distances.append(starts[right] - hi)
        return min(distances, default=np.nan)
    indices = range(len(genes)) if indices is None else indices
    F = np.full((len(indices), len(NAMES)), np.nan, np.float32)
    col = {n: k for k, n in enumerate(NAMES)}
    for output_i, i in enumerate(indices):
        g, chain = genes[i], chains[i]
        chrom, strand = (g['chrom'], g['strand'])
        seq = seqs[chrom]
        L = len(seq)
        row = {}
        ex = [(x - 1, y - 1) for x, y in chain] if strand == '+' else [(L - y, L - x) for x, y in reversed(chain)]
        wins = gene_windows(ex, L, RADIUS)
        if sum((e - s for s, e in wins)) != seq_off[i + 1] - seq_off[i]:
            raise ValueError(f"{g['id']}: rebuilt window length differs from the stored one")
        crd = np.concatenate([np.arange(s, e) for s, e in wins])
        pv = probs[seq_off[i]:seq_off[i + 1]].astype(np.float64)
        exc = np.concatenate([np.arange(s, e + 1) for s, e in ex])
        exl = np.searchsorted(crd, exc)
        if not np.array_equal(exl, ex_pos[ex_off[i]:ex_off[i + 1]]):
            raise ValueError(f"{g['id']}: stored exon positions differ from the rebuilt CDS")
        pe = pv[exl]
        row.update(a1_cds_mean=pe.mean(), a1_cds_min=pe.min(), a1_cds_p10=np.percentile(pe, 10), **{'a1_cds_frac_below_0.5': float((pe < 0.5).mean())})
        em = [pv[np.searchsorted(crd, np.arange(s, e + 1))].mean() for s, e in ex]
        row.update(a1_exon_mean_min=min(em), a1_exon_mean_max=max(em), a1_exon_mean_std=float(np.std(em)), a1_first_exon_mean=em[0], a1_last_exon_mean=em[-1])
        val = lambda lo, hi: pv[np.searchsorted(crd, np.arange(lo, hi + 1))]
        sharp, leak, stored, ilen_total = ([], [], 0, 0)
        for k in range(len(ex) - 1):
            (s1, e1), (s2, e2) = (ex[k], ex[k + 1])
            a_, b_ = (e1 + 1, s2 - 1)
            if b_ < a_:
                continue
            n = min(20, b_ - a_ + 1)
            sharp.append(val(max(s1, e1 - 19), e1).mean() - val(a_, a_ + n - 1).mean())
            sharp.append(val(s2, min(e2, s2 + 19)).mean() - val(b_ - n + 1, b_).mean())
            m, c = seg_max(crd, pv, a_, b_)
            leak.append(m)
            stored += c
            ilen_total += b_ - a_ + 1
        if sharp:
            row.update(a1_junction_sharpness_min=min(sharp), a1_junction_sharpness_mean=float(np.mean(sharp)), a1_intron_leak_max=np.nanmax(leak) if np.isfinite(leak).any() else np.nan, a1_intron_stored_fraction=stored / ilen_total)
        row['a1_upstream_leak_max'] = seg_max(crd, pv, ex[0][0] - RADIUS, ex[0][0] - 1)[0]
        row['a1_downstream_leak_max'] = seg_max(crd, pv, ex[-1][1] + 1, ex[-1][1] + RADIUS)[0]
        lo, hi = (chain[0][0], chain[-1][1])
        pad = 40
        a0, b0 = (max(1, lo - pad), min(L, hi + pad))
        span = seq[a0 - 1:b0].upper()
        if strand == '+':
            oex = [(x - a0, y - a0) for x, y in chain]
        else:
            span = span.translate(COMP)[::-1]
            oex = [(b0 - y, b0 - x) for x, y in reversed(chain)]
        don, acc, nonc, ills, elens = ([], [], 0, [], [])
        for k in range(len(oex) - 1):
            e1, s2 = (oex[k][1], oex[k + 1][0])
            don.append(pwm_score(st['donor'], span[e1 - 2:e1 + 7]))
            acc.append(pwm_score(st['acceptor'], span[s2 - 20:s2 + 3]))
            nonc += (span[e1 + 1:e1 + 3], span[s2 - 2:s2]) not in CANON
            ills.append(len_ll(st, 'intron_ll', s2 - e1 - 1))
        for x, y in oex[1:-1]:
            elens.append(len_ll(st, 'exon_ll', y - x + 1))
        if don:
            row.update(a2_donor_min=np.nanmin(don) if np.isfinite(don).any() else np.nan, a2_donor_mean=np.nanmean(don) if np.isfinite(don).any() else np.nan, a2_acceptor_min=np.nanmin(acc) if np.isfinite(acc).any() else np.nan, a2_acceptor_mean=np.nanmean(acc) if np.isfinite(acc).any() else np.nan, a2_intron_len_ll_min=min(ills), a2_intron_len_ll_mean=float(np.mean(ills)))
        row['a2_noncanonical_introns'] = nonc
        if elens:
            row.update(a2_exon_len_ll_min=min(elens), a2_exon_len_ll_mean=float(np.mean(elens)))
        cs0 = oex[0][0]
        row['a2_kozak'] = pwm_score(st['kozak'], span[cs0 - 6:cs0 + 4]) if cs0 >= 6 else np.nan
        cds = ''.join((span[x:y + 1] for x, y in oex))
        row['a2_start_is_atg'] = float(cds[:3] == 'ATG')
        row['a2_stop_type'] = STOPS.get(cds[-3:], np.nan)
        e = enc(cds)
        if len(e) >= 6:
            st_ = np.arange(0, len(e) - 5, 3)
            w = e[st_[:, None] + np.arange(6)]
            ok = (w < 4).all(1)
            if ok.any():
                row['a2_hexamer_llr'] = float(st['hex'][(w[ok].astype(np.int64) * POW6).sum(1)].mean())
        n = len(cds)
        acgt = e[e < 4]
        third = e[2::3]
        third = third[third < 4]
        row.update(a2_cds_len=n, a2_protein_len=n / 3 - 1, a2_exons=len(oex), a2_single_exon=float(len(oex) == 1), a2_cds_len_mod3_ok=float(n % 3 == 0), a2_cds_gc=float(np.isin(acgt, (1, 2)).mean()) if len(acgt) else np.nan, a2_gc3=float(np.isin(third, (1, 2)).mean()) if len(third) else np.nan, a2_malformed_flags=len(g['flags']))
        row['a3_masked_fraction'] = g['masked_fraction']
        row['a3_masked_exon_max'] = max((sum((ch.islower() for ch in seq[x - 1:y])) / (y - x + 1) for x, y in chain))
        gs, ge = gaps[chrom]
        if len(gs):
            j = np.searchsorted(gs, lo)
            d = []
            if j < len(gs):
                d.append(max(0, gs[j] - hi))
            if j > 0:
                d.append(max(0, lo - ge[j - 1]))
            row['a3_log10_gap_distance'] = np.log10(min(d) + 1)
        row['a3_log10_end_distance'] = np.log10(min(lo - 1, L - hi) + 1)
        row['a3_log10_seq_len'] = np.log10(L)
        idx = by_chrom[chrom]
        j0 = bisect.bisect_left(starts[chrom], lo - maxspan - 100000)
        j1 = bisect.bisect_right(starts[chrom], hi + 100000)
        nested, dens, ov = (0.0, 0, [])
        mid = (lo + hi) / 2
        for jj in idx[j0:j1]:
            o = genes[jj]
            if jj == representative[i]:
                continue
            gap = max(0, max(o['start'], lo) - min(o['end'], hi))
            if abs((o['start'] + o['end']) / 2 - mid) <= 100000:
                dens += 1
            if o['strand'] != strand and gap == 0:
                ov += [(max(x, c2), min(y, d2)) for x, y in chain for c2, d2 in chains[jj] if max(x, c2) <= min(y, d2)]
            if o['start'] <= lo and hi <= o['end']:
                oc = chains[jj]
                if any((oc[k][1] < lo and hi < oc[k + 1][0] for k in range(len(oc) - 1))):
                    nested = 1.0
        anti = sum((b - a + 1 for a, b in X.union(ov))) if ov else 0
        same = nearest(chrom, strand, lo, hi, own=genes[representative[i]])
        opp = nearest(chrom, '-' if strand == '+' else '+', lo, hi)
        row.update(a3_log10_same_strand_distance=np.log10(same + 1) if np.isfinite(same) else np.nan, a3_log10_opposite_strand_distance=np.log10(opp + 1) if np.isfinite(opp) else np.nan, a3_antisense_cds_overlap_bp=anti, a3_nested_in_intron=nested, a3_genes_within_100kb=dens, a3_splice_rule_keep=g['rule_keep'], a3_utr_repair_region=g['utr_repair_region'])
        for k2, v2 in row.items():
            F[output_i, col[k2]] = v2
    return F
