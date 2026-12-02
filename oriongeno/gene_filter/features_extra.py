"""Compute 11 structural and coding probability features."""

import numpy as np
from .windows import gene_windows
from .features import pwm_score, CANON, COMP
RADIUS = 512
NAMES = ['x_cds_ambiguous_fraction', 'x_noncanonical_fraction', 'x_splice_pair_min', 't_cds_span_occupancy', 't_longest_intron_span_fraction', 't_largest_exon_cds_fraction', 't_cds_frac_above_0.9', 't_intron_obs_frac_above_0.5', 't_prob_allocation_cds', 't_junction_contrast_100_min', 't_terminal_contrast_min']

def observed(crd, pv, lo, hi):
    """Stored probabilities for oriented coordinates lo..hi (inclusive); unobserved bases are simply absent."""
    a, b = (np.searchsorted(crd, lo, 'left'), np.searchsorted(crd, hi, 'right'))
    return pv[a:b]

def compute(genes, chains, seqs, arrays, st, indices=None):
    probs, seq_off, ex_pos, ex_off = arrays
    indices = range(len(genes)) if indices is None else indices
    F = np.full((len(indices), len(NAMES)), np.nan, np.float32)
    col = {n: k for k, n in enumerate(NAMES)}
    for output_i, i in enumerate(indices):
        g, chain = genes[i], chains[i]
        seq, strand = (seqs[g['chrom']], g['strand'])
        L = len(seq)
        ex = [(x - 1, y - 1) for x, y in chain] if strand == '+' else [(L - y, L - x) for x, y in reversed(chain)]
        wins = gene_windows(ex, L, RADIUS)
        if sum((e - s for s, e in wins)) != seq_off[i + 1] - seq_off[i]:
            raise ValueError(f"{g['id']}: window length differs")
        crd = np.concatenate([np.arange(s, e) for s, e in wins])
        pv = probs[seq_off[i]:seq_off[i + 1]].astype(np.float64)
        exc = np.concatenate([np.arange(s, e + 1) for s, e in ex])
        exl = np.searchsorted(crd, exc)
        if not np.array_equal(exl, ex_pos[ex_off[i]:ex_off[i + 1]]):
            raise ValueError(f"{g['id']}: stored exon positions differ")
        pe = pv[exl]
        row = {}
        nC = len(exc)
        S = ex[-1][1] - ex[0][0] + 1
        introns = [(ex[k][1] + 1, ex[k + 1][0] - 1) for k in range(len(ex) - 1) if ex[k + 1][0] - 1 >= ex[k][1] + 1]
        lo, hi = (chain[0][0], chain[-1][1])
        pad = 40
        a0, b0 = (max(1, lo - pad), min(L, hi + pad))
        span = seq[a0 - 1:b0].upper()
        if strand == '+':
            oex = [(x - a0, y - a0) for x, y in chain]
        else:
            span = span.translate(COMP)[::-1]
            oex = [(b0 - y, b0 - x) for x, y in reversed(chain)]
        cds = ''.join((span[x:y + 1] for x, y in oex))
        row['x_cds_ambiguous_fraction'] = 1 - sum((cds.count(b) for b in 'ACGT')) / len(cds)
        if len(oex) > 1:
            nonc, pair = (0, [])
            for k in range(len(oex) - 1):
                e1, s2 = (oex[k][1], oex[k + 1][0])
                nonc += (span[e1 + 1:e1 + 3], span[s2 - 2:s2]) not in CANON
                d, a_ = (pwm_score(st['donor'], span[e1 - 2:e1 + 7]), pwm_score(st['acceptor'], span[s2 - 20:s2 + 3]))
                if np.isfinite(d) and np.isfinite(a_):
                    pair.append(d + a_)
            row['x_noncanonical_fraction'] = nonc / (len(oex) - 1)
            if pair:
                row['x_splice_pair_min'] = min(pair)
        row['t_cds_span_occupancy'] = nC / S
        row['t_largest_exon_cds_fraction'] = max((e - s + 1 for s, e in ex)) / nC
        row['t_cds_frac_above_0.9'] = float((pe >= 0.9).mean())
        if introns:
            row['t_longest_intron_span_fraction'] = max((b - a + 1 for a, b in introns)) / S
            obs = np.concatenate([observed(crd, pv, a, b) for a, b in introns])
            if len(obs):
                row['t_intron_obs_frac_above_0.5'] = float((obs >= 0.5).mean())
                den = pe.sum() + obs.sum()
                if den > 0:
                    row['t_prob_allocation_cds'] = float(pe.sum() / den)
            contr = []
            for k in range(len(ex) - 1):
                (s1, e1), (s2, e2) = (ex[k], ex[k + 1])
                a_, b_ = (e1 + 1, s2 - 1)
                if b_ < a_:
                    continue
                n = min(100, b_ - a_ + 1)
                contr.append(observed(crd, pv, max(s1, e1 - 99), e1).mean() - observed(crd, pv, a_, a_ + n - 1).mean())
                contr.append(observed(crd, pv, s2, min(e2, s2 + 99)).mean() - observed(crd, pv, b_ - n + 1, b_).mean())
            if contr:
                row['t_junction_contrast_100_min'] = min(contr)
        term = []
        up = observed(crd, pv, ex[0][0] - 50, ex[0][0] - 1)
        if len(up):
            term.append(pe[:50].mean() - up.mean())
        dn = observed(crd, pv, ex[-1][1] + 1, ex[-1][1] + 50)
        if len(dn):
            term.append(pe[-50:].mean() - dn.mean())
        if term:
            row['t_terminal_contrast_min'] = min(term)
        for k2, v2 in row.items():
            F[output_i, col[k2]] = v2
    return F
