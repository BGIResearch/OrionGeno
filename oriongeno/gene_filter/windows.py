def gene_windows(exons, length, radius):
    """Merged half-open windows within `radius` of any exon of one gene, clipped to the strand."""
    widened = sorted(((max(0, a - radius), min(length, b + 1 + radius)) for a, b in exons))
    out = []
    for s, e in widened:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [tuple(w) for w in out]
