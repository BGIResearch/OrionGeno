import shutil

import numpy as np


def prepare_priors(output, *, statistics, priors, pool):
    if statistics:
        prior = pool(statistics)
    else:
        with np.load(priors, allow_pickle=False) as data:
            prior = {key: data[key] for key in data.files}
    required = {
        "donor",
        "acceptor",
        "kozak",
        "hex",
        "intron_ll",
        "exon_ll",
        "edges",
        "source_species",
    }
    if not required <= set(prior):
        raise ValueError(f"Learned priors missing {sorted(required - set(prior))}")
    for key, shape in [
        ("donor", (9, 4)),
        ("acceptor", (23, 4)),
        ("kozak", (10, 4)),
        ("hex", (4096,)),
    ]:
        if prior[key].shape != shape:
            raise ValueError(f"Invalid {key} prior shape")
    n = len(prior["edges"]) - 1
    if prior["edges"].ndim != 1 or n < 1 or not (np.diff(prior["edges"]) > 0).all():
        raise ValueError("Invalid length-bin edges")
    if prior["intron_ll"].shape != (n,) or prior["exon_ll"].shape != (n,):
        raise ValueError("Length prior/bin mismatch")
    for key in required - {"source_species"}:
        if not np.isfinite(prior[key]).all():
            raise ValueError(f"Nonfinite {key} learned prior")
    if prior["source_species"].ndim != 1 or prior["source_species"].dtype.kind not in "US":
        raise ValueError("Prior source_species must be a string vector")
    if statistics:
        np.savez_compressed(output, **prior)
    else:
        shutil.copy2(priors, output)
    return prior["source_species"].tolist()
