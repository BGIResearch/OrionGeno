"""Compute independent feature rows with shared, read-only disk arrays."""
from concurrent.futures import ProcessPoolExecutor
import logging
import multiprocessing
import os
from pathlib import Path
import pickle
import tempfile

import numpy as np

from ..data_processing.bounded_storage import MAX_ARRAY
from . import features as F, features_extra as E

ROWS_PER_TASK = 256


def feature_workers(count):
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    budget = min(available, max(1, int(os.environ.get('ORIONGENO_CPU_BUDGET', '1'))))
    # The output writer can score two annotation tracks at the same time.
    return max(1, min(budget // 2, (count + ROWS_PER_TASK - 1) // ROWS_PER_TASK)) if count >= 1024 else 1


class FeatureSequence:
    def __init__(self, path, offset, length, gaps):
        self.data = np.memmap(path, dtype=np.uint8, mode='r', offset=offset, shape=(length,))
        self.gaps = gaps

    def __len__(self):
        return len(self.data)

    def __getitem__(self, key):
        view = self.data[key]
        if view.nbytes > MAX_ARRAY:
            raise MemoryError('Refusing to read over 512 MiB of sequence at once; use sequence slices')
        return view.tobytes().decode('ascii')

    def gap_intervals(self):
        return self.gaps


def _initialize(directory):
    global _examples
    directory = Path(directory)
    with (directory/'metadata.pkl').open('rb') as source:
        genes, chains, sequences, prior = pickle.load(source)
    seqs = {name: FeatureSequence(directory/'sequences.bin', offset, length,
                tuple(np.load(directory/path, mmap_mode='r', allow_pickle=False) for path in gaps))
            for name, (offset, length, gaps) in sequences.items()}
    arrays = tuple(np.load(directory/f'array{i}.npy', mmap_mode='r', allow_pickle=False) for i in range(4))
    _examples = genes, chains, seqs, arrays, prior


def _compute(indices):
    genes, chains, seqs, arrays, prior = _examples
    # Every row still sees every gene when computing neighbors and overlaps.
    return np.concatenate([F.compute(genes, chains, seqs, arrays, prior, indices),
                           E.compute(genes, chains, seqs, arrays, prior, indices)], axis=1)


def compute_parallel(genes, chains, seqs, arrays, prior, workers):
    from ..data_processing.bounded_storage import BLOCK, check_disk_scratch

    check_disk_scratch(tempfile.gettempdir())
    logging.info('Learned filter features: %d rows, %d CPU processes.', len(genes), workers)
    with tempfile.TemporaryDirectory(prefix='oriongeno-features.') as temporary:
        directory = Path(temporary)
        sequences = {}
        with (directory/'sequences.bin').open('wb') as output:
            for index, (name, seq) in enumerate(seqs.items()):
                offset = output.tell()
                for start in range(0, len(seq), BLOCK):
                    output.write(seq[start:start+BLOCK].encode('ascii'))
                if hasattr(seq, 'gap_intervals'):
                    gaps = seq.gap_intervals()
                else:
                    from ..data_processing.bounded_storage import gap_intervals
                    gaps = gap_intervals(seq)
                gap_paths = tuple(f'gap{index}_{i}.npy' for i in range(2))
                for path, values in zip(gap_paths, gaps):
                    np.save(directory/path, values, allow_pickle=False)
                sequences[name] = offset, len(seq), gap_paths
        for i, array in enumerate(arrays):
            np.save(directory/f'array{i}.npy', array, allow_pickle=False)
        with (directory/'metadata.pkl').open('wb') as output:
            pickle.dump((genes, chains, sequences, prior), output, protocol=pickle.HIGHEST_PROTOCOL)
        tasks = [range(i, min(i+ROWS_PER_TASK, len(genes))) for i in range(0, len(genes), ROWS_PER_TASK)]
        # Spawn avoids inheriting CUDA state and locks from the two writer threads.
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=_initialize, initargs=(str(directory),)) as pool:
            return np.concatenate(list(pool.map(_compute, tasks)), axis=0)
