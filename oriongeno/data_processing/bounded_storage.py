"""Disk-backed sequences, lazy windows and sparse coding-probability storage."""
import bisect
import bz2
from collections import OrderedDict
import copy
import functools
import gzip
import logging
import math
import os
import re
import shutil
import tempfile
import threading

import numpy as np
from Bio.Seq import Seq, SequenceDataAbstractBaseClass
from Bio.SeqRecord import SeqRecord

BLOCK = 1024**2
MAX_ARRAY = 512 * BLOCK


@functools.lru_cache(maxsize=8)
def check_disk_scratch(path):
    path = os.path.realpath(path)
    if os.path.isfile('/proc/self/mountinfo'):
        match = ('', '')
        with open('/proc/self/mountinfo') as stream:
            for line in stream:
                before, after = line.split(' - ', 1)
                mount = re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), before.split()[4])
                if os.path.commonpath((path, mount)) == mount and len(mount) > len(match[0]):
                    match = mount, after.split()[0]
        if match[1] in {'tmpfs', 'ramfs'}:
            raise ValueError('TMPDIR is RAM-backed; large-genome scratch must use a real disk')


class Store:
    def __init__(self):
        check_disk_scratch(tempfile.gettempdir())
        self.file = tempfile.TemporaryFile(prefix='oriongeno-bounded.')
        self.lock = threading.RLock()
        self.unchecked = 64*1024**2
        self.gaps = {}
        self.sequence_blocks = OrderedDict()

    def read(self, start, count):
        with self.lock:
            self.file.seek(start)
            result = self.file.read(count)
        if len(result) != count:
            raise ValueError('Truncated OrionGeno scratch data')
        return result

    def read_sequence(self, start, count):
        """Cache at most eight blocks of immutable FASTA, shared by both tracks."""
        if count <= 0 or count > BLOCK or start//BLOCK != (start+count-1)//BLOCK:
            return self.read(start, count)
        base = start//BLOCK*BLOCK
        with self.lock:
            block = self.sequence_blocks.pop(base, None)
            if block is None:
                self.file.seek(base)
                block = self.file.read(BLOCK)
            self.sequence_blocks[base] = block
            if len(self.sequence_blocks) > 8:
                self.sequence_blocks.popitem(last=False)
            result = block[start-base:start-base+count]
        if len(result) != count:
            raise ValueError('Truncated OrionGeno scratch data')
        return result

    def check_space(self, size=BLOCK):
        self.unchecked += size
        if self.unchecked < 64*1024**2:
            return
        self.unchecked = 0
        if shutil.disk_usage(tempfile.gettempdir()).free < 1024**3:
            raise OSError('Less than 1 GiB scratch space remains; choose a larger TMPDIR')


class SequenceData(SequenceDataAbstractBaseClass):
    def __init__(self, store, offset, length, uppercase=False):
        self.store, self.offset, self.length, self.uppercase = store, offset, length, uppercase
        super().__init__()

    def __len__(self):
        return self.length

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.length)
            positions = range(start, stop, step)
            if not positions:
                return b''
            lo, hi = min(positions[0], positions[-1]), max(positions[0], positions[-1])+1
            if hi-lo > MAX_ARRAY:
                raise MemoryError('Refusing to read over 512 MiB of sequence at once; use sequence slices')
            data = self.store.read_sequence(self.offset+lo, hi-lo)
            data = data[::step] if step > 0 else data[::-1][::abs(step)]
            return data.upper() if self.uppercase else data
        index = int(key)
        if index < 0:
            index += self.length
        if not 0 <= index < self.length:
            raise IndexError(index)
        value = self.store.read_sequence(self.offset+index, 1)
        return (value.upper() if self.uppercase else value)[0]

    def upper(self):
        return SequenceData(self.store, self.offset, self.length, True)


class SequenceText:
    """String slices without converting a complete chromosome to a string."""
    def __init__(self, sequence):
        self.sequence = sequence

    def __len__(self):
        return len(self.sequence)

    def __getitem__(self, key):
        return str(self.sequence[key])

    def gap_intervals(self):
        data = getattr(self.sequence, '_data', None)
        if isinstance(data, SequenceData):
            key = data.offset, data.length
            with data.store.lock:
                if key not in data.store.gaps:
                    data.store.gaps[key] = gap_intervals(self)
                return data.store.gaps[key]
        return gap_intervals(self)


def gap_intervals(sequence):
    """Keep the filter's exact >=10 N/n runs without chromosome-sized masks."""
    from oriongeno.gene_filter.features import runs
    store, pending, count = Store(), None, 0
    for start in range(0, len(sequence), BLOCK):
        text = sequence[start:min(start+BLOCK, len(sequence))].encode('ascii')
        arr = np.frombuffer(text, np.uint8)
        starts, ends = runs((arr == 78) | (arr == 110))
        starts, ends = starts+start, ends+start
        if pending is not None:
            if len(starts) and starts[0] == start:
                starts[0] = pending
            else:
                if start-pending >= 10:
                    np.array([[pending+1, start]], np.int64).tofile(store.file)
                    count += 1
            pending = None
        if len(ends) and ends[-1] == start+len(arr):
            pending = int(starts[-1])
            starts, ends = starts[:-1], ends[:-1]
        keep = ends-starts >= 10
        pairs = np.column_stack((starts[keep]+1, ends[keep])).astype(np.int64)
        store.check_space(pairs.nbytes)
        pairs.tofile(store.file)
        count += len(pairs)
    if pending is not None and len(sequence)-pending >= 10:
        np.array([[pending+1, len(sequence)]], np.int64).tofile(store.file)
        count += 1
    if not count:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    store.file.flush()
    pairs = np.memmap(store.file, dtype=np.int64, mode='r', shape=(count, 2))
    return pairs[:, 0], pairs[:, 1]


def load_genome(path):
    store, records = Store(), {}
    opener = gzip.open if str(path).endswith('.gz') else bz2.open if str(path).endswith('.bz2') else open
    name, header, length, offset, line_start, in_header = None, bytearray(), 0, 0, True, False

    def flush():
        if name is not None:
            records[name] = SeqRecord(Seq(SequenceData(store, offset, length)), id=name,
                                      name=name, description=description)

    # Fixed-size reads also handle unwrapped, multi-gigabase FASTA lines.
    with opener(path, 'rb') as source:
        while True:
            block = source.read(BLOCK)
            if not block:
                break
            store.check_space(len(block))
            for part in block.splitlines(keepends=True):
                ended = part.endswith((b'\n', b'\r'))
                if line_start and part.startswith(b'>'):
                    flush()
                    header, in_header = bytearray(), True
                    part = part[1:]
                if in_header:
                    header.extend(part.rstrip(b'\r\n'))
                    if len(header) > 1024**2:
                        raise ValueError('FASTA header exceeds 1 MiB')
                    if ended:
                        description = header.decode('utf-8').strip()
                        if not description:
                            raise ValueError('Empty FASTA identifier')
                        name = description.split()[0]
                        if name in records:
                            raise ValueError('Duplicate FASTA identifier: '+name)
                        offset, length, in_header = store.file.tell(), 0, False
                else:
                    data = part.translate(None, b' \t\r\n')
                    if data and name is None:
                        raise ValueError('FASTA sequence before its header')
                    if not data.isascii():
                        raise ValueError('Non-ASCII FASTA sequence')
                    store.file.write(data)
                    length += len(data)
                line_start = ended
    if in_header:
        description = header.decode('utf-8').strip()
        if not description:
            raise ValueError('Empty FASTA identifier')
        name = description.split()[0]
        if name in records:
            raise ValueError('Duplicate FASTA identifier: '+name)
        offset, length = store.file.tell(), 0
    flush()
    store.file.flush()
    logging.info('Disk-backed FASTA: %d records, %d bases; TMPDIR=%s',
                 len(records), sum(len(r.seq) for r in records.values()), tempfile.gettempdir())
    return records


class Windows:
    _lazy_windows = True

    def __init__(self, sequences, names, core, flank, upper, strand, pad):
        self.sequences, self.core, self.flank = sequences, core, flank
        self.strand, self.upper = strand, upper
        self.plans, self.coords = [], []
        channels = 5 if upper else 9
        self.table = np.zeros((256, channels), np.uint8)
        self.table[:, 4] = 1
        for i, base in enumerate('ACGT' if upper else 'ACGTacgt'):
            self.table[ord(base)] = 0
            self.table[ord(base), i if i < 4 else i+1] = 1
        for name, sequence in zip(names, sequences):
            count = max(1, math.ceil(len(sequence)/core)) if pad else len(sequence)//core
            for i in range(count):
                self.plans.append((sequence, i*core))
                self.coords.append([name, strand, i*core+1, min((i+1)*core, len(sequence))])
        if not self.plans:
            raise ValueError('need at least one array to stack')
        self.rows = range(len(self.plans)) if strand != '-' else range(len(self.plans)-1, -1, -1)
        if strand == '-':
            self.coords.reverse()
        self.bases, self.channels = range(core+2*flank), range(channels)
        self.dtype = np.dtype(np.uint8)

    @property
    def shape(self):
        return len(self.rows), len(self.bases), len(self.channels)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        keys = list(key) if isinstance(key, tuple) else [key]
        if Ellipsis in keys:
            i = keys.index(Ellipsis)
            keys[i:i+1] = [slice(None)]*(4-len(keys))
        keys += [slice(None)]*(3-len(keys))
        row, bases, channels = keys
        if isinstance(row, (int, np.integer)):
            sequence, start = self.plans[self.rows[row]]
            a, b = start-self.flank, start+self.core+self.flank
            text = sequence[max(0, a):min(len(sequence), b)]
            data = b'N'*max(0, -a)+text.encode('ascii')+b'N'*max(0, b-len(sequence))
            result = self.table[np.frombuffer(data, np.uint8)]
            if self.strand == '-':
                comp = [3, 2, 1, 0, 4] if self.upper else [3, 2, 1, 0, 4, 8, 7, 6, 5]
                result = result[::-1][:, comp]
            stop = None if self.bases.step < 0 and self.bases.stop < 0 else self.bases.stop
            result = result[self.bases.start:stop:self.bases.step]
            channel_stop = None if self.channels.step < 0 and self.channels.stop < 0 else self.channels.stop
            result = result[:, self.channels.start:channel_stop:self.channels.step]
            return result[bases, channels]
        if not all(isinstance(k, slice) for k in keys):
            raise TypeError('Lazy windows support row indices and slice views')
        view = copy.copy(self)
        view.rows, view.bases, view.channels = self.rows[row], self.bases[bases], self.channels[channels]
        return view

    def __array__(self, dtype=None, copy=None):
        dtype = np.dtype(dtype or self.dtype)
        if math.prod(self.shape)*dtype.itemsize > MAX_ARRAY:
            raise MemoryError('Refusing to materialize over 512 MiB of windows; reduce inference group size')
        output = np.empty(self.shape, dtype)
        for i in range(len(self)):
            output[i] = self[i]
        return output


class Track:
    """Sparse, disk-backed float32 values; unwritten bases are NaN."""
    def __init__(self, length, store=None, offset=0, windows=None):
        self.length, self.store, self.offset = length, store or Store(), offset
        self.windows = [] if windows is None else [tuple(w) for w in windows]
        self.cropped = windows is not None
        self.reverse = False
        self.starts = [s-1 for s, _ in self.windows]
        self.offsets = []
        cumulative = 0
        for s, e in self.windows:
            self.offsets.append(cumulative)
            cumulative += e-s+1

    def __len__(self):
        return self.length

    def copy(self):
        return copy.copy(self)

    def __getitem__(self, key):
        if key == slice(None, None, -1):
            view = copy.copy(self)
            view.reverse = not self.reverse
            return view
        if not isinstance(key, slice):
            index = int(key)
            if index < 0:
                index += self.length
            if not 0 <= index < self.length:
                raise IndexError(index)
            return self[index:index+1][0]
        a, b, step = key.indices(self.length)
        if step != 1:
            raise ValueError('Probability slices require step=1 or full reversal')
        if b < a:
            b = a
        if self.reverse:
            view = copy.copy(self)
            view.reverse = False
            return view[self.length-b:self.length-a][::-1]
        if (b-a)*4 > MAX_ARRAY:
            raise MemoryError('Refusing to materialize over 512 MiB of probabilities')
        out = np.full(b-a, np.nan, np.float32)
        i = max(0, bisect.bisect_right(self.starts, a)-1)
        while i < len(self.windows):
            s, e = self.windows[i]
            if s-1 >= b:
                break
            lo, hi = max(a, s-1), min(b, e)
            if lo < hi:
                position = self.offsets[i]+lo-(s-1) if self.cropped else lo
                data = self.store.read(self.offset+4*position, 4*(hi-lo))
                out[lo-a:hi-a] = np.frombuffer(data, np.float32)
            i += 1
        return out

    def __setitem__(self, key, value):
        a, b, step = key.indices(self.length)
        if self.cropped or self.reverse or step != 1:
            raise ValueError('Cannot write to a probability view')
        values = np.asarray(value, np.float32)
        if values.shape != (b-a,):
            raise ValueError('Probability assignment shape mismatch')
        self.store.check_space(values.nbytes)
        self.store.file.seek(4*a)
        self.store.file.write(values.tobytes())
        self.store.file.flush()
        i = bisect.bisect_left(self.starts, a)
        if i and self.windows[i-1][1] >= a:
            i -= 1
        start, end, j = a+1, b, i
        while j < len(self.windows) and self.windows[j][0] <= end+1:
            start, end = min(start, self.windows[j][0]), max(end, self.windows[j][1])
            j += 1
        self.windows[i:j], self.starts[i:j] = [(start, end)], [start-1]



MEMORY_MAP_THRESHOLD_BYTES = 256 * 1024**2

def allocate_array(shape, dtype):
    dtype = np.dtype(dtype)
    size = math.prod(shape) * dtype.itemsize
    if size > MEMORY_MAP_THRESHOLD_BYTES:
        check_disk_scratch(tempfile.gettempdir())
        if shutil.disk_usage(tempfile.gettempdir()).free < size + 1024**3:
            raise OSError('Insufficient disk-backed scratch space; choose a larger TMPDIR')
        with tempfile.TemporaryFile(prefix='oriongeno-array.') as scratch:
            return np.memmap(scratch, dtype=dtype, mode='w+', shape=shape)
    return np.empty(shape, dtype=dtype)
