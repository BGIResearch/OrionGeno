"""Repeat posterior decoding, including independent binary paths for HiTE13.

Viterbi decoding maximizes sum(log(max(p[t, state[t]], eps))) minus the
penalty for every class switch. For categorical decoding, background0
participates like every other class. HiTE13 instead uses twelve independent
binary paths, preserving foreground overlaps and deriving background afterward.
For K classes the equivalent row-normalized transitions have
A_same=exp(penalty)/(exp(penalty)+K-1), A_other=1/(exp(penalty)+K-1).

Input class indices are preserved; checkpoint metadata owns their names.
Each invocation (and each batch row) starts a new independent path. Passing
chunk_size only divides the forward computation: scores carry between those
internal blocks and traceback remains global within each barrier-free segment.
Separate calls/windows/directions never share state. In particular decoding
flanked inference windows independently is not equivalent to whole-contig decoding.

Numba is optional for import, raw mode and zero penalty. Nonzero Viterbi needs
Numba, already used by the native gene HMM, rather than silently running a slow
per-base Python fallback or changing the request to raw argmax.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .repeat_modes import HITE_REPEAT_CLASS_NAMES

try:
    from numba import njit
except ImportError:
    njit = None


DEFAULT_SWITCH_PENALTY = 2.0
DEFAULT_EPS = 1e-12
PROBABILITY_SUM_ATOL = 1e-3
VALIDATION_BLOCK_ROWS = 262144
NUMBA_AVAILABLE = njit is not None
# Documentation of the experiment's mapping; decoding never renumbers classes.
BINARY_REPEAT_CLASS_NAMES = ("BACKGROUND", "REPEAT")


def _validate_probabilities(probabilities):
    values = np.asanyarray(probabilities)
    if values.ndim != 2 or not 2 <= values.shape[1] <= 256:
        raise ValueError("Probabilities must have shape (length, 2..256 classes).")
    if values.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("Probabilities must be float32 or float64; convert model outputs explicitly.")
    for start in range(0, len(values), VALIDATION_BLOCK_ROWS):
        block = values[start:start + VALIDATION_BLOCK_ROWS]
        if (not np.isfinite(block).all() or np.any(block < 0) or
                np.any(block > 1 + PROBABILITY_SUM_ATOL)):
            raise ValueError("Probabilities must be finite, nonnegative and at most1.")
        if not np.allclose(block.sum(axis=1, dtype=np.float64), 1, rtol=0, atol=PROBABILITY_SUM_ATOL):
            raise ValueError("Every probability row must sum to1; logits are not probabilities.")
    return values


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(name + " must be a positive integer.")
    return int(value)


def _parameters(switch_penalty, eps, classes, chunk_size):
    if isinstance(switch_penalty, (bool, np.bool_)) or isinstance(eps, (bool, np.bool_)):
        raise ValueError("switch_penalty and eps must be real numerical parameters, not booleans.")
    try:
        penalty, epsilon = float(switch_penalty), float(eps)
    except (TypeError, ValueError) as error:
        raise ValueError("switch_penalty and eps must be finite numbers.") from error
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("switch_penalty must be finite and nonnegative.")
    if not math.isfinite(epsilon) or not 0 < epsilon < 1 / classes:
        raise ValueError("eps must be finite, positive and smaller than1/classes.")
    if chunk_size is not None:
        chunk_size = _positive_integer(chunk_size, "chunk_size")
    return penalty, epsilon, chunk_size


def _barriers(barriers, shape):
    if barriers is None:
        return None
    mask = np.asanyarray(barriers)
    if mask.dtype != np.bool_ or mask.shape != shape:
        raise ValueError("barriers must be a boolean array matching the sequence/batch shape.")
    return mask


def long_run_barriers(mask, min_run=10):
    """Keep only True runs of at least min_run along each independent row.

    Accept a boolean (L,) or (B,L) N/n mask. Real N bases remain present and
    retain raw predictions; this helper only defines where decoding restarts.
    Call on the complete window mask before subdividing the DP computation.
    """
    mask = np.asanyarray(mask)
    if mask.dtype != np.bool_ or mask.ndim not in (1, 2):
        raise ValueError("The N/n mask must be boolean with shape (L,) or (B,L).")
    min_run = _positive_integer(min_run, "min_run")
    result = np.zeros(mask.shape, dtype=np.bool_)
    rows = mask[None, :] if mask.ndim == 1 else mask
    outputs = result[None, :] if mask.ndim == 1 else result
    for row, output in zip(rows, outputs):
        edges = np.flatnonzero(np.diff(np.concatenate(([False], row, [False]))))
        for start, end in zip(edges[::2], edges[1::2]):
            if end - start >= min_run:
                output[start:end] = True
    return result


def _segments(mask, length):
    if not length:
        return
    if mask is None:
        yield 0, length
        return
    edges = np.flatnonzero(np.diff(np.concatenate(([True], mask, [True]))))
    for start, end in zip(edges[::2], edges[1::2]):
        yield int(start), int(end)


def _label_output(values, out):
    if out is None:
        return np.empty(values.shape[:-1], dtype=np.uint8)
    result = np.asanyarray(out)
    if result.shape != values.shape[:-1] or result.dtype != np.uint8 or not result.flags.writeable:
        raise ValueError("out must be writable uint8 with the input sequence/batch shape.")
    if np.may_share_memory(values, result):
        raise ValueError("Label output must not alias input probabilities.")
    return result


def _forward_impl(values, penalty, eps, trace, previous, initialize):
    """O(L*K) exact recurrence; previous carries centered float64 block state."""
    length, classes = values.shape
    current = np.empty(classes, dtype=np.float64)
    start = 0
    if initialize and length:
        best = -np.inf
        for state in range(classes):
            previous[state] = math.log(max(float(values[0, state]), eps))
            trace[0, state] = state
            if previous[state] > best:
                best = previous[state]
        for state in range(classes):
            previous[state] -= best
        start = 1
    for position in range(start, length):
        best_state, second_state = -1, -1
        best, second = -np.inf, -np.inf
        for state in range(classes):
            score = previous[state]
            if score > best:
                second, second_state = best, best_state
                best, best_state = score, state
            elif score > second:
                second, second_state = score, state
        new_best = -np.inf
        for state in range(classes):
            predecessor, score = state, previous[state]
            alternate = second_state if state == best_state else best_state
            switch_score = (second if state == best_state else best) - penalty
            if switch_score > score or (switch_score == score and alternate < predecessor):
                predecessor, score = alternate, switch_score
            current[state] = score + math.log(max(float(values[position, state]), eps))
            trace[position, state] = predecessor
            if current[state] > new_best:
                new_best = current[state]
        for state in range(classes):
            previous[state] = current[state] - new_best


def _traceback_impl(trace, previous, labels):
    state, best = 0, previous[0]
    for candidate in range(1, len(previous)):
        if previous[candidate] > best:
            state, best = candidate, previous[candidate]
    labels[-1] = state
    for position in range(len(labels) - 1, 0, -1):
        state = int(trace[position, state])
        labels[position - 1] = state


_forward = njit(cache=True, nogil=True)(_forward_impl) if NUMBA_AVAILABLE else None
_traceback = njit(cache=True, nogil=True)(_traceback_impl) if NUMBA_AVAILABLE else None


def potts_viterbi(probabilities, switch_penalty=DEFAULT_SWITCH_PENALTY, barriers=None,
                  traceback_path=None, out=None, *, eps=DEFAULT_EPS, chunk_size=None):
    """Decode one independent (L,K) path, preserving class IDs and raw barriers.

    Exact DP ties select the lowest predecessor ID; terminal ties select the
    lowest state ID. Zero penalty returns raw argmax.
    Traceback needs L*K uint8 bytes; traceback_path optionally places those bytes
    in a caller-owned scratch memmap, which remains after return. Input/output
    files cannot be used for traceback. chunk_size does not change the path or
    reduce traceback storage, and never resets a non-barrier block boundary.
    """
    values = _validate_probabilities(probabilities)
    penalty, epsilon, chunk_size = _parameters(switch_penalty, eps, values.shape[-1], chunk_size)
    mask = _barriers(barriers, values.shape[:-1])
    result = _label_output(values, out)
    if mask is not None and np.may_share_memory(mask, result):
        raise ValueError("Label output must not alias the barrier mask.")
    active = len(values) > 0 and penalty > 0 and (mask is None or not mask.all())
    if active and not NUMBA_AVAILABLE:
        raise RuntimeError("Numba is required for nonzero repeat Viterbi decoding; raw mode remains available.")
    trace = None
    if active:
        if traceback_path is None:
            trace = np.empty(values.shape, dtype=np.uint8)
        else:
            path = Path(traceback_path)
            if any(filename is not None and path.resolve() == Path(filename).resolve()
                   for filename in (getattr(values, "filename", None), getattr(result, "filename", None))):
                raise ValueError("Traceback scratch must not overwrite input probabilities or output labels.")
            trace = np.memmap(path, dtype=np.uint8, mode="w+", shape=values.shape)
    try:
        for start in range(0, len(values), VALIDATION_BLOCK_ROWS):
            result[start:start + VALIDATION_BLOCK_ROWS] = values[start:start + VALIDATION_BLOCK_ROWS].argmax(axis=1)
        if not active:
            return result
        for start, end in _segments(mask, len(values)):
            previous = np.empty(values.shape[1], dtype=np.float64)
            span = chunk_size or end - start
            for block_start in range(start, end, span):
                block_end = min(end, block_start + span)
                _forward(values[block_start:block_end], penalty, epsilon,
                         trace[block_start:block_end], previous, block_start == start)
            _traceback(trace[start:end], previous, result[start:end])
    finally:
        if isinstance(trace, np.memmap):
            trace.flush()
        del trace
    return result


def _validate_multilabel_probabilities(probabilities):
    values = np.asanyarray(probabilities)
    if values.ndim not in (2, 3) or values.shape[-1] != len(HITE_REPEAT_CLASS_NAMES):
        raise ValueError("Multilabel HiTE probabilities must have shape (L,13) or (B,L,13).")
    if values.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("Probabilities must be float32 or float64; convert model outputs explicitly.")
    flattened = values.reshape(-1, values.shape[-1])
    for start in range(0, len(flattened), VALIDATION_BLOCK_ROWS):
        block = flattened[start:start + VALIDATION_BLOCK_ROWS]
        if not np.isfinite(block).all() or np.any(block < 0) or np.any(block > 1):
            raise ValueError("Independent HiTE probabilities must be finite and between0 and1.")
    return values


def _multilabel_thresholds(threshold, classes):
    if isinstance(threshold, (bool, np.bool_)):
        raise ValueError("threshold must be a probability, not a boolean.")
    try:
        thresholds = np.asarray(threshold, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("threshold must be a scalar probability or one probability per class.") from error
    if thresholds.ndim == 0:
        thresholds = np.full(classes, thresholds.item(), dtype=np.float64)
    if thresholds.shape != (classes,) or not np.isfinite(thresholds).all() or np.any(thresholds <= 0) or np.any(thresholds >= 1):
        raise ValueError("threshold must contain finite probabilities strictly between0 and1 for all13 classes.")
    return thresholds


def decode_multilabel_repeat_probabilities(probabilities, mode="viterbi",
        switch_penalty=DEFAULT_SWITCH_PENALTY, barriers=None, *, threshold=.5,
        eps=DEFAULT_EPS, chunk_size=None, out=None):
    """Return uint8 HiTE13 multi-hot labels without competition between classes.

    Each foreground channel has a separate two-state Bernoulli path with the
    same switch penalty. At threshold0.5 its emissions are (p,1-p), with the
    positive state first so exact ties call positive as training evaluation
    does. A different threshold shifts the emission log odds by -logit(tau).
    BG input probability never vetoes foreground calls: output BG is derived
    from no active foreground channel. Barriers retain raw independent calls.

    The default penalty is a continuity setting; optimize it against validation
    data when tuning the precision/recall tradeoff for these 13 classes.
    """
    if mode not in ("raw", "viterbi"):
        raise ValueError("Repeat decoder mode must be 'raw' or 'viterbi'.")
    values = _validate_multilabel_probabilities(probabilities)
    thresholds = _multilabel_thresholds(threshold, values.shape[-1])
    penalty, epsilon, chunk_size = _parameters(switch_penalty, eps, 2, chunk_size)
    mask = _barriers(barriers, values.shape[:-1])
    if out is None:
        result = np.empty(values.shape, dtype=np.uint8)
    else:
        result = np.asanyarray(out)
        if result.shape != values.shape or result.dtype != np.uint8 or not result.flags.writeable:
            raise ValueError("Multilabel out must be writable uint8 with the complete input shape.")
        if np.may_share_memory(values, result):
            raise ValueError("Label output must not alias input probabilities.")
    if mask is not None and np.may_share_memory(mask, result):
        raise ValueError("Label output must not alias the barrier mask.")
    active = (mode == "viterbi" and penalty > 0 and values.size > 0
              and (mask is None or not mask.all()))
    if active and not NUMBA_AVAILABLE:
        raise RuntimeError("Numba is required for nonzero repeat Viterbi decoding; raw mode remains available.")
    rows = values[None, ...] if values.ndim == 2 else values
    outputs = result[None, ...] if values.ndim == 2 else result
    masks = None if mask is None else (mask[None, ...] if values.ndim == 2 else mask)
    for row_index, (row, output) in enumerate(zip(rows, outputs)):
        row_mask = None if masks is None else masks[row_index]
        for channel in range(1, values.shape[-1]):
            probability = row[:, channel]
            tau = thresholds[channel]
            if mode == "raw" or penalty == 0 or not len(row) or (row_mask is not None and row_mask.all()):
                output[:, channel] = probability >= tau
                continue
            binary = np.empty((len(row), 2), dtype=values.dtype)
            if tau == .5:
                binary[:, 0] = probability
            else:
                positive = probability.astype(np.float64) * (1 - tau)
                negative = (1 - probability.astype(np.float64)) * tau
                binary[:, 0] = positive / (positive + negative)
            binary[:, 1] = 1 - binary[:, 0]
            path = potts_viterbi(binary, penalty, row_mask, eps=epsilon, chunk_size=chunk_size)
            output[:, channel] = path == 0
            if row_mask is not None:
                output[row_mask, channel] = probability[row_mask] >= tau
        output[:, 0] = ~output[:, 1:].any(axis=-1)
    return result


def decode_repeat_probabilities(probabilities, mode="viterbi", switch_penalty=DEFAULT_SWITCH_PENALTY,
                                barriers=None, *, eps=DEFAULT_EPS, chunk_size=None, out=None,
                                multilabel=False, threshold=.5):
    """Decode posteriors into uint8 class indices, or HiTE13 multi-hot labels.

    mode is 'viterbi' or 'raw'; no Gaussian smoothing is performed. Batch barriers
    must be boolean (B,L), single-sequence barriers (L,). No recurrence crosses
    batch rows. With multilabel=True, shape (L,13)/(B,L,13) and independent
    sigmoid channels are required; the output retains that complete shape.
    """
    if multilabel:
        return decode_multilabel_repeat_probabilities(probabilities, mode,
            switch_penalty, barriers, threshold=threshold, eps=eps,
            chunk_size=chunk_size, out=out)
    if mode not in ("raw", "viterbi"):
        raise ValueError("Repeat decoder mode must be 'raw' or 'viterbi'.")
    values = np.asanyarray(probabilities)
    if values.ndim not in (2, 3):
        raise ValueError("Probabilities must have shape (L,K) or (B,L,K).")
    if not 2 <= values.shape[-1] <= 256:
        raise ValueError("Expected2..256 probability classes.")
    penalty, _, _ = _parameters(switch_penalty, eps, values.shape[-1], chunk_size)
    if values.ndim == 2:
        return potts_viterbi(values, penalty if mode == "viterbi" else 0,
                            barriers, out=out, eps=eps, chunk_size=chunk_size)
    mask = _barriers(barriers, values.shape[:-1])
    if values.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("Probabilities must be float32 or float64.")
    # Reject a bad later row/backend before writing any caller-owned output.
    for row in values:
        _validate_probabilities(row)
    if (mode == "viterbi" and penalty > 0 and values.shape[0] > 0 and values.shape[1] > 0
            and (mask is None or not mask.all()) and not NUMBA_AVAILABLE):
        raise RuntimeError("Numba is required for nonzero repeat Viterbi decoding; raw mode remains available.")
    result = _label_output(values, out)
    if mask is not None and np.may_share_memory(mask, result):
        raise ValueError("Label output must not alias the barrier mask.")
    for index in range(len(values)):
        potts_viterbi(values[index], penalty if mode == "viterbi" else 0,
                      None if mask is None else mask[index], out=result[index],
                      eps=eps, chunk_size=chunk_size)
    return result
