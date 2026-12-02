"""Overlap unchanged window-task forwards with the preceding task's dual HMM."""

import concurrent.futures
import json
import logging
import os
from pathlib import Path
import time

import numpy as np


def event(stage, started, task):
    directory = os.environ.get("ORIONGENO_PIPELINE_EVENTS")
    if directory:
        row = dict(stage=stage, start=started, end=time.perf_counter(), task=task, pid=os.getpid())
        with (Path(directory) / (str(os.getpid()) + ".jsonl")).open("a") as stream:
            stream.write(json.dumps(row) + "\n")


def finish(predictor, message, raw, batch_size):
    import torch
    from oriongeno.coding_prob_export import export_enabled, CodingProbExporterV3
    from oriongeno.gene_tracks import track_module_name

    started = time.perf_counter()
    try:
        with torch.inference_mode():
            keys = [track_module_name("gene", i) for i in range(len(predictor.gene_tracks))]
            probabilities = [raw.pop(key) for key in keys]
            if export_enabled():
                for i, probability in enumerate(probabilities):
                    raw[track_module_name("coding", i)] = CodingProbExporterV3.coding(probability)
            while True:
                try:
                    decoded = predictor._decode_dual_gene_outputs(
                        message["chunks"], probabilities, batch_size
                    )
                    break
                except torch.cuda.OutOfMemoryError:
                    if not predictor.hmm or predictor.hmm_decode_batch <= 1:
                        raise
                    predictor.hmm_decode_batch = max(1, predictor.hmm_decode_batch // 2)
                    predictor.sequence_predictions = None
                    logging.warning(
                        "Pipelined HMM hit CUDA OOM; retrying with decode batch=%d",
                        predictor.hmm_decode_batch,
                    )
                import gc

                gc.collect()
                torch.cuda.empty_cache()
            raw.update(zip(keys, decoded))
            return {
                key: value.detach().cpu().numpy() if torch.is_tensor(value) else value
                for key, value in raw.items()
            }
    finally:
        event("hmm", started, message["id"])


def run_worker(connection, predictor, config):
    import numba
    import torch

    threads = numba.get_num_threads()
    if os.environ.get("ORIONGENO_PIPELINE_HMM_STREAMS", "1") == "1":
        if threads > 1 and numba.threading_layer() in {"omp", "tbb"}:
            predictor._secondary_hmm = predictor._build_gene_hmm()
        device = predictor._model_device()
        predictor._pipeline_hmm_streams = [
            torch.cuda.Stream(device=device, priority=-1) for _ in range(2)
        ]
        # All fixed HMM parameters are constructed before forwards are queued.
        for stream in predictor._pipeline_hmm_streams:
            stream.wait_stream(torch.cuda.current_stream(device))

    def forward(message):
        chunks = message["chunks"]
        predictor.adapt_batch_size(chunks.shape[1])
        if message.get("batch_size"):
            predictor.adapted_batch_size = min(predictor.adapted_batch_size, message["batch_size"])
        batch_size = predictor.adapted_batch_size
        started = time.perf_counter()
        with torch.inference_mode():
            raw = predictor.sequence_prediction(
                chunks,
                save=False,
                batch_size=batch_size,
                output_gene=True,
                output_repeat=False,
                both_gene_tracks=True,
            )
        event("forward", started, message["id"])
        return raw, batch_size

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=1, initializer=numba.set_num_threads, initargs=(threads,)
    ) as pool:
        while True:
            message = connection.recv()
            if message is None:
                return
            if message.get("operation") == "utr_repair":
                try:
                    with torch.inference_mode():
                        path, audit = predictor.repair_utr_region(
                            message["sequence"],
                            message["original"],
                            message["protected"],
                            message["offset"],
                            gene_track=message.get("gene_track", "anno1"),
                        )
                    connection.send(dict(id=message["id"], path=path, audit=audit))
                except (ValueError, MemoryError) as error:
                    connection.send(dict(id=message["id"], repair_error=str(error)))
                continue
            if not message.get("pipeline", False):
                from oriongeno.inference_runtime import predict_with_memory_backoff

                predictor.adapt_batch_size(message["chunks"].shape[1])
                if message.get("batch_size"):
                    predictor.adapted_batch_size = min(
                        predictor.adapted_batch_size, message["batch_size"]
                    )
                started = time.perf_counter()
                with torch.inference_mode():
                    outputs = predict_with_memory_backoff(
                        predictor,
                        message["chunks"],
                        save=False,
                        output_gene=message.get("output_gene", True),
                        output_repeat=message.get("output_repeat", False),
                    )
                outputs = {
                    key: value.detach().cpu().numpy() if torch.is_tensor(value) else value
                    for key, value in outputs.items()
                }
                connection.send(
                    dict(id=message["id"], outputs=outputs, seconds=time.perf_counter() - started)
                )
                del outputs, message
                continue
            started = time.perf_counter()
            raw, batch_size = forward(message)
            while True:
                pending = pool.submit(finish, predictor, message, raw, batch_size)
                # The coordinator sends another task only after this small acknowledgement.
                # Both sides therefore never block sending large arrays to one another.
                connection.send(dict(forward_ready=True, id=message["id"]))
                following = connection.recv()
                if following is None:
                    raise RuntimeError("Pipeline shutdown arrived before the drain marker")
                next_started = time.perf_counter()
                next_raw = None
                if following.get("operation") != "drain":
                    next_raw, next_batch = forward(following)
                outputs = pending.result()
                elapsed = time.perf_counter() - started
                connection.send(dict(id=message["id"], outputs=outputs, seconds=elapsed))
                del outputs, pending, message, raw
                if next_raw is None:
                    break
                message, raw, batch_size, started = following, next_raw, next_batch, next_started


def predict(
    pool,
    chunks,
    save=False,
    batch_size=None,
    output_gene=True,
    output_repeat=False,
    encoding_layer_oracle=None,
):
    from oriongeno.window_pool import window_slices
    from oriongeno.coding_prob_export import export_enabled

    if pool.closed:
        raise RuntimeError("Window pool is closed")
    if encoding_layer_oracle is not None or not output_gene or output_repeat:
        raise ValueError("Dual-task pipeline requires gene-only sequence prediction")
    slices = getattr(pool, "_pipeline_task_slices", None)
    if slices is None:
        slices = window_slices(len(chunks), len(pool.workers), pool.task_size)
    prefetch = len(slices) > len(pool.workers)
    jobs = iter(slices)
    active, outputs = [], {}
    expected = {"gene", "gene2"}
    if export_enabled():
        expected.update({"coding", "coding2"})

    def submit(worker):
        bounds = next(jobs, None)
        if bounds is None:
            return False
        start, end = bounds
        pool.counter += 1
        worker["pending"][pool.counter] = bounds
        assert len(worker["pending"]) <= 2
        worker["busy"] = True
        worker["connection"].send(
            dict(
                id=pool.counter,
                chunks=np.ascontiguousarray(chunks[start:end]),
                output_gene=True,
                output_repeat=False,
                batch_size=batch_size,
                pipeline=prefetch,
            )
        )
        return True

    try:
        for worker in pool.workers:
            worker["pending"] = {}
            if submit(worker):
                active.append(worker)
        while active:
            for worker in pool._ready(active):
                message = pool._receive(worker)
                task = message.get("id")
                if task not in worker["pending"]:
                    raise RuntimeError("Mismatched pipelined window task")
                if message.get("forward_ready"):
                    if not submit(worker):
                        worker["connection"].send(dict(operation="drain"))
                    continue
                start, end = worker["pending"].pop(task)
                if set(message["outputs"]) != expected:
                    raise RuntimeError("Window worker returned unexpected output heads")
                for key, value in message["outputs"].items():
                    if value.shape != (end - start, chunks.shape[1]):
                        raise RuntimeError("Window worker returned an invalid output shape")
                    if key not in outputs:
                        from .data_processing.bounded_storage import allocate_array

                        outputs[key] = allocate_array(chunks.shape[:2], dtype=value.dtype)
                    outputs[key][start:end] = value
                logging.info(
                    "Pipelined GPU %s completed windows %d:%d in %.3fs",
                    worker["device"],
                    start,
                    end,
                    message["seconds"],
                )
                if not worker["pending"]:
                    worker["busy"] = False
                    active.remove(worker)
    except BaseException:
        pool.close()
        raise
    return outputs


def preserved_slices(lengths, workers, task_size):
    from oriongeno.window_pool import window_slices

    if not lengths or not any(lengths):
        return []
    assert len(set(lengths)) == 1 and workers % len(lengths) == 0
    span = max(1, 64 // len(lengths))
    offsets = [sum(lengths[:i]) for i in range(len(lengths))]
    result = []
    for start in range(0, max(lengths), span):
        pieces = [
            (offset + start, offset + min(n, start + span))
            for offset, n in zip(offsets, lengths)
            if start < n
        ]
        virtual_offsets = [sum(b - a for a, b in pieces[:i]) for i in range(len(pieces))]
        for lo, hi in window_slices(sum(b - a for a, b in pieces), workers, task_size):
            owners = [
                (a + lo - virtual, a + hi - virtual)
                for (a, b), virtual in zip(pieces, virtual_offsets)
                if virtual <= lo < hi <= virtual + b - a
            ]
            assert len(owners) == 1, "Original task crosses noncontiguous strand slices"
            result.append(owners[0])
    return result


def enabled(config):
    return (
        os.environ.get("ORIONGENO_DUAL_TASK_PIPELINE", "1").lower()
        not in {"0", "false", "no", "off"}
        and config.get("dual_gene_decoder")
        and len(config.get("selected_gene_tracks", config.get("gene_tracks", []))) == 2
    )
