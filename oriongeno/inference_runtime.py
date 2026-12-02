"""Conservative CPU defaults and optional cuDNN policy for CLI inference."""
import logging
import os
import sys
import threading

_MAMBA_KERNEL_LOCK = threading.Lock()


def configure_mamba_inference_kernels():
    """Pin the Mamba2 inference forward reductions instead of timing autotune.

    This changes the loaded inference kernel object only. Dependency files and
    checkpoint tensors are untouched. A caller that has not imported Mamba need
    not acquire it; after model loading all required forward kernels must exist.
    Backward and unused experimental kernels are not configured here.
    """
    matrix_tile = {'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32}
    specifications = (
        ('layer_norm', '_layer_norm_fwd_1pass_kernel', {}, None),
        ('ssd_chunk_state', '_chunk_cumsum_fwd_kernel', {'BLOCK_SIZE_H': 1}, None),
        ('ssd_chunk_state', '_chunk_state_fwd_kernel', matrix_tile, 4),
        ('ssd_state_passing', '_state_passing_fwd_kernel', {'BLOCK_SIZE': 64}, None),
        ('ssd_bmm', '_bmm_chunk_fwd_kernel', matrix_tile, 4),
        ('ssd_chunk_scan', '_chunk_scan_fwd_kernel', matrix_tile, 4),
    )
    prefix = 'mamba_ssm.ops.triton.'
    if not any(sys.modules.get(prefix + module) is not None
               for module, _, _, _ in specifications):
        return None
    with _MAMBA_KERNEL_LOCK:
        selected = []
        policy = {'timing_autotune': False, 'forward_kernels': {}}
        # Validate the complete policy first so an unsupported installation
        # cannot leave only part of the model's forward path configured.
        for module_name, name, kwargs, stages in specifications:
            qualified = prefix + module_name + '.' + name
            module = sys.modules.get(prefix + module_name)
            if module is None:
                raise RuntimeError(f'Mamba inference requires the loaded forward kernel {qualified}; its module is missing.')
            kernel = getattr(module, name, None)
            configs = getattr(kernel, 'configs', None)
            cache = getattr(kernel, 'cache', None)
            if not isinstance(configs, (list, tuple)) or not callable(getattr(cache, 'clear', None)):
                raise RuntimeError(f'Mamba forward kernel {qualified} does not expose supported autotune configs and cache.')
            chosen = next((config for config in configs
                           if getattr(config, 'num_warps', None) == 4
                           and getattr(config, 'kwargs', None) == kwargs
                           and (stages is None or getattr(config, 'num_stages', None) == stages)), None)
            if chosen is None and len(configs) == 1:
                # Mamba 2.3 preselects these smaller kernels in deterministic mode.
                import torch
                upstream = {
                    ('layer_norm', '_layer_norm_fwd_1pass_kernel'): ({}, 1, 3),
                    ('ssd_chunk_state', '_chunk_state_fwd_kernel'): ({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32}, 2, 5),
                    ('ssd_bmm', '_bmm_chunk_fwd_kernel'): ({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32}, 2, 5),
                    ('ssd_chunk_scan', '_chunk_scan_fwd_kernel'): ({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32}, 2, 5),
                }.get((module_name, name))
                candidate = configs[0]
                actual = (getattr(candidate, 'kwargs', None), getattr(candidate, 'num_warps', None), getattr(candidate, 'num_stages', None))
                if torch.are_deterministic_algorithms_enabled() and upstream is not None and actual == upstream:
                    chosen = candidate
            if chosen is None or not isinstance(getattr(chosen, 'num_stages', None), int):
                raise RuntimeError(
                    f'Mamba forward kernel {qualified} requires an existing num_warps=4 '
                    f'configuration with kwargs={kwargs} and num_stages={stages if stages is not None else "preserved"}.')
            configuration = {'kwargs': dict(chosen.kwargs), 'num_warps': chosen.num_warps,
                             'num_stages': chosen.num_stages}
            selected.append((kernel, chosen, qualified, configuration))
            policy['forward_kernels'][qualified] = configuration
        for kernel, chosen, qualified, configuration in selected:
            if (getattr(kernel, '_oriongeno_forward_policy', None) != configuration
                    or len(kernel.configs) != 1 or kernel.configs[0] is not chosen):
                kernel.configs = [chosen]
                kernel.cache.clear()
                kernel._oriongeno_forward_policy = configuration
                logging.info('Mamba forward kernel %s: fixed configuration %s; timing autotuning disabled',
                             qualified, configuration)
    return policy


def configure_inference_environment(environ=None):
    """Disable library TF32 overrides before importing or initializing CUDA."""
    target = os.environ if environ is None else environ
    target['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'] = '0'
    target['NVIDIA_TF32_OVERRIDE'] = '0'
    target['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    return target


def configure_inference_numerics():
    """Use IEEE FP32 operations alongside the model's BF16 autocast policy.

    TF32 algorithm selection can differ between independently loaded output-head
    configurations. Keep FP32 matrix products and convolutions at the same
    precision so adding a repeat classifier cannot shift gene emissions.
    """
    configure_inference_environment()
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError('TF32 was forced before OrionGeno initialized; launch inference in a fresh process.')


def predict_with_memory_backoff(predictor, chunks, **kwargs):
    """Retry a complete window group when forward/HMM overlap exhausts VRAM.

    This supplements the model's forward-batch and HMM's internal OOM retries.
    The smaller decode group persists for later work on this predictor.
    """
    import gc
    import sys

    kwargs.setdefault("save", False)
    while True:
        try:
            return predictor.get_prediction_outputs(chunks, **kwargs)
        except Exception as error:
            # Only a predictor using PyTorch can raise its CUDA OOM. Resolve
            # that already-loaded backend after failure so NumPy-only callers
            # do not acquire a PyTorch dependency just by using this wrapper.
            torch = sys.modules.get("torch")
            if torch is None or not isinstance(error, torch.cuda.OutOfMemoryError):
                raise
            span = predictor.hmm_decode_batch
            if not predictor.hmm or span <= 1:
                raise
            predictor.hmm_decode_batch = max(1, span // 2)
            predictor.sequence_predictions = None
            logging.warning("GPU inference hit CUDA OOM; retrying with HMM decode batch=%d",
                            predictor.hmm_decode_batch)
        # Leave the exception scope first so its traceback releases tensors.
        gc.collect()
        torch.cuda.empty_cache()


def configure_inference_backend():
    """Optionally select deterministic cuDNN convolution algorithms.

    An unset ORIONGENO_DETERMINISTIC_CUDNN retains the caller's backend policy.
    This controls cuDNN, not every third-party CUDA operator or GPU architecture.
    """
    configure_inference_numerics()
    requested = os.environ.get("ORIONGENO_DETERMINISTIC_CUDNN")
    if requested is None:
        return
    import torch

    enabled = requested.lower() not in {
        "0", "false", "no", "off",
    }
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = enabled
    logging.info("Inference cuDNN deterministic=%s", enabled)


def configure_inference_threads():
    import torch

    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    requested = os.environ.get("ORIONGENO_TORCH_THREADS")
    if requested is not None:
        torch.set_num_threads(max(1, int(requested)))
    elif not any(os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        torch.set_num_threads(min(2, available))
    # Numba masks are thread-local. The pipeline worker installs this mask too.
    try:
        import numba
    except ImportError:
        logging.info("Inference CPU threads: torch=%d; Numba unavailable", torch.get_num_threads())
        return
    requested = os.environ.get("ORIONGENO_NUMBA_THREADS", os.environ.get("NUMBA_NUM_THREADS"))
    count = int(requested) if requested is not None else min(4, available)
    numba.set_num_threads(max(1, min(count, numba.config.NUMBA_NUM_THREADS)))
    logging.info("Inference CPU threads: torch=%d numba=%d", torch.get_num_threads(), numba.get_num_threads())
