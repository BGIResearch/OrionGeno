"""Prediction and annotation generation utilities for OrionGeno."""

import gc
import hashlib
import glob
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import numpy as np
import torch
from tqdm import tqdm

from .constants import DEFAULT_SEQUENCE_LENGTH
from .gene_tracks import configured_gene_tracks, select_prediction_gene_tracks, track_module_name
from .data_processing.genome_fasta import GenomeSequences
from .data_processing.state_features import (
    GENE_20_TO_FEATURE,
    GENE_FEATURE_NAMES as GENE_FEATURE_NAMES,
    gene_state_ranges,
    reduce_gene_states,
    resolve_utr_boundary_ranges,
)
from .genome_annotation import Anno
from .repeat_modes import HITE_REPEAT_CLASS_NAMES, get_repeat_class_names, repeat_decoder_options

GENE_LABEL_COUNT = 20
REPEAT_LABEL_COUNT = 2
BOUNDARY_REPREDICTION_LENGTH_FACTOR = 2
MODEL_INFERENCE_DTYPE = torch.bfloat16
HMM_INFERENCE_DTYPE = torch.float32
# Preserve saved parameters and normalization statistics. BF16 is an execution
# autocast policy, as in training validation, rather than a checkpoint rewrite.
INFERENCE_DTYPE = torch.float32
def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


CUDA_CACHE_CLEAR_INTERVAL = max(0, _env_int("ORIONGENO_CUDA_CACHE_CLEAR_INTERVAL", 0))

# HMM Viterbi decode batch size, decoupled from the model-forward batch size.
# The forward batch is constrained by transformer activation memory, but the
# HMM decode only consumes the already-computed gene probabilities plus the
# nucleotides; its Viterbi tensors are far lighter, so many more chunks can be
# decoded per viterbi() call. Larger decode batches give the CPU decoder more
# batch-level work and amortize per-step CUDA kernel-launch overhead on the GPU
# fallback path.
# 0 = fall back to the model-forward batch size (legacy behavior).
HMM_DECODE_BATCH_SIZE = max(0, _env_int("ORIONGENO_HMM_DECODE_BATCH", 0))

HMM_PREFILTER_WINDOW = 200
HMM_PREFILTER_CDS_THRESHOLD = 0.8
CDS_LABEL_INDICES = np.flatnonzero(GENE_20_TO_FEATURE == 2)


class PredictionAnnotator:
    """Run OrionGeno inference and convert predictions into annotation records.

    Attributes:
        model_path (str): Path to the pre-trained model.
        seq_len (int): Length of the sequences to process.
        batch_size (int): Batch size for prediction.
        hmm (bool): Whether to use HMM Viterbi decoding.
        model_device (torch.device): Device used by the sequence model.
    """

    def __init__(
        self,
        model_path="",
        seq_len=DEFAULT_SEQUENCE_LENGTH,
        batch_size=200,
        hmm=False,
        temp_dir="",
        annot_path="",
        genome_path="",
        genome=None,
        upper_only=True,
        strand="+",
        parallel_factor=1,
        hmm_decode_batch=0,
        repeat_head="repeat",
        repeat_decoder="viterbi",
        repeat_switch_penalty=2.0,
        output_heads=None,
        genetic_code=1,
        gene_tracks=None,
    ):
        """Configure the prediction runner.

        Args:
            model_path (str): Path to the 20-label OrionGeno checkpoint.
            seq_len (int): Central sequence length emitted per chunk.
            batch_size (int): Number of chunks processed per model batch.
            hmm (bool): Whether to apply HMM Viterbi decoding.
            temp_dir (str): Temporary directory for cached intermediate arrays.
            annot_path (str): Optional reference annotation path.
            genome_path (str): Input genome FASTA path.
            genome: Optional in-memory sequence-record mapping.
            upper_only (bool): Whether to ignore lowercase softmask tracks.
            strand (str): Strand to process, either "+" or "-".
            parallel_factor (int): Chunk-parallel factor used by Viterbi.
            repeat_head (str): Saved classifier to use: "repeat" or "hite_repeat".
            repeat_decoder (str): Viterbi (default) or raw argmax for repeat labels.
            repeat_switch_penalty (float): Viterbi class-switch cost in natural-log units.
        """
        if repeat_head not in {"repeat", "hite_repeat"}:
            raise ValueError("repeat_head must be repeat or hite_repeat.")
        self.repeat_head = repeat_head
        self.output_heads = tuple(output_heads) if output_heads is not None else ("gene", repeat_head)
        if (not self.output_heads or len(set(self.output_heads)) != len(self.output_heads)
                or not set(self.output_heads) <= {"gene", repeat_head}):
            raise ValueError("output_heads must request gene and/or the selected repeat head.")
        self.repeat_decoder = repeat_decoder
        self.repeat_switch_penalty = float(repeat_switch_penalty)
        repeat_decoder_options(self)
        self.repeat_class_names = ("BACKGROUND", "REPEAT") if repeat_head == "repeat" else None
        self.model_path = model_path
        available = configured_gene_tracks(self._read_model_config().get('settings', {}))
        self.gene_tracks = select_prediction_gene_tracks(gene_tracks, available)
        self.dual_gene_decoder = 'gene' in self.output_heads and len(self.gene_tracks) > 1
        self.gene_track = self.gene_tracks[0]
        from .genetic_code import genetic_code_id
        self.genetic_code = genetic_code_id(genetic_code)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.adapted_batch_size = batch_size
        self.annot_path = annot_path
        self.genome_path = genome_path
        self.genome = genome
        self.upper_only = upper_only
        self.hmm = hmm
        self.strand = strand
        self.model = None
        self.fasta_seq_lens = {}
        if temp_dir and not os.path.exists(temp_dir):
            os.makedirs(temp_dir, exist_ok=True)
        self.temp_dir = temp_dir
        self.sequence_predictions = None
        self.utr_repair_callback = None
        self.utr_repair_audit = []
        self.parallel_factor = parallel_factor
        # Explicit constructor arg wins; otherwise fall back to the env override.
        self.hmm_decode_batch = int(hmm_decode_batch) or HMM_DECODE_BATCH_SIZE
        self.sequence_model = None
        self.gene_label_count = GENE_LABEL_COUNT
        self.repeat_label_count = REPEAT_LABEL_COUNT if repeat_head == "repeat" else len(HITE_REPEAT_CLASS_NAMES)
        self.hmm_label_count = GENE_LABEL_COUNT
        self.model_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.cuda_cache_clear_interval = CUDA_CACHE_CLEAR_INTERVAL
        self._cuda_cache_release_calls = 0

    def reduce_label(self, arr):
        """Reduce 20-label states while retaining UTR exon-side markers.

        Args:
            arr (np.ndarray): 20-label gene state ids.

        Returns:
            np.ndarray: Feature ids, including unresolved UTR_EI/UTR_IE ids.
                Use get_ranges and post-stitch UTR resolution before export.
        """
        return reduce_gene_states(arr)

    def _chunk_has_cds_signal(self, chunk_probs):
        """Return True when a chunk has enough CDS probability to need HMM decoding."""
        chunk_probs = np.asarray(chunk_probs)
        if chunk_probs.ndim != 2 or chunk_probs.shape[-1] != GENE_LABEL_COUNT:
            raise ValueError(
                "HMM prefilter expects chunk probabilities with shape "
                f"(chunk_length, {GENE_LABEL_COUNT}), got {chunk_probs.shape}."
            )

        cds_prob = chunk_probs[:, CDS_LABEL_INDICES].sum(axis=-1)
        if cds_prob.size == 0:
            return False

        window = HMM_PREFILTER_WINDOW
        if cds_prob.size < window:
            return float(cds_prob.mean()) >= HMM_PREFILTER_CDS_THRESHOLD

        cumsum = np.cumsum(cds_prob, dtype=np.float32)
        window_sums = cumsum[window - 1:] - np.concatenate(([0.0], cumsum[:-window]))
        return float(window_sums.max()) / window >= HMM_PREFILTER_CDS_THRESHOLD

    def _read_model_config(self):
        config_path = os.path.join(self.model_path, "config.json")
        if not os.path.exists(config_path):
            return {}
        with open(config_path, "r", encoding="utf-8") as file_obj:
            return json.load(file_obj)

    def _load_sequence_model(self):
        config = self._read_model_config()
        architectures = config.get("architectures") or []
        model_type = config.get("model_type")

        if model_type not in (None, "orion_geno") and not any("OrionGeno" in name for name in architectures):
            raise ValueError(
                "This pipeline requires 20 gene labels and the requested repeat classifier."
            )

        from .model_packages.orion_geno import OrionGenoConfig, OrionGenoForJointLabeling

        saved_settings = config.get("settings", {}) or {}
        if self.repeat_head == "hite_repeat" and self.repeat_head in self.output_heads:
            self.repeat_class_names = get_repeat_class_names(self.model_path, "hite_repeat")
        elif self.repeat_head in self.output_heads and saved_settings.get("active_repeat_head", "repeat") == "hite_repeat":
            logging.warning(
                "Selecting the binary repeat classifier from a checkpoint saved with "
                "active_repeat_head=hite_repeat. The binary head was inactive during "
                "HiTE training; its predictions are not HiTE multiclass predictions."
            )

        # Select before construction, preserving the complete checkpoint config,
        # including backbone settings and bidirectional weight tying.
        model_config = OrionGenoConfig.from_dict(config)
        model_config.settings["active_repeat_head"] = self.repeat_head
        model_config.settings["inference_output_heads"] = list(self.output_heads)

        # low_cpu_mem_usage=True loads checkpoint weights straight into empty
        # tensors and skips the random _init_weights pass that is immediately
        # overwritten by checkpoint values. The nested fallback keeps both
        # dtype-vs-torch_dtype compatibility and older transformers support.
        def _from_pretrained(**extra):
            try:
                return OrionGenoForJointLabeling.from_pretrained(
                    self.model_path,
                    config=model_config,
                    dtype=INFERENCE_DTYPE,
                    **extra,
                )
            except TypeError:
                return OrionGenoForJointLabeling.from_pretrained(
                    self.model_path,
                    config=model_config,
                    torch_dtype=INFERENCE_DTYPE,
                    **extra,
                )

        try:
            model = _from_pretrained(low_cpu_mem_usage=True)
        except TypeError:
            model = _from_pretrained()
        settings = getattr(model.config, "settings", {}) or {}
        self.gene_label_count = int(settings.get("gene_label_count", model.gene_label_count))
        self.repeat_label_count = int(model.active_repeat_label_count)
        if self.gene_label_count != GENE_LABEL_COUNT:
            raise ValueError(
                f"Expected a {GENE_LABEL_COUNT}-label gene head, got {self.gene_label_count}."
            )
        expected_repeat_labels = REPEAT_LABEL_COUNT if self.repeat_head == "repeat" else len(HITE_REPEAT_CLASS_NAMES)
        if self.repeat_head in self.output_heads and self.repeat_label_count != expected_repeat_labels:
            raise ValueError(
                f"Expected a {expected_repeat_labels}-label {self.repeat_head} head, "
                f"got {self.repeat_label_count}."
            )
        return model

    def _freeze_model(self, model):
        from .inference_runtime import configure_inference_numerics, configure_mamba_inference_kernels

        configure_inference_numerics()
        self.inference_kernel_policy = configure_mamba_inference_kernels()
        model.eval()
        model.config.residual_in_fp32 = True
        model.model_dtype = INFERENCE_DTYPE
        for module in model.modules():
            if hasattr(module, "residual_in_fp32"):
                module.residual_in_fp32 = True
        # Tied weights share one tensor object, so .to() only moves shared
        # parameters once and is a near-noop for tensors already on target.
        model = model.to(device=self.model_device, dtype=INFERENCE_DTYPE)
        for param in model.parameters():
            param.requires_grad = False
        return model

    def _model_device(self):
        if self.sequence_model is None:
            return self.model_device
        try:
            return next(self.sequence_model.parameters()).device
        except StopIteration:
            return self.model_device

    def _model_dtype(self):
        if self.sequence_model is None:
            return MODEL_INFERENCE_DTYPE
        try:
            return next(self.sequence_model.parameters()).dtype
        except StopIteration:
            return MODEL_INFERENCE_DTYPE

    def _hmm_dtype(self):
        return HMM_INFERENCE_DTYPE

    def _disabled_autocast(self, device):
        try:
            return torch.autocast(device_type=device.type, enabled=False)
        except (AttributeError, RuntimeError, TypeError):
            if device.type == "cuda":
                return torch.cuda.amp.autocast(enabled=False)
            return nullcontext()

    def load_model(self, summary=True):
        """Load the OrionGeno checkpoint and optional 20-label HMM layer.

        Args:
            summary (bool, optional): If True, print the loaded model structure.
        """
        if not self.model_path:
            raise ValueError("model_path is required and must point to a 20-label OrionGeno checkpoint.")
        if self.model_path:
            self.sequence_model = self._freeze_model(self._load_sequence_model())
            self.model_device = self._model_device()
            print(
                f"Model loaded on {self.model_device}; "
                f"gene labels={self.gene_label_count}; {self.repeat_head} labels={self.repeat_label_count}"
            )
            if summary:
                print(self.sequence_model)
            if self.hmm:
                self.gene_pred_hmm_layer = self._build_gene_hmm()
                print(f"20-label HMM layer loaded; NCBI genetic code={self.genetic_code}")
                self.utr_repair_callback = self.repair_utr_region
        if summary:
            pass

    def _build_gene_hmm(self):
        from .hmm_layer import GenePredHMMLayer
        from .genetic_code import genetic_code_codons

        start, stop = genetic_code_codons(self.genetic_code)
        layer = GenePredHMMLayer(
            label_dim=self.hmm_label_count, parallel_factor=self.parallel_factor,
            start_codons=list(start), stop_codons=list(stop),
        ).to(device=self.model_device, dtype=self._hmm_dtype())
        layer.cell.recurrent_init()
        layer.reverse_cell.recurrent_init()
        return layer

    def adapt_batch_size(self, adapted_chunksize):
        """Update the forward-pass batch size for the adapted model window.

        The model forward accepts any batch size at runtime, so changing it only
        updates ``self.adapted_batch_size`` and never reloads the checkpoint.
        """
        if adapted_chunksize < self.seq_len:
            self.adapted_batch_size = self.batch_size * self.seq_len // adapted_chunksize
            self.adapted_batch_size = 2 ** int(np.log2(max(1, self.adapted_batch_size)))
        else:
            self.adapted_batch_size = self.batch_size

    def init_fasta(self, genome_path=None, chunk_len=None, min_seq_len=0):
        if genome_path is None:
            genome_path = self.genome_path
        if chunk_len is None:
            chunk_len = self.seq_len
        if self.genome:
            fasta = GenomeSequences(
                genome=self.genome,
                chunksize=chunk_len,
                overlap=0,
                min_seq_len=min_seq_len,
                upper_only=self.upper_only,
            )
        else:
            fasta = GenomeSequences(
                fasta_file=genome_path,
                chunksize=chunk_len,
                overlap=0,
                min_seq_len=min_seq_len,
                upper_only=self.upper_only,
            )
        return fasta

    def load_genome_data(
        self,
        fasta_object,
        seq_names,
        strand="",
        upper_only=True,
        flank_size=0,
        encode=True,
    ):
        if strand is None:
            strand = self.strand
        if encode:
            fasta_object.encode_sequences(seq=seq_names)

        f_chunk, coords, model_chunksize = fasta_object.get_flat_chunks(
            strand=strand,
            coords=True,
            sequence_names=seq_names,
            adapt_chunksize=True,
            parallel_factor=self.parallel_factor,
            flank_size=flank_size,
        )
        if not upper_only:
            f_chunk = f_chunk[:, :, :9]
        return f_chunk, coords, model_chunksize

    def _call_sequence_model(self, input_ids, gene_track=None):
        context = (torch.autocast(device_type="cuda", dtype=MODEL_INFERENCE_DTYPE)
                   if self.model_device.type == "cuda" else nullcontext())
        with context:
            kwargs = {}
            if getattr(self, 'gene_tracks', None):
                kwargs['gene_tracks'] = self.gene_tracks if gene_track == 'both' else (gene_track or self.gene_track)
                if gene_track and gene_track != 'both':
                    kwargs['output_heads'] = ('gene',)
            elif getattr(self, "dual_gene_decoder", False):
                kwargs["gene_track"] = gene_track or self.gene_track
                if kwargs["gene_track"] == "anno2":
                    kwargs["output_heads"] = ("gene",)
            return self.sequence_model(input_ids, **kwargs)

    def _require_20_label_gene_head(self, gene_head):
        if not torch.is_tensor(gene_head):
            raise TypeError(f"Gene head must be a tensor, got {type(gene_head)!r}.")
        if gene_head.shape[-1] != GENE_LABEL_COUNT:
            raise ValueError(
                f"Gene head must output exactly {GENE_LABEL_COUNT} labels, got {gene_head.shape[-1]}."
            )
        return gene_head

    def _extract_gene_head(self, model_output):
        if torch.is_tensor(model_output):
            return self._require_20_label_gene_head(model_output)
        gene_logits = getattr(model_output, "gene_logits", None)
        if gene_logits is not None:
            return self._require_20_label_gene_head(gene_logits)
        logits = getattr(model_output, "logits", None)
        if logits is not None:
            if isinstance(logits, (tuple, list)):
                return self._require_20_label_gene_head(logits[0])
            return self._require_20_label_gene_head(logits)
        if isinstance(model_output, (tuple, list)):
            for item in model_output:
                if torch.is_tensor(item) and item.dim() >= 3:
                    return self._require_20_label_gene_head(item)
                if isinstance(item, (tuple, list)) and item and torch.is_tensor(item[0]):
                    return self._require_20_label_gene_head(item[0])
        raise TypeError(f"Could not extract gene logits from model output type {type(model_output)!r}.")

    def _require_repeat_head(self, repeat_head):
        if not torch.is_tensor(repeat_head):
            raise TypeError(f"Repeat head must be a tensor, got {type(repeat_head)!r}.")
        if repeat_head.shape[-1] != self.repeat_label_count:
            raise ValueError(
                f"The selected {self.repeat_head} head must output exactly "
                f"{self.repeat_label_count} labels, got {repeat_head.shape[-1]}."
            )
        return repeat_head

    def _extract_repeat_head(self, model_output):
        field = "hite_repeat_logits" if self.repeat_head == "hite_repeat" else "repeat_logits"
        repeat_logits = getattr(model_output, field, None)
        if repeat_logits is not None:
            return self._require_repeat_head(repeat_logits)
        logits = getattr(model_output, "logits", None)
        if logits is not None:
            if isinstance(logits, (tuple, list)) and len(logits) > 1:
                return self._require_repeat_head(logits[1])
            if torch.is_tensor(logits) and logits.shape[-1] == self.repeat_label_count:
                return self._require_repeat_head(logits)
        if isinstance(model_output, (tuple, list)):
            if len(model_output) > 1 and torch.is_tensor(model_output[1]):
                return self._require_repeat_head(model_output[1])
            for item in model_output:
                if isinstance(item, (tuple, list)) and len(item) > 1 and torch.is_tensor(item[1]):
                    return self._require_repeat_head(item[1])
        raise TypeError(f"Could not extract repeat logits from model output type {type(model_output)!r}.")


    def _as_probabilities(self, values, dtype=None):
        if dtype is None:
            dtype = values.dtype if values.dtype.is_floating_point else self._model_dtype()
        values = values.to(dtype=dtype)
        sums = values.sum(dim=-1)
        looks_like_probabilities = (
            torch.isfinite(values).all()
            and values.min() >= -1e-6
            and torch.mean(torch.abs(sums - 1.0)) < 1e-3
        )
        if looks_like_probabilities:
            probabilities = values.clamp_min(0.0) / sums.clamp_min(1e-12).unsqueeze(-1)
            return probabilities.to(dtype=dtype)
        return torch.softmax(values, dim=-1, dtype=dtype)

    def _release_cuda_cache(self, force=False):
        if self.cuda_cache_clear_interval <= 0 and not force:
            return
        self._cuda_cache_release_calls += 1
        if (
            not force
            and self._cuda_cache_release_calls % self.cuda_cache_clear_interval != 0
        ):
            return
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except RuntimeError:
                pass

    def _prepare_gene_hmm_inputs(self, gene_outputs, device):
        dtype = self._hmm_dtype()
        if torch.is_tensor(gene_outputs):
            gene_outputs = gene_outputs.to(device=device, dtype=dtype)
        else:
            gene_outputs = torch.as_tensor(gene_outputs, dtype=dtype, device=device)

        probabilities = self._as_probabilities(gene_outputs, dtype=dtype)
        num_classes = probabilities.shape[-1]
        if num_classes != GENE_LABEL_COUNT:
            raise ValueError(
                f"Gene head must output exactly {GENE_LABEL_COUNT} labels, got {num_classes}."
            )
        return probabilities

    def _decode_repeat_logits(self, logits, nucleotide_chunks):
        """Decode each complete model window, including flanks, independently.

        Long N runs separate paths. Flanks are removed by the annotation runner
        after decoding. This is a bounded window path, not a chromosome-wide DP.
        """
        if self.repeat_head == "repeat" and self.repeat_decoder == "argmax":
            return logits.argmax(dim=-1).detach().cpu().numpy().astype(np.int8, copy=False)
        if self.repeat_head == "hite_repeat" and self.repeat_decoder == "argmax":
            # Match validation exactly, without sigmoid rounding a tiny
            # negative logit up to an apparent probability of 0.5.
            labels = (logits >= 0).detach().cpu().numpy().astype(np.int8, copy=False)
            labels[..., 0] = ~labels[..., 1:].astype(bool).any(axis=-1)
            return labels
        from .repeat_decoder import decode_repeat_probabilities, long_run_barriers

        multilabel = self.repeat_head == "hite_repeat"
        probabilities = (torch.sigmoid(logits.float()) if multilabel
                         else torch.softmax(logits.float(), dim=-1)).detach().cpu().numpy()
        unknown = np.asarray(nucleotide_chunks)[..., 4].astype(bool, copy=False)
        barriers = long_run_barriers(unknown, min_run=10)
        return decode_repeat_probabilities(
            probabilities, mode='raw' if self.repeat_decoder == 'argmax' else self.repeat_decoder,
            switch_penalty=self.repeat_switch_penalty, barriers=barriers,
            multilabel=multilabel,
        ).astype(np.int8, copy=False)

    def _cache_identity(self, inputs, output_gene, output_repeat):
        """Separate weight, input, ontology and decoder identities in disk caches."""
        if not hasattr(self, '_checkpoint_cache_identity'):
            files = {}
            paths = {os.path.join(self.model_path, 'config.json')}
            for pattern in ('pytorch_model*.bin', '*.safetensors', '*.index.json'):
                paths.update(glob.glob(os.path.join(self.model_path, pattern)))
            for path in sorted(paths):
                if not os.path.isfile(path):
                    continue
                value = hashlib.sha256()
                with open(path, 'rb') as handle:
                    for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                        value.update(block)
                files[os.path.basename(path)] = value.hexdigest()
            self._checkpoint_cache_identity = files
        array = np.ascontiguousarray(inputs)
        policy = {**repeat_decoder_options(self), 'schema': 'independent_hite_multilabel',
                  'repeat_head': self.repeat_head, 'repeat_class_count': self.repeat_label_count,
                  'class_names': list(self.repeat_class_names or HITE_REPEAT_CLASS_NAMES),
                  'threshold': .5, 'n_barrier_min_run': 10,
                  'gene': bool(output_gene), 'repeat': bool(output_repeat),
                  'forward_policy': 'fp32_checkpoint_bf16_cuda_autocast_ieee_fp32',
                  'float32_environment': 'tf32_library_overrides_disabled',
                  'gene_accumulation_policy': 'fp32_reductions_deterministic_workspace',
                  'mamba_forward_kernel_policy': getattr(self, 'inference_kernel_policy', None),
                  'checkpoint': self._checkpoint_cache_identity,
                  'input_shape': array.shape, 'input_dtype': str(array.dtype),
                  'input_sha256': hashlib.sha256(array.view(np.uint8)).hexdigest()}
        if output_gene and getattr(self, 'genetic_code', 1) != 1:
            policy['genetic_code'] = self.genetic_code
        return hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()[:24]

    def sequence_prediction(
        self,
        inp_chunks,
        save=True,
        batch_size=None,
        output_gene=True,
        output_repeat=False,
        both_gene_tracks=False,
    ):
        """Generate raw model-head predictions from OrionGeno.

        Arguments:
            inp_chunks (np.ndarray): One-hot encoded nucleotide chunks for the sequence model
                (converted to token ids internally).
            save (bool): A flag to indicate whether the predictions should be saved/loaded to/from a file.
            output_gene (bool): Return gene-head probabilities for downstream HMM/annotation generation.
            output_repeat (bool): Return selected repeat labels under the configured decoder.

        Returns:
            torch.Tensor or dict: Gene-head probability tensor for the legacy gene-only path, otherwise a
            dictionary containing requested heads. Repeat output is already decoded.
        """
        if not output_gene and not output_repeat:
            raise ValueError("At least one of output_gene or output_repeat must be True.")
        requested = ({"gene"} if output_gene else set()) | ({self.repeat_head} if output_repeat else set())
        if not requested <= set(self.output_heads):
            raise ValueError("Requested outputs were not constructed; create a predictor with those output_heads.")
        if not batch_size:
            batch_size = self.adapted_batch_size
        batch_size = max(1, int(batch_size))
        gene_predictions = []
        tracks = getattr(self, 'gene_tracks', ['anno1', 'anno2'])
        secondary_predictions = [[] for _ in tracks[1:]]
        repeat_predictions = []
        if both_gene_tracks and (not getattr(self, "dual_gene_decoder", False) or not output_gene):
            raise ValueError("Two gene tracks require a dual decoder checkpoint and gene output.")
        legacy_gene_only = output_gene and not output_repeat and not both_gene_tracks
        if both_gene_tracks or getattr(self, "gene_track", "anno1") != "anno1":
            save = False

        print(f"### Model input chunks shape: {inp_chunks.shape}")
        cache_suffix = "" if self.repeat_head == "repeat" else "_hite_repeat"
        policy_key = self._cache_identity(inp_chunks, output_gene, output_repeat) if save and self.temp_dir else ""
        heads_cache = (
            f"{self.temp_dir}/sequence_predictions_heads{cache_suffix}_{policy_key}.npz"
            if self.temp_dir else ""
        )
        if save and self.temp_dir and os.path.exists(heads_cache):
            with np.load(heads_cache) as cached:
                result = {key: cached[key] for key, wanted in [('gene', output_gene), ('repeat', output_repeat)] if wanted}
            if output_gene and result['gene'].shape != (*inp_chunks.shape[:2], GENE_LABEL_COUNT):
                raise ValueError("Cached gene output shape does not match these input windows.")
            if output_repeat:
                expected = (*inp_chunks.shape[:2], len(HITE_REPEAT_CLASS_NAMES)) if self.repeat_head == 'hite_repeat' else inp_chunks.shape[:2]
                if result['repeat'].shape != expected:
                    raise ValueError("Cached repeat output shape/ontology does not match these input windows.")
            return result['gene'] if legacy_gene_only else result

        chunk_count = inp_chunks.shape[0]
        chunk_pos = 0
        with tqdm(total=chunk_count, desc="Model prediction:") as progress:
            while chunk_pos < chunk_count:
                current_batch = min(batch_size, chunk_count - chunk_pos)
                input_ids = None
                model_output = None
                gene_head = None
                repeat_head = None
                probabilities = None
                try:
                    start_pos = chunk_pos
                    end_pos = chunk_pos + current_batch
                    input_ids = torch.as_tensor(inp_chunks[start_pos:end_pos])
                    input_ids = torch.argmax(input_ids, dim=-1).to(self.model_device)
                    with torch.inference_mode():
                        model_output = (self._call_sequence_model(input_ids, gene_track="both")
                                        if both_gene_tracks else self._call_sequence_model(input_ids))
                        y_gene = None
                        y_repeat = None
                        if output_gene:
                            gene_head = self._extract_gene_head(model_output)
                            probability_dtype = self._hmm_dtype() if self.hmm else None
                            probabilities = self._as_probabilities(
                                gene_head,
                                dtype=probability_dtype,
                            )
                            y_gene = probabilities.detach().to(dtype=torch.float16).cpu()
                            if both_gene_tracks:
                                by_track = getattr(model_output, 'gene_track_logits', None)
                                y_extra = []
                                for track in tracks[1:]:
                                    secondary = self._require_20_label_gene_head(
                                        by_track[track] if by_track is not None else model_output.gene_logits2)
                                    y_extra.append(self._as_probabilities(secondary, dtype=probability_dtype).detach().to(
                                        dtype=torch.float16).cpu())
                                del secondary
                        if output_repeat:
                            repeat_head = self._extract_repeat_head(model_output)
                            y_repeat = self._decode_repeat_logits(
                                repeat_head, inp_chunks[start_pos:end_pos],
                            )
                            if len(y_repeat.shape) == 1:
                                y_repeat = np.expand_dims(y_repeat, 0)
                            y_repeat = y_repeat.astype(np.int8, copy=False)
                    if output_gene:
                        gene_predictions.append(y_gene)
                    if both_gene_tracks:
                        for parts, values in zip(secondary_predictions, y_extra):
                            parts.append(values)
                    if output_repeat:
                        repeat_predictions.append(y_repeat)
                    chunk_pos = end_pos
                    progress.update(current_batch)
                    del input_ids, model_output, gene_head, repeat_head, probabilities
                    self._release_cuda_cache()
                except torch.cuda.OutOfMemoryError:
                    del input_ids, model_output, gene_head, repeat_head, probabilities
                    self._release_cuda_cache(force=True)
                    if current_batch <= 1:
                        raise
                    next_batch = max(1, current_batch // 2)
                    logging.warning(
                        "Model-forward batch of %d hit CUDA OOM; retrying with batch_size=%d.",
                        current_batch,
                        next_batch,
                    )
                    batch_size = next_batch
                    self.adapted_batch_size = min(self.adapted_batch_size, next_batch)
        result = {}
        if output_gene:
            result["gene"] = torch.cat(gene_predictions, dim=0)
        if both_gene_tracks:
            for index, parts in enumerate(secondary_predictions, 1):
                result[track_module_name('gene', index)] = torch.cat(parts, dim=0)
        if output_repeat:
            result["repeat"] = np.concatenate(repeat_predictions, axis=0)

        if save and self.temp_dir:
            cache_result = dict(result)
            if output_gene:
                cache_result["gene"] = result["gene"].float().numpy()
            np.savez(heads_cache, **cache_result)
        if legacy_gene_only:
            return result["gene"]
        return result

    def hmm_predictions_filtered(
        self, inp_chunks, sequence_predictions, save=True, batch_size=None
    ):
        """Generate HMM predictions after a lightweight pre-filter.
        It first analyzes the gene label probabilities from OrionGeno over
        windows of 200 base pairs (bp) in length. The HMM makes predictions on
        an example only if there's at least one window where the average summed
        probability across the CDS-mapped states is 0.8 or higher. If no such window exists,
        the HMM will skip making predictions for that example, and all positions
        within it are labeled as intergenic region.

        Arguments:
            inp_chunks (np.array): One hot encoded representation of the input nucleotide sequence.
            sequence_predictions (np.array): Gene label probabilities from OrionGeno.
            save (bool): A flag to indicate whether the predictions should be saved/loaded to/from a file.

        Returns:
            np.ndarray: HMM-decoded labels.
        """
        if not batch_size:
            batch_size = self.adapted_batch_size

        # Decode batch is decoupled from the model-forward batch: when set, use
        # it to fill larger Viterbi batches and amortize kernel-launch overhead.
        decode_batch = self.hmm_decode_batch if self.hmm_decode_batch > 0 else batch_size

        print("### Running HMM Viterbi filtered decoding")

        hmm_predictions = []

        prefilter_probs = (
            sequence_predictions.detach().cpu().numpy()
            if torch.is_tensor(sequence_predictions)
            else np.asarray(sequence_predictions)
        )
        if prefilter_probs.ndim != 3 or prefilter_probs.shape[-1] != GENE_LABEL_COUNT:
            raise ValueError(
                "HMM filtered prediction expects probabilities with shape "
                f"(num_chunks, chunk_length, {GENE_LABEL_COUNT}), got {prefilter_probs.shape}."
            )
        hmm_cache = None
        if save and self.temp_dir:
            emission_key = hashlib.sha256(np.ascontiguousarray(prefilter_probs).view(np.uint8)).hexdigest()[:24]
            input_key = self._cache_identity(inp_chunks, True, False)
            hmm_cache = os.path.join(self.temp_dir, f'hmm_predictions_{input_key}_{emission_key}.npy')
            if os.path.exists(hmm_cache):
                cached = np.load(hmm_cache)
                if cached.shape != inp_chunks.shape[:2]:
                    raise ValueError('Cached gene HMM output shape does not match these input windows.')
                return cached

        batch_i = []
        hmm_predictions = np.zeros(
            (inp_chunks.shape[0], inp_chunks.shape[1]), dtype=np.int16
        )
        for i in tqdm(
            range(inp_chunks.shape[0]),
            desc=f"HMM filtered prediction: {hmm_predictions.shape}",
        ):
            if self._chunk_has_cds_signal(prefilter_probs[i]):
                batch_i += [i]
            else:
                hmm_predictions[i] = 0

            if batch_i and (
                len(batch_i) == decode_batch
                or i == inp_chunks.shape[0] - 1
            ):
                y_hmm = self._decode_vit_batch(
                    inp_chunks, sequence_predictions, batch_i
                )
                if len(y_hmm.shape) == 1:
                    y_hmm = np.expand_dims(y_hmm, 0)
                for j1, j2 in enumerate(batch_i):
                    hmm_predictions[j2] = y_hmm[j1]
                batch_i = []
                del y_hmm
                self._release_cuda_cache()

        if save and self.temp_dir:
            np.save(hmm_cache, hmm_predictions)
        return hmm_predictions

    def _decode_vit_batch(self, inp_chunks, sequence_predictions, batch_i):
        """Run Viterbi on a batch of chunk indices, halving on CUDA OOM.

        Larger HMM decode batches give the CPU decoder more batch-level work and
        amortize per-step kernel-launch overhead on the GPU fallback path. The
        emission step's memory grows with the batch. If the device runs out of
        memory we recursively split the batch in half and retry, so a too large
        ORIONGENO_HMM_DECODE_BATCH degrades gracefully instead of crashing.
        """
        try:
            y_hmm = (
                self.predict_vit(
                    inp_chunks[batch_i], sequence_predictions[batch_i]
                )
                .cpu()
                .numpy()
                .squeeze()
            )
            if len(y_hmm.shape) == 1:
                y_hmm = np.expand_dims(y_hmm, 0)
            return y_hmm
        except torch.cuda.OutOfMemoryError:
            if len(batch_i) <= 1:
                raise
            self._release_cuda_cache(force=True)
            mid = len(batch_i) // 2
            logging.warning(
                "HMM decode batch of %d hit CUDA OOM; retrying as %d + %d.",
                len(batch_i),
                mid,
                len(batch_i) - mid,
            )
            left = self._decode_vit_batch(
                inp_chunks, sequence_predictions, batch_i[:mid]
            )
            right = self._decode_vit_batch(
                inp_chunks, sequence_predictions, batch_i[mid:]
            )
            return np.concatenate([left, right], axis=0)

    def get_predictions(
        self,
        inp_chunks,
        save=True,
        encoding_layer_oracle=None,
        batch_size=None,
    ):
        """Run the sequence model and optional HMM for input chunks.

        Args:
            inp_chunks (np.ndarray): Input chunks for which to get predictions.
            save (bool): A flag to indicate whether the predictions should be saved/loaded to/from a file.
            encoding_layer_oracle (np.ndarray or None): Pre-computed gene-label predictions. When provided
                (not None), the sequence model forward pass is skipped and these predictions are used directly.
                Use for debugging.

        Returns:
            np.ndarray: HMM predictions for all chunks.
        """
        if not batch_size:
            batch_size = self.adapted_batch_size

        start_time = time.time()
        if encoding_layer_oracle is not None:
            encoding_layer_pred = encoding_layer_oracle
        else:
            encoding_layer_pred = self.sequence_prediction(
                inp_chunks, save=save, batch_size=batch_size
            )

        self.sequence_predictions = encoding_layer_pred
        model_end = time.time()
        duration = model_end - start_time
        print(f"OrionGeno sequence model took {duration/60:.4f} minutes to execute.")
        if not self.hmm:
            if torch.is_tensor(encoding_layer_pred):
                encoding_layer_pred = encoding_layer_pred.argmax(dim=-1).cpu().numpy()
            else:
                encoding_layer_pred = np.argmax(encoding_layer_pred, axis=-1)
            return encoding_layer_pred

        hmm_predictions = self.hmm_predictions_filtered(
            inp_chunks, encoding_layer_pred, save=save, batch_size=batch_size
        )
        hmm_end = time.time()
        duration = hmm_end - model_end
        print(f"HMM took {duration/60:.4f} minutes to execute.")
        return hmm_predictions

    def _use_hmm_pipeline(self, encoding_layer_oracle, output_gene):
        # Caches and oracle inputs retain the existing whole-array semantics.
        if (not output_gene or not self.hmm or encoding_layer_oracle is not None
                or self.temp_dir or self.model_device.type != "cuda"
                or os.environ.get("ORIONGENO_HMM_PIPELINE", "1").lower()
                in {"0", "false", "no", "off"}):
            return False
        from .hmm_layer.Viterbi import _cpu_viterbi_available, _cpu_viterbi_enabled
        return _cpu_viterbi_available() and _cpu_viterbi_enabled()

    def _pipelined_prediction_outputs(self, inp_chunks, batch_size, output_repeat):
        """Overlap the next forward group with one ordered HMM job.

        At most two probability groups are resident. Only the worker accesses
        the HMM; model forward stays on the calling thread. CUDA emissions use
        the existing device and dtype, preserving decoding numerics.
        """
        import numba
        numba_threads = numba.get_num_threads()
        span = max(1, self.hmm_decode_batch or batch_size)
        forward_batch = batch_size
        gene_parts, repeat_parts, coding_parts = [], [], []
        from .coding_prob_export import export_enabled, CodingProbExporterV3
        export_coding = export_enabled()

        def decode(chunks, probabilities):
            with torch.inference_mode():
                return self.hmm_predictions_filtered(chunks, probabilities, save=False,
                                                     batch_size=batch_size)

        pending = None
        start_time = time.perf_counter()
        with ThreadPoolExecutor(max_workers=1, initializer=numba.set_num_threads,
                                initargs=(numba_threads,)) as pool:
            for start in range(0, len(inp_chunks), span):
                chunks = inp_chunks[start:start + span]
                raw = self.sequence_prediction(chunks, save=False, batch_size=forward_batch,
                                               output_gene=True, output_repeat=output_repeat)
                # Keep a model OOM reduction for subsequent forward groups.
                forward_batch = min(forward_batch, self.adapted_batch_size)
                if output_repeat:
                    repeat_parts.append(raw["repeat"])
                    probabilities = raw["gene"]
                else:
                    probabilities = raw
                if export_coding:
                    coding_parts.append(CodingProbExporterV3.coding(probabilities))
                if pending is not None:
                    gene_parts.append(pending.result())
                pending = pool.submit(decode, chunks, probabilities)
                del raw, probabilities
            if pending is not None:
                gene_parts.append(pending.result())
        self.sequence_predictions = None
        outputs = {"gene": np.concatenate(gene_parts, axis=0)}
        if export_coding:
            outputs['coding'] = np.concatenate(coding_parts, axis=0)
        if output_repeat:
            outputs["repeat"] = np.concatenate(repeat_parts, axis=0)
        logging.info("Pipelined model + HMM took %.3f seconds", time.perf_counter() - start_time)
        return outputs

    def get_prediction_outputs(
        self,
        inp_chunks,
        save=True,
        encoding_layer_oracle=None,
        batch_size=None,
        output_gene=True,
        output_repeat=False,
    ):
        """Run requested output heads, applying HMM only to gene predictions."""
        if not output_gene and not output_repeat:
            return {}
        if not batch_size:
            batch_size = self.adapted_batch_size
        if output_gene and getattr(self, "dual_gene_decoder", False):
            if encoding_layer_oracle is not None:
                raise ValueError("Dual decoding requires both model outputs.")
            raw_heads = self.sequence_prediction(
                inp_chunks, save=False, batch_size=batch_size, output_gene=True,
                output_repeat=output_repeat, both_gene_tracks=True,
            )
            from .coding_prob_export import export_enabled, CodingProbExporterV3
            count = len(getattr(self, 'gene_tracks', ['anno1', 'anno2']))
            keys = [track_module_name('gene', i) for i in range(count)]
            probabilities = [raw_heads.pop(label) for label in keys]
            for index, probs in enumerate(probabilities):
                if export_enabled():
                    raw_heads[track_module_name('coding', index)] = CodingProbExporterV3.coding(probs)
            raw_heads.update(zip(keys, self._decode_dual_gene_outputs(inp_chunks, probabilities, batch_size)))
            return raw_heads

        if len(inp_chunks) and self._use_hmm_pipeline(encoding_layer_oracle, output_gene):
            return self._pipelined_prediction_outputs(inp_chunks, batch_size, output_repeat)

        start_time = time.time()
        if encoding_layer_oracle is not None:
            if output_repeat:
                raise NotImplementedError("encoding_layer_oracle only supplies gene predictions.")
            raw_heads = {"gene": encoding_layer_oracle}
        else:
            raw_heads = self.sequence_prediction(
                inp_chunks,
                save=save,
                batch_size=batch_size,
                output_gene=output_gene,
                output_repeat=output_repeat,
            )
            if output_gene and not output_repeat:
                raw_heads = {"gene": raw_heads}

        outputs = {}
        model_end = time.time()
        duration = model_end - start_time
        print(f"OrionGeno sequence model took {duration/60:.4f} minutes to execute.")

        if output_gene:
            gene_predictions = raw_heads["gene"]
            from .coding_prob_export import export_enabled, CodingProbExporterV3
            if export_enabled():
                outputs['coding'] = CodingProbExporterV3.coding(gene_predictions)
            self.sequence_predictions = gene_predictions
            if not self.hmm:
                if torch.is_tensor(gene_predictions):
                    outputs["gene"] = gene_predictions.argmax(dim=-1).cpu().numpy()
                else:
                    outputs["gene"] = np.argmax(gene_predictions, axis=-1)
            else:
                outputs["gene"] = self.hmm_predictions_filtered(
                    inp_chunks,
                    gene_predictions,
                    save=save,
                    batch_size=batch_size,
                )
            hmm_end = time.time()
            duration = hmm_end - model_end
            print(f"HMM took {duration/60:.4f} minutes to execute.")

        if output_repeat:
            outputs["repeat"] = raw_heads["repeat"]


        return outputs
    def _decode_dual_gene_outputs(self, chunks, probabilities, batch_size):
        if not self.hmm:
            return tuple(p.argmax(dim=-1).cpu().numpy() for p in probabilities)

        def decode(predictor, probs, index=0):
            from contextlib import nullcontext
            streams = getattr(self, '_pipeline_hmm_streams', None)
            context = torch.cuda.stream(streams[index]) if streams else nullcontext()
            with torch.inference_mode(), context:
                return predictor.hmm_predictions_filtered(chunks, probs, save=False, batch_size=batch_size)

        if len(probabilities) == 2 and self._use_hmm_pipeline(None, True):
            import copy
            import numba

            threads = numba.get_num_threads()
            # Numba's workqueue backend cannot enter parallel kernels from two threads.
            if threads > 1 and numba.threading_layer() in {"omp", "tbb"}:
                if not hasattr(self, "_secondary_hmm"):
                    self._secondary_hmm = self._build_gene_hmm()
                    logging.info("Parallel gene HMMs enabled (%s, %d threads per track).",
                                 numba.threading_layer(), threads // 2)
                secondary = copy.copy(self)
                secondary.gene_pred_hmm_layer = self._secondary_hmm
                # Keep the combined CPU thread budget the same as the serial decoder.
                try:
                    with ThreadPoolExecutor(max_workers=2, initializer=numba.set_num_threads,
                                            initargs=(threads // 2,)) as pool:
                        jobs = [pool.submit(decode, predictor, probs, index)
                                for index, (predictor, probs) in enumerate(zip((self, secondary), probabilities))]
                        return tuple(job.result() for job in jobs)
                except torch.cuda.OutOfMemoryError:
                    logging.warning("Parallel gene HMMs ran out of GPU memory; retrying serially.")
                    self._release_cuda_cache(force=True)
        return tuple(decode(self, probs, index) for index, probs in enumerate(probabilities))

    def predict_vit(self, x, gene_outputs):
        """Perform prediction using Viterbi decoding on gene label probabilities.

        This method applies the Viterbi algorithm to OrionGeno gene label probabilities
        to find the most likely sequence of hidden states. When enabled, candidate genic
        regions are detected first to reduce Viterbi workload on intergenic sequences.

        Args:
            x (np.ndarray): Encoded nucleotide input for the current batch.
            gene_outputs (np.ndarray): Gene label probabilities used for Viterbi decoding.

        Returns:
            torch.Tensor: Predicted state sequence after Viterbi decoding.
        """
        device = self._model_device()
        gene_probabilities = self._prepare_gene_hmm_inputs(gene_outputs, device)

        nucleotides_ids = torch.as_tensor(x, dtype=self._hmm_dtype(), device=device)
        if not self.upper_only and nucleotides_ids.shape[-1] >= 9:
            nuc = torch.stack(
                [
                    nucleotides_ids[..., 0] + nucleotides_ids[..., 5],
                    nucleotides_ids[..., 1] + nucleotides_ids[..., 6],
                    nucleotides_ids[..., 2] + nucleotides_ids[..., 7],
                    nucleotides_ids[..., 3] + nucleotides_ids[..., 8],
                    nucleotides_ids[..., 4],
                ],
                dim=-1,
            )
        elif nucleotides_ids.shape[-1] >= 5:
            nuc = nucleotides_ids[..., :5]
        else:
            raise ValueError(f"Expected nucleotide input with at least 5 channels, got {nucleotides_ids.shape}.")

        if not self.hmm:
            return gene_probabilities.argmax(dim=-1)

        # Candidate genic region filtering (controlled by ORIONGENO_GENIC_REGION_FILTER)
        # Disabled by default; use 1 to enable or auto for the size/coverage heuristic.
        filter_mode = os.environ.get("ORIONGENO_GENIC_REGION_FILTER", "0").lower()

        if filter_mode == "auto":
            # Heuristic: enable only for long sequences (likely sparse genomes)
            batch_size, seq_len, num_states = gene_probabilities.shape
            use_region_filter = seq_len > 5_000_000
        else:
            use_region_filter = filter_mode not in {"0", "false", "no", "off"}

        with self._disabled_autocast(device):
            if not use_region_filter:
                # Original path: decode the full sequence
                return self.gene_pred_hmm_layer.viterbi(gene_probabilities, nucleotides=nuc)

            # Import here to avoid overhead when disabled
            from .hmm_layer.genic_region_filter import filter_genic_regions

            batch_size, seq_len, num_states = gene_probabilities.shape
            if batch_size != 1:
                # Region filtering only supports batch=1; fall back to full decode
                return self.gene_pred_hmm_layer.viterbi(gene_probabilities, nucleotides=nuc)

            # Detect candidate genic regions
            genic_regions = filter_genic_regions(
                gene_probabilities,
                min_avg_threshold=0.1,
                max_threshold=0.5,
                min_cds_length=50,
                buffer_size=100,
                step=50,
            )

            # If the entire sequence is one region, decode as normal
            if len(genic_regions) == 1 and genic_regions[0] == (0, seq_len):
                return self.gene_pred_hmm_layer.viterbi(gene_probabilities, nucleotides=nuc)

            # Decode each genic region independently and fill intergenic with state 0
            viterbi_paths = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)

            for start, end in genic_regions:
                # Slice the region (end is inclusive in our representation)
                region_probs = gene_probabilities[:, start:end+1, :]
                region_nuc = nuc[:, start:end+1, :]

                # Decode this region
                region_path = self.gene_pred_hmm_layer.viterbi(region_probs, nucleotides=region_nuc)

                # Copy into full path
                viterbi_paths[:, start:end+1] = region_path

            return viterbi_paths


    def get_tx_from_range(self, range_):
        """Split feature ranges into complete and boundary-fragmented transcripts.

        Parameters:
        - range_ (list): Feature ranges whose first item is the feature type.

        Returns:
        - initial_tx (list): Feature ranges for the first boundary-fragmented transcript.
        - txs (list): Complete transcripts found within the range list.
        - current_tx (list): Feature ranges for the last boundary-fragmented transcript.
        """

        txs = []
        current_tx = []
        initial_tx = []

        for region in range_:
            if region[0] == "intergenic":
                if current_tx:
                    txs.append(current_tx)
                    current_tx = []
            else:
                current_tx.append(region)
        if range_[0][0] != "intergenic" and txs:
            initial_tx = txs[0]
            txs = txs[1:]
        return initial_tx, txs, current_tx

    def _predict_boundary_windows(self, windows, oracles, batch_size):
        """Bucket unequal boundary contexts and unpad model outputs afterward."""
        groups = {}
        alignment = max(1, getattr(self, "model_input_alignment", 1)) if oracles is None else 1
        for index, window in enumerate(windows):
            length = ((len(window) + alignment - 1) // alignment) * alignment
            groups.setdefault(length, []).append(index)
        result = [None] * len(windows)
        for length, indices in groups.items():
            inputs = []
            for index in indices:
                window = windows[index]
                padded = np.zeros((length, window.shape[1]), dtype=window.dtype)
                padded[:, 4] = 1
                padded[:len(window)] = window
                inputs.append(padded)
            oracle = None if oracles is None else np.stack([oracles[i] for i in indices])
            predictions = self.get_predictions(np.stack(inputs), save=False, batch_size=batch_size,
                                               encoding_layer_oracle=oracle)
            for index, prediction in zip(indices, predictions):
                result[index] = prediction[:len(windows[index])]
        return result

    def repair_utr_region(self, sequence, original, protected, offset, probabilities=None, gene_track="anno1"):
        from .data_processing.utr_repair import joint_decode
        previous = getattr(self, "gene_track", "anno1")
        self.gene_track = gene_track
        try:
            return joint_decode(self, sequence, original, protected, offset, probabilities)
        finally:
            self.gene_track = previous

    def create_gene_annotation(
        self,
        y_label,
        coords,
        f_chunks,
        out_file="",
        strand="+",
        correct_y_label=None,
        anno=None,
        tx_id=0,
        filt=True,
        allow_boundary_reprediction=True,
    ):
        """Create gene annotation records from predictions.

        This method translates model predictions into annotation records. Optional boundary
        re-prediction reruns a centered window around disagreeing chunk borders.

        Args:
            y_label (np.ndarray): The array of encoded labels predicted by the model.
            coords (np.ndarray): The array of genomic coordinates: [seq_name, strand, chunk_start, chunk_end].
            out_file (str): Path to the output annotation file.
            f_chunks (np.array): One hot encoded nucleotide sequence.
            correct_y_label (np.array): Correct y_label for debugging.
        """
        batch_size = max(1, self.adapted_batch_size)

        # Row lists also support compact tails with unequal window lengths.
        y_label = [np.asarray(row) for row in y_label]
        f_chunks = f_chunks if getattr(f_chunks, '_lazy_windows', False) else list(f_chunks)
        if correct_y_label is not None:
            correct_y_label = [np.asarray(row) for row in correct_y_label]
        # Convert minus-strand batches back to genomic coordinate order.
        if strand == "-":
            y_label = [row[::-1] for row in y_label[::-1]]
            f_chunks = f_chunks[::-1]
            coords = coords[::-1]
            if correct_y_label is not None:
                correct_y_label = [row[::-1] for row in correct_y_label[::-1]]

        # Accumulate transcript feature ranges by sequence name.
        ranges = {}
        if not anno:
            anno = Anno(out_file, "anno")

        re_pred_inp = []
        re_correct_y_label = []
        re_pred_meta = []

        if allow_boundary_reprediction:
            from .data_processing.window_stitching import boundary_transition

            for i in range(len(y_label) - 1):
                if (coords[i][0] == coords[i + 1][0]
                    and int(coords[i + 1][2]) == int(coords[i][3]) + 1
                    and not boundary_transition(y_label[i][-1], y_label[i + 1][0], strand)):
                    left_context = int(f_chunks[i].shape[0])
                    right_context = int(f_chunks[i + 1].shape[0])
                    if left_context <= 0 or right_context <= 0:
                        continue
                    if coords[i][1] == "+":
                        re_pred_inp.append(
                            np.concatenate(
                                [
                                    f_chunks[i],
                                    f_chunks[i + 1],
                                ],
                                axis=0,
                            )
                        )
                        if correct_y_label is not None:
                            re_correct_y_label.append(
                                np.concatenate(
                                    [
                                        correct_y_label[i],
                                        correct_y_label[i + 1],
                                    ],
                                    axis=0,
                                )
                            )
                        left_replace = left_context
                        right_replace = right_context
                    else:
                        re_pred_inp.append(
                            np.concatenate(
                                [
                                    f_chunks[i + 1],
                                    f_chunks[i],
                                ],
                                axis=0,
                            )
                        )
                        if correct_y_label is not None:
                            re_correct_y_label.append(
                                np.concatenate(
                                    [
                                        correct_y_label[i + 1],
                                        correct_y_label[i],
                                    ],
                                    axis=0,
                                )
                            )
                        left_replace = left_context
                        right_replace = right_context

                    re_pred_meta.append(
                        {
                            "index": i,
                            "left_replace": left_replace,
                            "right_replace": right_replace,
                            "reverse": coords[i][1] == "-",
                        }
                    )

        # Re-predict ambiguous chunk boundaries using both complete adjacent
        # chunks, producing a centered window twice the normal chunk length.
        if re_pred_inp:
            boundary_batch_size = max(1, batch_size // BOUNDARY_REPREDICTION_LENGTH_FACTOR)
            re_pred = self._predict_boundary_windows(
                re_pred_inp, re_correct_y_label or None, boundary_batch_size,
            )

            for current_re, meta in zip(re_pred, re_pred_meta):
                if meta["reverse"]:
                    current_re = current_re[::-1]
                i = meta["index"]
                left_replace = meta["left_replace"]
                right_replace = meta["right_replace"]
                y_label[i][-left_replace:] = current_re[:left_replace]
                y_label[i + 1][:right_replace] = current_re[
                    left_replace : left_replace + right_replace
                ]

        from .data_processing.window_stitching import stitch_window_ranges, has_complete_coding_path

        blocks, checks = stitch_window_ranges(y_label, coords, strand, self.get_ranges)
        self.utr_repair_audit = []
        if (self.utr_repair_callback is not None
                and os.environ.get("ORIONGENO_UTR_JOINT_REPAIR", "1") != "0"
                and any(c["status"] == "utr_context_conflict" for c in checks)):
            from .data_processing.utr_repair import repair_conflicts
            self.utr_repair_audit = repair_conflicts(
                y_label, coords, f_chunks, strand, checks, self.utr_repair_callback,
            )
            for audit in self.utr_repair_audit:
                logging.info("UTR joint repair: %s", audit)
            blocks, checks = stitch_window_ranges(y_label, coords, strand, self.get_ranges)
        self.boundary_checks = checks
        for check in checks:
            if check["status"] != "joined":
                logging.warning("HMM window join rejected: %s", check)
        for seq_name, block in blocks:
            initial, transcripts, terminal = self.get_tx_from_range(block)
            # Complete coding paths may touch a scaffold/block end. Keep those
            # without reconnecting partial paths across invalid window joins.
            if initial and has_complete_coding_path(initial, seq_name, y_label, coords, strand):
                transcripts.insert(0, initial)
            if terminal and has_complete_coding_path(terminal, seq_name, y_label, coords, strand):
                transcripts.append(terminal)
            ranges.setdefault(seq_name, []).extend(transcripts)

        for seq in ranges:
            phase = -1
            for tx in ranges[seq]:
                # A window may begin/end in a UTR intron without either UTR
                # body in that window. Resolve the preserved exon-side markers
                # only after legal joins have supplied the transcript context.
                tx = resolve_utr_boundary_ranges(tx)
                tx_id += 1
                t_id = f"g{tx_id}.t1"
                g_id = f"g{tx_id}"
                phase = 0
                anno.transcript_update(t_id, g_id, seq, strand)
                anno.genes_update(g_id, t_id)
                for r in tx:
                    line = [
                        seq,
                        "OrionGeno",
                        r[0],
                        r[1],
                        r[2],
                        ".",
                        strand,
                        phase,
                        f'gene_id "{g_id}"; transcript_id "{t_id}";',
                    ]
                    anno.transcripts[t_id].add_line(line)
                    if r[0] == "CDS":
                        phase = (3 - (r[2] - r[1] + 1 - phase) % 3) % 3

        remove_tx = []
        for tx in anno.transcripts.values():
            tx.check_splits()
            if filt and tx.get_cds_len() < 201:
                remove_tx.append(tx.id)
            else:
                tx.redo_phase()

        for tx in remove_tx:
            anno.transcripts.pop(tx)

        if out_file:
            anno.norm_tx_format()
            anno.find_genes()
            anno.write_anno(out_file)

        return anno, tx_id

    def get_ranges(self, encoded_labels, offset=0):
        """Convert encoded label runs into genomic feature ranges.

        UTR splice markers are restored to their explicitly labeled UTR side.
        Markers without local context are retained until transcript assembly
        after window stitching; they must not be exported as intron bases.

        Args:
            encoded_labels (Iterable[int]): Encoded labels representing genomic features.

        Returns:
            List[List]: A list of three-element lists where each list contains the feature type
            as a string and the start and end points as integers.
        """
        return gene_state_ranges(encoded_labels, offset)
