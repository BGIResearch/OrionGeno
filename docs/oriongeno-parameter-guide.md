# OrionGeno Parameter Guide

OrionGeno 1.1.2 uses the lineage checkpoint supplied with `--checkpoint`.
The installed `oriongeno` command and `python -m oriongeno` accept the
same arguments. From a source checkout you can also use `python main.py`.
Use `oriongeno predict --help` or `oriongeno multi --help` for the full reference.

## Entry Points

Single GPU:

```bash
oriongeno predict \
  --genome /path/to/genome.fna \
  --output /path/to/output/genes.gff3 \
  --checkpoint ./model-weights/checkpoints/1.1.2/Vertebrate \
  --gene-tracks anno1,anno2 --gene-filter-mode learned
```

Multiple GPUs on one host:

```bash
oriongeno multi \
  --genome /path/to/genome.fna \
  --output /path/to/output/genes.gff3 \
  --checkpoint ./model-weights/checkpoints/1.1.2/Vertebrate \
  --devices 0,1 --gene-tracks anno1,anno2 --gene-filter-mode learned
```

## Required Inputs

| Parameter | Default | Description |
| --- | --- | --- |
| `--genome` | `ORIONGENO_GENOME` or empty | Genome for a new prediction. Plain, `.gz`, and `.bz2` FASTA are supported. |
| `--output` | `ORIONGENO_OUT` or empty | Path for complete gene annotations (GFF3 or GTF). |
| `--checkpoint` | `ORIONGENO_CHECKPOINT` or empty | Hugging Face lineage directory for a new prediction. Gene prediction requires the matching filter assets. |

Re-filtering an existing scored annotation requires only the complete output
path and `--gene-filter-mode learned`. Supply the checkpoint and genome if
a requested track still needs to be predicted.

## Prediction Parameters

Defaults below apply when the checkpoint has no saved setting. Explicit
arguments take precedence over environment variables and checkpoint settings.
The three 1.1.2 checkpoint directories select `anno1,anno2` and `learned`.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `--genome` | `ORIONGENO_GENOME` or empty | Input genome FASTA for a new prediction. |
| `--checkpoint` | `ORIONGENO_CHECKPOINT` or empty | Hugging Face lineage directory for a new prediction. |
| `--output` | required, or `ORIONGENO_OUT` | `.gff`/`.gff3` for GFF3, `.gtf` for GTF; optional `.gz`. |
| `--length` | `640000` | Output window length in bases. |
| `--flank` | `40000` | Context added on each side of an output window. |
| `--batch-size` | `auto` | Neural-model batch size. An integer sets it explicitly. |
| `--hmm-decode-batch` | `auto` | HMM batch size; `0` reuses the neural-model batch size. |
| `--hmm-parallel-factor` | `0` | HMM chunk parallelism; `0` selects it automatically. |
| `--window-sizing` | `legacy` | `legacy`, `compact-short`, or `compact`. |
| `--gene-tracks` | first two saved tracks | Ordered tracks, e.g. `anno1,anno2`, or `all` (up to five). |
| `--gene-filter-mode` | `none` unless set by the checkpoint | Both modes score coding transcripts. `learned` also writes a filtered copy. |
| `--gene-filter-threshold` | checkpoint cutoff | In `learned` mode, keep scored transcripts with a score at or above this value (0–1). |
| `--output-gene` | `True` | Write gene annotations. |
| `--output-repeat` | `False` | Write repeat annotations beside the gene output. |
| `--output-hite-repeat` | `False` | Write HiTE repeats with a compatible checkpoint. Select at most one repeat output. |
| `--profile-hmm` | `False` | Report prediction and HMM timing. |

Enable at least one output. Each repeat output requires a checkpoint trained
with the corresponding head. Gene prediction uses `legacy` window sizing and
a positive flank in both filter modes. For repeat-only runs, `compact-short`
reduces padding for short records and `compact` also shortens final windows.

Positive and negative strand chunks can share a sequence group. Neural model
batches and HMM decoding batches are sized independently; memory backoff keeps
the reduced size for subsequent work. CPU Viterbi uses the Numba decoder when
available. The Python/PyTorch time-parallel fallback retains compact
backpointers; `ORIONGENO_HMM_PARALLEL_BACKPOINTERS=0` selects its older
full-score path for debugging.

## Multi-GPU Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `--devices` | `auto` | Comma-separated GPU IDs, or automatic device discovery. |
| `--window-task-size` | `32` | Sequence windows assigned to a worker per task. |
| `--work-dir` | derived from output | Temporary prediction directory. |
| `--keep-work-dir` | off | Retain temporary prediction files after success. |

Each GPU worker loads its checkpoint once and processes sequence-window
tasks. Windows from the same chromosome can use several GPUs, including when
the input contains fewer FASTA records than the GPU count. With one selected
GPU and an uninitialized CUDA context, inference runs directly in the process.

Fragmented assemblies can be packed into pseudo-contigs before prediction.
Predictions crossing an artificial N spacer are discarded, and affected
scaffolds are re-predicted independently before coordinates are restored.

For repeat-only prediction across nodes, run `oriongeno multi` with
`--num-nodes` and `--node-rank`. The scheduler assigns whole FASTA records
to workers on a shared filesystem. See [multi-GPU and multi-node prediction](multi-gpu.md).

## Outputs

Use `.gff` or `.gff3` for GFF3 output and `.gtf` for GTF. Append `.gz` to
write compressed annotations. Gene annotations include genes, transcripts,
exons and CDS. Exon intervals include UTR sequence.

With `--gene-tracks anno1,anno2 --output genes.gff3`, each track has its own output.

| Track | Full annotation | Additional file in `learned` mode |
| --- | --- | --- |
| `anno1` | `genes.gff3` | `genes.filtered.gff3` |
| `anno2` | `genes.anno2.gff3` | `genes.anno2.filtered.gff3` |

Both `none` and `learned` score each coding transcript, including individual
isoforms. In GFF3, the source in column 2 is `OrionGeno`. Column 9 on each
coding transcript records `learned_score` and `learned_threshold` to four
decimal places. The full annotation records the model cutoff. Each filtered
copy records the cutoff applied to it. Noncoding transcripts pass through.

To change the cutoff on an existing scored annotation, use the complete output
path from the original run:

```bash
oriongeno predict --output genes.gff3 --gene-filter-mode learned --gene-filter-threshold 0.05
```

A transcript passes if its score is at least the cutoff. OrionGeno reads the
original candidates each time, so lowering the threshold can restore a
previously filtered transcript. Keep `genes.gff3.filter_scores.tsv` and
`genes.gff3.filter.json` beside the GFF3 (and each other track's matching
files) to retain the full-precision scores and model cutoff. A standalone
scored GFF3 uses the precision recorded in its attributes.

With `--output-repeat True`, `genes.gff3` produces `genes.repeat.gff3`.
The corresponding HiTE output is `genes.hite_repeat.gff3` when
`--output-hite-repeat True` is selected. On multiple nodes, rank 0 writes the
repeat annotation after the record shards and any re-predictions finish.

## Fragmented Assemblies

The fragmented-assembly controls are intentionally environment variables rather
than public command-line options.

| Environment variable | Default | Description |
| --- | --- | --- |
| `ORIONGENO_ASSEMBLY_MODE` | `auto` | `auto`, `native`, or `packed`. |
| `ORIONGENO_FRAGMENTED_RECORD_THRESHOLD` | `1` | In `auto` mode, consider packing when the retained FASTA record count is above this value. |
| `ORIONGENO_PACK_SPACER_LEN` | `4096` | Artificial `N` spacer length between packed records; must be non-negative. |
| `ORIONGENO_PACK_TARGET_SIZE` | `51200000` | Approximate target size for each packed pseudo-contig. |

Use the default `auto` mode for most draft assemblies. Set
`ORIONGENO_ASSEMBLY_MODE=native` only when you need to preserve every original
FASTA record as an independent inference record.

## Memory Controls

CPU memory peaks are mostly driven by how many bases are prepared per sequence
group before model batches are moved to the GPU. Short scaffolds are bucketed by
their adaptive chunk size, so many small scaffolds can share a group without
being estimated as full `--length` windows. The target is split across strands
when positive and negative strands are queued together. Lower this value on
hosts with limited CPU RAM:

```bash
ORIONGENO_SEQUENCE_GROUP_SIZE=4000000 oriongeno predict ...
```

The default is `51200000`.

By default, positive and negative strands share a sequence group
(`ORIONGENO_BATCH_BOTH_STRANDS=True`). Set
`ORIONGENO_BATCH_BOTH_STRANDS=False` to process strands separately and reduce
CPU memory peaks, at the cost of additional scheduling overhead.

Long chromosomes can still produce hundreds of model chunks even when the
sequence group target is small. To cap that peak, OrionGeno splits each sequence
group into internal inference windows before model prediction and HMM decoding:

```bash
ORIONGENO_MAX_CHUNKS_PER_INFERENCE_GROUP=256 oriongeno predict ...
```

The default is `256`. When `ORIONGENO_BATCH_BOTH_STRANDS=True`, the value is
shared across both strands, so the default runs up to about 128 chunks per
strand in each internal window. Lower the value further, for example `128`, on
CPU-memory constrained hosts. Set it to `0` only to restore the old unbounded
per-group behavior.

Use `--batch-size auto` and `--hmm-decode-batch auto` for automatic sizing.
For GPU memory pressure with explicit batch sizes, reduce the affected batch.
The prediction runner also sets the following unless it is already configured:

```text
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## Environment Variables

| Variable | Description |
| --- | --- |
| `ORIONGENO_GENOME` | Default genome FASTA path. |
| `ORIONGENO_OUT` | Default output GFF3 or GTF path. |
| `ORIONGENO_CHECKPOINT` | Default checkpoint directory. |
| `ORIONGENO_GENE_TRACKS` | Ordered gene track selection, e.g. `anno1,anno2`. |
| `ORIONGENO_DEVICES` | Default multi-GPU device list. |
| `CUDA_VISIBLE_DEVICES` | Fallback multi-GPU device list and per-process GPU visibility. |
| `ORIONGENO_KEEP_TEMP_FASTA` | Keep packed/recheck staging FASTA files after shard FASTA files are created; default removes them. |
| `ORIONGENO_SEQ_LEN` | Default output window length. |
| `ORIONGENO_FLANK_SIZE` | Default flank size. |
| `ORIONGENO_BATCH_SIZE` | Neural-model batch size; default `auto`. |
| `ORIONGENO_HMM_DECODE_BATCH` | Independent HMM batch size; default `auto`; `0` reuses the neural batch size. |
| `ORIONGENO_GENE_FILTER_MODE` | `none` or `learned`. |
| `ORIONGENO_GENE_FILTER_THRESHOLD` | Override the checkpoint cutoff for `learned` filtering. |
| `ORIONGENO_HMM_PARALLEL_FACTOR` | Default HMM chunk-parallel override; `0` keeps automatic selection. |
| `ORIONGENO_HMM_PARALLEL_BACKPOINTERS` | Use compact Python/PyTorch backpointers for time-parallel HMM; default `1`. |
| `ORIONGENO_PROFILE_HMM` | Print HMM timing breakdowns when truthy. |
| `ORIONGENO_SPARSE_VITERBI` | Sparse fixed-topology Viterbi mode. Default `auto` keeps the current 20-state HMM on dense decoding; set `1` to force sparse or `0` to force dense. |
| `ORIONGENO_CUDA_CACHE_CLEAR_INTERVAL` | CUDA cache cleanup interval; default `0` disables per-batch cleanup. |
| `ORIONGENO_OUTPUT_GENE` | Default gene-output switch. |
| `ORIONGENO_OUTPUT_REPEAT` | Default repeat-output switch. |
| `ORIONGENO_SEQUENCE_GROUP_SIZE` | CPU-side prepared-model-base target per sequence group. |
| `ORIONGENO_BATCH_BOTH_STRANDS` | Batch positive and negative strands from the same sequence group together when truthy. Default `True` shares the group across strands; set `False` to lower CPU memory use. |
| `ORIONGENO_MAX_CHUNKS_PER_INFERENCE_GROUP` | Maximum model chunks processed per internal inference window. Default `256`; lower it to reduce CPU peak memory. |
| `ORIONGENO_ASSEMBLY_MODE` | Fragmented assembly mode. |
| `ORIONGENO_FRAGMENTED_RECORD_THRESHOLD` | Auto-packing record-count threshold. |
| `ORIONGENO_PACK_SPACER_LEN` | Artificial N spacer length for packed scaffolds. |
| `ORIONGENO_PACK_TARGET_SIZE` | Packed pseudo-contig target size. |

## CPU and memory settings

| Environment variable | Behavior |
| --- | --- |
| `ORIONGENO_TORCH_THREADS` | Explicit PyTorch CPU thread count. Otherwise a conservative default is used when OpenMP/MKL counts are unset. |
| `ORIONGENO_NUMBA_THREADS` | Active CPU decoder thread count; bounded by the Numba thread pool. |
| `NUMBA_NUM_THREADS` | Numba thread-pool limit. |
| `ORIONGENO_CUDA_CACHE_CLEAR_INTERVAL` | `0` disables periodic cache clearing; a positive value sets the interval. |
| `ORIONGENO_DETERMINISTIC_CUDNN` | Explicitly choose deterministic cuDNN convolution behavior. |

Automatic model and HMM batch sizing are independent. Memory backoff reduces
the affected batch and keeps the smaller value for subsequent work.
