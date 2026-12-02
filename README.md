# Advancing ab initio gene annotation with OrionGeno

<p align="center">
  <strong>OrionGeno takes a genome FASTA and produces gene annotations in GFF3 or GTF format.</strong>
</p>

<p align="center">
  <img alt="OrionGeno V1.1.2" src="https://img.shields.io/badge/Version-1.1.2-0a7f5a?style=flat-square">
  <a href="https://db.cngb.org/genomics/orion_geno"><img alt="Online API" src="https://img.shields.io/badge/Online%20API-CNGBdb-0ea5e9?style=flat-square&logo=fastapi&logoColor=white"></a>
  <a href="https://huggingface.co/BGI-Research/OrionGeno"><img alt="Hugging Face model weights" src="https://img.shields.io/badge/Model%20Weights-Hugging%20Face-ffcc4d?style=flat-square&logo=huggingface&logoColor=black"></a>
  <a href="https://modelscope.cn/models/BGI-Research/OrionGeno/files"><img alt="ModelScope model weights" src="https://img.shields.io/badge/ModelScope-Weights-6246ea?style=flat-square"></a>
  <img alt="Python 3.10" src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="Outputs" src="https://img.shields.io/badge/Outputs-GFF3%20%7C%20GTF%20%7C%20Repeats-0a7f5a?style=flat-square">
  <img alt="License" src="https://img.shields.io/badge/License-Non--Commercial-b45309?style=flat-square">
</p>

<p align="center">
  <img src="docs/figures/benchmark-overview.svg" alt="Mean precision and sensitivity across 20 species" width="980">
</p>

<p align="center">
  <sub>V1.0.2 benchmark. Mean precision and sensitivity across 20 species at gene, CDS chain, and transcript levels. <a href="docs/figures/benchmark-overview.svg">SVG</a></sub>
</p>

## What OrionGeno Does

OrionGeno is a deep learning-based *ab initio* model for eukaryotic gene annotation. It takes FASTA-formatted genomic sequences as input and generates GFF3 or GTF annotations for gene structures, including exons, introns, UTRs, and optional repeat regions. Powered by a phylogeny-aware architecture, it achieves state-of-the-art accuracy across diverse lineages, including Vertebrates, Invertebrates, Viridiplantae, and Fungi.

## Online API

An online OrionGeno API is available at [https://db.cngb.org/genomics/orion_geno](https://db.cngb.org/genomics/orion_geno). We welcome researchers to test the service and share feedback. The API will be updated continuously as additional curated species annotations become available.

## Benchmark

The [V1.0.2 benchmark](docs/benchmark.md) reports gene, CDS chain, and
transcript accuracy, runtime, and checkpoints for 20 species.

**Benchmark hardware:** 32 CPU threads + 2 × NVIDIA RTX 4090 D GPUs.

<details>
<summary>Gene-level results for all 20 species</summary>

![Gene-level precision and sensitivity across 20 species](docs/figures/benchmark-gene-by-species.svg)

</details>

<details>
<summary>CDS chain-level results for all 20 species</summary>

![CDS chain-level precision and sensitivity across 20 species](docs/figures/benchmark-cds-by-species.svg)

</details>

<details>
<summary>Transcript-level results for all 20 species</summary>

![Transcript-level precision and sensitivity across 20 species](docs/figures/benchmark-transcript-by-species.svg)

</details>

<details>
<summary>V1.0.1 gene and protein benchmark</summary>

- [Gene benchmark](docs/benchmark/gene_benchmark.md)
- [Protein benchmark](docs/benchmark/protein_benchmark.md)

<p align="center">
  <img src="docs/img/Fig2.png" alt="Protein benchmark summary" width="980">
</p>

<p align="center">
  <sub>Figure 2. Mean protein-level F1 across the tested models at coverage thresholds from 0.6 to 1.0. <a href="docs/img/Fig2.png">HD</a></sub>
</p>

</details>

## Installation

#### Environment

- Linux x86-64 or AArch64 (ARM64)
- Python 3.10
- An NVIDIA GPU and a compatible host driver for new predictions. The 1.1.2
  Conda package was tested on an RTX 4090 D and an A100 with PyTorch 2.7.1
  and CUDA 12.9.

#### Create and Install

Once OrionGeno 1.1.2 is available on Bioconda, create the environment with:

```bash
conda create -n OrionGeno --override-channels --strict-channel-priority \
  -c conda-forge -c bioconda oriongeno=1.1.2
conda activate OrionGeno
oriongeno --version
```

The version command should print `1.1.2`. With the Bioconda channels
already configured, use `conda install OrionGeno` in an active environment.
The [installation guide](docs/oriongeno-installation-success-notes.md)
covers channel setup and GPU checks. You can also [install V1.1.2 from source](docs/oriongeno-installation-success-notes.md#install-v112-from-source).

#### Docker

After the 1.1.2 image is published, use the same tag on Linux x86-64 and
ARM64. Docker selects the image for the machine:

```bash
docker pull ghcr.io/bgiresearch/oriongeno:1.1.2
docker run --rm --gpus all ghcr.io/bgiresearch/oriongeno:1.1.2 --version
```

Download the weights separately. The [Docker instructions](docs/oriongeno-installation-success-notes.md#docker)
show how to mount a checkpoint and FASTA, run a GPU prediction, and save the
GFF3 files on the host.

## Download Model Weights

The [1.1.2 checkpoints on Hugging Face](https://huggingface.co/BGI-Research/OrionGeno/tree/main/checkpoints/1.1.2)
are organized into `Vertebrate`, `Invertebrate`, and `Microbes` directories.
Download the directory for your lineage, including its `filter/` files.
For example, to download only the vertebrate checkpoint:

```bash
hf download BGI-Research/OrionGeno --include 'checkpoints/1.1.2/Vertebrate/*' \
  --local-dir ./model-weights
```

Use `./model-weights/checkpoints/1.1.2/Vertebrate` as the checkpoint path
for the examples below. Earlier checkpoints are also listed in the
[Hugging Face](https://huggingface.co/BGI-Research/OrionGeno) and
[ModelScope](https://modelscope.cn/models/BGI-Research/OrionGeno/files) catalogs.

## Quick Start

### Inputs

For a new prediction, supply the lineage checkpoint, a genome FASTA, and
an output GFF3 or GTF path.

### Execution

Run gene prediction on one GPU:

```bash
oriongeno predict \
  --genome /path/to/genome.fna \
  --checkpoint ./model-weights/checkpoints/1.1.2/Vertebrate \
  --output genes.gff3 \
  --gene-tracks anno1,anno2 --gene-filter-mode learned
```

Alternatively, run the prediction on two GPUs on one host:

```bash
oriongeno multi \
  --genome /path/to/genome.fna \
  --checkpoint ./model-weights/checkpoints/1.1.2/Vertebrate \
  --output genes.gff3 --devices 0,1 \
  --gene-tracks anno1,anno2 --gene-filter-mode learned
```

Use a fresh output path for a new assembly. Window and batch settings come
from the checkpoint. To size batches for the available GPU memory, add
`--batch-size auto --hmm-decode-batch auto`.

### Outputs

With the checkpoint directory above, each track has its own complete and
filtered GFF3:

| Track | All candidates | Passing the checkpoint cutoff |
| --- | --- | --- |
| `anno1` | `genes.gff3` | `genes.filtered.gff3` |
| `anno2` | `genes.anno2.gff3` | `genes.anno2.filtered.gff3` |

`--gene-filter-mode none` writes all candidates and scores each coding transcript. Gene annotation
rows use `OrionGeno` in column 2 of the GFF3. Each coding transcript carries
its own `learned_score` and `learned_threshold` in column 9.

To try a different cutoff, give OrionGeno the same complete output path:

```bash
oriongeno predict --output genes.gff3 --gene-filter-mode learned --gene-filter-threshold 0.05
```

This updates the filtered copies from the saved scores and keeps the full
annotations. Re-filtering works without the genome, checkpoint, or GPU.
Keep the `.filter_scores.tsv` and `.filter.json` files beside each annotation.

Use `.gff` or `.gff3` for GFF3 and `.gtf` for GTF. Both support `.gz`.
With `--output-repeat True` and a compatible checkpoint, binary repeat
annotations are written beside the gene output, e.g. `genes.repeat.gff3`.

## Arguments

The table lists CLI defaults. A checkpoint can supply its own settings, and
explicit arguments override them. All three 1.1.2 checkpoints select
`anno1,anno2` and `learned` by default.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `--genome` | `ORIONGENO_GENOME` or empty | Input genome FASTA for a new prediction. |
| `--checkpoint` | `ORIONGENO_CHECKPOINT` or empty | Hugging Face lineage checkpoint directory for a new prediction. |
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

Multi-GPU mode also accepts:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `--devices` | `auto` | Comma-separated GPU IDs, or automatic device discovery. |
| `--window-task-size` | `32` | Sequence windows assigned to a worker per task. |
| `--work-dir` | derived from output | Temporary prediction directory. |
| `--keep-work-dir` | off | Retain temporary prediction files after success. |

See the [parameter guide](docs/oriongeno-parameter-guide.md) for environment
variables, assembly packing, and multi-node options.

## Acceleration and Memory Optimization

### Fragmented Assemblies and CPU Memory

For highly fragmented assemblies, running every short scaffold as an independent
inference record would create heavy scheduling overhead. In `auto` mode,
OrionGeno can pack short scaffolds into pseudo-contigs and then remap predictions
back to the original FASTA records after inference. This improves throughput on
draft assemblies with many scaffolds.

CPU memory peaks are mainly controlled by how much sequence is prepared for a
prediction group at one time. To lower CPU memory usage, reduce the sequence
group target:

```bash
ORIONGENO_SEQUENCE_GROUP_SIZE=4000000 oriongeno predict ...
```

If a fragmented assembly still creates very large packed records, reduce the
packed pseudo-contig target size as well:

```bash
ORIONGENO_PACK_TARGET_SIZE=10000000 oriongeno predict ...
```

Smaller values reduce memory peaks but may increase the number of groups and
slightly reduce throughput.

### GPU Memory

For GPU memory pressure, reduce `--batch-size`:

```bash
oriongeno predict ... --batch-size 2
```

The prediction runner also sets the following PyTorch allocator option unless it
is already configured:

```text
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### V1.0.2 Performance Changes

- Keep a loaded checkpoint in each GPU worker and distribute sequence windows
  across those workers, including windows from long chromosomes.
- Tune model-forward and HMM decode batches independently, with memory backoff.
- Overlap model prediction and HMM decoding and reuse model outputs between stages.
- Load checkpoint weights without an unnecessary random initialization pass.
- Limit inference thread pools and avoid clearing the CUDA cache on every batch.
- Normalize cumulative CPU Viterbi scores to preserve float32 decoding precision.

The [version history](docs/versions.md) records changes through V1.1.2.

## Troubleshooting

If the GPU is unavailable or a native extension fails to load, check the
activated environment, CUDA-enabled PyTorch, and driver as described in the
[installation guide](docs/oriongeno-installation-success-notes.md#verify-the-installation).

If scoring fails, make sure `--checkpoint` points to the complete lineage
directory, with the matching `filter/` files. For gene prediction, use
`--window-sizing legacy` with a positive `--flank`.

## Documentation

- [Documentation index](docs/README.md)
- [Installation](docs/oriongeno-installation-success-notes.md)
- [Parameters](docs/oriongeno-parameter-guide.md)
- [Multi-GPU and multi-node prediction](docs/multi-gpu.md)
- [Benchmark](docs/benchmark.md)
- [Version history](docs/versions.md)
- [Development tests](tests/README.md)

## License

OrionGeno is distributed under the **OrionGeno Non-Commercial License (Academic & Non-Commercial Use Only)**.
The code and model weights are personal/academic research achievements.
To prevent unauthorized commercial exploitation, this project is released under a non-commercial license.
Commercial use requires a separate license.

1. **Academic & Non-Commercial Use**: You may use, copy, and modify the software for academic research, education, and non-commercial science under the [license](LICENSE). See the license for distribution terms.

2. **Commercial Use**: Any commercial utilization, including but not limited to selling the software, integrating it into commercial platforms, using it for enterprise internal production, or providing paid cloud services, is **strictly prohibited** without prior written permission and a separate commercial license from BGI-Research.

*For commercial licensing inquiries and formal cooperation, please use the BGI-Research contact listed in the [license](LICENSE).*

## Citation

If you use this codebase, or otherwise find our work valuable, please cite OrionGeno:

Lin Liu, Xudong Cai, Shengfu Wang, Yuan Deng, Yiwen Wu, Youliang Pan, Jieyu Wang, Chao Zhang, Haopeng Xia, Nongzhang Tan, Kui Su, Yang Liu, Xuping Zhou, Longqi Liu, Tong Wei, Yong Zhang, Qiye Li, Yuxiang Li, Peng Yin, Xun Xu. Advancing ab initio genome annotation with OrionGeno. Preprint at bioRxiv https://doi.org/10.64898/2026.04.26.720859 (2026).

For questions about OrionGeno, please open a [GitHub issue](https://github.com/BGIResearch/OrionGeno/issues).
