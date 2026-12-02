# OrionGeno Installation Success Notes

The 1.1.2 Conda package was tested on Linux x86-64 (RTX 4090 D) and Linux
AArch64 (A100), using Python 3.10, PyTorch 2.7.1, and CUDA 12.9. New
predictions need an NVIDIA GPU with a compatible driver. Model weights are
downloaded separately.

## Conda Environment (Quick Setup)

Once version 1.1.2 is published on Bioconda, run the following commands on
either Linux architecture. Conda installs the GPU extensions and the
dependencies for transcript scoring.

```bash
conda create -n OrionGeno --override-channels --strict-channel-priority \
  -c conda-forge -c bioconda oriongeno=1.1.2
conda activate OrionGeno
oriongeno --version
oriongeno predict --help
oriongeno multi --help
```

The version command should print `1.1.2`. The explicit channel arguments apply
to this environment creation only.

## Install into an Existing Environment

If you use Bioconda regularly, configure the channels once. Add them in this
order to give conda-forge the higher priority:

```bash
conda config --add channels bioconda
conda config --add channels conda-forge
conda config --set channel_priority strict
```

After publication, activate the environment where you want OrionGeno and run:

```bash
conda install OrionGeno
oriongeno --version
```

To select this specific version, use `conda install oriongeno=1.1.2`.
[Bioconda channel setup](https://bioconda.github.io/#with-conda)

## Verify the Installation

Run these checks from the activated 1.1.2 environment on a GPU node:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python -c "import mamba_ssm, causal_conv1d, numba, scipy, xgboost; print('imports_ok')"
```

The first command prints the PyTorch version, CUDA runtime version, and GPU
name. The second should print `imports_ok`. The validated Conda environment
included `mamba-ssm` 2.2.5, `causal-conv1d` 1.5.2, and the compiler and CUDA
headers used by Triton.

For a prediction check, download a [1.1.2 lineage checkpoint](../README.md#download-model-weights)
and use a short FASTA from that lineage. This example uses anno1 only:

```bash
oriongeno predict --genome /path/to/short.fa \
  --checkpoint ./model-weights/checkpoints/1.1.2/Vertebrate \
  --output test.gff3 --gene-tracks anno1 --gene-filter-mode learned
```

Use a new output path for this check. A successful run writes `test.gff3`
and `test.filtered.gff3`. See the [parameter guide](oriongeno-parameter-guide.md#outputs)
for transcript scores and filtering.

## If Something Goes Wrong

- If Conda cannot find `oriongeno=1.1.2`, check whether it has reached the
  public channel with `conda search --override-channels -c bioconda oriongeno=1.1.2`.
- If `oriongeno --version` prints a different version, check `which oriongeno`
  and activate the intended environment.
- If CUDA is unavailable, run `nvidia-smi` on the GPU node and check the
  driver and selected GPU. If an extension fails to import, check
  `conda list` in the active environment. The 1.1.2 Conda installation
  supplies builds for the host architecture.
- For a missing filter file, download the full lineage directory, including
  `filter/filter.json`, `filter/model.json`, and `filter/priors.npz`.

## Install V1.1.2 from Source

To use the public source while the Bioconda package is under review, run the
following from a Linux GPU host. The environment file installs the GPU
dependencies from conda-forge on x86-64 and ARM64.

```bash
git clone https://github.com/BGIResearch/OrionGeno.git
cd OrionGeno
conda env create -f environment.min.yml
conda activate OrionGeno
python -m pip install --no-deps .
oriongeno --version
```

The version command should print `1.1.2`. For V1.0.2, see the
[archived installation guide](https://github.com/BGIResearch/OrionGeno/blob/59eab4f06a6a538b81011746c7b6b85e843c6c9c/docs/oriongeno-installation-success-notes.md).

## Docker

The 1.1.2 image uses the same OrionGeno Conda package on Linux x86-64
(`linux/amd64`) and AArch64 (`linux/arm64`). Install Docker and configure
the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
on the GPU host. The 1.1.2 candidate was tested with GPU prediction on an
RTX 4090 D (x86-64) and an A100 (ARM64).

### Pull and Verify

After the image is published, run:

```bash
IMAGE=ghcr.io/bgiresearch/oriongeno:1.1.2
docker pull "$IMAGE"
docker run --rm "$IMAGE" --version
docker run --rm --gpus all --entrypoint /usr/local/bin/_entrypoint.sh "$IMAGE" \
  python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

The first check should print `1.1.2`. The second prints the GPU model.
To inspect both published platforms, use `docker buildx imagetools inspect "$IMAGE"`.

### Run a GPU Prediction

Use an absolute path for each host mount. Download the full
[1.1.2 checkpoint directory](../README.md#download-model-weights), including
its `filter/` files. Select a new output directory for a new prediction.

```bash
MODEL=/absolute/path/to/model-weights/checkpoints/1.1.2/Vertebrate
INPUT=/absolute/path/to/directory/containing/genome.fna
OUT="$PWD/oriongeno-output"
mkdir -p "$OUT"

docker run --rm --gpus all --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$MODEL:/weights:ro" -v "$INPUT:/data:ro" -v "$OUT:/out" \
  "$IMAGE" predict --genome /data/genome.fna --checkpoint /weights \
  --output /out/genes.gff3 --gene-tracks anno1,anno2 --gene-filter-mode learned
```

For these directory weights, the host output directory receives `genes.gff3`,
`genes.anno2.gff3`, and the corresponding `.filtered.gff3` files. To change
the threshold later, mount the same output directory and re-filter:

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$OUT:/out" \
  "$IMAGE" predict --output /out/genes.gff3 --gene-filter-mode learned \
  --gene-filter-threshold 0.05
```

### Build Locally

From the repository directory, once `oriongeno=1.1.2` is available on Bioconda:

```bash
docker build -t oriongeno:1.1.2-local .
IMAGE=oriongeno:1.1.2-local
docker run --rm "$IMAGE" --version
```

This builds for the architecture of the local Docker host. Before Bioconda
publication, developers can point `ORIONGENO_CHANNEL` at a Conda channel
containing the 1.1.2 candidate. The build must be able to reach that channel:

```bash
docker build --build-arg ORIONGENO_CHANNEL="$CANDIDATE_CHANNEL_URL" \
  -t oriongeno:1.1.2-local .
```

The [release workflow](../.github/workflows/docker-publish.yml) builds on a
native runner for each architecture and publishes the shared version tag after
both builds succeed. The newest stable version also receives the `latest` tag.
It installs the package version from the Git tag, so the
matching package must be available on Bioconda. If the Git tag is created
first, run **Docker Publish** again on that same tag after the package appears.
For V1.0.2, see the [archived Docker instructions](https://github.com/BGIResearch/OrionGeno/blob/59eab4f06a6a538b81011746c7b6b85e843c6c9c/docs/oriongeno-installation-success-notes.md#docker).
