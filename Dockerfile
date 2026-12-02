FROM ghcr.io/mamba-org/micromamba:2.10.0

ARG ORIONGENO_VERSION=1.1.2
ARG CONDA_FORGE_CHANNEL=conda-forge
ARG ORIONGENO_CHANNEL=bioconda

# The build runner has no GPU. The installed runtime uses the host NVIDIA driver.
RUN CONDA_OVERRIDE_CUDA=12.9 micromamba install -y -n base --override-channels --strict-channel-priority \
        -c "$CONDA_FORGE_CHANNEL" -c "$ORIONGENO_CHANNEL" "oriongeno=${ORIONGENO_VERSION}" \
    && test "$(micromamba run -n base oriongeno --version)" = "$ORIONGENO_VERSION" \
    && micromamba run -n base python -c "import torch; assert torch.version.cuda" \
    && micromamba clean --all --yes

ENTRYPOINT ["/usr/local/bin/_entrypoint.sh", "oriongeno"]
CMD ["--help"]
