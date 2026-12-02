# Multi-GPU and multi-node prediction

## Multiple GPUs on one node

Use GPUs on the same host for gene prediction, including runs with both gene tracks.

```bash
oriongeno multi \
  --genome genome.fna \
  --checkpoint model-weights/checkpoints/1.1.2/Vertebrate \
  --output results/oriongeno.gff3 \
  --devices 0,1 --gene-tracks anno1,anno2 --gene-filter-mode learned \
  --batch-size auto \
  --hmm-decode-batch auto
```

Each GPU worker loads the checkpoint once. The scheduler assigns sequence
windows to those workers and assembles annotations in genomic order. This
allows a long chromosome to use more than one GPU.

`--window-task-size` controls the number of windows assigned per task.
`--work-dir` selects the temporary directory; `--keep-work-dir` retains it
after a successful run. Failed runs retain their temporary files.

## Multiple nodes

V1.1.2 supports repeat-only prediction across nodes. Choose a checkpoint with a
trained repeat head. Launch one OrionGeno process per node. Each process controls the GPUs listed
in `--devices`. All nodes must see the same input files, checkpoint, output
path, and work directory.

For two nodes with two GPUs each, run this on node 0:

```bash
oriongeno multi \
  --genome /shared/genome.fna \
  --checkpoint /shared/model-weights/checkpoints/1.1.2/Vertebrate \
  --output /shared/results/oriongeno.gtf \
  --work-dir /shared/work/oriongeno \
  --devices 0,1 \
  --num-nodes 2 --node-rank 0 \
  --output-gene False --output-repeat True
```

Run the same command on node 1 with `--node-rank 1`. Each FASTA record runs
on one worker. Rank 0 combines the repeat annotations into
`/shared/results/oriongeno.repeat.gtf`.

`--num-nodes auto --node-rank auto` reads supported SLURM, OpenMPI, PMI, or
torchrun environment values. The launcher must start one OrionGeno process per node.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `--num-nodes` | `1` | Total node count, or `auto`. |
| `--node-rank` | `0` | Zero-based node rank, or `auto`. |
| `--distributed-timeout` | `0` | Coordination wait limit in seconds; `0` waits indefinitely. |
| `--distributed-poll-interval` | `5` | Coordination polling interval in seconds. |
