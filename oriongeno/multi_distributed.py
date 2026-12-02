"""Shared-filesystem coordination for persistent prediction workers."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import time
import uuid

from .repeat_modes import repeat_decoder_options, repeat_output_requested, selected_repeat_head

AUTO_DISTRIBUTED_VALUE = "auto"
DISTRIBUTED_MANIFEST_VERSION = 1


def _is_auto_value(value):
    return str(value).strip().lower() == AUTO_DISTRIBUTED_VALUE


def _parse_distributed_int(value, option_name, *, minimum):
    if _is_auto_value(value):
        return None
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{option_name} must be an integer or 'auto', got {value!r}.") from exc
    if result < minimum:
        raise ValueError(f"{option_name} must be >= {minimum}.")
    return result


def _env_int_or_none(name):
    value = os.environ.get(name)
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {value!r}.") from exc


def _first_env_int(names):
    for name in names:
        value = _env_int_or_none(name)
        if value is not None:
            return value, name
    return None, ""


def _check_single_launcher_task_per_node(source, *, local_rank_names=(), local_size_names=()):
    local_rank, local_rank_name = _first_env_int(local_rank_names)
    local_size, local_size_name = _first_env_int(local_size_names)
    if local_size is not None and local_size > 1:
        raise ValueError(
            f"{source} auto rank detected {local_size_name}={local_size}. "
            "Launch one OrionGeno process per node because each process controls "
            "all GPUs listed in --devices."
        )
    if local_rank is not None and local_rank != 0:
        raise ValueError(
            f"{source} auto rank detected {local_rank_name}={local_rank}. "
            "Launch one OrionGeno process per node, for example with "
            "--ntasks-per-node=1 or --nproc-per-node=1."
        )


def _check_auto_launcher_shape():
    _check_single_launcher_task_per_node(
        "SLURM",
        local_rank_names=("SLURM_LOCALID",),
    )
    _check_single_launcher_task_per_node(
        "OpenMPI",
        local_rank_names=("OMPI_COMM_WORLD_LOCAL_RANK",),
        local_size_names=("OMPI_COMM_WORLD_LOCAL_SIZE",),
    )
    _check_single_launcher_task_per_node(
        "PMI",
        local_rank_names=("PMI_LOCAL_RANK", "MPI_LOCALRANKID", "PALS_LOCAL_RANKID"),
    )
    _check_single_launcher_task_per_node(
        "torchrun",
        local_rank_names=("LOCAL_RANK",),
        local_size_names=("LOCAL_WORLD_SIZE",),
    )


def _torchrun_num_nodes():
    world_size = _env_int_or_none("WORLD_SIZE")
    if world_size is None:
        return None, ""
    local_world_size = _env_int_or_none("LOCAL_WORLD_SIZE")
    if local_world_size is not None:
        if local_world_size < 1:
            raise ValueError("LOCAL_WORLD_SIZE must be >= 1.")
        if local_world_size > 1:
            raise ValueError(
                "torchrun auto rank requires --nproc-per-node=1 because each "
                "OrionGeno process controls all GPUs listed in --devices."
            )
        if world_size % local_world_size != 0:
            raise ValueError("WORLD_SIZE must be divisible by LOCAL_WORLD_SIZE.")
        return world_size // local_world_size, "WORLD_SIZE/LOCAL_WORLD_SIZE"
    return world_size, "WORLD_SIZE"


def _torchrun_node_rank():
    group_rank = _env_int_or_none("GROUP_RANK")
    if group_rank is not None:
        return group_rank, "GROUP_RANK"
    rank = _env_int_or_none("RANK")
    if rank is None:
        return None, ""
    local_world_size = _env_int_or_none("LOCAL_WORLD_SIZE")
    if local_world_size is not None:
        if local_world_size < 1:
            raise ValueError("LOCAL_WORLD_SIZE must be >= 1.")
        if local_world_size > 1:
            raise ValueError(
                "torchrun auto rank requires --nproc-per-node=1 because each "
                "OrionGeno process controls all GPUs listed in --devices."
            )
        return rank // local_world_size, "RANK/LOCAL_WORLD_SIZE"
    return rank, "RANK"


def detect_scheduler_num_nodes():
    value, source = _first_env_int(("SLURM_JOB_NUM_NODES", "SLURM_NNODES"))
    if value is not None:
        _check_single_launcher_task_per_node(
            "SLURM",
            local_rank_names=("SLURM_LOCALID",),
        )
        return value, f"SLURM:{source}"

    value, source = _first_env_int(("OMPI_COMM_WORLD_SIZE",))
    if value is not None:
        _check_single_launcher_task_per_node(
            "OpenMPI",
            local_rank_names=("OMPI_COMM_WORLD_LOCAL_RANK",),
            local_size_names=("OMPI_COMM_WORLD_LOCAL_SIZE",),
        )
        return value, f"OpenMPI:{source}"

    value, source = _first_env_int(("PMI_SIZE",))
    if value is not None:
        _check_single_launcher_task_per_node(
            "PMI",
            local_rank_names=("PMI_LOCAL_RANK", "MPI_LOCALRANKID", "PALS_LOCAL_RANKID"),
        )
        return value, f"PMI:{source}"

    value, source = _torchrun_num_nodes()
    if value is not None:
        return value, f"torchrun:{source}"

    return None, ""


def detect_scheduler_node_rank():
    value, source = _first_env_int(("SLURM_NODEID", "SLURM_PROCID"))
    if value is not None:
        _check_single_launcher_task_per_node(
            "SLURM",
            local_rank_names=("SLURM_LOCALID",),
        )
        return value, f"SLURM:{source}"

    value, source = _first_env_int(("OMPI_COMM_WORLD_RANK",))
    if value is not None:
        _check_single_launcher_task_per_node(
            "OpenMPI",
            local_rank_names=("OMPI_COMM_WORLD_LOCAL_RANK",),
            local_size_names=("OMPI_COMM_WORLD_LOCAL_SIZE",),
        )
        return value, f"OpenMPI:{source}"

    value, source = _first_env_int(("PMI_RANK",))
    if value is not None:
        _check_single_launcher_task_per_node(
            "PMI",
            local_rank_names=("PMI_LOCAL_RANK", "MPI_LOCALRANKID", "PALS_LOCAL_RANKID"),
        )
        return value, f"PMI:{source}"

    value, source = _torchrun_node_rank()
    if value is not None:
        return value, f"torchrun:{source}"

    return None, ""


def resolve_distributed_args(args):
    auto_requested = _is_auto_value(getattr(args, "num_nodes", 1)) or _is_auto_value(
        getattr(args, "node_rank", 0)
    )
    if auto_requested:
        _check_auto_launcher_shape()

    num_nodes = _parse_distributed_int(getattr(args, "num_nodes", 1), "--num-nodes", minimum=1)
    node_rank = _parse_distributed_int(getattr(args, "node_rank", 0), "--node-rank", minimum=0)

    if num_nodes is None:
        num_nodes, source = detect_scheduler_num_nodes()
        if num_nodes is None:
            raise ValueError(
                "Could not resolve --num-nodes auto from scheduler environment. "
                "Set --num-nodes explicitly or launch under SLURM/OpenMPI/PMI/torchrun."
            )
        logging.info("Resolved --num-nodes auto as %s from %s.", num_nodes, source)

    if node_rank is None:
        node_rank, source = detect_scheduler_node_rank()
        if node_rank is None:
            if num_nodes == 1:
                node_rank = 0
                source = "single-node fallback"
            else:
                raise ValueError(
                    "Could not resolve --node-rank auto from scheduler environment. "
                    "Set --node-rank explicitly or launch under SLURM/OpenMPI/PMI/torchrun."
                )
        logging.info("Resolved --node-rank auto as %s from %s.", node_rank, source)

    args.num_nodes = int(num_nodes)
    args.node_rank = int(node_rank)
    return args.num_nodes, args.node_rank


def create_stage_manifest(
    input_fasta,
    work_dir,
    output_prefix,
    *,
    total_shards,
    num_nodes,
    devices_per_node,
    remove_input_after_split=False,
):
    from .multi_predict import split_fasta_by_record, remove_temp_fasta
    from .data_processing.fasta_io import count_fasta_records

    shard_dir = os.path.join(work_dir, output_prefix)
    shard_inputs = split_fasta_by_record(input_fasta, shard_dir, total_shards)
    shard_record_counts = [count_fasta_records(shard_input) for shard_input in shard_inputs]
    if remove_input_after_split:
        remove_temp_fasta(input_fasta, f"creating {output_prefix} shard FASTA files")
    shard_outputs = [
        os.path.join(shard_dir, f"{output_prefix}_{index}.gtf")
        for index in range(total_shards)
    ]
    shard_logs = [
        os.path.join(shard_dir, f"{output_prefix}_{index}.log")
        for index in range(total_shards)
    ]
    manifest = {
        "version": DISTRIBUTED_MANIFEST_VERSION,
        "stage": output_prefix,
        "input_fasta": os.path.abspath(input_fasta),
        "num_nodes": int(num_nodes),
        "devices_per_node": int(devices_per_node),
        "total_shards": int(total_shards),
        "shard_inputs": shard_inputs,
        "shard_outputs": shard_outputs,
        "shard_logs": shard_logs,
        "shard_record_counts": shard_record_counts,
        "created_at": time.time(),
    }
    return manifest


def manifest_output_paths(manifest):
    return [
        output_path
        for output_path, record_count in zip(
            manifest["shard_outputs"],
            manifest["shard_record_counts"],
        )
        if int(record_count) > 0
    ]


def assigned_stage_shards(manifest, devices, node_rank):
    devices_per_node = int(manifest["devices_per_node"])
    if len(devices) != devices_per_node:
        raise RuntimeError(
            "Every node in a distributed OrionGeno run must use the same number "
            f"of local devices. Manifest expects {devices_per_node}, got {len(devices)}."
        )
    start_index = int(node_rank) * devices_per_node
    assignments = []
    for local_index, device in enumerate(devices):
        shard_index = start_index + local_index
        if shard_index >= int(manifest["total_shards"]):
            continue
        record_count = int(manifest["shard_record_counts"][shard_index])
        if record_count <= 0:
            logging.info(
                "Distributed stage %s shard %s has no FASTA records; node %s GPU %s is skipped.",
                manifest["stage"],
                shard_index,
                node_rank,
                device,
            )
            continue
        assignments.append(
            {
                "shard_index": shard_index,
                "device": device,
                "input": manifest["shard_inputs"][shard_index],
                "output": manifest["shard_outputs"][shard_index],
                "log": manifest["shard_logs"][shard_index],
            }
        )
    return assignments


def add_distributed_arguments(parser):
    from .cli_config import env_int, env_str

    parser.add_argument("--num-nodes", default=env_str("ORIONGENO_NUM_NODES", "1"),
                        help="Total nodes sharing --work-dir; integer or scheduler 'auto'.")
    parser.add_argument("--node-rank", default=env_str("ORIONGENO_NODE_RANK", "0"),
                        help="Zero-based node rank; integer or SLURM/OpenMPI/PMI/torchrun 'auto'.")
    parser.add_argument("--distributed-timeout", type=int,
                        default=env_int("ORIONGENO_DISTRIBUTED_TIMEOUT", 0),
                        help="Seconds allowed per coordination/stage wait; 0 waits indefinitely.")
    parser.add_argument("--distributed-poll-interval", type=int,
                        default=env_int("ORIONGENO_DISTRIBUTED_POLL_INTERVAL", 5),
                        help="Seconds between shared-filesystem coordination checks.")


def validate_distributed_args(args, devices):
    try:
        nodes, rank = resolve_distributed_args(args)
        if nodes < 1 or not 0 <= rank < nodes:
            raise ValueError("--node-rank must be in [0, --num-nodes).")
        if getattr(args, "distributed_timeout", 0) < 0:
            raise ValueError("--distributed-timeout must be >= 0.")
        if getattr(args, "distributed_poll_interval", 5) < 1:
            raise ValueError("--distributed-poll-interval must be >= 1.")
        if len(set(devices)) != len(devices):
            raise ValueError("--devices must not contain duplicate GPU ids.")
    except ValueError as error:
        raise SystemExit(str(error)) from error


def is_distributed_run(args):
    return int(getattr(args, "num_nodes", 1)) > 1


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return None


def _write_json(path, value):
    """Publish within an existing controller-owned directory atomically."""
    temporary = Path(f"{path}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _control_path(args, name):
    session = args._distributed_session
    return os.path.join(session["control_dir"], f"{session['id']}.{name}.json")


def _check_failure(args):
    failure = _read_json(_control_path(args, "failed"))
    if failure is not None:
        raise RuntimeError(f"Distributed node {failure['node_rank']} failed: {failure['error']}")


def report_failure(args, error):
    if not hasattr(args, "_distributed_session"):
        return
    try:
        _write_json(_control_path(args, "failed"),
                    {"node_rank": args.node_rank, "error": str(error) or type(error).__name__})
    except OSError:
        logging.exception("Could not publish distributed failure status.")


def _deadline_checker(args, description, *, check_failure=True):
    started = time.monotonic()
    timeout = getattr(args, "distributed_timeout", 0)

    def check():
        if check_failure:
            _check_failure(args)
        if timeout and time.monotonic() - started > timeout:
            raise TimeoutError(f"Timed out waiting for {description}.")
    return check


def _wait_until(args, description, predicate):
    check = _deadline_checker(args, description)
    while True:
        check()
        value = predicate()
        if value:
            return value
        time.sleep(getattr(args, "distributed_poll_interval", 5))


def start_controller(args, devices, work_dir):
    control_dir = os.path.join(work_dir, "distributed")
    os.makedirs(control_dir, exist_ok=True)
    session = {"id": uuid.uuid4().hex, "control_dir": control_dir,
               "num_nodes": args.num_nodes, "devices_per_node": len(devices),
               "output": os.path.abspath(args.output),
                "repeat_head": selected_repeat_head(args) if repeat_output_requested(args) else None,
                "repeat_decoder": repeat_decoder_options(args) if repeat_output_requested(args) else None,
                "genetic_code": getattr(args, "genetic_code", 1)}
    args._distributed_session = session
    _write_json(os.path.join(control_dir, "session.json"), session)
    members = []
    for rank in range(1, args.num_nodes):
        joined = _wait_until(args, f"node {rank} to join",
                             lambda rank=rank: _read_json(_control_path(args, f"join.{rank}")))
        _write_json(_control_path(args, f"accepted.{rank}"), {"token": joined["token"]})
        members.append(joined)
    for joined in members:
        if joined["num_nodes"] != args.num_nodes or joined["devices_per_node"] != len(devices):
            raise RuntimeError("All nodes must use the same --num-nodes and local device count.")
        if joined["output"] != session["output"]:
            raise RuntimeError("All nodes must use the same shared output path.")
        if joined.get("repeat_head") != session["repeat_head"]:
            raise RuntimeError("All nodes must select the same repeat output mode.")
        if joined.get("repeat_decoder") != session["repeat_decoder"]:
            raise RuntimeError("All nodes must select the same repeat decoding policy.")
        if joined.get("genetic_code", 1) != session["genetic_code"]:
            raise RuntimeError("All nodes must select the same NCBI genetic code.")


def assign_sequence_tasks(tasks, num_nodes):
    """Greedily balance complete records by the main prediction window cost."""
    assignments = [[] for _ in range(num_nodes)]
    costs = [0] * num_nodes
    for task in sorted(tasks, key=lambda item: (-item["cost"], item["index"])):
        rank = min(range(num_nodes), key=lambda index: (costs[index], len(assignments[index]), index))
        assignments[rank].append(task)
        costs[rank] += task["cost"]
    return assignments


def _run_node_stage(args, devices, manifest):
    from .multi_predict import run_sequence_tasks

    stage = manifest["stage"]
    check = _deadline_checker(args, f"distributed stage {stage}")
    outputs = run_sequence_tasks(
        args, devices, manifest["assignments"][args.node_rank], manifest["task_dir"],
        worker_prefix=f"worker_node{args.node_rank}", check_status=check,
    )
    _write_json(_control_path(args, f"{stage}.done.{args.node_rank}"), {"outputs": outputs})


def run_controller_stage(args, devices, tasks, task_dir, stage):
    manifest = {"stage": stage, "task_dir": task_dir,
                "assignments": assign_sequence_tasks(tasks, args.num_nodes)}
    _write_json(_control_path(args, f"{stage}.manifest"), manifest)
    _run_node_stage(args, devices, manifest)
    _wait_until(args, f"all nodes to finish {stage}", lambda: all(
        _read_json(_control_path(args, f"{stage}.done.{rank}")) is not None
        for rank in range(args.num_nodes)
    ))
    return [task["output"] for task in sorted(tasks, key=lambda item: item["index"])]


def finish_controller(args):
    _write_json(_control_path(args, "complete"), {"complete": True})
    _wait_until(args, "all nodes to acknowledge completion", lambda: all(
        _read_json(_control_path(args, f"ack.{rank}")) is not None
        for rank in range(1, args.num_nodes)
    ))


def _join_controller(args, devices, work_dir):
    """Require acknowledgement of a fresh nonce, ignoring stale retained runs."""
    session_path = os.path.join(work_dir, "distributed", "session.json")
    token = uuid.uuid4().hex
    previous_id = None
    check = _deadline_checker(args, "controller session", check_failure=False)
    while True:
        check()
        session = _read_json(session_path)
        if session is not None:
            args._distributed_session = session
            if session["id"] != previous_id:
                try:
                    _write_json(_control_path(args, f"join.{args.node_rank}"),
                                {"token": token, "num_nodes": args.num_nodes,
                                 "devices_per_node": len(devices),
                                 "output": os.path.abspath(args.output),
                                 "repeat_head": selected_repeat_head(args)
                                  if repeat_output_requested(args) else None,
                                  "repeat_decoder": repeat_decoder_options(args)
                                  if repeat_output_requested(args) else None,
                                  "genetic_code": getattr(args, "genetic_code", 1)})
                except FileNotFoundError:
                    # Node zero may be replacing a previous owned work directory.
                    continue
                previous_id = session["id"]
            # A controller can fail before accepting this node. The default
            # timeout is unlimited, so waiting only for acceptance would hang.
            _check_failure(args)
            accepted = _read_json(_control_path(args, f"accepted.{args.node_rank}"))
            if accepted is not None and accepted.get("token") == token:
                return
        time.sleep(getattr(args, "distributed_poll_interval", 5))


def run_distributed_worker(args, devices, work_dir):
    _join_controller(args, devices, work_dir)
    try:
        completed_stages = set()
        while True:
            def next_stage():
                # Each product may independently need no packed-scaffold
                # rechecks. Do not wait on a skipped gene stage while a repeat
                # stage is ready (or on an absent repeat stage at completion).
                for stage in ("shard", "gene_recheck", "repeat_recheck", "recheck"):
                    if stage in completed_stages:
                        continue
                    manifest = _read_json(_control_path(args, f"{stage}.manifest"))
                    if manifest is not None:
                        return manifest
                if _read_json(_control_path(args, "complete")) is not None:
                    return "complete"
                return None

            manifest = _wait_until(args, "pending stage tasks or completion", next_stage)
            if manifest == "complete":
                break
            _run_node_stage(args, devices, manifest)
            completed_stages.add(manifest["stage"])
        _wait_until(args, "final outputs", lambda: _read_json(_control_path(args, "complete")))
        _write_json(_control_path(args, f"ack.{args.node_rank}"), {"acknowledged": True})
    except BaseException as error:
        report_failure(args, error)
        raise
