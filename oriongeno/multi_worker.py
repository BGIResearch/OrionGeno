"""Internal persistent GPU worker. Tasks arrive as JSON lines on stdin."""

import json
import logging
import os
from pathlib import Path
import sys
import time


def run_worker(config_path, task_stream, *, predict=None):
    from .prediction_runner import build_predict_parser, run_prediction
    from .repeat_modes import (
        repeat_output_path, repeat_output_requested, selected_repeat_head,
        validate_repeat_output_options,
    )

    predict = predict or run_prediction
    with open(config_path, encoding="utf-8") as handle:
        args = build_predict_parser().parse_args(json.load(handle))
    validate_repeat_output_options(args)
    session = {}
    for line in task_stream:
        task = json.loads(line)
        args.genome, args.out = task["genome"], task["output"]
        started = time.monotonic()
        logging.info("Starting task %s: %s", task["index"], task["name"])
        predict(args, session=session)
        expected = []
        if args.output_gene:
            expected.append(args.out)
        if repeat_output_requested(args):
            expected.append(repeat_output_path(args.out, selected_repeat_head(args)))
        for path in expected:
            if not os.path.isfile(path):
                raise RuntimeError(f"Prediction returned without expected output: {path}")
        result = {"index": task["index"], "device": os.environ.get("CUDA_VISIBLE_DEVICES"),
                  "seconds": time.monotonic() - started}
        temporary = Path(task["done"] + ".tmp")
        temporary.write_text(json.dumps(result), encoding="utf-8")
        os.replace(temporary, task["done"])
        logging.info("Completed task %s in %.2fs", task["index"], result["seconds"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
    run_worker(sys.argv[1], sys.stdin)
