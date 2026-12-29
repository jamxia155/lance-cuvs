#!/usr/bin/env python3
"""Build an IVF_PQ index on a Lance dataset and report the wall-clock time.

A benchmarking harness for ``LanceDataset.create_index`` with the CPU path or
``accelerator="cuvs"``. It measures only the overall ``create_index`` time. The
stage breakdown comes from the log lines of Lance and of the cuVS backends
(set ``LANCE_LOG=info``), for example ``cuVS transform staged N batches in
place and M by copy`` and ``Lance loans: R read, D decode, X declined`` from
the ``cuvs_local`` backend. The script prints Lance's own per-stage times as
``phase <stage> (lance): X.XXXs``, and the ``cuvs_local`` backend logs
``phase train_ivf+train_quantizer ...``, ``phase shuffle ...`` and
``cuVS train sample time: ...``.

For ``accelerator="cuvs"`` the CUDA context is created before the timer starts,
so its one-time setup is not charged to ``create_index``. Pass
``--no-cuda-warmup`` to leave it inside the timing. The pinned host pool, the
RMM pool and the cuVS kernel loading remain inside the timed region either way.

Select the backend with ``LANCE_CUVS_BACKEND`` (``cu12`` or ``cu12-local``).
Backend options such as ``LANCE_CUVS_LANCE_HOOKS`` and
``LANCE_CUVS_PINNED_POOL_GIB`` are environment variables read by the backend;
see its documentation.

To capture a Chrome trace of Lance's internal spans, set ``LANCE_TRACING=debug``
before starting the process (it is read once at import) and pass
``--trace-file``.

Benchmark on a real dataset path. A shallow clone of a dataset can hide the
direct-I/O read hook.

Example:
    LANCE_CUVS_BACKEND=cu12-local LANCE_LOG=info \\
    python tools/run_create_index.py --dataset /path/to/dataset.lance \\
        --accelerator cuvs --metric cosine --num-sub-vectors 256 \\
        --num-partitions 3755 --sample-rate 256 --cuvs-direct-io \\
        --merge-write-pipeline-depth 8
"""

import argparse
import ctypes
import resource
import time

import lance


class StageTimer:
    """A ``create_index`` progress callback that prints each stage's wall time.

    Lance reports ``start`` and ``complete`` events per stage (for IVF_PQ:
    ``train_ivf``, ``train_quantizer``, ``shuffle``, ``merge_partitions``).
    With ``accelerator="cuvs"`` the backend trains before Lance's own stages
    run, so ``train_ivf`` and ``train_quantizer`` are near zero there; the
    backend logs its own ``phase ...`` lines with ``LANCE_LOG=info``.
    """

    def __init__(self) -> None:
        self._starts: dict[str, float] = {}

    def __call__(self, event) -> None:
        if event.event == "start":
            self._starts[event.stage] = time.perf_counter()
        elif event.event == "complete":
            start = self._starts.pop(event.stage, None)
            if start is not None:
                print(
                    f"phase {event.stage} (lance): {time.perf_counter() - start:.3f}s",
                    flush=True,
                )


def warm_up_cuda_context() -> float:
    """Create the CUDA primary context on device 0 and return the seconds taken.

    The selected backend is loaded first, so that the CUDA runtime it links
    (``libcudart.so.12`` for ``cu12``, ``.13`` for the CUDA 13 local build) is
    mapped. ``cudaFree(0)`` then creates the context through that library.
    """
    start = time.perf_counter()
    import lance_cuvs

    lance_cuvs._backend()
    with open("/proc/self/maps") as maps:
        cudart_paths = sorted(
            {
                line.split()[-1]
                for line in maps
                if "libcudart.so" in line and line.split()[-1].startswith("/")
            }
        )
    if not cudart_paths:
        raise SystemExit(
            "CUDA warm-up: the backend did not map a libcudart; "
            "rerun with --no-cuda-warmup to skip it"
        )
    try:
        cudart = ctypes.CDLL(cudart_paths[0])
    except OSError as error:
        raise SystemExit(
            f"CUDA warm-up: could not load {cudart_paths[0]} ({error}); "
            "rerun with --no-cuda-warmup to skip it"
        )
    status = cudart.cudaFree(ctypes.c_void_p(0))
    if status != 0:
        raise SystemExit(f"CUDA warm-up: cudaFree(0) failed with cudaError {status}")
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--column", type=str, default="vector")
    parser.add_argument("--index-type", type=str, default="IVF_PQ")
    parser.add_argument("--metric", type=str, default="l2")
    parser.add_argument(
        "--accelerator",
        type=str,
        default=None,
        help="'cuvs' for the lance-cuvs GPU backend, omit for the CPU path",
    )
    parser.add_argument("--num-partitions", type=int, default=None)
    parser.add_argument(
        "--target-partition-size",
        type=int,
        default=None,
        help="rows per IVF partition; lance derives num_partitions from it "
        "(num_partitions wins if both are given)",
    )
    parser.add_argument("--num-sub-vectors", type=int, default=128)
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="training rows per IVF partition (lance default 256); the cuVS "
        "path trains on num_partitions * sample_rate rows",
    )
    parser.add_argument("--num-bits", type=int, default=8)
    parser.add_argument(
        "--merge-write-pipeline-depth",
        type=int,
        default=None,
        help="create_index(merge_write_pipeline_depth=N): storage batches whose "
        "page writes the merge step may leave pending (lance default 0)",
    )
    parser.add_argument(
        "--cuvs-batch-size",
        type=int,
        default=None,
        help="create_index(cuvs_batch_size=N): rows per encoding batch with "
        "accelerator=cuvs (default 131072)",
    )
    parser.add_argument(
        "--cuvs-bucket-buffer-rows",
        type=int,
        default=None,
        help="create_index(cuvs_bucket_buffer_rows=N): rows staged per bucket by "
        "the artifact writer with accelerator=cuvs (default: the writer's "
        "32768); larger values give the merge fewer, larger ranges to read at "
        "the cost of staging memory",
    )
    parser.add_argument(
        "--cuvs-direct-io",
        action="store_true",
        help="create_index(cuvs_direct_io=True): read the dataset with O_DIRECT "
        "(accelerator=cuvs only; needed for the Lance read hook)",
    )
    parser.add_argument(
        "--storage-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="lance.dataset(storage_options={KEY: VALUE}); repeat for several. "
        "The dataset's storage options also reach the cuVS backend and the "
        "merge, e.g. --storage-option local_writer_thread=true",
    )
    parser.add_argument(
        "--no-stage-times",
        action="store_true",
        help="Do not print Lance's per-stage times (phase <stage> (lance): ...)",
    )
    parser.add_argument(
        "--no-replace",
        action="store_true",
        help=(
            "Fail if an index already exists on this dataset (Lance's own "
            "default). Without this flag, an existing index is replaced, the "
            "sensible default for a repeatable script re-run on one dataset."
        ),
    )
    parser.add_argument(
        "--trace-file",
        type=str,
        default=None,
        help=(
            "If set, write a Chrome-trace JSON of Lance's internal spans here. "
            "Requires LANCE_TRACING to also be set in the environment before "
            "this process starts (it is read once at import time)."
        ),
    )
    parser.add_argument(
        "--no-cuda-warmup",
        action="store_true",
        help=(
            "Skip creating the CUDA context before the timed create_index call "
            "(accelerator=cuvs only). By default it is created first, so the "
            "one-time context setup is reported separately instead of being "
            "charged to create_index."
        ),
    )
    args = parser.parse_args()

    if args.accelerator != "cuvs":
        for name in (
            "cuvs_batch_size",
            "cuvs_bucket_buffer_rows",
            "cuvs_direct_io",
        ):
            if getattr(args, name):
                parser.error(f"--{name.replace('_', '-')} needs --accelerator cuvs")

    trace_guard = None
    if args.trace_file:
        import os

        from lance.tracing import trace_to_chrome

        if not os.environ.get("LANCE_TRACING"):
            print(
                "WARNING: --trace-file was given but LANCE_TRACING is not set in "
                "the environment. Tracing level defaults to 'info', which may "
                "miss the spans you want. Re-run with LANCE_TRACING=debug set "
                "before this process starts."
            )
        print(f"tracing enabled, writing to {args.trace_file}")
        trace_guard = trace_to_chrome(file=args.trace_file)

    storage_options = {}
    for item in args.storage_option:
        key, sep, value = item.partition("=")
        if not sep or not key:
            parser.error(f"--storage-option needs KEY=VALUE, got {item!r}")
        storage_options[key] = value

    print(f"opening dataset: {args.dataset}")
    if storage_options:
        print(f"storage options: {storage_options}")
    ds = lance.dataset(args.dataset, storage_options=storage_options or None)
    print(f"row count: {ds.count_rows()}")
    print(f"schema: {ds.schema}")

    kwargs = dict(
        index_type=args.index_type,
        metric=args.metric,
        num_sub_vectors=args.num_sub_vectors,
        num_bits=args.num_bits,
        replace=not args.no_replace,
    )
    if args.accelerator:
        kwargs["accelerator"] = args.accelerator
    if args.num_partitions is not None:
        kwargs["num_partitions"] = args.num_partitions
    if args.target_partition_size is not None:
        kwargs["target_partition_size"] = args.target_partition_size
    if args.sample_rate is not None:
        kwargs["sample_rate"] = args.sample_rate
    if args.merge_write_pipeline_depth is not None:
        kwargs["merge_write_pipeline_depth"] = args.merge_write_pipeline_depth
    if args.cuvs_batch_size is not None:
        kwargs["cuvs_batch_size"] = args.cuvs_batch_size
    if args.cuvs_bucket_buffer_rows is not None:
        kwargs["cuvs_bucket_buffer_rows"] = args.cuvs_bucket_buffer_rows
    if args.cuvs_direct_io:
        kwargs["cuvs_direct_io"] = True

    if args.accelerator == "cuvs" and not args.no_cuda_warmup:
        seconds = warm_up_cuda_context()
        print(f"CUDA warm-up (context creation, untimed): {seconds:.2f}s")

    print(f"create_index kwargs: {kwargs}")
    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    start = time.perf_counter()
    if not args.no_stage_times:
        kwargs["progress_callback"] = StageTimer()
    ds.create_index(args.column, **kwargs)
    elapsed = time.perf_counter() - start
    usage = resource.getrusage(resource.RUSAGE_SELF)

    print(f"\ncreate_index wall time: {elapsed:.2f}s")
    print(
        f"process during create_index: user {usage.ru_utime - usage_before.ru_utime:.1f}s, "
        f"system {usage.ru_stime - usage_before.ru_stime:.1f}s, "
        f"minor page faults {usage.ru_minflt - usage_before.ru_minflt}, "
        f"major {usage.ru_majflt - usage_before.ru_majflt}, max RSS {usage.ru_maxrss / 1048576:.1f} GiB"
    )
    print(f"accelerator: {args.accelerator or 'none (CPU path)'}")

    if trace_guard is not None:
        trace_guard.finish_tracing()
        print(f"trace written to {args.trace_file}")


if __name__ == "__main__":
    main()
