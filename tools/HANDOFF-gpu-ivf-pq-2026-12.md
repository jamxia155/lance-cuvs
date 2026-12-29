# Handoff (2026-12-21): GPU IVF_PQ build with lance + lance-cuvs + cuVS dev trees

Written for a session with no project memory on a different node. Everything here was
observed on one H100 node; items marked UNVERIFIED were not checked.

## 1. Goal

Reproduce, with current upstream-based dev trees, an old prototype run that built an
IVF_PQ index on a 1B-row, 2048-dim float32 dataset in 901 s (32768 partitions, cosine,
256 sub-vectors, 8 bits, sample rate 256, H200 node; CPU baseline 5720 s). The prototype
used lance/lance-cuvs/cuVS branches that were later split into upstream PRs. This session
refreshed the dev trees on current upstream and measured a 15M-row dataset.
Nothing is filed on GitHub as a PR; the work is on personal forks (section 3).

## 2. Machine requirements

- Linux (Ubuntu 24.04), root in a container, one NVIDIA GPU of sm_90 (H100/H200). The cuVS
  build in section 4 uses `--gpu-arch="90-real"`; other GPUs need another arch.
- CUDA 13.4 toolchain (comes from a conda env, section 4) and a driver that supports it.
- About 250 GiB RAM (a 24 GiB pinned host pool is used), a fast local disk with about 300
  GB free for a 119 GB dataset copy plus the index. Use a local path, not NFS, for runs.
- No python3 on the original system; maturin/uv/conda provide Python 3.12 in a venv.

## 3. Source (all pushed; nothing here needs the original NFS)

Required directory layout: the Rust crate `cuvs_local` uses path dependencies on sibling
directories, so clone into one parent directory ($ROOT) with these exact names:

| dir under $ROOT | repo | branch | commit |
|---|---|---|---|
| `lance-dev` | github.com/lance-format/lance (also jamxia155/lance) | `dev/refresh-2026-12` | `d4225fa9c` (= upstream main on 2026-12-29; contains #12976 allocator hooks, #13050 `merge_write_pipeline_depth`, #11835 deferred writes, #13594 FullZip reuse of direct-read buffers, #13645 `MAX_READ_PADDING` = 12 KiB, #13954 `with_bucket_buffer_rows`, #14031 `local_writer_thread` storage option, #14112 `cuvs_bucket_buffer_rows`; see section 11) |
| `lance-cuvs-dev` | github.com/jamxia155/lance-cuvs | `dev/refresh-on-lance-cuvs-pr12-2026-12` | branch tip (this file is `tools/HANDOFF-gpu-ivf-pq-2026-12.md` on it; rebased 2026-12-29 onto lance-format/lance-cuvs main `14228023c` = PR #13, which includes PR #12; 16 dev-only commits, all `cuvs_local`/`tools`, never for upstream) |
| `cuvs-lance-local` | github.com/jamxia155/cuvs | `lance-integration-main-3144-3212-3148` | `59cfdc117` (NVIDIA/cuvs main + PRs #3144 at head `aeaa53c3c` (the CCCL pinned-pool-handle API), #3148, #3183, #3191, #3212, #3216, #3218, merged locally) |

Notes:
- `lance-cuvs-dev` has a commit `TEMPORARY: cuvs_local: LANCE_CUVS_ENCODE_BACKEND ...`: env
  knobs in `cuvs_local` are temporary and must become real options before any upstreaming.
- The cuVS PRs are open drafts on NVIDIA/cuvs; this branch is a local integration of them.
  PR #3117 is superseded: ignore it.
- The three cuVS-side facts that matter: C struct `cuvsIvfPqIndexParams` is 80 bytes in the
  merged tree (assignment fields at 56-72, `encode_backend` at 72); serialization version 6.
- Uncommitted instrumentation (raw-scan counters in `backend.rs`/`lance_hooks.rs`) was NOT
  pushed and is not needed.
- The old build-all.sh/env-local.sh helper scripts and SETUP.md are not in any repo; section 4 reproduces what they do.

## 4. Build (order matters; pylance LAST)

Run as root in the container; `export HOME=/root` for builds (the toolchain lives there).

1. Toolchain: `apt install -y git gh` (and build essentials), Rust via rustup, `cargo
   install just`, `uv`, Miniconda at `$ROOT/miniconda3`.
2. Conda env `cuvs-cu134` from
   `$ROOT/cuvs-lance-local/conda/environments/all_cuda-134_arch-x86_64.yaml`
   (`conda env create --name cuvs-cu134 -f <yaml>`; accept the conda TOS first).
3. cuVS (inside `conda activate cuvs-cu134`), from `$ROOT/cuvs-lance-local`:
   ```
   export INSTALL_PREFIX=$PWD/install PARALLEL_LEVEL=$(nproc)
   ./build.sh libcuvs --gpu-arch="90-real" \
     --cmake-args="\"-Drtcx_DIR=rtcx_DIR-NOTFOUND -DCMAKE_FIND_NO_INSTALL_PREFIX=ON\""
   cp -f cpp/build/_deps/rmm-build/librmm.so install/lib/
   ```
   The rmm copy is required (cuVS main pins a newer rmm than the conda env). Grep the log
   for `CMake Error`. A rebuild after an earlier install may need `zstd_DIR` in
   `cpp/build/CMakeCache.txt` pointed at `install/lib/cmake/zstd`.
4. Python env: create a venv (`$ROOT/shared-venv`, Python 3.12), then from `lance-cuvs-dev`:
   `uv sync --group dev --active --inexact`. (This installs a PyPI pylance; step 6 replaces it.)
5. `cuvs_local` backend (maturin develop in `lance-cuvs-dev/backends/cuvs_local`), with the
   cuVS install visible to CMake: `CMAKE_PREFIX_PATH=$ROOT/cuvs-lance-local/install`,
   `cuvs_DIR` likewise, `CUVS_LOCAL_INSTALL_PREFIX=$ROOT/cuvs-lance-local/install`,
   cmake on PATH, `CARGO_TARGET_DIR` under /tmp (not NFS). About 5-6 min.
6. pylance from `lance-dev/python`: `maturin develop --release` with
   `CARGO_TARGET_DIR=/tmp/lance-target CARGO_PROFILE_RELEASE_INCREMENTAL=true
   RUSTFLAGS="-C target-cpu=x86-64-v2"` and `env -u CONDA_PREFIX`. It took 8 min here.
   If you skip it, `create_index` will not know `merge_write_pipeline_depth`.
7. Check: the venv's `import lance` must come from `lance-dev/python/python/lance`, and the
   backend must map `cuvs-lance-local/install/lib/libcuvs.so` / `libcuvs_c.so`.

## 5. Running the cuVS-local backend

Select the backend with `LANCE_CUVS_BACKEND=cu12-local`. At run time preload, in this
order: `$ROOT/cuvs-lance-local/install/lib/librmm.so`, then the conda env's
`libssl.so.3` and `libcrypto.so.3` (`$ROOT/miniconda3/envs/cuvs-cu134/lib/`). Without the
rmm preload the import fails with `undefined symbol: _ZN3rmm9_RMM_27_223available_device_memoryEv`.
The run was `LD_PRELOAD="<conda libssl> <conda libcrypto> <install rmm>" ... python x.py`.

Pass `accelerator="cuvs"` to `LanceDataset.create_index`. Python kwargs that matter:
`cuvs_direct_io=True` (O_DIRECT reads; required for the read hook), `cuvs_batch_size`
(default 131072 rows), `merge_write_pipeline_depth` (default 0; deferred merge writes),
`cuvs_bucket_buffer_rows` (rows staged per artifact bucket; default is the writer's 32768;
larger values give the merge fewer, larger ranges to read at the cost of staging memory;
lance PR #14112, merged, so `lance-dev` has it; the `cuvs_local` backend takes
`bucket_buffer_rows` in `build_ivf_pq_artifact`, mirroring lance-cuvs #13 for `cuvs_26_02`).

Environment of the 15M runs (the 1B best run's set is in section 7):
```
GLIBC_TUNABLES=glibc.malloc.hugetlb=1   LANCE_LOG=info
LANCE_CUVS_LANCE_HOOKS=read,decode      LANCE_CUVS_PINNED_POOL_GIB=24
LANCE_CUVS_ENCODE_BACKEND=tensor3       LANCE_CUVS_RMM_POOL=90,90
LANCE_IO_THREADS=32
```
(`LANCE_CUVS_PREPARE_WORKERS` and `..._SCAN_FRAGMENT_READAHEAD` were set to 8 and 64 but are
not read by the dev `cuvs_local` backend: I found no reference to them.)
Other `cuvs_local` knobs: `LANCE_CUVS_ASSIGNMENT=exhaustive|ivf` (+ `_N_LISTS`, `_N_PROBES`,
`_KMEANS_N_ITERS`), `LANCE_CUVS_ENCODE_BACKEND=baseline|simt|tensor|tensor3` (`tensor*`
need pq_len = dim/num_sub_vectors in {8,16,24,32}; `simt` needs 1..32).
`LANCE_CUVS_PINNED_POOL_GIB` is required by the hooks; hooks need a lance tree with #12976.

Use the committed harness `tools/run_create_index.py` in `lance-cuvs-dev` (it has `--cuvs-direct-io`, `--merge-write-pipeline-depth`, `--cuvs-batch-size`, `--cuvs-bucket-buffer-rows`, `--storage-option`, `--no-cuda-warmup`; verified: 15M, depth 8, 67.58 s, same hook counts), e.g.
`LANCE_CUVS_BACKEND=cu12-local LANCE_LOG=info python tools/run_create_index.py --dataset <real copy> --accelerator cuvs --metric cosine --num-sub-vectors 256 --num-partitions 3755 --sample-rate 256 --cuvs-direct-io --merge-write-pipeline-depth 8`.
The equivalent inline version:
```python
import lance, ctypes, lance_cuvs, time
ds = lance.dataset("/path/to/real/copy.lance")        # NOT a shallow clone
lance_cuvs._backend()
# create the CUDA context before timing: load libcudart from /proc/self/maps, call cudaFree(0)
t = time.perf_counter()
ds.create_index("vector", index_type="IVF_PQ", metric="cosine", num_sub_vectors=256,
    num_bits=8, num_partitions=3755, sample_rate=256, replace=True, accelerator="cuvs",
    cuvs_direct_io=True, merge_write_pipeline_depth=0)   # or 8
print(time.perf_counter() - t)
```
Look for these log lines: `cuVS transform staged N batches in place and M by copy` and
`Lance loans: R read, D decode, X declined`.

## 6. Results so far (15.4M rows, one run each, H100)

Dataset: 15,380,795 rows, 16 fragments of 1M rows, 2048-dim f32, data file format v2.0
(256 byte-sized pages of about 31 MiB per fragment). It lived at
`datasets/coyo-ve-qwen3vl-2048/base.lance` (119 GB, internal; not available elsewhere). If
you do not have it, a synthetic dataset with the same shape (2048-dim random f32 vectors,
`data_storage_version="2.0"`, 1M rows per fragment) tests the same code paths; times would
not be comparable. Copy datasets byte-for-byte to a local disk (`cp -r`, about 355 MB/s).

| run | create_index | hooks |
|---|---|---|
| depth 0 | 69.43 s | 123 batches staged in place, 0 by copy; loans 3996 read / 123 decode / 0 declined |
| depth 8 | 66.23 s | identical |

What the times include: the CUDA context is created BEFORE the timer (cudaFree(0) on the
backend's libcudart, as `run_create_index.py` does by default; its `--no-cuda-warmup` flag
skips this, and GPU measurements taken before the warm-up existed were made that way, so
the context cost, about 14 CPU-s per the script's comments, lands inside their timings. The CPU
baseline (5720 s) used the same script with no `--accelerator` plus `--no-cuda-warmup`, which
is a no-op there: a CPU run creates no CUDA context).
The timed `create_index` still includes the 24 GiB pinned-pool allocation, the 90 GiB RMM
pool and cuVS kernel loading; I did not measure how much of the 69 s that is. Compare only
runs that treat the warm-up the same way.

Conclusions and cautions:
- Both `merge_write_pipeline_depth` values work; 3 s difference is one sample each and is
  probably noise at this size (3755 partitions). I did not compare the resulting indexes,
  or measure memory.
- Per-phase times now exist: `tools/run_create_index.py` prints Lance's `phase <stage> (lance): Xs`
  lines, and `cuvs_local` logs `phase train_ivf+train_quantizer ...` (with the `cuvsIvfPqBuild`
  share), `cuVS train sample time` and `phase shuffle ...` at `LANCE_LOG=info`. One depth-0 run on
  the 15M copy on a container-local disk (not the 8-drive array): wall 68.68 s = train 21.59 s
  (sample 2.69 s, cuvsIvfPqBuild 3.81 s, so about 15 s is other setup in that phase, not
  separated yet) + shuffle 42.96 s + lance merge_partitions 3.59 s. The old prototype on the
  array had train 9.0 s, shuffle 16.6 s, merge 6.1 s (31-33 s total), so compare only on the
  same disk. The old merge-phase breakdown (`take_s` etc.) is not ported.
- **Benchmark on a real dataset path, not a shallow clone.** A shallow clone of the same data
  gave 0 read loans (123 decode loans); the real copy gave 3996. Likely cause is that the
  clone's data files come through a base path; this was not isolated.
- File format v2.0 vs v2.1 does not change whether the hooks fire. With v2.1 and a batch
  smaller than a page (roughly cuvs_batch_size below the rows per page), lance copies the batch
  inside a single page; that does not occur at the default batch size here.
- Earlier 500k-row real copies (256 partitions) also gave 4/0 staged and 130 read loans.

## 7. Old best 1B run (901.32 s) and what is still missing

Old command environment (prototype branches; most knobs no longer exist as env vars):
```
GLIBC_TUNABLES=glibc.malloc.hugetlb=1 LANCE_CUVS_TRANSFORM_OVERLAP=1 LANCE_CUVS_REGISTRATION_CACHE=0
LANCE_CUVS_DIRECT_IO=1 LANCE_CUVS_SCAN_WINDOW_GIB=8 LANCE_CUVS_PREPARE_WORKERS=8
LANCE_IS_FINITE_THREADS=32 LANCE_IO_THREADS=32 LANCE_CUVS_SCAN_FRAGMENT_READAHEAD=64
LANCE_CUVS_RMM_POOL=90,90 LANCE_CUVS_TOP1NN_BACKEND=unfused LANCE_CUVS_ASSIGN=grouped
LANCE_CUVS_PQ_ENCODE_BACKEND=tensor3 LANCE_CUVS_BATCH_POOL_GIB=16 LANCE_CUVS_BATCH_SLOT_MIB=1024
LANCE_PARTITION_ARTIFACT_FLUSH_WORKERS=8 LANCE_MERGE_WRITE_PIPELINE=8
python run_create_index.py --dataset coyo-1b.lance --accelerator cuvs --metric cosine \
  --num-sub-vectors 256 --num-bits 8 --num-partitions 32768 --sample-rate 256
```
Phases then: train 65 s, shuffle 426 s (scan-bound, about 21 GB/s from a 5-drive array),
merge 409 s (partition reads, consumer waited 274 s). The merge step went 567 s -> 409 s
with the write pipeline; the shuffle 781 s -> 410 s with parallel flush.

Mapping to the dev trees:
- Upstream in lance main (and in `lance-dev`): `file+direct://` + whole-page reads
  (#11901), `cuvs_direct_io` (#12797/#12827), deferred writes (#11835), the
  `merge_write_pipeline_depth` kwarg replacing `LANCE_MERGE_WRITE_PIPELINE` (#13050),
  sampling skip + parallel is_finite (#12001), allocator hooks (#12976), artifact flush
  workers (default 8). `LANCE_IS_FINITE_THREADS` no longer exists (rayon pool now).
- cuVS side: `LANCE_CUVS_PQ_ENCODE_BACKEND=tensor3` is now `LANCE_CUVS_ENCODE_BACKEND=tensor3`
  (PRs #3216, #3218). The old batch pool is replaced by `LANCE_CUVS_PINNED_POOL_GIB` plus
  the hooks (not tested beyond 24 GiB at 15M).
- **Missing**: grouped coarse assignment (`LANCE_CUVS_ASSIGN=grouped`, a grouped-GEMM
  assignment; the open cuVS assignment stack #3183/#3191/#3212 is a different algorithm) and
  the `unfused` top-1 NN training backend. These are the largest gaps; the old shuffle went
  781 s -> 410 s partly because of them. Also not compared: the old prepare-worker /
  scan-readahead / scan-window behavior in `cuvs_local`.
- Lance-side differences found by a read-only comparison against the old best commit
  `f71fb4a02` (a model-generated report; not re-verified): tiled PQ transpose exists only
  for aarch64 upstream; lance's own builder scan is no longer unordered
  (`scan_in_order(false)`, unordered worker with backpressure). The second probably does not
  affect the cuVS path (shuffle scan runs in the backend). Merge-read window planning and
  artifact I/O capacity are upstream in a grouped form.

## 8. Suggested next steps

1. If a 1B dataset (`coyo-1b.lance`) is reachable, run depth 0 vs 8 with the section 5
   environment on a real path, with peak-RSS monitoring (iostat and `top -H` were standard).
2. Decide how to replace grouped assignment: port it, or first measure the new
   `LANCE_CUVS_ASSIGNMENT=ivf` vs `exhaustive` at 15M.
3. Confirm unverified items: PQ transpose tiling on x86 and unordered scan relevance.
4. Update docs for the depth kwarg (not yet written anywhere).
5. Ask the user before pushing anything else or opening/commenting on any PR.

## 9. Gotchas

- `run_local`-style preload of librmm is mandatory (section 5).
- A pinned pool of 24 GiB worked; much smaller pools make the read/decode hooks decline.
- Fresh containers lose `/tmp`, `/root`, CARGO_TARGET_DIR and any local dataset copy.
- `cargo`/`cmake` builds need cmake on PATH and `CARGO_TARGET_DIR` off NFS.
- NFS home with root squash: use `umask 000` when writing shared files.
- Do not modify the `cuvs_26_02` backend (the published-cuVS backend); only `cuvs_local`.
- The user's rules: no pushing/PRs/comments without explicit approval; nothing user-specific
  (name, email) in external requests; commit author for work is James Xia.

## 10. Update 2026-12-23 (cuVS #3144 CCCL pool, lance #13594/#13645)

- **Pinned pool API changed.** cuVS #3144 now exposes handles: `cuvsPinnedMemoryPoolCreate/Alloc/Free/Destroy`
  and `cuvsResourcesSetPinnedMemoryPool` (the old process-wide `cuvsRMMPinnedHostPoolEnable` is gone).
  `cuvs_local` creates the pool once from `LANCE_CUVS_PINNED_POOL_GIB` (same `max` / `initial,max` syntax),
  allocates pinned buffers and Lance loans from it, attaches it to the training resources, and logs
  `cuVS pinned host pool created: initial .. B, max .. B, in X.XXXs`. The pool has no device affinity.
  Exhaustion still returns an error (loans are declined, Lance falls back to the heap).
- **Pool creation is faster** (microbench, pre-allocating 1 GiB blocks, one process per config, this H100 node): initial 8 GiB
  3.0 s old -> 0.8-1.4 s new; 24 GiB 8.3 s old -> 2.4-4.1 s new; growing past the initial size no longer
  stalls (old: one allocation took about 4 s). Plain `cudaHostAlloc` is about 0.64 s per GiB.
- **Read loans report their capacity** (`PoolBuf::with_capacity`), so Lance can keep a direct read as a
  FullZip page without copying it (v2.1+ files only; the COYO dataset is v2.0 until you rewrite it).
  The pool only guarantees 256-byte alignment (measured: blocks are 512-byte multiples, 4 KiB-aligned
  only while every request is a multiple of 4096), so a loan carries up to 4 KiB of tail slack;
  lance #13645 raised the reuse bound to 12 KiB to cover exactly that. Needs lance with #13645.
- **15M runs, same H100 node** (`LANCE_CUVS_PINNED_POOL_GIB=0,32`, hooks read+decode, depth 8, v2.0 and a
  v2.2 rewrite of the same data): 54-55 s wall for both formats and 24 GiB (56.4 s) alike; train phase
  7-9 s (was 21.6 s with the old pool), shuffle 43.5-44.2 s, lance merge 2.6-3.5 s. Staged 123 in place / 0 by copy;
  loans 3996 read (v2.0) or 1892 read (v2.2), 123 decode, 0 declined. The shuffle moves about 126 GB in
  44 s (about 3 GB/s), so the 15M shuffle is limited by something other than the read copy or the disk.
- Known remaining: the 1B shuffle slowdown (shuffle 707 s vs 458 s best, GPU about 50% busy) is not
  investigated; candidates are listed in the earlier notes (prepare workers, scan readahead, append queue).
- Build gotchas seen today: set `CUVS_DIR` etc. BEFORE sourcing `env-local.sh` (else `CUVS_INSTALL`
  points at the old `cuvs/install`); after moving `lance-dev` run `cargo metadata` in
  `backends/cuvs_local` to refresh `Cargo.lock` (the build uses `--locked`); standalone C and Rust
  cuVS tests need `LD_PRELOAD=<install>/lib/librmm.so`, `CMAKE_PREFIX_PATH=<install>` and
  `LIBRARY_PATH=/usr/local/cuda-13.4/lib64`.

## 11. Update 2026-12-29 (lance #13954/#14031/#14112, lance-cuvs #13, fresh container)

- **`lance-dev` has no dev-only commits left.** `dev/refresh-2026-12` is plain upstream main (`d4225fa9c`). Merged since
  section 10: `with_bucket_buffer_rows` (#13954), the dedicated-thread `LocalWriter` sink (#14031), and the
  `cuvs_bucket_buffer_rows` kwarg (#14112).
- **lance-cuvs dev branch rebased** onto main `14228023c` (lance-cuvs #13). #12 (`file+direct` registry, no `direct_io`
  flag) was already mirrored in `cuvs_local`. #13 is now mirrored too: `bucket_buffer_rows` in `build_ivf_pq_artifact`,
  plus the `StorageRegistry` / `lance_io::storage` rename that `python.rs` needs against current Lance. The harness has
  `--cuvs-bucket-buffer-rows`. The `LANCE_PARTITION_ARTIFACT_BUCKET_BUFFER_ROWS` TEMP env knob is not on this branch.
- **`local_writer_thread` is a storage option, not an env var.** In merged #14031 it is read from the dataset's storage
  options (`{"local_writer_thread": "true"}`, key matched case-insensitively). `grep` finds no `LANCE_LOCAL_WRITER_THREAD`
  or `LANCE_LOCAL_WRITER_POOL_MIB` in `lance-dev` at `d4225fa9c`; an earlier PR iteration used env vars. A run that only
  sets the env var against this tree would not enable the writer thread. Use
  `tools/run_create_index.py --storage-option local_writer_thread=true` (repeatable `KEY=VALUE`, passed to
  `lance.dataset(storage_options=...)`; an invalid value fails at dataset open). Checked 2026-12-29 on the H100 with
  `accelerator="cuvs"` (`cuvs_local`, 6M x 128, 1024 partitions): with the flag up to 75 `lance-local-writer` threads were
  alive during `create_index`, without it none; which stage (artifact buckets or merge) owns them was not distinguished,
  and the 4 s runs say nothing about speed.
- **`hugetlb` differs between runs.** Section 5's environment has `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`. The 1B CPU run on
  the 64-core / 2x H100 NVL / 8x NVMe node overrode it to 0 in its script copy. Compare runs only with the same value.
- **Building in a container without `/usr/bin/python3.12`.** `shared-venv/bin/python` is a symlink to it, so the venv
  is unusable there. What worked: `conda create -p /tmp/py312 -c conda-forge python=3.12 pyarrow numpy pytest pip`, then
  `maturin build --release --auditwheel skip -i /tmp/py312/bin/python -o <wheels>` for `backends/cuvs_local` (9.5 min, env as
  in step 5 plus `LIBRARY_PATH=/usr/local/cuda/lib64`, `LIBCLANG_PATH` and
  `BINDGEN_EXTRA_CLANG_ARGS=-I/usr/lib/gcc/x86_64-linux-gnu/13/include`) and for `lance-dev/python` (30 min clean build), then
  `pip install` both wheels. `lance-io`/`lance` need `PROTOC`; with none installed, build one from a scratch crate depending on
  `protobuf-src =2.1.1` and point `PROTOC` / `PROTOC_INCLUDE` at its `out/` dir. Run tests with
  `LANCE_CUVS_BACKEND=cu12-local`, `LD_PRELOAD=<install>/lib/librmm.so <conda>/lib/libssl.so.3 <conda>/lib/libcrypto.so.3`,
  `LD_LIBRARY_PATH=<install>/lib:<conda>/lib:/usr/local/cuda/lib64` and `PYTHONPATH=python`.
- **Verified 2026-12-29** (H100, `lance-dev` `d4225fa9c`, `cuvs_local` at the dev tip plus the uncommitted TEMP histogram):
  `cargo check --features python --all-targets` and `clippy -D warnings -A deprecated` pass; `pytest tests` gives 14 passed
  (7 in `test_smoke.py`, including the bucket-buffer test).
