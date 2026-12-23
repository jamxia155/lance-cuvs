// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lance's allocator hooks (lance #12976) backed by the cuVS pinned host pool.
//!
//! With `LANCE_CUVS_LANCE_HOOKS` set, Lance reads `file+direct://` pages and
//! assembles decoded `FixedSizeList<Float32>` batches in pool memory. A batch that
//! lies inside such a loan is already pinned, so [`crate::backend`] hands it to the
//! H2D copy as it is instead of copying it into a pinned staging buffer first.

use crate::cuda::{pinned_alloc, pinned_free, pinned_pool_from_env};
use lance_core::{Error, Result};
use lance_encoding::output_pool::{DecodeOutputAllocator, OutputBuf, set_decode_output_allocator};
use lance_io::buffer_pool::{DirectBufAllocator, PoolBuf, set_direct_buf_allocator};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Direct reads need 4096. The decode hook needs 64, which 4096 also satisfies.
const ALIGN: usize = 4096;

/// Gives a loan back to the pool; called exactly once.
type Release = Box<dyn FnOnce() + Send + Sync>;

/// Live loans as `start -> end` byte addresses, so a batch can be recognised as
/// pinned wherever it ends up (slices of a loan keep pointing inside it).
static LIVE: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

static STAGED_IN_PLACE: AtomicU64 = AtomicU64::new(0);
static STAGED_BY_COPY: AtomicU64 = AtomicU64::new(0);
/// Loans handed to Lance per hook (`read`, `decode`) and requests the pool declined.
static READ_LOANS: AtomicU64 = AtomicU64::new(0);
static DECODE_LOANS: AtomicU64 = AtomicU64::new(0);
static DECLINED: AtomicU64 = AtomicU64::new(0);

fn live() -> std::sync::MutexGuard<'static, BTreeMap<usize, usize>> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

/// A pool loan of `len` bytes aligned to [`ALIGN`], or `None` when the pool cannot
/// supply it (cuVS fails the allocation when the pool is exhausted), so Lance falls
/// back to the heap. Also returns the capacity: the bytes the pool block holds from the
/// aligned start, which exceed `len` by the slack left by the alignment.
fn loan(len: usize, counter: &AtomicU64) -> Option<(NonNull<u8>, usize, Release)> {
    let total = len.checked_add(ALIGN)?;
    let pool = pinned_pool_from_env().ok().flatten();
    let Ok(raw) = pinned_alloc(pool, total, "allocate a pinned loan for Lance") else {
        DECLINED.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    counter.fetch_add(1, Ordering::Relaxed);
    let base = raw as usize;
    let start = base.next_multiple_of(ALIGN);
    live().insert(start, start + len);
    let release = Box::new(move || {
        live().remove(&start);
        // The pool is never destroyed, so this is valid however late it runs.
        pinned_free(pool, base as *mut c_void, total);
    });
    Some((NonNull::new(start as *mut u8)?, base + total - start, release))
}

/// Whether `values` lies entirely inside a live pinned loan.
pub(crate) fn is_pinned(values: &[f32]) -> bool {
    let start = values.as_ptr() as usize;
    let end = start + std::mem::size_of_val(values);
    !values.is_empty()
        && live()
            .range(..=start)
            .next_back()
            .is_some_and(|(_, loan_end)| end <= *loan_end)
}

pub(crate) fn note_staged(in_place: bool) {
    let counter = if in_place {
        &STAGED_IN_PLACE
    } else {
        &STAGED_BY_COPY
    };
    counter.fetch_add(1, Ordering::Relaxed);
}

/// `(staged in place, staged by copy)` batch counts since the process started.
/// `(read loans, decode loans, declined requests)` since the process started.
pub(crate) fn loan_counts() -> (u64, u64, u64) {
    (
        READ_LOANS.load(Ordering::Relaxed),
        DECODE_LOANS.load(Ordering::Relaxed),
        DECLINED.load(Ordering::Relaxed),
    )
}

pub(crate) fn staged_counts() -> (u64, u64) {
    (
        STAGED_IN_PLACE.load(Ordering::Relaxed),
        STAGED_BY_COPY.load(Ordering::Relaxed),
    )
}

struct PinnedAllocator;

// SAFETY: `loan` returns 4096-aligned memory of at least `len` bytes that nothing else
// touches until `release` frees it. The cuVS pool is enabled once and never disabled,
// so the memory stays valid until `release` runs, including after the hook is
// uninstalled.
unsafe impl DirectBufAllocator for PinnedAllocator {
    fn alloc(&self, len: usize) -> Option<PoolBuf> {
        let (ptr, capacity, release) = loan(len, &READ_LOANS)?;
        // SAFETY: see the impl-level comment; `capacity` is what the block holds from `ptr`.
        // Reporting it lets Lance reuse a read as a FullZip page without a copy (lance #13594).
        Some(unsafe { PoolBuf::with_capacity(ptr, capacity, release) })
    }
}

// SAFETY: as for `DirectBufAllocator` above; 4096 also meets the 64-byte requirement.
unsafe impl DecodeOutputAllocator for PinnedAllocator {
    fn alloc(&self, len: usize) -> Option<OutputBuf> {
        let (ptr, _capacity, release) = loan(len, &DECODE_LOANS)?;
        // SAFETY: see the impl-level comment.
        Some(unsafe { OutputBuf::new(ptr, release) })
    }
}

/// Parses `LANCE_CUVS_LANCE_HOOKS`: a comma-separated subset of `read` and `decode`.
fn parse_hooks(config: &str) -> std::result::Result<(bool, bool), String> {
    let (mut read, mut decode) = (false, false);
    for hook in config.split(',').map(str::trim) {
        match hook {
            "read" => read = true,
            "decode" => decode = true,
            _ => {
                return Err(format!(
                    "invalid LANCE_CUVS_LANCE_HOOKS '{config}': expected read, decode or read,decode"
                ));
            }
        }
    }
    Ok((read, decode))
}

/// Installs Lance's allocator hooks over the cuVS pinned pool when
/// `LANCE_CUVS_LANCE_HOOKS` is set (`read`, `decode` or `read,decode`); unset, Lance
/// allocates as usual. Pinned memory stays opt-in, so this also requires
/// `LANCE_CUVS_PINNED_POOL_GIB`; the pool must cover every loan alive at once plus the
/// staging buffers, and a loan it cannot supply makes Lance use the heap instead.
/// Installed once per process, before the first Lance read of the transform stage.
pub(crate) fn install_from_env(_device: i32) -> Result<()> {
    static RESULT: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    RESULT
        .get_or_init(|| {
            let Ok(value) = std::env::var("LANCE_CUVS_LANCE_HOOKS") else {
                return Ok(());
            };
            let (read, decode) = parse_hooks(&value)?;
            if std::env::var_os("LANCE_CUVS_PINNED_POOL_GIB").is_none() {
                return Err(
                    "LANCE_CUVS_LANCE_HOOKS needs the pinned pool: set LANCE_CUVS_PINNED_POOL_GIB"
                        .to_owned(),
                );
            }
            pinned_pool_from_env().map_err(|error| error.to_string())?;
            if read {
                set_direct_buf_allocator(Some(Arc::new(PinnedAllocator)));
            }
            if decode {
                set_decode_output_allocator(Some(Arc::new(PinnedAllocator)));
            }
            log::info!("Lance allocator hooks installed over the pinned pool: {value}");
            Ok(())
        })
        .clone()
        .map_err(Error::invalid_input)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hooks_config_takes_read_decode_or_both() {
        assert_eq!(parse_hooks("read").unwrap(), (true, false));
        assert_eq!(parse_hooks("decode").unwrap(), (false, true));
        assert_eq!(parse_hooks("read, decode").unwrap(), (true, true));
    }

    #[test]
    fn hooks_config_rejects_anything_else() {
        for bad in ["", "all", "read,", "read;decode"] {
            assert!(parse_hooks(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn is_pinned_matches_slices_inside_a_live_loan_only() {
        let data = vec![0f32; 64];
        let start = data.as_ptr() as usize;
        let bytes = std::mem::size_of_val(data.as_slice());
        live().insert(start, start + bytes);
        assert!(is_pinned(&data));
        assert!(is_pinned(&data[8..16]));
        assert!(!is_pinned(&data[..0]));
        live().remove(&start);
        assert!(!is_pinned(&data));
    }
}
