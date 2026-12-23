// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::cast::AsArray;
use arrow_array::types::{Float16Type, Float32Type, Float64Type};
use arrow_array::{FixedSizeListArray, Float32Array};
use arrow_schema::DataType;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::{Error, Result};
use lance_linalg::distance::DistanceType;
use std::borrow::Cow;
use std::marker::PhantomData;
use std::ptr;
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::Instant;

use std::ffi::{CStr, c_char, c_uint, c_void};

type CudaEventHandle = *mut c_void;
type RawStream = cuvs_sys::cudaStream_t;

// cuvs-sys on cuVS main blocklists `cuda.*` from its bindings and declares
// only `cudaStream_t` and `cudaDataType_t` itself, so the cudart types and
// functions this backend needs are declared here.
type CudaError = c_uint;
const CUDA_SUCCESS: CudaError = 0;
type CudaMemcpyKind = c_uint;
/// `cudaMemcpyDefault`: direction inferred from the pointers (UVA).
const CUDA_MEMCPY_DEFAULT: CudaMemcpyKind = 4;

#[link(name = "cudart")]
unsafe extern "C" {
    fn cudaGetErrorName(error: CudaError) -> *const c_char;
    fn cudaGetDevice(device: *mut i32) -> CudaError;
    fn cudaSetDevice(device: i32) -> CudaError;
    fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: CudaMemcpyKind,
        stream: RawStream,
    ) -> CudaError;
    fn cudaMallocAsync(ptr: *mut *mut c_void, size: usize, stream: RawStream) -> CudaError;
    fn cudaFreeAsync(ptr: *mut c_void, stream: RawStream) -> CudaError;
    fn cudaMemcpy2DAsync(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
        kind: CudaMemcpyKind,
        stream: RawStream,
    ) -> CudaError;
    fn cudaStreamCreateWithFlags(stream: *mut RawStream, flags: u32) -> CudaError;
    fn cudaStreamDestroy(stream: RawStream) -> CudaError;
    fn cudaStreamSynchronize(stream: RawStream) -> CudaError;
    fn cudaStreamWaitEvent(stream: RawStream, event: CudaEventHandle, flags: u32) -> CudaError;
    fn cudaEventCreateWithFlags(event: *mut CudaEventHandle, flags: u32) -> CudaError;
    fn cudaEventDestroy(event: CudaEventHandle) -> CudaError;
    fn cudaEventRecord(event: CudaEventHandle, stream: RawStream) -> CudaError;
    fn cudaEventSynchronize(event: CudaEventHandle) -> CudaError;
}

/// Owns a `cuvsResources_t`. `cuvs::Resources` on cuVS main keeps its raw
/// handle private to the `cuvs` crate, and this backend calls the C API
/// directly, so it owns the handle itself.
pub(crate) struct Resources(pub(crate) cuvs_sys::cuvsResources_t);

impl Resources {
    pub(crate) fn new() -> Result<Self> {
        let mut handle: cuvs_sys::cuvsResources_t = 0;
        check_cuvs(
            unsafe { cuvs_sys::cuvsResourcesCreate(&mut handle) },
            "create cuVS resources",
        )?;
        Ok(Self(handle))
    }

    /// Makes cuVS's own pinned host allocations on these resources draw from the
    /// pinned pool (`LANCE_CUVS_PINNED_POOL_GIB`), which then also bounds them. A
    /// no-op without the variable.
    pub(crate) fn use_pinned_pool(&self) -> Result<()> {
        if let Some(pool) = pinned_pool_from_env()? {
            check_cuvs(
                unsafe { cuvs_sys::cuvsResourcesSetPinnedMemoryPool(self.0, pool) },
                "attach the pinned host pool to the cuVS resources",
            )?;
        }
        Ok(())
    }

    pub(crate) fn get_cuda_stream(&self) -> Result<RawStream> {
        let mut stream = ptr::null_mut();
        check_cuvs(
            unsafe { cuvs_sys::cuvsStreamGet(self.0, &mut stream) },
            "get cuVS resources CUDA stream",
        )?;
        Ok(stream)
    }

    pub(crate) fn set_cuda_stream(&self, stream: RawStream) -> Result<()> {
        check_cuvs(
            unsafe { cuvs_sys::cuvsStreamSet(self.0, stream) },
            "set cuVS resources CUDA stream",
        )
    }

    pub(crate) fn sync_stream(&self) -> Result<()> {
        check_cuvs(
            unsafe { cuvs_sys::cuvsStreamSync(self.0) },
            "sync cuVS resources CUDA stream",
        )
    }
}

impl Drop for Resources {
    fn drop(&mut self) {
        let _ = unsafe { cuvs_sys::cuvsResourcesDestroy(self.0) };
    }
}

pub(crate) fn current_device() -> Result<i32> {
    let mut device = 0;
    check_cuda(
        unsafe { cudaGetDevice(&mut device) },
        "get current CUDA device",
    )?;
    Ok(device)
}

pub(crate) struct DeviceGuard {
    previous: Option<i32>,
    _thread: PhantomData<*mut ()>,
}

impl DeviceGuard {
    pub(crate) fn select(device: i32) -> Result<Self> {
        let previous = current_device()?;
        let previous = if previous == device {
            None
        } else {
            check_cuda(unsafe { cudaSetDevice(device) }, "select CUDA device")?;
            Some(previous)
        };
        Ok(Self {
            previous,
            _thread: PhantomData,
        })
    }
}

impl Drop for DeviceGuard {
    fn drop(&mut self) {
        if let Some(device) = self.previous {
            let _ = unsafe { cudaSetDevice(device) };
        }
    }
}

pub(crate) struct CuvsIvfPqIndex {
    pub(crate) raw: cuvs_sys::cuvsIvfPqIndex_t,
    device: i32,
}

impl CuvsIvfPqIndex {
    pub(crate) fn try_new(device: i32) -> Result<Self> {
        let mut raw = ptr::null_mut();
        check_cuvs(
            unsafe { cuvs_sys::cuvsIvfPqIndexCreate(&mut raw) },
            "create IVF_PQ index",
        )?;
        Ok(Self { raw, device })
    }
}

impl Drop for CuvsIvfPqIndex {
    fn drop(&mut self) {
        if let Ok(_device) = DeviceGuard::select(self.device) {
            let _ = unsafe { cuvs_sys::cuvsIvfPqIndexDestroy(self.raw) };
        }
    }
}

pub(crate) struct HostTensorView {
    _shape: Vec<i64>,
    tensor: cuvs_sys::DLManagedTensor,
}

impl HostTensorView {
    pub(crate) fn try_new<T: DlElement>(shape: &[usize], data: *mut c_void) -> Self {
        let shape = shape.iter().map(|dim| *dim as i64).collect::<Vec<_>>();
        let tensor = cuvs_sys::DLManagedTensor {
            dl_tensor: cuvs_sys::DLTensor {
                data,
                device: cuvs_sys::DLDevice {
                    device_type: cuvs_sys::DLDeviceType::kDLCPU,
                    device_id: 0,
                },
                ndim: shape.len() as i32,
                dtype: T::dl_dtype(),
                shape: shape.as_ptr() as *mut i64,
                strides: ptr::null_mut(),
                byte_offset: 0,
            },
            manager_ctx: ptr::null_mut(),
            deleter: None,
        };
        Self {
            _shape: shape,
            tensor,
        }
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut cuvs_sys::DLManagedTensor {
        &mut self.tensor
    }

    pub(crate) fn tensor(&self) -> &cuvs_sys::DLManagedTensor {
        &self.tensor
    }
}

impl Drop for HostTensorView {
    fn drop(&mut self) {
        // cuVS owns the shape and strides of exported tensors. Its deleter
        // releases that metadata while the index still owns the device data.
        if let Some(deleter) = self.tensor.deleter {
            unsafe { deleter(&mut self.tensor) };
        }
    }
}

pub(crate) trait DlElement: Copy + Default {
    fn dl_dtype() -> cuvs_sys::DLDataType;
}

impl DlElement for f32 {
    fn dl_dtype() -> cuvs_sys::DLDataType {
        cuvs_sys::DLDataType {
            code: cuvs_sys::DLDataTypeCode::kDLFloat as u8,
            bits: 32,
            lanes: 1,
        }
    }
}

impl DlElement for u8 {
    fn dl_dtype() -> cuvs_sys::DLDataType {
        cuvs_sys::DLDataType {
            code: cuvs_sys::DLDataTypeCode::kDLUInt as u8,
            bits: 8,
            lanes: 1,
        }
    }
}

impl DlElement for u32 {
    fn dl_dtype() -> cuvs_sys::DLDataType {
        cuvs_sys::DLDataType {
            code: cuvs_sys::DLDataTypeCode::kDLUInt as u8,
            bits: 32,
            lanes: 1,
        }
    }
}

fn tensor_bytes<T>(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(size_of::<T>(), |bytes, &dim| bytes.checked_mul(dim))
        .ok_or_else(|| Error::invalid_input("device tensor byte size exceeds usize"))
}

pub(crate) struct DeviceTensor<T: DlElement> {
    shape: Vec<i64>,
    tensor: cuvs_sys::DLManagedTensor,
    capacity_bytes: usize,
    current_bytes: usize,
    stream: RawStream,
    _marker: PhantomData<T>,
}

impl<T: DlElement> DeviceTensor<T> {
    pub(crate) fn try_new(resources: &Resources, device: i32, shape: &[usize]) -> Result<Self> {
        let capacity_bytes = tensor_bytes::<T>(shape)?;
        // Stream-ordered allocation on the resources stream: `cuvsRMMAlloc` on cuVS
        // main draws from RAFT's capped workspace resource rather than the current
        // device resource (the `LANCE_CUVS_RMM_POOL` pool), as it did in 26.02.
        let stream = resources.get_cuda_stream()?;
        let mut data = ptr::null_mut();
        check_cuda(
            unsafe { cudaMallocAsync(&mut data, capacity_bytes, stream) },
            "allocate device tensor",
        )?;
        let shape = shape.iter().map(|dim| *dim as i64).collect::<Vec<_>>();
        let tensor = cuvs_sys::DLManagedTensor {
            dl_tensor: cuvs_sys::DLTensor {
                data,
                device: cuvs_sys::DLDevice {
                    device_type: cuvs_sys::DLDeviceType::kDLCUDA,
                    device_id: device,
                },
                ndim: shape.len() as i32,
                dtype: T::dl_dtype(),
                shape: shape.as_ptr() as *mut i64,
                strides: ptr::null_mut(),
                byte_offset: 0,
            },
            manager_ctx: ptr::null_mut(),
            deleter: None,
        };
        Ok(Self {
            shape,
            tensor,
            capacity_bytes,
            current_bytes: capacity_bytes,
            stream,
            _marker: PhantomData,
        })
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut cuvs_sys::DLManagedTensor {
        &mut self.tensor
    }

    pub(crate) fn set_shape(&mut self, shape: &[usize]) -> Result<()> {
        let bytes = tensor_bytes::<T>(shape)?;
        if shape.len() != self.shape.len() || bytes > self.capacity_bytes {
            return Err(Error::invalid_input(format!(
                "cuVS batch shape {shape:?} exceeds transform slot capacity"
            )));
        }
        for (dst, src) in self.shape.iter_mut().zip(shape) {
            *dst = *src as i64;
        }
        self.current_bytes = bytes;
        Ok(())
    }

    pub(crate) fn copy_from_host_async(&mut self, stream: RawStream, src: &[T]) -> Result<()> {
        if size_of_val(src) != self.current_bytes {
            return Err(Error::io("cuVS input does not match device tensor shape"));
        }
        check_cuda(
            unsafe {
                cudaMemcpyAsync(
                    self.tensor.dl_tensor.data,
                    src.as_ptr().cast(),
                    self.current_bytes,
                    CUDA_MEMCPY_DEFAULT,
                    stream,
                )
            },
            "copy host tensor to device",
        )
    }

    pub(crate) fn copy_to_host_async(&self, stream: RawStream, dst: &mut [T]) -> Result<()> {
        if size_of_val(dst) != self.current_bytes {
            return Err(Error::io("cuVS output does not match device tensor shape"));
        }
        check_cuda(
            unsafe {
                cudaMemcpyAsync(
                    dst.as_mut_ptr().cast(),
                    self.tensor.dl_tensor.data,
                    self.current_bytes,
                    CUDA_MEMCPY_DEFAULT,
                    stream,
                )
            },
            "copy device tensor to host",
        )
    }
}

impl<T: DlElement> Drop for DeviceTensor<T> {
    fn drop(&mut self) {
        let _ = unsafe { cudaFreeAsync(self.tensor.dl_tensor.data, self.stream) };
    }
}

/// Allocates `bytes` of pinned host memory: carved from `pool` when there is one
/// (see [`pinned_pool_from_env`]), otherwise one `cudaHostAlloc`.
pub(crate) fn pinned_alloc(
    pool: Option<cuvs_sys::cuvsPinnedMemoryPool_t>,
    bytes: usize,
    what: &str,
) -> Result<*mut c_void> {
    let mut raw = ptr::null_mut();
    let status = match pool {
        Some(pool) => unsafe { cuvs_sys::cuvsPinnedMemoryPoolAlloc(pool, &mut raw, bytes) },
        None => unsafe { cuvs_sys::cuvsRMMHostAlloc(&mut raw, bytes) },
    };
    check_cuvs(status, what)?;
    Ok(raw)
}

/// Returns memory from [`pinned_alloc`]; `pool` and `bytes` must be what it got.
pub(crate) fn pinned_free(
    pool: Option<cuvs_sys::cuvsPinnedMemoryPool_t>,
    ptr: *mut c_void,
    bytes: usize,
) {
    let _ = match pool {
        Some(pool) => unsafe { cuvs_sys::cuvsPinnedMemoryPoolFree(pool, ptr, bytes) },
        None => unsafe { cuvs_sys::cuvsRMMHostFree(ptr, bytes) },
    };
}

/// Pinned host memory from the pinned pool when `LANCE_CUVS_PINNED_POOL_GIB`
/// created one (see [`pinned_pool_from_env`]), otherwise one `cudaHostAlloc` per
/// buffer.
pub(crate) struct PinnedHostBuffer<T> {
    ptr: *mut T,
    len: usize,
    bytes: usize,
    pool: Option<cuvs_sys::cuvsPinnedMemoryPool_t>,
}

impl<T: DlElement> PinnedHostBuffer<T> {
    pub(crate) fn try_new(len: usize) -> Result<Self> {
        let bytes = tensor_bytes::<T>(&[len])?;
        let pool = pinned_pool_from_env()?;
        let raw = pinned_alloc(
            pool,
            bytes,
            "allocate pinned host buffer (is LANCE_CUVS_PINNED_POOL_GIB large enough?)",
        )?;
        let ptr = raw.cast::<T>();
        // Initialize the allocation before creating typed slices.
        for offset in 0..len {
            unsafe { ptr.add(offset).write(T::default()) };
        }
        Ok(Self {
            ptr,
            len,
            bytes,
            pool,
        })
    }

    fn check_len(&self, len: usize) -> Result<()> {
        if len <= self.len {
            Ok(())
        } else {
            Err(Error::io("cuVS output exceeds pinned host buffer capacity"))
        }
    }

    pub(crate) fn prefix(&self, len: usize) -> Result<&[T]> {
        self.check_len(len)?;
        Ok(unsafe { std::slice::from_raw_parts(self.ptr, len) })
    }

    pub(crate) fn prefix_mut(&mut self, len: usize) -> Result<&mut [T]> {
        self.check_len(len)?;
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, len) })
    }
}

impl<T> Drop for PinnedHostBuffer<T> {
    fn drop(&mut self) {
        pinned_free(self.pool, self.ptr.cast(), self.bytes);
    }
}

pub(crate) struct CudaStream {
    raw: RawStream,
    device: i32,
}

impl CudaStream {
    pub(crate) fn try_new(device: i32) -> Result<Self> {
        const CUDA_STREAM_NON_BLOCKING: u32 = 1;
        let mut raw = ptr::null_mut();
        check_cuda(
            unsafe { cudaStreamCreateWithFlags(&mut raw, CUDA_STREAM_NON_BLOCKING) },
            "create CUDA stream",
        )?;
        Ok(Self { raw, device })
    }

    pub(crate) fn raw(&self) -> RawStream {
        self.raw
    }
    pub(crate) fn device(&self) -> i32 {
        self.device
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        check_cuda(
            unsafe { cudaStreamSynchronize(self.raw) },
            "synchronize CUDA stream",
        )
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        let _ = unsafe { cudaStreamDestroy(self.raw) };
    }
}

pub(crate) struct CudaEvent {
    raw: CudaEventHandle,
}

impl CudaEvent {
    pub(crate) fn try_new() -> Result<Self> {
        const CUDA_EVENT_DISABLE_TIMING: u32 = 2;
        let mut raw = ptr::null_mut();
        check_cuda(
            unsafe { cudaEventCreateWithFlags(&mut raw, CUDA_EVENT_DISABLE_TIMING) },
            "create CUDA event",
        )?;
        Ok(Self { raw })
    }

    pub(crate) fn record(&self, stream: RawStream) -> Result<()> {
        check_cuda(
            unsafe { cudaEventRecord(self.raw, stream) },
            "record CUDA event",
        )
    }

    pub(crate) fn make_stream_wait(&self, stream: RawStream) -> Result<()> {
        check_cuda(
            unsafe { cudaStreamWaitEvent(stream, self.raw, 0) },
            "order CUDA streams",
        )
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        check_cuda(
            unsafe { cudaEventSynchronize(self.raw) },
            "synchronize CUDA event",
        )
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        let _ = unsafe { cudaEventDestroy(self.raw) };
    }
}

pub(crate) fn check_cuvs(status: cuvs_sys::cuvsError_t, context: &str) -> Result<()> {
    if status == cuvs_sys::cuvsError_t::CUVS_SUCCESS {
        return Ok(());
    }
    let message = unsafe {
        let text = cuvs_sys::cuvsGetLastErrorText();
        if text.is_null() {
            format!("{status:?}")
        } else {
            format!("{status:?}: {}", CStr::from_ptr(text).to_string_lossy())
        }
    };
    Err(Error::io(format!("cuVS failed to {context}: {message}")))
}

fn check_cuda(status: CudaError, context: &str) -> Result<()> {
    if status == CUDA_SUCCESS {
        return Ok(());
    }
    let name = unsafe {
        let name = cudaGetErrorName(status);
        if name.is_null() {
            format!("error {status}")
        } else {
            CStr::from_ptr(name).to_string_lossy().into_owned()
        }
    };
    Err(Error::io(format!("CUDA failed to {context}: {name}")))
}

fn parse_pool_config(config: &str) -> std::result::Result<(i32, i32), String> {
    let (initial, max) = config.split_once(',').unwrap_or((config, config));
    let parse = |value: &str| {
        value
            .trim()
            .parse::<i32>()
            .ok()
            .filter(|p| (0..=100).contains(p))
    };
    match (parse(initial), parse(max)) {
        (Some(initial), Some(max)) if max > 0 && initial <= max => Ok((initial, max)),
        _ => Err(format!(
            "invalid LANCE_CUVS_RMM_POOL '{config}': expected a percentage or initial,max percentages with 0 <= initial <= max <= 100 and max > 0"
        )),
    }
}

pub(crate) fn enable_rmm_pool_from_env(device: i32) -> Result<()> {
    static CONFIG: OnceLock<Option<std::result::Result<(i32, i32), String>>> = OnceLock::new();
    static DEVICES: Mutex<Vec<i32>> = Mutex::new(Vec::new());
    let Some(config) = CONFIG.get_or_init(|| {
        std::env::var("LANCE_CUVS_RMM_POOL")
            .ok()
            .map(|value| parse_pool_config(&value))
    }) else {
        return Ok(());
    };
    let (initial, max) = *config
        .as_ref()
        .map_err(|message| Error::invalid_input(message.clone()))?;
    let mut devices = DEVICES
        .lock()
        .map_err(|_| Error::io("cuVS RMM initialization lock poisoned"))?;
    if devices.contains(&device) {
        return Ok(());
    }
    let (ready, result) = mpsc::sync_channel(0);
    std::thread::Builder::new()
        .name(format!("cuvs-rmm-device-{device}"))
        .spawn(move || {
            let configured = DeviceGuard::select(device).and_then(|_device| {
                check_cuvs(
                    unsafe { cuvs_sys::cuvsRMMPoolMemoryResourceEnable(initial, max, false) },
                    "enable RMM pool memory resource",
                )
            });
            let enabled = configured.is_ok();
            let _ = ready.send(configured);
            // cuVS installs the pool per device but owns it in thread-local storage.
            // Keep its owner alive even if the thread that requested training exits.
            if enabled {
                loop {
                    std::thread::park();
                }
            }
        })
        .map_err(|error| Error::io(format!("could not start cuVS RMM pool thread: {error}")))?;
    result
        .recv()
        .map_err(|error| Error::io(format!("cuVS RMM pool initialization failed: {error}")))??;
    devices.push(device);
    Ok(())
}

/// Parses `LANCE_CUVS_PINNED_POOL_GIB`: `max` or `initial,max`, in GiB (fractions
/// allowed), returning both sizes in bytes (multiples of 256, as cuVS requires).
fn parse_pinned_pool_config(config: &str) -> std::result::Result<(usize, usize), String> {
    let (initial, max) = config.split_once(',').unwrap_or((config, config));
    let parse = |value: &str| {
        value
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|gib| gib.is_finite() && *gib >= 0.0)
            .map(|gib| ((gib * (1u64 << 30) as f64) as usize) & !255)
    };
    match (parse(initial), parse(max)) {
        (Some(initial), Some(max)) if max > 0 && initial <= max => Ok((initial, max)),
        _ => Err(format!(
            "invalid LANCE_CUVS_PINNED_POOL_GIB '{config}': expected a size or initial,max sizes in GiB with 0 <= initial <= max and max > 0"
        )),
    }
}

/// Creates the pinned host pool (`cuvsPinnedMemoryPoolCreate`, cuVS #3144) once,
/// when `LANCE_CUVS_PINNED_POOL_GIB` is set, and returns its handle; without the
/// variable pinned buffers are allocated one `cudaHostAlloc` at a time. The pool
/// is not tied to a device and is usable from any thread. Exhausting it makes
/// later allocations fail rather than fall back, so size it for every pinned
/// buffer alive at once. Creation (which pre-allocates `initial`) is timed and
/// logged.
pub(crate) fn pinned_pool_from_env() -> Result<Option<cuvs_sys::cuvsPinnedMemoryPool_t>> {
    static RESULT: OnceLock<std::result::Result<Option<cuvs_sys::cuvsPinnedMemoryPool_t>, String>> =
        OnceLock::new();
    RESULT
        .get_or_init(|| {
            let Ok(value) = std::env::var("LANCE_CUVS_PINNED_POOL_GIB") else {
                return Ok(None);
            };
            let (initial, max) = parse_pinned_pool_config(&value)?;
            let mut pool: cuvs_sys::cuvsPinnedMemoryPool_t = 0;
            let start = Instant::now();
            check_cuvs(
                unsafe { cuvs_sys::cuvsPinnedMemoryPoolCreate(&mut pool, initial, max) },
                "create the pinned host pool",
            )
            .map_err(|error| error.to_string())?;
            log::info!(
                "cuVS pinned host pool created: initial {initial} B, max {max} B, in {:.3}s",
                start.elapsed().as_secs_f64()
            );
            Ok(Some(pool))
        })
        .clone()
        .map_err(Error::invalid_input)
}

/// How cuVS assigns vectors to cluster centers (cuVS #3212), from
/// `LANCE_CUVS_ASSIGNMENT`: `exhaustive` (default, an exact scan of the centers)
/// or `ivf` (approximate, through an IVF-Flat index over the centers). For `ivf`,
/// `LANCE_CUVS_ASSIGNMENT_N_LISTS`, `_N_PROBES` and `_KMEANS_N_ITERS` override
/// the cuVS defaults (0 or unset keeps them).
struct AssignmentConfig {
    kind: cuvs_sys::cuvsIvfPqAssignmentKind,
    n_lists: u32,
    n_probes: u32,
    kmeans_n_iters: u32,
}

impl AssignmentConfig {
    fn from_env() -> Result<Self> {
        let number = |name: &str| -> Result<u32> {
            match std::env::var(name) {
                Err(_) => Ok(0),
                Ok(value) => value.trim().parse::<u32>().map_err(|_| {
                    Error::invalid_input(format!(
                        "invalid {name} '{value}': expected a non-negative integer"
                    ))
                }),
            }
        };
        let kind = match std::env::var("LANCE_CUVS_ASSIGNMENT") {
            Err(_) => cuvs_sys::cuvsIvfPqAssignmentKind::CUVS_IVF_PQ_ASSIGNMENT_EXHAUSTIVE,
            Ok(value) => match value.trim().to_ascii_lowercase().as_str() {
                "" | "exhaustive" => {
                    cuvs_sys::cuvsIvfPqAssignmentKind::CUVS_IVF_PQ_ASSIGNMENT_EXHAUSTIVE
                }
                "ivf" => cuvs_sys::cuvsIvfPqAssignmentKind::CUVS_IVF_PQ_ASSIGNMENT_IVF,
                other => {
                    return Err(Error::invalid_input(format!(
                        "invalid LANCE_CUVS_ASSIGNMENT '{other}': expected exhaustive or ivf"
                    )));
                }
            },
        };
        Ok(Self {
            kind,
            n_lists: number("LANCE_CUVS_ASSIGNMENT_N_LISTS")?,
            n_probes: number("LANCE_CUVS_ASSIGNMENT_N_PROBES")?,
            kmeans_n_iters: number("LANCE_CUVS_ASSIGNMENT_KMEANS_N_ITERS")?,
        })
    }
}

/// The kernel cuVS uses to PQ-encode vectors in `transform` (cuVS #3216, #3218), from
/// `LANCE_CUVS_ENCODE_BACKEND`: `baseline` (default), `simt`, `tensor` or `tensor3`.
/// The alternatives need `pq_bits == 8` and per-subspace codebooks; `simt` needs
/// `pq_len` in 1..=32 and the tensor backends `pq_len` in {8, 16, 24, 32}.
/// `cuvsIvfPqBuild` fails if the index cannot use the requested backend.
fn encode_backend_from_env() -> Result<cuvs_sys::cuvsIvfPqEncodeBackend> {
    use cuvs_sys::cuvsIvfPqEncodeBackend as Backend;
    match std::env::var("LANCE_CUVS_ENCODE_BACKEND") {
        Err(_) => Ok(Backend::CUVS_IVF_PQ_ENCODE_BACKEND_BASELINE),
        Ok(value) => match value.trim().to_ascii_lowercase().as_str() {
            "" | "baseline" => Ok(Backend::CUVS_IVF_PQ_ENCODE_BACKEND_BASELINE),
            "simt" => Ok(Backend::CUVS_IVF_PQ_ENCODE_BACKEND_SIMT),
            "tensor" => Ok(Backend::CUVS_IVF_PQ_ENCODE_BACKEND_TENSOR),
            "tensor3" => Ok(Backend::CUVS_IVF_PQ_ENCODE_BACKEND_TENSOR3),
            other => Err(Error::invalid_input(format!(
                "invalid LANCE_CUVS_ENCODE_BACKEND '{other}': expected baseline, simt, tensor or tensor3"
            ))),
        },
    }
}

fn cuvs_distance_type(metric_type: DistanceType) -> Result<cuvs_sys::cuvsDistanceType> {
    match metric_type {
        DistanceType::L2 => Ok(cuvs_sys::cuvsDistanceType::L2Expanded),
        DistanceType::Cosine => Ok(cuvs_sys::cuvsDistanceType::CosineExpanded),
        DistanceType::Dot => Ok(cuvs_sys::cuvsDistanceType::InnerProduct),
        other => Err(Error::not_supported(format!(
            "cuVS IVF_PQ does not support metric {other:?}"
        ))),
    }
}

pub(crate) fn create_index_params(
    metric_type: DistanceType,
    num_partitions: usize,
    num_sub_vectors: usize,
    sample_rate: usize,
    max_iters: usize,
    num_bits: usize,
) -> Result<cuvs_sys::cuvsIvfPqIndexParams_t> {
    let metric = cuvs_distance_type(metric_type)?;
    let assignment = AssignmentConfig::from_env()?;
    let encode_backend = encode_backend_from_env()?;
    let mut params = ptr::null_mut();
    check_cuvs(
        unsafe { cuvs_sys::cuvsIvfPqIndexParamsCreate(&mut params) },
        "allocate IVF_PQ index params",
    )?;
    unsafe {
        (*params).metric = metric;
        (*params).metric_arg = 0.0;
        (*params).add_data_on_build = false;
        (*params).n_lists = num_partitions as u32;
        (*params).kmeans_n_iters = max_iters as u32;
        (*params).kmeans_trainset_fraction = 1.0;
        (*params).pq_bits = num_bits as u32;
        (*params).pq_dim = num_sub_vectors as u32;
        (*params).codebook_kind =
            cuvs_sys::cuvsIvfPqCodebookGen::CUVS_IVF_PQ_CODEBOOK_GEN_PER_SUBSPACE;
        (*params).force_random_rotation = false;
        (*params).conservative_memory_allocation = false;
        (*params).max_train_points_per_pq_code = sample_rate as u32;
        (*params).codes_layout = cuvs_sys::cuvsIvfPqListLayout::CUVS_IVF_PQ_LIST_LAYOUT_FLAT;
        (*params).assignment_kind = assignment.kind;
        (*params).assignment_n_lists = assignment.n_lists;
        (*params).assignment_n_probes = assignment.n_probes;
        (*params).assignment_kmeans_n_iters = assignment.kmeans_n_iters;
        (*params).encode_backend = encode_backend;
    }
    Ok(params)
}

pub(crate) fn destroy_index_params(params: cuvs_sys::cuvsIvfPqIndexParams_t) {
    let _ = unsafe { cuvs_sys::cuvsIvfPqIndexParamsDestroy(params) };
}

pub(crate) fn make_tensor_view() -> HostTensorView {
    HostTensorView::try_new::<f32>(&[], ptr::null_mut())
}

fn tensor_shape<const D: usize>(tensor: &cuvs_sys::DLTensor) -> Result<[usize; D]> {
    if tensor.ndim != D as i32 {
        return Err(Error::io(format!(
            "expected a {D}D cuVS tensor, got {} dimensions",
            tensor.ndim
        )));
    }
    Ok(std::array::from_fn(|axis| unsafe {
        *tensor.shape.add(axis) as usize
    }))
}

pub(crate) fn copy_tensor_to_host_f32_2d(
    resources: &Resources,
    tensor: &cuvs_sys::DLManagedTensor,
) -> Result<(Vec<f32>, [usize; 2])> {
    let tensor = &tensor.dl_tensor;
    let [rows, cols] = tensor_shape(tensor)?;
    // cuVS returns a view into centers whose underlying rows may be padded.
    let row_stride = if tensor.strides.is_null() {
        cols
    } else {
        let row_stride = unsafe { *tensor.strides };
        let col_stride = unsafe { *tensor.strides.add(1) };
        if row_stride < cols as i64 || col_stride != 1 {
            return Err(Error::not_supported(format!(
                "unsupported cuVS center strides: {row_stride}, {col_stride}"
            )));
        }
        row_stride as usize
    };
    let mut values = vec![0.0f32; rows * cols];
    let stream = resources
        .get_cuda_stream()
        .map_err(|e| Error::io(e.to_string()))?;
    let data = unsafe { tensor.data.cast::<u8>().add(tensor.byte_offset as usize) };
    let row_bytes = cols * size_of::<f32>();
    check_cuda(
        unsafe {
            cudaMemcpy2DAsync(
                values.as_mut_ptr().cast(),
                row_bytes,
                data.cast(),
                row_stride * size_of::<f32>(),
                row_bytes,
                rows,
                CUDA_MEMCPY_DEFAULT,
                stream,
            )
        },
        "copy cuVS centers to host",
    )?;
    resources
        .sync_stream()
        .map_err(|e| Error::io(e.to_string()))?;
    Ok((values, [rows, cols]))
}

pub(crate) fn copy_tensor_to_host_f32_3d(
    resources: &Resources,
    tensor: &cuvs_sys::DLManagedTensor,
) -> Result<(Vec<f32>, [usize; 3])> {
    let tensor = &tensor.dl_tensor;
    let shape: [usize; 3] = tensor_shape(tensor)?;
    if !tensor.strides.is_null() {
        let strides = unsafe { std::slice::from_raw_parts(tensor.strides, shape.len()) };
        if strides != [(shape[1] * shape[2]) as i64, shape[2] as i64, 1] {
            return Err(Error::not_supported(format!(
                "unsupported cuVS PQ center strides: {strides:?}"
            )));
        }
    }
    let mut values = vec![0.0f32; shape.iter().product()];
    let stream = resources
        .get_cuda_stream()
        .map_err(|e| Error::io(e.to_string()))?;
    let data = unsafe { tensor.data.cast::<u8>().add(tensor.byte_offset as usize) };
    check_cuda(
        unsafe {
            cudaMemcpyAsync(
                values.as_mut_ptr().cast(),
                data.cast(),
                size_of_val(values.as_slice()),
                CUDA_MEMCPY_DEFAULT,
                stream,
            )
        },
        "copy cuVS PQ centers to host",
    )?;
    resources
        .sync_stream()
        .map_err(|e| Error::io(e.to_string()))?;
    Ok((values, shape))
}

pub(crate) fn matrix_from_vectors(vectors: &FixedSizeListArray) -> Result<Cow<'_, [f32]>> {
    let values = vectors.values();
    match vectors.value_type() {
        DataType::Float32 => Ok(Cow::Borrowed(values.as_primitive::<Float32Type>().values())),
        DataType::Float16 => Ok(Cow::Owned(
            values
                .as_primitive::<Float16Type>()
                .values()
                .iter()
                .map(|value| value.to_f32())
                .collect(),
        )),
        DataType::Float64 => Ok(Cow::Owned(
            values
                .as_primitive::<Float64Type>()
                .values()
                .iter()
                .map(|value| *value as f32)
                .collect(),
        )),
        other => Err(Error::not_supported(format!(
            "cuVS IVF_PQ currently supports float16/float32/float64 vectors, got {other}"
        ))),
    }
}

pub(crate) fn ivf_centroids_from_host(
    values: Vec<f32>,
    shape: [usize; 2],
) -> Result<FixedSizeListArray> {
    Ok(FixedSizeListArray::try_new_from_values(
        Float32Array::from(values),
        shape[1] as i32,
    )?)
}

pub(crate) fn pq_codebook_from_host(
    values: Vec<f32>,
    shape: [usize; 3],
    num_sub_vectors: usize,
    dimension: usize,
    num_bits: usize,
) -> Result<FixedSizeListArray> {
    let pq_book_size = 1usize << num_bits;
    let subvector_dim = dimension / num_sub_vectors;
    let expected = [num_sub_vectors, subvector_dim, pq_book_size];
    if shape != expected {
        return Err(Error::io(format!(
            "cuVS returned incompatible PQ codebook shape: expected {expected:?}, got {shape:?}"
        )));
    }
    // Lance expects a contiguous vector for each (subspace, code) pair.
    let mut flattened = Vec::with_capacity(values.len());
    for subspace in values.chunks_exact(subvector_dim * pq_book_size) {
        for code in 0..pq_book_size {
            for component in subspace.chunks_exact(pq_book_size) {
                flattened.push(component[code]);
            }
        }
    }
    Ok(FixedSizeListArray::try_new_from_values(
        Float32Array::from(flattened),
        subvector_dim as i32,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_pool_config_accepts_a_max_or_initial_and_max() {
        let gib = 1usize << 30;
        assert_eq!(parse_pinned_pool_config("4").unwrap(), (4 * gib, 4 * gib));
        assert_eq!(
            parse_pinned_pool_config("1, 2.5").unwrap(),
            (gib, 2 * gib + gib / 2)
        );
    }

    #[test]
    fn pinned_pool_config_rejects_bad_sizes() {
        for bad in ["", "x", "0", "3,2", "-1", "nan"] {
            assert!(parse_pinned_pool_config(bad).is_err(), "{bad:?}");
        }
    }
}
