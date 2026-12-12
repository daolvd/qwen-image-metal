//! Pure Rust + Metal runtime built directly on Apple's Metal framework via `objc2`.
//! Zero ggml / stable-diffusion.cpp / C++ wrappers.

#![allow(dead_code)]

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use objc2::{
    Encode, Encoding, class, msg_send,
    rc::Retained,
    runtime::{AnyObject, Bool},
};
use std::{
    ffi::{CStr, CString, c_char, c_void},
    marker::PhantomData,
    ptr,
    slice,
    sync::Arc,
};

// ============================================================================
// Metal ABI Constants & C Entrypoints
// ============================================================================

pub const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0 << 4;
pub const MTL_RESOURCE_STORAGE_MODE_PRIVATE: usize = 2 << 4;
pub const MTL_RESOURCE_HAZARD_TRACKING_DEFAULT: usize = 0;

pub const MTL_DATA_TYPE_FLOAT: usize = 3;
pub const MTL_DATA_TYPE_INT: usize = 29;
pub const MTL_DATA_TYPE_UINT: usize = 33;
pub const MTL_DATA_TYPE_BOOL: usize = 53;

pub const MTL_DISPATCH_TYPE_SERIAL: usize = 0;
pub const MTL_DISPATCH_TYPE_CONCURRENT: usize = 1;

pub const MTL_BARRIER_SCOPE_BUFFERS: usize = 1 << 0;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtlSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

impl MtlSize {
    #[inline]
    pub const fn new(width: usize, height: usize, depth: usize) -> Self {
        Self {
            width,
            height,
            depth,
        }
    }

    #[inline]
    pub const fn d1(width: usize) -> Self {
        Self::new(width, 1, 1)
    }

    #[inline]
    pub const fn d2(width: usize, height: usize) -> Self {
        Self::new(width, height, 1)
    }
}

unsafe impl Encode for MtlSize {
    const ENCODING: Encoding = Encoding::Struct(
        "?",
        &[usize::ENCODING, usize::ENCODING, usize::ENCODING],
    );
}

unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> *mut AnyObject;
    fn dispatch_data_create(
        buffer: *const c_void,
        size: usize,
        queue: *mut c_void,
        destructor: *const c_void,
    ) -> *mut AnyObject;
    fn dispatch_release(object: *mut AnyObject);
}

fn ns_string(s: &str) -> Result<Retained<AnyObject>> {
    let c = CString::new(s)?;
    let obj: Option<Retained<AnyObject>> =
        unsafe { msg_send![class!(NSString), stringWithUTF8String: c.as_ptr()] };
    obj.context("failed to create NSString")
}

fn ns_error_string(err: *mut AnyObject) -> String {
    if err.is_null() {
        return "unknown Metal error".to_string();
    }
    unsafe {
        let desc: *mut AnyObject = msg_send![err, localizedDescription];
        if desc.is_null() {
            return "unknown Metal error".to_string();
        }
        let cstr: *const c_char = msg_send![desc, UTF8String];
        if cstr.is_null() {
            return "unknown Metal error".to_string();
        }
        CStr::from_ptr(cstr).to_string_lossy().into_owned()
    }
}

// ============================================================================
// Device, Queue, Library, FunctionConstants, ComputePipeline
// ============================================================================

pub struct MetalDevice {
    raw: Retained<AnyObject>,
}

impl MetalDevice {
    pub fn system_default() -> Result<Self> {
        let ptr = unsafe { MTLCreateSystemDefaultDevice() };
        let raw = unsafe { Retained::from_raw(ptr) }.context("no Metal GPU device available")?;
        Ok(Self { raw })
    }

    pub fn name(&self) -> String {
        unsafe {
            let s: *mut AnyObject = msg_send![&*self.raw, name];
            if s.is_null() {
                return "Apple GPU".to_string();
            }
            let cstr: *const c_char = msg_send![s, UTF8String];
            if cstr.is_null() {
                "Apple GPU".to_string()
            } else {
                CStr::from_ptr(cstr).to_string_lossy().into_owned()
            }
        }
    }

    pub fn max_buffer_length(&self) -> usize {
        unsafe { msg_send![&*self.raw, maxBufferLength] }
    }

    pub fn recommended_max_working_set_size(&self) -> u64 {
        unsafe { msg_send![&*self.raw, recommendedMaxWorkingSetSize] }
    }

    pub fn new_command_queue(&self) -> Result<CommandQueue> {
        let raw: Option<Retained<AnyObject>> = unsafe { msg_send![&*self.raw, newCommandQueue] };
        let raw = raw.context("failed to create MTLCommandQueue")?;
        Ok(CommandQueue { raw })
    }

    pub fn new_library_from_bytes(&self, metallib: &[u8]) -> Result<MetalLibrary> {
        let dispatch_data = unsafe {
            dispatch_data_create(
                metallib.as_ptr().cast(),
                metallib.len(),
                ptr::null_mut(),
                ptr::null(), // DISPATCH_DATA_DESTRUCTOR_DEFAULT copies bytes
            )
        };
        ensure!(!dispatch_data.is_null(), "dispatch_data_create failed");
        let mut err: *mut AnyObject = ptr::null_mut();
        let lib: Option<Retained<AnyObject>> = unsafe {
            msg_send![
                &*self.raw,
                newLibraryWithData: dispatch_data,
                error: &mut err
            ]
        };
        unsafe { dispatch_release(dispatch_data) };
        match lib {
            Some(raw) => Ok(MetalLibrary {
                device: self.raw.clone(),
                raw,
            }),
            None => bail!("newLibraryWithData failed: {}", ns_error_string(err)),
        }
    }

    pub fn alloc_shared(&self, len: usize) -> Result<MetalBuffer> {
        self.alloc(len, MTL_RESOURCE_STORAGE_MODE_SHARED)
    }

    pub fn alloc_private(&self, len: usize) -> Result<MetalBuffer> {
        self.alloc(len, MTL_RESOURCE_STORAGE_MODE_PRIVATE)
    }

    fn alloc(&self, len: usize, options: usize) -> Result<MetalBuffer> {
        let actual_len = len.max(16);
        let raw: Option<Retained<AnyObject>> = unsafe {
            msg_send![
                &*self.raw,
                newBufferWithLength: actual_len,
                options: options
            ]
        };
        let raw = raw.with_context(|| format!("MTLBuffer allocation failed ({actual_len} B)"))?;
        Ok(MetalBuffer {
            raw,
            len: actual_len,
            _backing: None,
        })
    }

    pub fn buffer_with_bytes(&self, bytes: &[u8]) -> Result<MetalBuffer> {
        let buf = self.alloc_shared(bytes.len())?;
        buf.as_mut_bytes()[..bytes.len()].copy_from_slice(bytes);
        Ok(buf)
    }

    pub fn buffer_with_slice<T: Copy>(&self, data: &[T]) -> Result<MetalBuffer> {
        let bytes = unsafe {
            slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        self.buffer_with_bytes(bytes)
    }

    /// Wrap an OS `mmap` directly as a zero-copy `MTLBuffer` (zero anonymous RAM).
    /// Requires page-aligned base pointer (guaranteed by `mmap`) and rounds length
    /// up to the OS page boundary (macOS `mmap` backs the full trailing page).
    /// Wrap bytes `[start, end)` of a mapping as a zero-copy buffer. The range is widened to
    /// page boundaries; the returned start is the aligned file offset that buffer offset 0
    /// corresponds to. The buffer holds the mapping alive.
    pub fn wrap_mmap_range(
        &self,
        mmap: &Arc<Mmap>,
        start: usize,
        end: usize,
    ) -> Result<(MetalBuffer, usize)> {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let aligned_start = start & !(page - 1);
        let aligned_end = end.checked_add(page - 1).context("range overflow")? & !(page - 1);
        ensure!(aligned_end > aligned_start, "empty mmap range");
        ensure!(
            aligned_end - aligned_start <= self.max_buffer_length(),
            "mmap range exceeds Metal maxBufferLength"
        );
        let ptr = unsafe { mmap.as_ptr().add(aligned_start) } as *mut c_void;
        let len = aligned_end - aligned_start;
        let raw: Option<Retained<AnyObject>> = unsafe {
            msg_send![
                &*self.raw,
                newBufferWithBytesNoCopy: ptr,
                length: len,
                options: MTL_RESOURCE_STORAGE_MODE_SHARED,
                deallocator: ptr::null::<c_void>()
            ]
        };
        let raw = raw.with_context(|| format!("newBufferWithBytesNoCopy failed ({len} B)"))?;
        Ok((
            MetalBuffer {
                raw,
                len,
                _backing: Some(Arc::clone(mmap)),
            },
            aligned_start,
        ))
    }

    pub fn wrap_mmap_no_copy(&self, mmap: Arc<Mmap>) -> Result<MetalBuffer> {
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let ptr = mmap.as_ptr() as *mut c_void;
        ensure!(
            (ptr as usize).is_multiple_of(page_size),
            "mmap pointer is not page-aligned"
        );
        let aligned_len = mmap
            .len()
            .checked_add(page_size - 1)
            .context("mmap length overflow")?
            & !(page_size - 1);
        ensure!(
            aligned_len <= self.max_buffer_length(),
            "mmap length ({aligned_len} B) exceeds Metal maxBufferLength ({} B)",
            self.max_buffer_length()
        );
        let raw: Option<Retained<AnyObject>> = unsafe {
            msg_send![
                &*self.raw,
                newBufferWithBytesNoCopy: ptr,
                length: aligned_len,
                options: MTL_RESOURCE_STORAGE_MODE_SHARED,
                deallocator: ptr::null::<c_void>()
            ]
        };
        let raw = raw.with_context(|| {
            format!("newBufferWithBytesNoCopy failed ({aligned_len} B)")
        })?;
        // IMPORTANT: `raw` is declared before `_backing`, so Rust drops the MTLBuffer
        // BEFORE releasing `Arc<Mmap>` (munmap).
        Ok(MetalBuffer {
            raw,
            len: mmap.len(),
            _backing: Some(mmap),
        })
    }
}

pub struct FunctionConstants {
    raw: Retained<AnyObject>,
}

impl FunctionConstants {
    pub fn new() -> Result<Self> {
        let raw: Option<Retained<AnyObject>> =
            unsafe { msg_send![class!(MTLFunctionConstantValues), new] };
        Ok(Self {
            raw: raw.context("failed to allocate MTLFunctionConstantValues")?,
        })
    }

    pub fn set_bool(&mut self, index: usize, value: bool) -> &mut Self {
        let v: u8 = u8::from(value);
        unsafe {
            let _: () = msg_send![
                &*self.raw,
                setConstantValue: (&v as *const u8).cast::<c_void>(),
                type: MTL_DATA_TYPE_BOOL,
                atIndex: index
            ];
        }
        self
    }

    pub fn set_u32(&mut self, index: usize, value: u32) -> &mut Self {
        unsafe {
            let _: () = msg_send![
                &*self.raw,
                setConstantValue: (&value as *const u32).cast::<c_void>(),
                type: MTL_DATA_TYPE_UINT,
                atIndex: index
            ];
        }
        self
    }

    pub fn set_f32(&mut self, index: usize, value: f32) -> &mut Self {
        unsafe {
            let _: () = msg_send![
                &*self.raw,
                setConstantValue: (&value as *const f32).cast::<c_void>(),
                type: MTL_DATA_TYPE_FLOAT,
                atIndex: index
            ];
        }
        self
    }
}

pub struct MetalLibrary {
    device: Retained<AnyObject>,
    raw: Retained<AnyObject>,
}

impl MetalLibrary {
    /// Specializes every boolean function constant (indices 0..15) to false.
    pub fn pipeline(&self, name: &str) -> Result<ComputePipeline> {
        let mut constants = FunctionConstants::new()?;
        for index in 0..15 {
            constants.set_bool(index, false);
        }
        self.pipeline_with_constants(name, Some(&constants))
    }

    pub fn pipeline_with_constants(
        &self,
        name: &str,
        constants: Option<&FunctionConstants>,
    ) -> Result<ComputePipeline> {
        let ns_name = ns_string(name)?;
        let func: Option<Retained<AnyObject>> = if let Some(fc) = constants {
            let mut err: *mut AnyObject = ptr::null_mut();
            let f: Option<Retained<AnyObject>> = unsafe {
                msg_send![
                    &*self.raw,
                    newFunctionWithName: &*ns_name,
                    constantValues: &*fc.raw,
                    error: &mut err
                ]
            };
            if f.is_none() {
                bail!(
                    "newFunctionWithName({name}) failed: {}",
                    ns_error_string(err)
                );
            }
            f
        } else {
            unsafe { msg_send![&*self.raw, newFunctionWithName: &*ns_name] }
        };
        let func = func.with_context(|| format!("Metal kernel function '{name}' not found"))?;
        let mut err: *mut AnyObject = ptr::null_mut();
        let pso: Option<Retained<AnyObject>> = unsafe {
            msg_send![
                &*self.device,
                newComputePipelineStateWithFunction: &*func,
                error: &mut err
            ]
        };
        let raw = match pso {
            Some(p) => p,
            None => bail!(
                "newComputePipelineStateWithFunction({name}) failed: {}",
                ns_error_string(err)
            ),
        };
        Ok(ComputePipeline { raw })
    }
}

pub struct ComputePipeline {
    raw: Retained<AnyObject>,
}

impl ComputePipeline {
    pub fn max_total_threads_per_threadgroup(&self) -> usize {
        unsafe { msg_send![&*self.raw, maxTotalThreadsPerThreadgroup] }
    }

    pub fn thread_execution_width(&self) -> usize {
        unsafe { msg_send![&*self.raw, threadExecutionWidth] }
    }

    pub fn static_threadgroup_memory_length(&self) -> usize {
        unsafe { msg_send![&*self.raw, staticThreadgroupMemoryLength] }
    }
}

// ============================================================================
// MetalBuffer (field drop order guarantees MTLBuffer drops before Arc<Mmap>)
// ============================================================================

pub struct MetalBuffer {
    raw: Retained<AnyObject>,
    len: usize,
    _backing: Option<Arc<Mmap>>,
}

impl MetalBuffer {
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn contents_ptr(&self) -> *mut c_void {
        unsafe { msg_send![&*self.raw, contents] }
    }

    pub fn as_bytes(&self) -> &[u8] {
        let ptr = self.contents_ptr();
        assert!(!ptr.is_null(), "cannot read CPU contents of Private MTLBuffer");
        unsafe { slice::from_raw_parts(ptr.cast::<u8>(), self.len) }
    }

    pub fn as_mut_bytes(&self) -> &mut [u8] {
        let ptr = self.contents_ptr();
        assert!(!ptr.is_null(), "cannot write CPU contents of Private MTLBuffer");
        unsafe { slice::from_raw_parts_mut(ptr.cast::<u8>(), self.len) }
    }

    pub fn as_slice<T: Copy>(&self) -> &[T] {
        let bytes = self.as_bytes();
        let count = bytes.len() / std::mem::size_of::<T>();
        unsafe { slice::from_raw_parts(bytes.as_ptr().cast::<T>(), count) }
    }

    pub fn as_mut_slice<T: Copy>(&self) -> &mut [T] {
        let bytes = self.as_mut_bytes();
        let count = bytes.len() / std::mem::size_of::<T>();
        unsafe { slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<T>(), count) }
    }
}

// ============================================================================
// CommandQueue, CommandBuffer, ComputeEncoder
// ============================================================================

pub struct CommandQueue {
    raw: Retained<AnyObject>,
}

impl CommandQueue {
    pub fn command_buffer(&self) -> Result<CommandBuffer> {
        let raw: Option<Retained<AnyObject>> = unsafe { msg_send![&*self.raw, commandBuffer] };
        let raw = raw.context("failed to create MTLCommandBuffer")?;
        Ok(CommandBuffer { raw })
    }
}

pub struct CommandBuffer {
    raw: Retained<AnyObject>,
}

impl CommandBuffer {
    pub fn compute_encoder(&self) -> Result<ComputeEncoder<'static>> {
        let raw: Option<Retained<AnyObject>> =
            unsafe { msg_send![&*self.raw, computeCommandEncoder] };
        let raw = raw.context("failed to create MTLComputeCommandEncoder")?;
        Ok(ComputeEncoder {
            raw,
            ended: false,
            _marker: PhantomData,
        })
    }

    pub fn concurrent_compute_encoder(&self) -> Result<ComputeEncoder<'static>> {
        let raw: Option<Retained<AnyObject>> = unsafe {
            msg_send![
                &*self.raw,
                computeCommandEncoderWithDispatchType: MTL_DISPATCH_TYPE_CONCURRENT
            ]
        };
        let raw = raw.context("failed to create concurrent MTLComputeCommandEncoder")?;
        Ok(ComputeEncoder {
            raw,
            ended: false,
            _marker: PhantomData,
        })
    }

    pub fn commit(&self) {
        unsafe {
            let _: () = msg_send![&*self.raw, commit];
        }
    }

    pub fn wait_until_completed(&self) -> Result<()> {
        unsafe {
            let _: () = msg_send![&*self.raw, waitUntilCompleted];
            let err: *mut AnyObject = msg_send![&*self.raw, error];
            if !err.is_null() {
                bail!("Metal command buffer error: {}", ns_error_string(err));
            }
        }
        Ok(())
    }

    pub fn commit_and_wait(&self) -> Result<()> {
        self.commit();
        self.wait_until_completed()
    }

    /// GPU execution duration in milliseconds (valid after `wait_until_completed`).
    pub fn gpu_duration_ms(&self) -> f64 {
        unsafe {
            let start: f64 = msg_send![&*self.raw, GPUStartTime];
            let end: f64 = msg_send![&*self.raw, GPUEndTime];
            (end - start) * 1000.0
        }
    }
}

pub struct ComputeEncoder<'a> {
    raw: Retained<AnyObject>,
    ended: bool,
    _marker: PhantomData<&'a ()>,
}

impl ComputeEncoder<'_> {
    #[inline]
    pub fn set_pipeline(&self, pipeline: &ComputePipeline) {
        unsafe {
            let _: () = msg_send![&*self.raw, setComputePipelineState: &*pipeline.raw];
        }
    }

    #[inline]
    pub fn set_buffer(&self, index: usize, buffer: &MetalBuffer, offset: usize) {
        unsafe {
            let _: () = msg_send![
                &*self.raw,
                setBuffer: &*buffer.raw,
                offset: offset,
                atIndex: index
            ];
        }
    }

    #[inline]
    pub fn set_bytes<T: Copy>(&self, index: usize, value: &T) {
        unsafe {
            let _: () = msg_send![
                &*self.raw,
                setBytes: (value as *const T).cast::<c_void>(),
                length: std::mem::size_of::<T>(),
                atIndex: index
            ];
        }
    }

    #[inline]
    pub fn set_threadgroup_memory(&self, index: usize, length: usize) {
        unsafe {
            let _: () = msg_send![
                &*self.raw,
                setThreadgroupMemoryLength: length,
                atIndex: index
            ];
        }
    }

    #[inline]
    pub fn dispatch_threadgroups(&self, grid: MtlSize, threads_per_tg: MtlSize) {
        unsafe {
            let _: () = msg_send![
                &*self.raw,
                dispatchThreadgroups: grid,
                threadsPerThreadgroup: threads_per_tg
            ];
        }
    }

    #[inline]
    pub fn dispatch_threads(&self, grid: MtlSize, threads_per_tg: MtlSize) {
        unsafe {
            let _: () = msg_send![
                &*self.raw,
                dispatchThreads: grid,
                threadsPerThreadgroup: threads_per_tg
            ];
        }
    }

    #[inline]
    pub fn memory_barrier_buffers(&self) {
        unsafe {
            let _: () = msg_send![
                &*self.raw,
                memoryBarrierWithScope: MTL_BARRIER_SCOPE_BUFFERS
            ];
        }
    }

    #[inline]
    pub fn end(mut self) {
        if !self.ended {
            unsafe {
                let _: () = msg_send![&*self.raw, endEncoding];
            }
            self.ended = true;
        }
    }
}

impl Drop for ComputeEncoder<'_> {
    fn drop(&mut self) {
        if !self.ended {
            unsafe {
                let _: () = msg_send![&*self.raw, endEncoding];
            }
            self.ended = true;
        }
    }
}

/// Embedded precompiled `.metallib` compiled by `build.rs` from `shaders/qwen_dit.metal`.
pub static QWEN_DIT_METALLIB: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/qwen_dit.metallib"));

#[allow(unused_imports)]
use Bool as _UnusedBool;
