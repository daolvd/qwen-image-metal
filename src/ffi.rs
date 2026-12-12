use anyhow::{Result, bail, ensure};
use std::{
    ffi::{CStr, CString, c_char, c_void},
    ptr::{self, NonNull},
    slice,
};

type Handle = *mut c_void;
type ConstHandle = *const c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct Bytes {
    data: ConstHandle,
    len: usize,
}

#[repr(C)]
union InputValue {
    tensor: ConstHandle,
    string: *const c_char,
    bytes: Bytes,
}

#[repr(C)]
struct RawInput {
    name: *const c_char,
    kind: i32,
    value: InputValue,
}

#[repr(C)]
struct Progress {
    stage: *const c_char,
    detail: *const c_char,
    unit: *const c_char,
    completed: i64,
    total: i64,
    stage_data: ConstHandle,
}

type Open = unsafe extern "C" fn() -> Handle;
type Free = unsafe extern "C" fn(Handle);
type Dgl = unsafe extern "C" fn(Handle) -> Handle;

unsafe extern "C" {
    fn qwen_metal_set_native_attention(dit: bool, vae: bool);
    fn qwen_open_encode() -> Handle;
    fn qwen_open_dit() -> Handle;
    fn qwen_open_vae() -> Handle;
    fn qwen_free_encode_ctx(ctx: Handle);
    fn qwen_free_dit_ctx(ctx: Handle);
    fn qwen_free_vae_ctx(ctx: Handle);
    fn qwen_encode_dgl(ctx: Handle) -> Handle;
    fn qwen_dit_dgl(ctx: Handle) -> Handle;
    fn qwen_vae_dgl(ctx: Handle) -> Handle;
    fn sd_tensor_create(
        kind: i32,
        rank: usize,
        shape: *const i64,
        data: ConstHandle,
        size: usize,
    ) -> Handle;
    fn sd_tensor_free(tensor: Handle);
    fn sd_tensor_type(tensor: ConstHandle) -> i32;
    fn sd_tensor_rank(tensor: ConstHandle) -> usize;
    fn sd_tensor_dim(tensor: ConstHandle, axis: usize) -> i64;
    fn sd_tensor_data(tensor: ConstHandle) -> ConstHandle;
    fn sd_tensor_byte_size(tensor: ConstHandle) -> usize;
    fn sd_dgl_error() -> *const c_char;
    fn sd_dgl_run(
        ctx: Handle,
        source: *const c_char,
        inputs: *const RawInput,
        count: usize,
        result: *mut Handle,
    ) -> i32;
    fn sd_dgl_result_tensor(result: ConstHandle, name: *const c_char) -> ConstHandle;
    fn sd_dgl_result_free(result: Handle);
    fn sd_dgl_ctx_set_progress_callback(
        ctx: Handle,
        callback: unsafe extern "C" fn(*const Progress, Handle),
        data: Handle,
        options: ConstHandle,
    ) -> i32;
    fn sd_set_log_callback(
        callback: unsafe extern "C" fn(i32, *const c_char, Handle),
        data: Handle,
        use_thread: bool,
    );
}

fn last_error() -> String {
    unsafe {
        let text = sd_dgl_error();
        if text.is_null() {
            return "unknown native error".to_owned();
        }
        CStr::from_ptr(text).to_string_lossy().into_owned()
    }
}

pub fn configure_logging(verbose: bool) {
    unsafe {
        sd_set_log_callback(
            log,
            ptr::without_provenance_mut(usize::from(verbose)),
            false,
        )
    }
}

unsafe extern "C" fn log(level: i32, message: *const c_char, data: Handle) {
    if (level >= 3 || data.addr() == 1) && !message.is_null() {
        use std::io::Write;
        let message = unsafe { CStr::from_ptr(message) }.to_string_lossy();
        let _ = writeln!(std::io::stderr().lock(), "{}", message.trim_end());
    }
}

pub const U8: i32 = 1;
pub const I32: i32 = 2;
pub const F32: i32 = 4;

#[derive(Clone, Debug)]
pub struct Tensor {
    pub kind: i32,
    pub shape: Vec<i64>,
    pub data: Vec<u8>,
}

pub fn element_count(shape: &[i64]) -> Result<usize> {
    ensure!(!shape.is_empty() && shape.len() <= 8, "invalid tensor rank");
    shape.iter().try_fold(1usize, |count, &dim| {
        let dim = usize::try_from(dim)?;
        ensure!(dim != 0, "empty tensor dimension");
        count
            .checked_mul(dim)
            .ok_or_else(|| anyhow::anyhow!("tensor shape overflow"))
    })
}

impl Tensor {
    pub fn from_f32(shape: Vec<i64>, values: impl IntoIterator<Item = f32>) -> Self {
        Self {
            kind: F32,
            shape,
            data: values.into_iter().flat_map(f32::to_le_bytes).collect(),
        }
    }

    pub fn f32_values(&self) -> Result<impl Iterator<Item = f32> + '_> {
        ensure!(
            self.kind == F32 && self.data.len().is_multiple_of(4),
            "expected F32 tensor"
        );
        Ok(self
            .data
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap())))
    }

    pub fn validate(&self) -> Result<()> {
        let item_size = match self.kind {
            U8 => 1,
            I32 | F32 => 4,
            kind => bail!("unsupported phase tensor type {kind}"),
        };
        ensure!(
            element_count(&self.shape)?.checked_mul(item_size) == Some(self.data.len()),
            "tensor shape and byte count disagree"
        );
        Ok(())
    }
}

pub enum Input<'a> {
    String(&'a str),
    Tensor(&'a Tensor),
}

struct NativeTensor(NonNull<c_void>);

impl NativeTensor {
    fn new(tensor: &Tensor) -> Result<Self> {
        tensor.validate()?;
        let raw = unsafe {
            sd_tensor_create(
                tensor.kind,
                tensor.shape.len(),
                tensor.shape.as_ptr(),
                tensor.data.as_ptr().cast(),
                tensor.data.len(),
            )
        };
        Ok(Self(
            NonNull::new(raw).ok_or_else(|| anyhow::anyhow!("{}", last_error()))?,
        ))
    }
}

impl Drop for NativeTensor {
    fn drop(&mut self) {
        unsafe { sd_tensor_free(self.0.as_ptr()) }
    }
}

enum BoundInput {
    String(CString),
    Tensor(NativeTensor),
}

#[derive(Clone, Copy)]
pub enum Component {
    Encoder,
    Dit,
    Vae,
    VaeDecode { native_attention: bool },
}

struct Context {
    pointer: NonNull<c_void>,
    free: Free,
    dgl: Dgl,
}

impl Context {
    fn new(component: Component) -> Result<Self> {
        let (open, free, dgl): (Open, Free, Dgl) = match component {
            Component::Encoder => (qwen_open_encode, qwen_free_encode_ctx, qwen_encode_dgl),
            Component::Dit => (qwen_open_dit, qwen_free_dit_ctx, qwen_dit_dgl),
            Component::Vae | Component::VaeDecode { .. } => {
                (qwen_open_vae, qwen_free_vae_ctx, qwen_vae_dgl)
            }
        };
        let pointer =
            NonNull::new(unsafe { open() }).ok_or_else(|| anyhow::anyhow!("{}", last_error()))?;
        Ok(Self { pointer, free, dgl })
    }

    fn dgl(&self) -> Handle {
        unsafe { (self.dgl)(self.pointer.as_ptr()) }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe { (self.free)(self.pointer.as_ptr()) }
    }
}

struct NativeResult(NonNull<c_void>);

impl Drop for NativeResult {
    fn drop(&mut self) {
        unsafe { sd_dgl_result_free(self.0.as_ptr()) }
    }
}

impl NativeResult {
    fn tensor(&self, name: &str) -> Result<Tensor> {
        let key = CString::new(name)?;
        let raw = unsafe { sd_dgl_result_tensor(self.0.as_ptr(), key.as_ptr()) };
        ensure!(!raw.is_null(), "missing phase output {name}");
        let tensor = unsafe {
            let len = sd_tensor_byte_size(raw);
            let data = sd_tensor_data(raw);
            ensure!(len > 0 && !data.is_null(), "empty phase output {name}");
            Tensor {
                kind: sd_tensor_type(raw),
                shape: (0..sd_tensor_rank(raw))
                    .map(|axis| sd_tensor_dim(raw, axis))
                    .collect(),
                data: slice::from_raw_parts(data.cast(), len).to_vec(),
            }
        };
        tensor.validate()?;
        Ok(tensor)
    }
}

unsafe extern "C" fn progress(event: *const Progress, data: Handle) {
    if let Some(event) = unsafe { event.as_ref() }
        && !event.stage.is_null()
        && unsafe { CStr::from_ptr(event.stage) } == c"sampling"
        && event.completed >= 0
        && event.total > 0
    {
        let bar = unsafe { &*data.cast::<indicatif::ProgressBar>() };
        bar.set_length(event.total as u64);
        bar.set_position(event.completed as u64);
    }
}

pub fn run(
    component: Component,
    source: &str,
    inputs: &[(&str, Input<'_>)],
    outputs: &[&str],
) -> Result<Vec<Tensor>> {
    let native_dit = matches!(component, Component::Dit)
        && std::env::var_os("QWEN_DIT_ATTENTION").is_none_or(|value| value != "ggml");
    // Phases execute sequentially within each process.
    let native_vae = matches!(
        component,
        Component::VaeDecode {
            native_attention: true
        }
    );
    unsafe { qwen_metal_set_native_attention(native_dit, native_vae) };
    let source = CString::new(source)?;
    let names = inputs
        .iter()
        .map(|(name, _)| CString::new(*name))
        .collect::<Result<Vec<_>, _>>()?;
    let values = inputs
        .iter()
        .map(|(_, input)| -> Result<_> {
            Ok(match input {
                Input::String(text) => BoundInput::String(CString::new(*text)?),
                Input::Tensor(tensor) => BoundInput::Tensor(NativeTensor::new(tensor)?),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let raw = names
        .iter()
        .zip(&values)
        .map(|(name, input)| match input {
            BoundInput::String(value) => RawInput {
                name: name.as_ptr(),
                kind: 2,
                value: InputValue {
                    string: value.as_ptr(),
                },
            },
            BoundInput::Tensor(value) => RawInput {
                name: name.as_ptr(),
                kind: 0,
                value: InputValue {
                    tensor: value.0.as_ptr(),
                },
            },
        })
        .collect::<Vec<_>>();

    let bar = indicatif::ProgressBar::new(0);
    bar.set_style(indicatif::ProgressStyle::with_template(
        "Denoise [{bar:28}] {pos}/{len} {elapsed_precise}",
    )?);
    let ctx = Context::new(component)?;
    if matches!(component, Component::Dit) {
        let status = unsafe {
            sd_dgl_ctx_set_progress_callback(
                ctx.dgl(),
                progress,
                ptr::from_ref(&bar).cast_mut().cast(),
                ptr::null(),
            )
        };
        ensure!(status == 0, "DGL progress: {}", last_error());
    }
    let mut output = ptr::null_mut();
    let status = unsafe {
        sd_dgl_run(
            ctx.dgl(),
            source.as_ptr(),
            raw.as_ptr(),
            raw.len(),
            &mut output,
        )
    };
    bar.finish_and_clear();
    ensure!(status == 0, "DGL execution: {}", last_error());
    let result = NativeResult(
        NonNull::new(output).ok_or_else(|| anyhow::anyhow!("DGL returned no result"))?,
    );
    outputs.iter().map(|name| result.tensor(name)).collect()
}
