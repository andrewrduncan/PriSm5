//! In-process AMD instruction listing for the native ACO bridge. The common
//! rewrite owns the instruction bytes; LLVM supplies the operand spelling that
//! the bridge's assembler parser already consumes.

use super::{listing_with, Refusal};
use libloading::Library;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::OnceLock;

type Init = unsafe extern "C" fn();
type Create = unsafe extern "C" fn(*const c_char, *const c_char, *const c_char, *mut c_void, c_int, *mut c_void, *mut c_void) -> *mut c_void;
type Disasm = unsafe extern "C" fn(*mut c_void, *mut u8, u64, u64, *mut c_char, usize) -> usize;
type Dispose = unsafe extern "C" fn(*mut c_void);
type Version = unsafe extern "C" fn(*mut u32, *mut u32, *mut u32);

struct Llvm {
    _library: Library,
    create: Create,
    disasm: Disasm,
    dispose: Dispose,
    id: String,
}

impl Llvm {
    fn load() -> Result<Self, Refusal> {
        let mut errors = Vec::new();
        for name in ["libLLVM.so.21.1", "libLLVM.so.22.1", "libLLVM-21.so", "libLLVM-22.so", "libLLVM.so"] {
            match Self::open(name) {
                Ok(llvm) => return Ok(llvm),
                Err(error) => errors.push(format!("{name}: {error}")),
            }
        }
        Err(Refusal(format!("AMD instruction decoder unavailable ({})", errors.join("; "))))
    }

    fn open(name: &str) -> Result<Self, libloading::Error> {
        // SAFETY: load only the system LLVM C API. The library is retained for
        // the process lifetime along with every function pointer from it.
        unsafe {
            let library = Library::new(name)?;
            let create = *library.get::<Create>(b"LLVMCreateDisasmCPUFeatures\0")?;
            let disasm = *library.get::<Disasm>(b"LLVMDisasmInstruction\0")?;
            let dispose = *library.get::<Dispose>(b"LLVMDisasmDispose\0")?;
            let target_info = *library.get::<Init>(b"LLVMInitializeAMDGPUTargetInfo\0")?;
            let target_mc = *library.get::<Init>(b"LLVMInitializeAMDGPUTargetMC\0")?;
            let disassembler = *library.get::<Init>(b"LLVMInitializeAMDGPUDisassembler\0")?;
            let id = if let Ok(version) = library.get::<Version>(b"LLVMGetVersion\0") {
                let (mut major, mut minor, mut patch) = (0, 0, 0);
                version(&mut major, &mut minor, &mut patch);
                format!("{name}/{major}.{minor}.{patch}")
            } else {
                name.to_owned()
            };
            target_info();
            target_mc();
            disassembler();
            Ok(Self { _library: library, create, disasm, dispose, id })
        }
    }
}

fn llvm() -> Result<&'static Llvm, Refusal> {
    static LLVM: OnceLock<Result<Llvm, Refusal>> = OnceLock::new();
    LLVM.get_or_init(Llvm::load).as_ref().map_err(Clone::clone)
}

/// The decoder identity for a native program store key.
pub fn listing_decoder_id() -> Result<&'static str, Refusal> {
    Ok(&llvm()?.id)
}

struct Context {
    llvm: &'static Llvm,
    handle: *mut c_void,
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: this non-null handle is owned by this context.
        unsafe { (self.llvm.dispose)(self.handle) }
    }
}

/// A labeled ACO listing of already rewritten guest gfx1013 words. Each call
/// owns a separate LLVM disassembly context, so concurrent shader preparation
/// does not share decoder state. Unavailable or unsupported instructions are
/// clean refusals. No subprocess or temporary file is needed.
pub fn listing(words: &[u32], code_base: u64, wave: u8) -> Result<String, Refusal> {
    let features = match wave {
        32 => c"+wavefrontsize32,-wavefrontsize64",
        64 => c"+wavefrontsize64,-wavefrontsize32",
        _ => return Err(Refusal(format!("unsupported guest wave size {wave}"))),
    };
    let llvm = llvm()?;
    // SAFETY: C strings and null optional callbacks follow the LLVM C API.
    let handle = unsafe { (llvm.create)(c"amdgcn-amd-amdhsa".as_ptr(), c"gfx1013".as_ptr(), features.as_ptr(), std::ptr::null_mut(), 0, std::ptr::null_mut(), std::ptr::null_mut()) };
    if handle.is_null() {
        return Err(Refusal(format!("LLVM cannot decode gfx1013 wave{wave}")));
    }
    let context = Context { llvm, handle };
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut text = [0 as c_char; 2048];
    listing_with(words, |pc, _| {
        let address = code_base.checked_add(u64::from(pc)).ok_or_else(|| Refusal("guest instruction address overflow".into()))?;
        let remaining = &mut bytes[pc as usize..];
        text.fill(0);
        // SAFETY: the remaining input and output buffers are valid for their
        // lengths and the decoder context is exclusive to this call.
        let size = unsafe { (context.llvm.disasm)(context.handle, remaining.as_mut_ptr(), remaining.len() as u64, address, text.as_mut_ptr(), text.len()) };
        if size == 0 || *text.last().unwrap() != 0 {
            return Err(Refusal(format!("{pc:#x}: LLVM cannot decode instruction")));
        }
        // SAFETY: the buffer is zero-initialized and has a terminating zero.
        let inst = unsafe { CStr::from_ptr(text.as_ptr()) }.to_str().map_err(|_| Refusal(format!("{pc:#x}: non-UTF8 instruction")))?;
        Ok((size, inst.to_owned()))
    })
}
