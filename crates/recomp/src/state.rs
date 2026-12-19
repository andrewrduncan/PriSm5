//! The guest CPU's state as translated code and its harnesses keep it in memory, and the
//! fixed assignment of guest registers to host ones.

/// x86 flag bits in RFLAGS.
pub mod flag {
    pub const CF: u64 = 1 << 0;
    pub const PF: u64 = 1 << 2;
    pub const AF: u64 = 1 << 4;
    pub const ZF: u64 = 1 << 6;
    pub const SF: u64 = 1 << 7;
    pub const DF: u64 = 1 << 10;
    pub const OF: u64 = 1 << 11;
    /// The six arithmetic flags.
    pub const ARITH: u64 = CF | PF | AF | ZF | SF | OF;
}

/// A guest thread's registers, in the layout translated code addresses them by (`x27` points
/// here while it runs).
#[repr(C, align(16))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cpu {
    /// rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8-r15 (x86's encoding order).
    pub gpr: [u64; 16],
    pub rflags: u64,
    pub rip: u64,
    pub fs_base: u64,
    pub mxcsr: u32,
    pub _pad: u32,
    /// xmm0-15 (the low 128 bits of ymm0-15), as two 64-bit halves each.
    pub xmm: [[u64; 2]; 16],
    /// The high 128 bits of ymm0-15.
    pub ymm_hi: [[u64; 2]; 16],
    /// The x87 unit, as the first 160 bytes of an `fxsave` image: FCW (0), FSW (2, TOP in
    /// bits 11-13), the abridged tag byte (4, a bit per physical register, set when valid),
    /// the last instruction's details (6-23, not kept), MXCSR's place (24-31, unused here),
    /// ST(0)-ST(7) (32, 16 bytes each, the 80-bit value in the low 10).
    pub x87: [u8; 160],
    /// The host function translated code calls for an instruction it does not translate:
    /// `extern "C" fn(cpu: *mut Cpu, rip: u64)` (it runs the instruction at `rip` and leaves
    /// `rip` past it).
    pub interp: u64,
    pub _pad2: u64,
}

impl Default for Cpu {
    fn default() -> Cpu {
        let mut x87 = [0u8; 160];
        // finit: FCW 0x37f, the stack empty.
        x87[0..2].copy_from_slice(&0x37fu16.to_le_bytes());
        Cpu { gpr: [0; 16], rflags: 0x202, rip: 0, fs_base: 0, mxcsr: 0x1f80, _pad: 0, xmm: [[0; 2]; 16], ymm_hi: [[0; 2]; 16], x87, interp: 0, _pad2: 0 }
    }
}

pub mod off {
    pub const GPR: u32 = 0;
    pub const RFLAGS: u32 = 128;
    pub const RIP: u32 = 136;
    pub const FS_BASE: u32 = 144;
    pub const MXCSR: u32 = 152;
    pub const XMM: u32 = 160;
    pub const YMM_HI: u32 = 416;
    pub const X87: u32 = 672;
    pub const INTERP: u32 = 832;
    pub const SIZE: u32 = 848;
}

const _: () = assert!(std::mem::size_of::<Cpu>() == off::SIZE as usize);

impl Cpu {
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self as *const Cpu as *const u8, off::SIZE as usize) }
    }
    pub fn from_bytes(b: &[u8]) -> Cpu {
        assert!(b.len() >= off::SIZE as usize);
        let mut c = Cpu::default();
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), &mut c as *mut Cpu as *mut u8, off::SIZE as usize) };
        c
    }
}

/// Host (arm64) registers.
pub mod host {
    /// Guest general register `i` (x86 numbering) lives in host `x<i>`.
    pub const fn gpr(i: u32) -> u32 {
        i
    }
    /// Guest `xmm<i>` lives in host `v<i>`.
    pub const fn xmm(i: u32) -> u32 {
        i
    }
    /// Scratch general registers (x18 is the platform's and never touched).
    pub const T: [u32; 9] = [16, 17, 19, 20, 21, 22, 23, 24, 25];
    /// PF and AF, kept where RFLAGS has them (bits 2 and 4), when computed.
    pub const PFAF: u32 = 26;
    /// The `Cpu` of the running thread.
    pub const CPU: u32 = 27;
    /// Scratch vector registers.
    pub const VT: [u32; 16] = [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31];
}

/// The memory window of the single-instruction tests: the same address in the x86 oracle
/// process and the native one (1 TiB: free in both on macOS).
pub const TEST_MEM: u64 = 0x100_0000_0000;
pub const TEST_MEM_SIZE: usize = 0x1000;
/// Where the instruction under test sits in the oracle (its `rip`).
pub const TEST_RIP: u64 = TEST_MEM + 0x10_0800;
