//! The x86 side of the instruction tests: an x86-64 process that runs one instruction on a given
//! state and reports the state after it. Built for x86_64 (on a Mac it runs under Rosetta).
//!
//! Requests on stdin, one at a time: the instruction (1 length byte, 15 bytes, encoded for
//! [`TEST_RIP`]), a [`Cpu`] and the [`TEST_MEM_SIZE`] bytes of memory at [`TEST_MEM`]. Reply on
//! stdout: the `Cpu` and the memory after the instruction. `fs_base` is not applied.

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    eprintln!("recomp-oracle runs x86-64 code: build it for an x86_64 target");
    std::process::exit(2);
}

#[cfg(target_arch = "x86_64")]
fn main() {
    oracle::main();
}

#[cfg(target_arch = "x86_64")]
mod oracle {
    use iced_x86::{BlockEncoder, BlockEncoderOptions, Code, Instruction, InstructionBlock, MemoryOperand, Register};
    use recomp::state::{Cpu, TEST_MEM, TEST_MEM_SIZE, TEST_RIP, off};
    use std::io::{Read, Write};

    const STUB: u64 = TEST_MEM + 0x10_0000;
    const BACK: u64 = TEST_MEM + 0x10_0c00;
    const DATA: u64 = TEST_MEM + 0x10_1000;
    const IN: u64 = DATA;
    const OUT: u64 = DATA + 0x400;
    const HOST_RSP: u64 = DATA + 0x800;
    const HOST_MXCSR: u64 = DATA + 0x808;
    /// The x87 state, as an fxsave image.
    const FX: u64 = DATA + 0xa00;
    const SPAN: usize = 0x10_2000;

    fn m(addr: u64) -> MemoryOperand {
        MemoryOperand::with_base_displ(Register::RIP, addr as i64)
    }

    const GPRS: [Register; 16] = [
        Register::RAX,
        Register::RCX,
        Register::RDX,
        Register::RBX,
        Register::RSP,
        Register::RBP,
        Register::RSI,
        Register::RDI,
        Register::R8,
        Register::R9,
        Register::R10,
        Register::R11,
        Register::R12,
        Register::R13,
        Register::R14,
        Register::R15,
    ];
    const SAVED: [Register; 6] = [Register::RBX, Register::RBP, Register::R12, Register::R13, Register::R14, Register::R15];

    fn xmm(i: usize) -> Register {
        unsafe { std::mem::transmute::<u8, Register>(Register::XMM0 as u8 + i as u8) }
    }
    fn ymm(i: usize) -> Register {
        unsafe { std::mem::transmute::<u8, Register>(Register::YMM0 as u8 + i as u8) }
    }

    fn encode(ip: u64, list: &[Instruction]) -> Vec<u8> {
        let block = InstructionBlock::new(list, ip);
        BlockEncoder::encode(64, block, BlockEncoderOptions::NONE).expect("stub encodes").code_buffer
    }

    /// The entry (at STUB) and the return path (at BACK).
    fn stubs() -> (Vec<u8>, Vec<u8>) {
        let i1 = |c, a: MemoryOperand| Instruction::with1(c, a).unwrap();
        let r1 = |c, a: Register| Instruction::with1(c, a).unwrap();
        let mut e = Vec::new();
        for r in SAVED {
            e.push(r1(Code::Push_r64, r));
        }
        e.push(Instruction::with2(Code::Mov_rm64_r64, m(HOST_RSP), Register::RSP).unwrap());
        e.push(i1(Code::Stmxcsr_m32, m(HOST_MXCSR)));
        e.push(i1(Code::Fxrstor64_m512byte, m(FX)));
        e.push(i1(Code::Ldmxcsr_m32, m(IN + off::MXCSR as u64)));
        e.push(i1(Code::Push_rm64, m(IN + off::RFLAGS as u64)));
        e.push(Instruction::with(Code::Popfq));
        for i in 0..16 {
            e.push(Instruction::with2(Code::VEX_Vmovdqu_xmm_xmmm128, xmm(i), m(IN + (off::XMM + 16 * i as u32) as u64)).unwrap());
            e.push(Instruction::with4(Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8, ymm(i), ymm(i), m(IN + (off::YMM_HI + 16 * i as u32) as u64), 1).unwrap());
        }
        for (i, r) in GPRS.iter().enumerate() {
            e.push(Instruction::with2(Code::Mov_r64_rm64, *r, m(IN + 8 * i as u64)).unwrap());
        }
        e.push(Instruction::with_branch(Code::Jmp_rel32_64, TEST_RIP).unwrap());
        let mut b = Vec::new();
        for (i, r) in GPRS.iter().enumerate() {
            b.push(Instruction::with2(Code::Mov_rm64_r64, m(OUT + 8 * i as u64), *r).unwrap());
        }
        b.push(Instruction::with2(Code::Mov_r64_rm64, Register::RSP, m(HOST_RSP)).unwrap());
        b.push(Instruction::with(Code::Pushfq));
        b.push(i1(Code::Pop_rm64, m(OUT + off::RFLAGS as u64)));
        b.push(Instruction::with(Code::Cld));
        for i in 0..16 {
            b.push(Instruction::with2(Code::VEX_Vmovdqu_xmmm128_xmm, m(OUT + (off::XMM + 16 * i as u32) as u64), xmm(i)).unwrap());
            b.push(Instruction::with3(Code::VEX_Vextractf128_xmmm128_ymm_imm8, m(OUT + (off::YMM_HI + 16 * i as u32) as u64), ymm(i), 1).unwrap());
        }
        b.push(i1(Code::Stmxcsr_m32, m(OUT + off::MXCSR as u64)));
        b.push(i1(Code::Fxsave64_m512byte, m(FX)));
        b.push(i1(Code::Ldmxcsr_m32, m(HOST_MXCSR)));
        b.push(Instruction::with(Code::VEX_Vzeroupper));
        for r in SAVED.iter().rev() {
            b.push(r1(Code::Pop_r64, *r));
        }
        b.push(Instruction::with(Code::Retnq));
        (encode(STUB, &e), encode(BACK, &b))
    }

    pub fn main() {
        unsafe {
            let p = libc::mmap(TEST_MEM as *mut _, SPAN, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED, -1, 0);
            assert_eq!(p as u64, TEST_MEM, "mapping the test window");
        }
        let (entry, back) = stubs();
        let put = |at: u64, b: &[u8]| unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), at as *mut u8, b.len()) };
        put(STUB, &entry);
        put(BACK, &back);
        let run: extern "C" fn() = unsafe { std::mem::transmute(STUB) };
        let mut stdin = std::io::stdin().lock();
        let mut stdout = std::io::stdout().lock();
        let mut req = vec![0u8; 16 + off::SIZE as usize + TEST_MEM_SIZE];
        loop {
            if stdin.read_exact(&mut req).is_err() {
                return;
            }
            let n = req[0] as usize;
            let mut code = req[1..1 + n].to_vec();
            // jmp BACK
            let rel = (BACK as i64 - (TEST_RIP as i64 + n as i64 + 5)) as i32;
            code.push(0xe9);
            code.extend_from_slice(&rel.to_le_bytes());
            put(TEST_RIP, &code);
            put(IN, &req[16..16 + off::SIZE as usize]);
            // The x87 part of the fxsave image from the Cpu's (MXCSR valid in it).
            let x87 = &req[16 + off::X87 as usize..16 + off::X87 as usize + 160];
            let mut fx = [0u8; 160];
            fx.copy_from_slice(x87);
            fx[6..24].fill(0);
            fx[24..28].copy_from_slice(&0x1f80u32.to_le_bytes());
            fx[28..32].copy_from_slice(&0xffffu32.to_le_bytes());
            put(FX, &fx);
            put(TEST_MEM, &req[16 + off::SIZE as usize..]);
            run();
            let out = unsafe { std::slice::from_raw_parts(OUT as *const u8, off::SIZE as usize) };
            let mut cpu = Cpu::from_bytes(out);
            cpu.fs_base = 0;
            let fx = unsafe { std::slice::from_raw_parts(FX as *const u8, 160) };
            cpu.x87[0..6].copy_from_slice(&fx[0..6]);
            cpu.x87[32..160].copy_from_slice(&fx[32..160]);
            let mem = unsafe { std::slice::from_raw_parts(TEST_MEM as *const u8, TEST_MEM_SIZE) };
            stdout.write_all(cpu.as_bytes()).unwrap();
            stdout.write_all(mem).unwrap();
            stdout.flush().unwrap();
        }
    }
}
