//! Additional page-fault evidence, collected by the recovery service, never the signal handler.
//! Reserved host memory alone does not establish a guest allocation or permission to commit it.

#[path = "fault_memory.rs"]
mod fault_memory;

fn read_words(address: u64, words: &mut [u64]) -> bool {
    let len = std::mem::size_of_val(words);
    if address.checked_add(len as u64).is_none() { return false; }
    unsafe { crate::platform::sys::read_memory(address, words.as_mut_ptr().cast(), len) == len as isize }
}

pub(super) fn unrecovered(address: u64, rip: u64, pointers: [u64; 4]) {
    let locations = [("fault", address), ("rbx", pointers[0]), ("rsi", pointers[1]),
        ("rdi", pointers[2]), ("rsp", pointers[3])];
    if let Some(memory) = crate::mem::MEM.try_lock() {
        for (name, at) in locations {
            crate::error!("fault context {name} {at:#x}: guest VMA {:?}", memory.find(at));
        }
        let before = memory.vmas.range(..=address).next_back().map(|(_, v)| v);
        let after = memory.vmas.range(address..).next().map(|(_, v)| v);
        crate::error!("fault neighboring VMAs: before={before:?}; after={after:?}");
    } else {
        crate::error!("fault guest VMAs unavailable: memory map lock busy (not evidence of an unmapped guest range)");
    }
    // Windows already includes these notes in its fatal report. The Linux signal handler
    // cannot lock or symbolize; the service can, before releasing the faulting thread.
    for (name, at) in locations {
        if !(crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(&at) { continue; }
        crate::error!("fault context {name} {at:#x}: file-read history {:?}", crate::platform::file_hooks::read_history(at));
        let notes = crate::mem::unmaps_covering(at);
        crate::error!("fault context {name} {at:#x}: recent unmap/protection notes {notes:?}");
        if let Some(history) = crate::gpu::resident::writeback_history(at) {
            crate::error!("fault context {name} {at:#x}: mirror write-backs {history}");
        }
    }
    // PPSA01341 01.007.000's four-byte stream read. This is observation only: a zero
    // available length may be an unchecked-stream sentinel, not necessarily corruption.
    // In the tour fault cursor=0x55fffe and available=0; the unsigned remaining count
    // wrapped, bypassing the refill branch. Do not recover by inventing zero-filled data.
    if rip == crate::mem::MODULE_BASE + 0x813a72 {
        let mut fields = [0u64; 7];
        if let Some(at) = pointers[0].checked_add(0x108) {
            if read_words(at, &mut fields) {
                let [cursor, available, refill, buffer, field128, consumed, field138] = fields;
                crate::error!("fault stream object {:#x}: cursor={cursor:#x} available={available:#x} remaining_unsigned={:#x} cursor_past_available={} refill_arg={refill:#x} buffer={buffer:#x} computed_source={:?} field128={field128:#x} consumed={consumed:#x} field138={field138:#x}",
                    pointers[0], available.wrapping_sub(cursor), cursor > available, buffer.checked_add(cursor));
                crate::error!("fault stream buffer: {}", crate::mem::describe_host(buffer, 1));
                let mut vtable = [0];
                if read_words(pointers[0], &mut vtable) {
                    let mut methods = [0u64; 4];
                    if read_words(vtable[0], &mut methods) {
                        crate::error!("fault stream vtable {:#x}: methods {methods:#x?}", vtable[0]);
                    }
                }
            } else {
                crate::error!("fault stream object unreadable at {:#x}", pointers[0]);
            }
        }
    }
}

/// The names of a request's further registers.
const OTHERS: [&str; 12] = ["rax", "rcx", "rdx", "rbp", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];

/// For every register that points into the guest's memory: the words there and the GPU work that
/// wrote them (`DS_WRITE_HIST=1`). A pointer or a vtable changed under the title's code shows as a
/// value of another kind among its neighbours.
pub(super) fn written(fault: u64, rip: u64, pointers: [u64; 4], others: [u64; 12], cutoff:crate::write_history::Cutoff) {
    fault_memory::report(rip, pointers, others, cutoff);
    if crate::write_history::on() { runtime_writes(fault, rip, pointers, others, cutoff); }
    if !crate::gpu::writehist::on() {
        return;
    }
    let named = ["rbx", "rsi", "rdi", "rsp"].into_iter().zip(pointers).chain(OTHERS.into_iter().zip(others));
    for (name, at) in named {
        if !(crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(&at) {
            continue;
        }
        let from = (at & !7).saturating_sub(0x20);
        let mut words = [0u64; 12];
        if !read_words(::platform::guestspace::host(from), &mut words) {
            continue;
        }
        crate::error!("fault words {name} {at:#x}: from {from:#x} {words:x?}; GPU writes over them {}", crate::gpu::writehist::near(from, 96));
    }
    let read = |at: u64, words: &mut [u64]| (crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(&at) && read_words(::platform::guestspace::host(at), words);
    let roots: Vec<u64> = pointers.into_iter().chain(others).collect();
    let held = holders(fault, &roots, &read);
    if held.is_empty() {
        crate::error!("fault value {fault:#x}: in no memory near what the registers point to");
    }
    for (at, path) in held {
        let from = at.saturating_sub(0x40);
        let mut words = [0u64; 16];
        read(from, &mut words);
        crate::error!(
            "fault value {fault:#x} held at {at:#x} (reached by {path:x?}): from {from:#x} {words:x?}; GPU writes over it {}; unmaps {:?}",
            crate::gpu::writehist::near(at, 8),
            crate::mem::unmaps_covering(at)
        );
    }
}

/// Where the faulting address came from: words that hold it, or one up to a page before it (the
/// access added a field's offset), in what the registers point to and what that points to, up to
/// eight pointers away (a list's links), with the way there. The first four, the nearest first.
fn holders(fault: u64, roots: &[u64], read: &dyn Fn(u64, &mut [u64]) -> bool) -> Vec<(u64, Vec<u64>)> {
    const OBJECTS: usize = 1 << 14;
    let mut seen: std::collections::HashSet<u64> = Default::default();
    let mut queue: std::collections::VecDeque<(u64, Vec<u64>)> = roots.iter().map(|&r| (r & !7, Vec::new())).collect();
    let mut found = Vec::new();
    while let Some((at, path)) = queue.pop_front() {
        if seen.len() >= OBJECTS || found.len() >= 4 {
            break;
        }
        if !seen.insert(at) {
            continue;
        }
        // (A register may point into a table: more of it than of an object a link leads to.)
        let mut words = [0u64; 256];
        let n = if path.is_empty() && read(at, &mut words) { 256 } else { 16 };
        if n == 16 && !read(at, &mut words[..16]) {
            continue;
        }
        let mut way = path.clone();
        way.push(at);
        for (k, &w) in words[..n].iter().enumerate() {
            if w != 0 && w <= fault && fault - w < 0x1000 && fault >= 0x1000 {
                found.push((at + 8 * k as u64, way.clone()));
            } else if way.len() < 8 && w & 7 == 0 {
                queue.push_back((w, way.clone()));
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    /// A list whose third link was written over: the link is found from the table's register.
    #[test]
    fn the_word_that_held_a_bad_link_is_found() {
        let mem: std::collections::HashMap<u64, u64> = [(0x10_0040, 0x20_0000), (0x20_0010, 0x30_0000), (0x30_0010, 0x1_0000_0003)].into();
        let read = |at: u64, words: &mut [u64]| {
            let there = (0x10_0000..0x40_0000).contains(&at);
            if there {
                words.iter_mut().enumerate().for_each(|(k, w)| *w = mem.get(&(at + 8 * k as u64)).copied().unwrap_or(0));
            }
            there
        };
        let held = super::holders(0x1_0000_0003, &[5, 0x10_0000], &read);
        assert_eq!(held, [(0x30_0010, vec![0x10_0000, 0x20_0000, 0x30_0000])]);
        assert!(super::holders(0x7777_0000, &[0x10_0000], &read).is_empty());
    }

    use super::*;

    #[test]
    fn diagnostic_reads_do_not_fault_on_reserved_pages() {
        const PAGE: usize = crate::platform::vm::PAGE;
        let memory = crate::platform::vm::Reservation::new_at(0, 2 * PAGE).unwrap();
        memory.protect(0, PAGE, crate::platform::vm::READ | crate::platform::vm::WRITE).unwrap();
        let mut words = [0; 2];
        assert!(read_words(memory.base() as u64, &mut words), "at {:#x}: {}", memory.base() as u64, std::io::Error::last_os_error());
        assert_eq!(words, [0, 0]);
        assert!(!read_words(memory.base() as u64 + PAGE as u64, &mut words));
        assert!(!read_words(memory.base() as u64 + PAGE as u64 - 8, &mut words));
        assert!(!read_words(u64::MAX, &mut words));
    }
}

fn runtime_writes(fault:u64, rip:u64, pointers:[u64;4], others:[u64;12], cutoff:crate::write_history::Cutoff) {
    let values=[others[0],pointers[0],others[1],others[2],pointers[2],pointers[1],others[3],pointers[3],others[4],others[5],others[6],others[7],others[8],others[9],others[10],others[11]];
    let names=["rax","rbx","rcx","rdx","rdi","rsi","rbp","rsp","r8","r9","r10","r11","r12","r13","r14","r15"];
    let report=|name:&str,at:u64| {
        if !(crate::mem::GUEST_BASE..crate::mem::GUEST_END).contains(&at) {return;}
        let from=at.saturating_sub(64);let mut words=[0u64;16];
        let readable=read_words(::platform::guestspace::host(from),&mut words);
        crate::error!("runtime writers {name} {at:#x}, +/-64 bytes from {from:#x}: readable={readable}, words={words:x?}; writes={:?}; file reads={:?}",crate::write_history::near_before(from,128,cutoff),crate::platform::file_hooks::read_history(at));
    };
    report("fault",fault);
    for (name,at) in names.into_iter().zip(values) {report(name,at);}
    let start=rip.saturating_sub(64);let mut code=[0u8;80];
    if unsafe {crate::platform::sys::read_memory(::platform::guestspace::host(start),code.as_mut_ptr().cast(),code.len())}!=code.len() as isize {return;}
    let read=|at:u64| {let mut word=[0u64];read_words(::platform::guestspace::host(at),&mut word).then_some(word[0])};
    for (slot,load) in source_slots(start,&code,rip,values,&read) {
        crate::error!("runtime writer pointer-source candidate {slot:#x}, load at {load:#x}: bounded straight-line MOV/ADD replay matches the fault register; not an execution trace");
        report("pointer-source",slot);
    }
}

/// Replays supported loads/arithmetic ending exactly at RIP. A candidate is retained only
/// when the pointer used by the faulting instruction agrees with the captured register.
/// This is deliberately bounded and reports candidates, not reconstructed execution history.
fn source_slots(start:u64,code:&[u8],rip:u64,initial:[u64;16],read:&dyn Fn(u64)->Option<u64>)->Vec<(u64,u64)> {
    use iced_x86::{Decoder,DecoderOptions,Instruction,Mnemonic,OpKind,Register,InstructionInfoFactory,OpAccess};
    const REGS:[Register;16]=[Register::RAX,Register::RBX,Register::RCX,Register::RDX,Register::RDI,Register::RSI,Register::RBP,Register::RSP,Register::R8,Register::R9,Register::R10,Register::R11,Register::R12,Register::R13,Register::R14,Register::R15];
    let index=|r:Register| REGS.iter().position(|&x|x==r.full_register());
    let at_fault=(rip-start) as usize;if at_fault>=code.len(){return Vec::new();}
    let fault=Decoder::with_ip(64,&code[at_fault..],rip,DecoderOptions::NONE).decode();
    let Some(target)=index(fault.memory_base()) else {return Vec::new()};
    let address=|i:&Instruction,regs:&[Option<u64>;16]|->Option<u64> {
        if i.is_ip_rel_memory_operand(){return Some(i.ip_rel_memory_address());}
        if !matches!(i.memory_segment(),Register::DS|Register::SS){return None;}
        let get=|r:Register|if r==Register::None {Some(0)} else {index(r).and_then(|k|regs[k])};
        Some(get(i.memory_base())?.wrapping_add(get(i.memory_index())?.wrapping_mul(i.memory_index_scale() as u64)).wrapping_add(i.memory_displacement64()))
    };
    let mut out=Vec::new();let mut info=InstructionInfoFactory::new();
    for offset in 0..at_fault {
        let mut d=Decoder::with_ip(64,&code[offset..at_fault],start+offset as u64,DecoderOptions::NONE);
        let mut regs=initial.map(Some);let mut slots=[None;16];let mut valid=true;let mut jumped_to_fault=false;
        while d.can_decode() {
            let i=d.decode();if i.is_invalid() {valid=false;break;}
            if i.flow_control()==iced_x86::FlowControl::ConditionalBranch && i.near_branch_target()==rip {jumped_to_fault=true;break;}
            if i.flow_control()!=iced_x86::FlowControl::Next {valid=false;break;}
            let dst=index(i.op0_register());let mut handled=None;
            if let Some(k)=dst.filter(|&k|i.op0_kind()==OpKind::Register && i.op0_register()==REGS[k]) {
                match (i.mnemonic(),i.op1_kind()) {
                    (Mnemonic::Mov,OpKind::Memory)=>{
                        let a=address(&i,&regs);regs[k]=a.and_then(read);slots[k]=a.map(|a|(a,i.ip()));handled=Some(k);
                    }
                    (Mnemonic::Mov,OpKind::Register)=>{regs[k]=index(i.op1_register()).and_then(|x|regs[x]);slots[k]=index(i.op1_register()).and_then(|x|slots[x]);handled=Some(k);}
                    (Mnemonic::Add|Mnemonic::Sub,OpKind::Immediate8to64)=>{
                        let v=i.immediate8to64() as u64;regs[k]=regs[k].map(|x|if i.mnemonic()==Mnemonic::Add{x.wrapping_add(v)}else{x.wrapping_sub(v)});handled=Some(k);
                    }
                    (Mnemonic::Lea,OpKind::Memory)=>{regs[k]=address(&i,&regs);slots[k]=None;handled=Some(k);}
                    _=>{}
                }
            }
            for r in info.info(&i).used_registers() {
                if matches!(r.access(),OpAccess::Write|OpAccess::CondWrite|OpAccess::ReadWrite|OpAccess::ReadCondWrite) {
                    if let Some(k)=index(r.register()).filter(|k|Some(*k)!=handled) {regs[k]=None;slots[k]=None;}
                }
            }
        }
        if valid && (d.ip()==rip || jumped_to_fault) && regs[target]==Some(initial[target]) {
            if let Some(slot)=slots[target] {if !out.contains(&slot){out.push(slot);}}
        }
    }
    out.truncate(8);out
}

#[cfg(test)]
#[test]
fn pointer_source_replay_finds_nested_load_and_field_adjustment() {
    // mov rax,[rsp+60h]; shr rdx,1; mov rax,[rax+48h]; add rax,4; cmp [rax],rsi
    let code=[0x48,0x8b,0x44,0x24,0x60,0x48,0xd1,0xea,0x48,0x8b,0x40,0x48,0x48,0x83,0xc0,4,0x48,0x39,0x30];
    let mut regs=[0;16];regs[0]=0xbd99c0bc3f0e702b;regs[7]=0x10000;
    let read=|a|match a {0x10060=>Some(0x20000),0x20048=>Some(0xbd99c0bc3f0e7027),_=>None};
    assert!(source_slots(0x8000,&code,0x8010,regs,&read).contains(&(0x20048,0x8008)));
}

#[cfg(test)]
#[test]
fn pointer_source_replay_follows_a_branch_directly_to_the_fault() {
    // mov rcx,[r8+20h]; cmp rcx,r8; ja fault; (unexecuted bytes); fault:mov rbx,[rcx+38h]
    let mut code=vec![0x49,0x8b,0x48,0x20,0x4c,0x39,0xc1,0x77,0x26];
    code.extend([0xcc;0x26]);let rip=0x8000+code.len() as u64;code.extend([0x48,0x8b,0x59,0x38]);
    let mut regs=[0;16];regs[2]=0x723e65d53426f724;regs[8]=0x1149fe3bc0;
    let read=|at|(at==0x1149fe3be0).then_some(0x723e65d53426f724);
    assert!(source_slots(0x8000,&code,rip,regs,&read).contains(&(0x1149fe3be0,0x8000)));
}
