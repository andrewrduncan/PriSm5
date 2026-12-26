//! Local diagnostics for shader stores that could satisfy the traced label.
use super::*;
use rdna::analysis::{Plan, ResKind};
use std::collections::VecDeque;

enum Writer {
    QueuedCp { packet: u64, opcode: u32, first_word: Option<u32> },
    EncodedCp,
    SkippedShader { packet: u64, program: u64, reason: String },
}

struct Entry {
    queue: QueueId,
    start: u64,
    bytes: u64,
    at: Instant,
    writer: Writer,
}

type History = (VecDeque<Entry>, VecDeque<Entry>);

fn history() -> Option<&'static Mutex<History>> {
    static HISTORY: OnceLock<Option<Mutex<History>>> = OnceLock::new();
    HISTORY.get_or_init(|| std::env::var_os("DS_METAL_AUDIT_LABELS").map(|_| Mutex::default())).as_ref()
}

pub(super) fn enabled() -> bool {
    history().is_some() || label_trace_enabled()
}

fn record(queue: QueueId, start: u64, bytes: u64, writer: Writer) {
    let Some(history) = history() else { return };
    let mut history = history.lock().unwrap();
    let entries = if matches!(writer, Writer::SkippedShader { .. }) {
        &mut history.1
    } else {
        &mut history.0
    };
    if entries.len() == 32_768 {
        entries.pop_front();
    }
    entries.push_back(Entry { queue, start, bytes, at: Instant::now(), writer });
}

pub fn audit_queued_label_writers(queue: QueueId, list: &WorkList) {
    if history().is_none() { return; }
    for work in list.work() {
        if let Some(range) = crate::queue::cp_write_range(work) {
            let first_word = match work.node.op {
                Op::Release(release) if matches!(release.data_kind(), 1 | 2) => Some(release.data as u32),
                Op::Memory(Memory::Write { fixed_address, .. }) => {
                    let data = list.body(work);
                    (if fixed_address { data.last() } else { data.first() }).copied()
                }
                _ => None,
            };
            record(queue, range.start, range.size, Writer::QueuedCp {
                packet: work.node.source.address, opcode: work.node.opcode(), first_word,
            });
        }
    }
}

pub(super) fn encoded_cp(queue: QueueId, start: u64, bytes: u64) {
    record(queue, start, bytes, Writer::EncodedCp);
}

pub fn audit_stalled_label(queue: QueueId, address: u64, bytes: u64) {
    let Some(history) = history() else { return };
    let history = history.lock().unwrap();
    for (entries, kind) in [(&history.0, "CP writes"), (&history.1, "skipped shader store candidates")] {
        let matches = entries.iter().rev().filter(|entry| {
            address < entry.start.saturating_add(entry.bytes) && entry.start < address.saturating_add(bytes)
        }).collect::<Vec<_>>();
        eprintln!("Metal label audit q{} {address:#x}: {} {kind} in recent history", queue.0, matches.len());
        for entry in matches.into_iter().take(12).rev() {
            let Entry { queue, start, bytes, at, writer } = entry;
            match writer {
                Writer::QueuedCp { packet, opcode, first_word } => trace_label(*at, *queue, address, format_args!(
                    "queued CP opcode {opcode:#x} at {packet:#x} writing {start:#x}+{bytes:#x} first word {first_word:x?}",
                )),
                Writer::EncodedCp => trace_label(*at, *queue, address, format_args!("encoded CP write {start:#x}+{bytes:#x}")),
                Writer::SkippedShader { packet, program, reason } => trace_label(*at, *queue, address, format_args!(
                    "skipped shader store candidate at packet {packet:#x} program {program:#x} range {start:#x}+{bytes:#x}: {reason}",
                )),
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Audit {
    plans: HashMap<(draw::Program, u16, u16), Plan>,
}

impl Audit {
    pub(super) fn skipped(
        &mut self,
        gpu: &MetalGpu,
        queue: QueueId,
        list: &WorkList,
        work: &Work,
        reason: &str,
    ) {
        let sh = |index| list.register(work.state, Bank::Shader, index);
        let stages = match work.node.op {
            Op::Dispatch(_) => &[(0x20c, 0x213, 0x240, 0, 16)][..],
            Op::Draw(_) => &[(0xc8, 0x8b, 0x8c, 8, 32), (8, 0xb, 0xc, 0, 32)][..],
            _ => return,
        };
        let regions = gpu.regions.lock().unwrap();
        for &(program, rsrc2, first_user, user_base, user_capacity) in stages {
            let code_base = (u64::from(sh(program)) << 8) | (u64::from(sh(program + 1) & 255) << 40);
            let user_count = ((sh(rsrc2) >> 1) & 31) as u16;
            let uncached;
            let code = if let Some((_, code)) = regions.programs.get(&code_base) {
                code
            } else {
                let Some((base, region)) = regions.find(code_base, 4) else { continue };
                let code = region.guest_words((code_base - base) as usize);
                let Ok(instructions) = rdna::decode_words(code) else { continue };
                let Some(last) = instructions.last() else { continue };
                uncached = draw::Program::new(&code[..(last.pc / 4 + u32::from(last.len)) as usize]);
                &uncached
            };
            if self.plans.len() == 4096 {
                self.plans.clear();
            }
            let plan = self.plans.entry((code.clone(), user_count, user_base)).or_insert_with(|| {
                rdna::decode_program(&code.words).map_or_else(|_| Plan::default(), |instructions| {
                    rdna::analysis::analyze(&instructions, user_count, user_base)
                })
            });
            let user: [u32; 32] = std::array::from_fn(|i| sh(first_user + i));
            let mut resolver = image::Resolver { user: &user[..user_capacity], code_base, regions: &regions };
            for (index, resource) in plan.resources.iter().enumerate().filter(|(_, r)| r.written && !r.runtime) {
                let words = &resource.dwords;
                let range = match resource.kind {
                    ResKind::Buffer => resolver.resolve::<4>(words).ok().map(|v| {
                        let base = u64::from(v[0]) | (u64::from(v[1] & 65535) << 32);
                        let stride = u64::from((v[1] >> 16) & 16383).max(1);
                        let (offset, end) = plan.store_spans.get(index).copied().flatten()
                            .map_or((0, stride * u64::from(v[2])), |(offset, end)| {
                                (u64::from(offset), u64::from(end))
                            });
                        (base + offset, end.saturating_sub(offset))
                    }),
                    ResKind::Image => {
                        if let Ok(t) = resolver.resolve::<8>(words)
                            && let Ok(view) = image::image_view(&gpu.device, t, u32::from(resource.dim), true, false)
                        {
                            for part in view.subresources() {
                                let size = part.bytes.end - part.bytes.start;
                                record(queue, part.bytes.start, size, Writer::SkippedShader {
                                    packet: work.node.source.address, program: code_base, reason: reason_key(reason).to_owned(),
                                });
                                if let Some(label) = traced_write(part.bytes.start, size) {
                                    trace_label(Instant::now(), queue, label, format_args!(
                                        "skipped image store candidate packet {:#x} program {code_base:#x}: {}",
                                        work.node.source.address, reason_key(reason),
                                    ));
                                }
                            }
                        }
                        None
                    }
                    ResKind::Global | ResKind::ImageTable | ResKind::RuntimeImage | ResKind::Sampler => None,
                };
                if let Some((address, bytes)) = range {
                    record(queue, address, bytes, Writer::SkippedShader {
                        packet: work.node.source.address, program: code_base, reason: reason_key(reason).to_owned(),
                    });
                    if let Some(label) = traced_write(address, bytes) {
                        trace_label(Instant::now(), queue, label, format_args!(
                            "skipped shader store candidate packet {:#x} program {code_base:#x} {:?} {address:#x}+{bytes:#x}: {}",
                            work.node.source.address, resource.kind, reason_key(reason),
                        ));
                    }
                }
            }
        }
    }
}
