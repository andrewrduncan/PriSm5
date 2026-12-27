//! Memory, image, interpolation, export and stage-interface semantics: one file per kind of
//! instruction or of access (`mem/`), all of them over the imports and helpers named here.

use super::{e, ok, ImageDim, NumClass, ResSpec, Stage, R, T};
use crate::format::{self, Num};
use crate::{bits, Enc, Inst};
use rspirv::dr::Operand;
use rspirv::spirv::{self, BuiltIn, Decoration, GlslStd450Op as GLOp, ImageOperands, StorageClass, Word};

mod access;
mod atomics;
mod buffer;
mod components;
mod export;
mod global;
pub(crate) mod image;
mod inputs;
mod interp;
mod lds;
mod marks;
mod paging;
mod runs;
mod sample;
mod smem;
pub(super) use smem::real_time;

use access::*;
use atomics::*;
use buffer::*;
use components::*;
use image::*;
use marks::*;
use paging::*;
use runs::*;
use sample::*;

// The entry points: one per encoding, and what starts a stage.
pub(super) use buffer::buffer;
pub(super) use export::export;
pub use export::exports_fit;
pub(super) use global::{global, guest_global, scratch};
pub(super) use image::image;
pub(super) use inputs::stage_inputs;
pub(super) use interp::{interp, interp16};
pub(super) use lds::ds;
pub(super) use paging::Side;
pub(super) use components::{format_runs, RtFormat};
pub(super) use runs::{buf_runs, page_runs, run_load, Member, Span};
pub(super) use paging::gpu_resolved;
#[cfg(test)]
pub(super) use runs::BUF_RUNS_TEST;
pub(super) use smem::{smem, smem_dwords};
// For ray queries (`bvh`), which read guest memory themselves.
pub(super) use access::aligned;
pub(super) use global::guest_ptr;
pub(super) use image::addr_vgpr;
pub(super) use paging::{checked_address, either, load_mirror_address, page_table, preload_addresses, preload_table, pt_translate_on, report_miss, zero_page};
#[cfg(test)]
pub(super) use buffer::load_dwords_for_test;

/// Write packed D16 load results, preserving the upper half of the last
/// destination VGPR when the number of 16-bit components is odd.
fn set_d16_load_results(tr: &mut T, vd: u32, halves: &[Word]) -> R<()> {
    let u = tr.t.u32;
    for (k, pair) in halves.chunks(2).enumerate() {
        let dst = vd + k as u32;
        let value = if pair.len() == 2 {
            let k16 = tr.u(16);
            let high = e(tr.b.shift_left_logical(u, None, pair[1], k16))?;
            e(tr.b.bitwise_or(u, None, pair[0], high))?
        } else {
            let old = tr.vreg(dst)?;
            let high_mask = tr.u(0xffff0000);
            let low_mask = tr.u(0xffff);
            let high = e(tr.b.bitwise_and(u, None, old, high_mask))?;
            let low = e(tr.b.bitwise_and(u, None, pair[0], low_mask))?;
            e(tr.b.bitwise_or(u, None, low, high))?
        };
        tr.set_vreg(dst, value)?;
    }
    Ok(())
}

/// Whether LDS instruction `name` is done under a lock (`atomics::lds_locked_x2`).
pub(super) fn needs_lds_locks(name: &str) -> bool {
    lds::lds_x2_locked(name).is_some()
}
