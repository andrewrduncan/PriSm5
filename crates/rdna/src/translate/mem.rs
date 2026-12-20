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
mod image;
mod inputs;
mod interp;
mod lds;
mod marks;
mod paging;
mod runs;
mod sample;
mod smem;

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
pub(super) use global::{global, guest_global, scratch};
pub(super) use image::image;
pub(super) use inputs::stage_inputs;
pub(super) use interp::{interp, interp16};
pub(super) use lds::ds;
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
