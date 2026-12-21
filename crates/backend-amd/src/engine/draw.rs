//! Native draws in the standalone backend (overhaul, NATIVEC A2–A5).
//!
//! The guest's register state at the draw goes to the host through `regmap` unchanged, render
//! targets and depth included: memory is native-owned (only the host GPU touches it), so the
//! guest's addresses, swizzle modes and metadata stay self-consistent. The backend adds what it
//! owns: the lifted ES (NGG primitive) and PS programs, their user data with the attribute ring,
//! and the graphics preamble. One PM4 sequence per draw on the graphics lane.
use super::*;
use crate::pm4::gfx::{attr_ring_bytes, attr_ring_descriptor, preamble_gfx11, GFX12_POS_RING_BYTES, GFX12_RING_BYTES};

/// The attribute ring's allocation. SPI_ATTRIBUTE_RING_SIZE (ATTR_RING_BYTES) is per shader
/// engine, as RADV sizes it (attribute_ring_size_per_se * max_se): one SE's worth let the second
/// SE's exports run past the buffer (VM fault in the guard gap, then a GFX ring timeout). Sized
/// for up to 8 SEs, as the device's SE count is not queried here.
pub(crate) const ATTR_RING_ALLOC: u64 = crate::pm4::gfx::ATTR_RING_BYTES * 8;
