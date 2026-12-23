//! PM4 opcodes and the private packets our Agc writers emit (`[NOP header, DS_MAGIC, op, args...]`).
//! The title's inline PM4 and our writers share one packet format; the walker parses both.

// PM4 type-3 opcodes (gfx10; AMD's open-source headers, see docs/PROVENANCE.md).
pub mod op {
    pub const NOP: u32 = 0x10;
    pub const SET_BASE: u32 = 0x11;
    pub const CLEAR_STATE: u32 = 0x12;
    pub const INDEX_BUFFER_SIZE: u32 = 0x13;
    pub const DISPATCH_DIRECT: u32 = 0x15;
    pub const DISPATCH_INDIRECT: u32 = 0x16;
    pub const SET_PREDICATION: u32 = 0x20;
    pub const ATOMIC_GDS: u32 = 0x1D;
    pub const ATOMIC_MEM: u32 = 0x1E;
    pub const COND_EXEC: u32 = 0x22;
    pub const DRAW_INDIRECT: u32 = 0x24;
    pub const DRAW_INDEX_INDIRECT: u32 = 0x25;
    pub const INDEX_BASE: u32 = 0x26;
    pub const DRAW_INDEX_2: u32 = 0x27;
    pub const CONTEXT_CONTROL: u32 = 0x28;
    pub const INDEX_TYPE: u32 = 0x2A;
    pub const DRAW_INDIRECT_MULTI: u32 = 0x2C;
    pub const DRAW_INDEX_AUTO: u32 = 0x2D;
    pub const NUM_INSTANCES: u32 = 0x2F;
    pub const DRAW_INDEX_MULTI_AUTO: u32 = 0x30;
    pub const DRAW_INDEX_OFFSET_2: u32 = 0x35;
    pub const WRITE_DATA: u32 = 0x37;
    pub const DRAW_INDEX_INDIRECT_MULTI: u32 = 0x38;
    pub const MEM_SEMAPHORE: u32 = 0x39;
    pub const WAIT_REG_MEM: u32 = 0x3C;
    pub const INDIRECT_BUFFER: u32 = 0x3F;
    pub const COPY_DATA: u32 = 0x40;
    pub const PFP_SYNC_ME: u32 = 0x42;
    pub const COND_WRITE: u32 = 0x45;
    pub const EVENT_WRITE: u32 = 0x46;
    pub const RELEASE_MEM: u32 = 0x49;
    pub const DMA_DATA: u32 = 0x50;
    pub const ACQUIRE_MEM: u32 = 0x58;
    pub const REWIND: u32 = 0x59;
    pub const PRIME_UTCL2: u32 = 0x5D;
    pub const LOAD_UCONFIG_REG: u32 = 0x5E;
    pub const LOAD_SH_REG: u32 = 0x5F;
    pub const LOAD_CONTEXT_REG: u32 = 0x61;
    pub const LOAD_SH_REG_INDEX: u32 = 0x63;
    pub const SET_CONFIG_REG: u32 = 0x68;
    pub const SET_CONTEXT_REG: u32 = 0x69;
    pub const SET_CONTEXT_REG_INDEX: u32 = 0x6A;
    pub const SET_SH_REG: u32 = 0x76;
    pub const SET_SH_REG_OFFSET: u32 = 0x77;
    pub const SET_UCONFIG_REG: u32 = 0x79;
    pub const SET_UCONFIG_REG_INDEX: u32 = 0x7A;
    pub const WAIT_REG_MEM64: u32 = 0x93;
    pub const SET_SH_REG_INDEX: u32 = 0x9B;
    pub const LOAD_CONTEXT_REG_INDEX: u32 = 0x9F;
}

/// VGT_INDEX_TYPE (uconfig 0x3090C) as a uconfig dword index.
pub const REG_VGT_INDEX_TYPE: u32 = 0x243;

/// First payload dword of private NOP packets ("DSHP").
pub const DS_MAGIC: u32 = 0x5048_5344;

/// Private NOP payload operations (`[hdr, DS_MAGIC, op, args...]`).
pub mod pop {
    pub const FLIP: u32 = 1; // handle, index, mode, arg lo, arg hi
    pub const WAIT_SAFE_FOR_RENDERING: u32 = 2; // handle, index
    pub const WORKLOADS_ACTIVE: u32 = 3; // stream, count, ids...
    pub const WORKLOAD_COMPLETE: u32 = 4; // stream, id
    pub const PUSH_MARKER: u32 = 5; // color, chars...
    pub const SET_MARKER: u32 = 6; // color, chars...
    pub const POP_MARKER: u32 = 7;
    pub const BRANCH: u32 = 8; // mode|func<<8, cmp lo, hi, mask lo, hi, ref lo, hi, b1 lo, hi, size1|cp<<28, b2 lo, hi, size2|cp<<28
    pub const DRAW_INDEX_MULTI_INSTANCED: u32 = 9; // count, addr lo, hi, ids lo, hi, instances, initiator
    pub const LOD_STATS: u32 = 10; // buffer lo, hi, size, flags
    pub const ACB_RESET: u32 = 11; // op
    pub const CONTEXT_STATE: u32 = 12; // operation
    pub const WORKLOAD_INACTIVE: u32 = 13; // stream, then five zero words
}
