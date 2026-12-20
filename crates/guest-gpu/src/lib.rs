//! The guest GPU front end (ARCH-SPEC.md §2, §3): PM4 parser and decode-once, register-group
//! snapshots, the guest work IR, the queue/label/flip model, capture format, program identity,
//! tiling and swizzle tables. No host GPU API types.

pub mod ir;
pub mod opcodes;
pub mod pm4;
pub mod registers;
pub mod state;
pub mod walk;
pub mod worklist;
