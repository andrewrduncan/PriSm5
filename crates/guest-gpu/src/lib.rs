//! The guest GPU front end (ARCH-SPEC.md §2, §3): PM4 parser and decode-once, register-group
//! snapshots, the guest work IR, the queue/label/flip model, capture format, program identity,
//! tiling and swizzle tables. No host GPU API types. Empty until M4 (M2 skeleton, 2026-12-20).

pub mod pm4;
pub mod registers;
