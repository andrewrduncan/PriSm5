//! The Metal backend, moved out of `runtime` (ARCH-SPEC M1, 2026-12-20). It does not build as a
//! crate yet: its files still name the runtime's items as `crate::...`. The Mac agent re-targets
//! it at `gpu-backend` / `gpu-hal`; README.md lists what it used from the runtime.
