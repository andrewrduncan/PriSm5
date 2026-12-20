//! The host OS layer (ARCH-SPEC.md §2, §9 A3): `vm` (reserve, map, unmap, protect, query,
//! physical views), `guestmem` (the guest memory manager and its ordered mapping change stream),
//! write tracking, files (APR), threads, time, signals. Linux-native and Windows implementations.
//! Never depends on a backend. Empty until M3 moves the runtime's code here (M2 skeleton,
//! 2026-12-20).
