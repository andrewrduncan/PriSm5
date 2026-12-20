//! The VM manager (DESIGN.md §3): guest memory at its own addresses in the GPU VM that RADV and
//! our contexts share. `table` holds the rules; the kernel side (chunk imports through udmabuf,
//! va operations through libdrm) implements `table::Kernel`.

pub mod table;
