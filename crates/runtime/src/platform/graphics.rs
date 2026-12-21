//! Shader-construction hooks into the existing renderer.
pub use crate::gpu::tune::precompile;
pub use crate::gpu::precompile::{created_graphics, created};
pub use crate::gpu::{submit, GFX};

pub(crate) fn compute_program_visible(addr: u64) {
    use crate::gpu::translation_ahead::{self, Source};
    translation_ahead::reference(addr, Source::Object);
}

#[cfg(windows)]
pub fn sparse_buffer_binds(input: &[ash::vk::SparseMemoryBind]) -> std::borrow::Cow<'_, [ash::vk::SparseMemoryBind]> {
    std::borrow::Cow::Borrowed(input)
}
#[cfg(unix)]
pub use super::sparse::binds as sparse_buffer_binds;
