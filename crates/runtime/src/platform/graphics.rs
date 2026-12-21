//! Shader-construction hooks into the existing renderer.
pub use crate::gpu::tune::precompile;
pub use crate::gpu::precompile::{created_graphics, created};
pub use crate::gpu::{submit, GFX};

pub(crate) fn program_visible(addr: u64, stage: u8) {
    use crate::gpu::translation_ahead::{self, Source};
    use rdna::translate::Stage;
    let stage = match stage {
        0 => Stage::Compute,
        1 => Stage::Fragment,
        2 => Stage::Vertex,
        _ => return,
    };
    translation_ahead::reference(addr, stage, Source::Object);
}

#[cfg(windows)]
pub fn sparse_buffer_binds(input: &[ash::vk::SparseMemoryBind]) -> std::borrow::Cow<'_, [ash::vk::SparseMemoryBind]> {
    std::borrow::Cow::Borrowed(input)
}
#[cfg(unix)]
pub use super::sparse::binds as sparse_buffer_binds;
