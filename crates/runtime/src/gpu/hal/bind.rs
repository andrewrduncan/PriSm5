//! Descriptors: what a shader binding holds.
//!
//! A buffer binding is a range of a buffer (`backend::BufferRange`, with public `buffer`,
//! `offset` and `range`), an image or sampler binding a view or sampler
//! (`backend::ImageBinding`, made with `image_binding`/`sampler_binding`). The Vulkan backend's
//! are its descriptor info structures, so it writes them into descriptor updates and pushes as
//! they are; the Metal backend's are its own.

/// The kind of descriptor a binding holds.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
pub enum DescKind {
    StorageBuffer,
    UniformBuffer,
    SampledImage,
    StorageImage,
    Sampler,
}

impl DescKind {
    pub const fn is_buffer(self) -> bool {
        matches!(self, DescKind::StorageBuffer | DescKind::UniformBuffer)
    }
}
