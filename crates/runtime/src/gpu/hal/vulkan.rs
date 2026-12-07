//! The Vulkan backend of `gpu::hal` (Linux, Windows; macOS on MoltenVK until the Metal backend).
//!
//! It records through `vk::ctx().device`, whose command functions the deferred recorder
//! (`gpu::vk::defer`) may have replaced, so moving a call site onto `hal` changes nothing about how
//! the command is recorded or replayed.

use super::{Access, Aspects, Format, ImageBarrier, Layout, MemoryBarrier, Stages, Subresources};
use ash::vk;

/// An image (a transparent `VkImage` until the image area moves onto `hal`).
pub type Image = vk::Image;

/// A command buffer being recorded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(transparent)]
pub struct Cmd(vk::CommandBuffer);

impl Cmd {
    /// Wraps a command buffer the caller allocated through Vulkan. Transitional: call sites use it
    /// until command buffer allocation itself moves onto `hal`.
    pub const fn raw(cb: vk::CommandBuffer) -> Self {
        Self(cb)
    }

    pub const fn vk(self) -> vk::CommandBuffer {
        self.0
    }

    /// Makes `memory` and `images` accesses of the `src` stages visible to the `dst` stages, and
    /// changes the images' layouts.
    pub fn barrier(self, src: Stages, dst: Stages, memory: &[MemoryBarrier], images: &[ImageBarrier]) {
        // Converted on the stack (no allocation per barrier) unless a call carries many images.
        const N: usize = 4;
        let mut mb = [vk::MemoryBarrier::default(); N];
        let mut ib = [vk::ImageMemoryBarrier::default(); N];
        let mb_heap: Vec<vk::MemoryBarrier>;
        let ib_heap: Vec<vk::ImageMemoryBarrier>;
        let mbs: &[vk::MemoryBarrier] = if memory.len() <= N {
            for (d, m) in mb.iter_mut().zip(memory) {
                *d = memory_barrier(*m);
            }
            &mb[..memory.len()]
        } else {
            mb_heap = memory.iter().map(|m| memory_barrier(*m)).collect();
            &mb_heap
        };
        let ibs: &[vk::ImageMemoryBarrier] = if images.len() <= N {
            for (d, b) in ib.iter_mut().zip(images) {
                *d = image_barrier(*b);
            }
            &ib[..images.len()]
        } else {
            ib_heap = images.iter().map(|b| image_barrier(*b)).collect();
            &ib_heap
        };
        let c = crate::gpu::vk::ctx();
        unsafe { c.device.cmd_pipeline_barrier(self.0, stages(src), stages(dst), vk::DependencyFlags::empty(), mbs, &[], ibs) };
    }
}

pub fn memory_barrier(m: MemoryBarrier) -> vk::MemoryBarrier<'static> {
    vk::MemoryBarrier::default().src_access_mask(access(m.src)).dst_access_mask(access(m.dst))
}

pub fn image_barrier(b: ImageBarrier) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .src_access_mask(access(b.src))
        .dst_access_mask(access(b.dst))
        .old_layout(layout(b.old))
        .new_layout(layout(b.new))
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(b.image)
        .subresource_range(subresources(b.range))
}

pub fn stages(s: Stages) -> vk::PipelineStageFlags {
    use vk::PipelineStageFlags as F;
    const MAP: [(Stages, F); 10] = [
        (Stages::TOP, F::TOP_OF_PIPE),
        (Stages::DRAW_INDIRECT, F::DRAW_INDIRECT),
        (Stages::EARLY_FRAGMENT_TESTS, F::EARLY_FRAGMENT_TESTS),
        (Stages::LATE_FRAGMENT_TESTS, F::LATE_FRAGMENT_TESTS),
        (Stages::COLOR_OUTPUT, F::COLOR_ATTACHMENT_OUTPUT),
        (Stages::COMPUTE, F::COMPUTE_SHADER),
        (Stages::TRANSFER, F::TRANSFER),
        (Stages::BOTTOM, F::BOTTOM_OF_PIPE),
        (Stages::HOST, F::HOST),
        (Stages::ALL, F::ALL_COMMANDS),
    ];
    MAP.iter().filter(|(h, _)| s.contains(*h)).fold(F::empty(), |a, (_, v)| a | *v)
}

pub fn access(a: Access) -> vk::AccessFlags {
    use vk::AccessFlags as F;
    const MAP: [(Access, F); 12] = [
        (Access::SHADER_READ, F::SHADER_READ),
        (Access::SHADER_WRITE, F::SHADER_WRITE),
        (Access::COLOR_READ, F::COLOR_ATTACHMENT_READ),
        (Access::COLOR_WRITE, F::COLOR_ATTACHMENT_WRITE),
        (Access::DEPTH_STENCIL_READ, F::DEPTH_STENCIL_ATTACHMENT_READ),
        (Access::DEPTH_STENCIL_WRITE, F::DEPTH_STENCIL_ATTACHMENT_WRITE),
        (Access::TRANSFER_READ, F::TRANSFER_READ),
        (Access::TRANSFER_WRITE, F::TRANSFER_WRITE),
        (Access::HOST_READ, F::HOST_READ),
        (Access::HOST_WRITE, F::HOST_WRITE),
        (Access::MEMORY_READ, F::MEMORY_READ),
        (Access::MEMORY_WRITE, F::MEMORY_WRITE),
    ];
    MAP.iter().filter(|(h, _)| a.contains(*h)).fold(F::empty(), |acc, (_, v)| acc | *v)
}

pub fn aspects(a: Aspects) -> vk::ImageAspectFlags {
    let mut f = vk::ImageAspectFlags::empty();
    if a.contains(Aspects::COLOR) {
        f |= vk::ImageAspectFlags::COLOR;
    }
    if a.contains(Aspects::DEPTH) {
        f |= vk::ImageAspectFlags::DEPTH;
    }
    if a.contains(Aspects::STENCIL) {
        f |= vk::ImageAspectFlags::STENCIL;
    }
    f
}

/// The neutral aspects of Vulkan aspect flags (colour, depth and stencil only).
pub fn from_vk_aspects(f: vk::ImageAspectFlags) -> Aspects {
    let mut a = Aspects::empty();
    if f.contains(vk::ImageAspectFlags::COLOR) {
        a |= Aspects::COLOR;
    }
    if f.contains(vk::ImageAspectFlags::DEPTH) {
        a |= Aspects::DEPTH;
    }
    if f.contains(vk::ImageAspectFlags::STENCIL) {
        a |= Aspects::STENCIL;
    }
    a
}

pub fn subresources(r: Subresources) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: aspects(r.aspects),
        base_mip_level: r.base_level,
        level_count: r.levels,
        base_array_layer: r.base_layer,
        layer_count: r.layers,
    }
}

/// The neutral form of a Vulkan subresource range (transitional, for areas still holding one).
pub fn from_vk_subresources(r: vk::ImageSubresourceRange) -> Subresources {
    Subresources { aspects: from_vk_aspects(r.aspect_mask), base_level: r.base_mip_level, levels: r.level_count, base_layer: r.base_array_layer, layers: r.layer_count }
}

/// The Vulkan format (`Format` is numbered as `VkFormat`).
pub const fn format(f: Format) -> vk::Format {
    vk::Format::from_raw(f.as_raw())
}

pub const fn from_vk_format(f: vk::Format) -> Format {
    Format::from_raw(f.as_raw())
}

pub fn layout(l: Layout) -> vk::ImageLayout {
    match l {
        Layout::Undefined => vk::ImageLayout::UNDEFINED,
        Layout::General => vk::ImageLayout::GENERAL,
        Layout::TransferSrc => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        Layout::TransferDst => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        Layout::Present => vk::ImageLayout::PRESENT_SRC_KHR,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_flag_maps() {
        for (name, f) in Stages::ALL_FLAGS {
            assert!(!stages(*f).is_empty(), "stage {name}");
        }
        for (name, f) in Access::ALL_FLAGS {
            assert!(!access(*f).is_empty(), "access {name}");
        }
        assert_eq!(stages(Stages::TRANSFER | Stages::HOST), vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::HOST);
        assert_eq!(subresources(Subresources::COLOR).layer_count, vk::REMAINING_ARRAY_LAYERS);
        assert_eq!(subresources(Subresources::COLOR).level_count, vk::REMAINING_MIP_LEVELS);
    }

    #[test]
    fn formats_are_numbered_as_vulkan() {
        for f in Format::ALL {
            assert_eq!(format!("{:?}", format(*f)), f.name().unwrap());
        }
    }
}
