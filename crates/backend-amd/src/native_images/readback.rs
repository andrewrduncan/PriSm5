//! Fallback when the full GPU retile cannot run. DMA a retired linear image
//! through a bounded GTT window before applying the CPU layout equation.
use crate::{
    device::Device,
    pm4::Ib,
    queue::{Engine, GpuBuf, Queue},
    sync::QueueId,
};
use std::sync::Arc;

pub(super) const WINDOW: u64 = 2 << 20;
const PAYLOAD: usize = WINDOW as usize - 256; // separate release cache line

pub(super) struct Readback {
    queue: Queue,
    window: GpuBuf,
    gfx12: bool,
    linear: Vec<u8>,
}

impl Readback {
    pub(super) fn new(device: &Arc<Device>) -> Result<Self, String> {
        Ok(Self {
            queue: Queue::new(device, QueueId(11), Engine::Compute { ring: 0 })?,
            window: GpuBuf::new(device, WINDOW, false, false)?,
            gfx12: device.info.gfx.ok_or("image hardware level")?.is_gfx12(),
            linear: Vec::new(),
        })
    }

    // Both BOs are VM_ALWAYS_VALID. Keep the exclusive borrow until each
    // private ticket signals, including the last chunk before CPU access.
    pub(super) fn copy(&mut self, src: &GpuBuf, bytes: u64) -> Result<&[u8], String> {
        if bytes > src.size {
            return Err("readback exceeds shadow".into());
        }
        self.linear.resize(bytes as usize, 0);
        for (i, chunk) in self.linear.chunks_mut(PAYLOAD).enumerate() {
            let mut ib = Ib::for_ring(self.gfx12, true);
            ib.acquire_inv();
            ib.dma_move(src.va + (i * PAYLOAD) as u64, self.window.va, chunk.len() as u64, true);
            ib.release(self.window.va + PAYLOAD as u64, Some(1), false, true);
            let ticket = self.queue.submit(&mut ib, &[], 0).map_err(|e| self.queue.private_error(e))?;
            self.queue.wait_private(ticket.seq);
            // SAFETY: fenced DMA, exclusive window, at most PAYLOAD bytes.
            chunk.copy_from_slice(unsafe { std::slice::from_raw_parts(self.window.cpu, chunk.len()) });
        }
        Ok(&self.linear)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires an AMD render node"]
    fn gpu_readback_reuses_window_and_copies_last_partial_chunk() {
        let dev = Arc::new(Device::open_owned(128).unwrap());
        let mut readback = Readback::new(&dev).unwrap();
        let bytes = (2 * PAYLOAD + 256) as u64;
        let src = if dev.info.has_dedicated_vram {
            GpuBuf::vram_cpu_visible(&dev, bytes, false).unwrap()
        } else {
            GpuBuf::new(&dev, bytes, false, false).unwrap()
        };
        assert!(readback.copy(&src, src.size + 1).is_err());
        for salt in [0x35, 0xa2] {
            let data: Vec<_> = (0..bytes).map(|i| (i ^ (i >> 11) ^ (i >> 19)) as u8 ^ salt).collect();
            src.write(0, &data);
            for n in [256, PAYLOAD as u64, bytes] {
                assert_eq!(readback.copy(&src, n).unwrap(), &data[..n as usize]);
            }
        }
    }
}
