//! Snapshot the program, image descriptors, samplers and raw reads of an
//! isolated image dispatch. Layout, ownership and submission are separate.

use super::{DescriptorRead, NativeHost, descriptor_snapshot, scalar_read_uses};
use crate::pm4::Dispatch;
use rdna::Enc;
use rdna::analysis::ResKind;
use rdna::reenc::{ComputePlan, DescriptorSnapshots, NativeGfx};

#[derive(Debug, PartialEq, Eq)]
pub struct ComputeImageUse {
    pub index: usize,
    pub descriptor: [u32; 8],
    pub read: bool,
    pub written: bool,
}

#[derive(Debug)]
pub struct ComputeImageSources {
    images: Vec<ComputeImageUse>,
    views: Vec<Option<[u32; 8]>>,
    samplers: Vec<Option<[u32; 4]>>,
    raw_reads: Vec<(u64, u64)>,
    source_words: Vec<(u64, u32)>,
}

impl ComputeImageSources {
    /// Read code and descriptor sources through the caller's currentness check.
    /// The caller owns exclusion and must keep every provided read range valid
    /// through submission, including scalar payloads read by the GPU.
    pub fn inspect(
        host: &dyn NativeHost, plan: &ComputePlan<'_>,
        dispatch: &Dispatch, before_read: &mut DescriptorRead<'_>,
    ) -> Result<Self, String> {
        let launch = plan.launch();
        if launch.host != NativeGfx::Gfx11 || launch.wave != 64 || dispatch.initiator & 0x8000 != 0
            || dispatch.code_va != launch.code_base || dispatch.rsrc1 != launch.rsrc1 || dispatch.rsrc2 != launch.rsrc2
            || dispatch.user.len() != ((launch.rsrc2 >> 1) & 31) as usize || dispatch.groups.contains(&0)
        {
            return Err("unsupported compute image launch".into());
        }
        let analysis = plan.resources();
        if !analysis.errors.is_empty() || analysis.resources.iter().any(|r| {
            r.runtime || r.picked || r.open || match r.kind {
                ResKind::Image => !r.read && !r.written,
                ResKind::Sampler => r.written,
                _ => true,
            }
        }) {
            return Err("compute image source requires static images and samplers".into());
        }
        if plan.instructions().iter().any(|i| match i.enc {
            Enc::Mimg => !i.base_name().is_some_and(|name| {
                name.starts_with("image_load") || name.starts_with("image_sample") || name.starts_with("image_gather4")
                    || matches!(name, "image_store" | "image_store_pck" | "image_get_lod" | "image_get_resinfo")
            }) || !analysis.inst_res.get(&i.pc).is_some_and(|&(index, _)| {
                analysis.resources.get(index).is_some_and(|r| r.kind == ResKind::Image)
            }),
            Enc::Mubuf | Enc::Mtbuf | Enc::Flat | Enc::Global | Enc::Scratch | Enc::Ds => true,
            _ => false,
        }) {
            return Err("compute image source has an unproved memory instruction".into());
        }
        let scalar_loads = scalar_read_uses(analysis, plan.instructions()).ok_or("compute image scalar access unproved")?;
        let size = plan.words().len() as u64 * 4;
        if launch.code_base == 0 || size == 0 || launch.code_base.checked_add(size).is_none() {
            return Err("invalid compute image code span".into());
        }
        before_read(launch.code_base, size)?;
        if !host.program_matches(launch.code_base, plan.words()) {
            return Err("compute image program changed".into());
        }
        let (descriptors, mut raw_reads, scalar_reads, words) = descriptor_snapshot(
            host, &analysis.resources, Some(&scalar_loads), &dispatch.user, launch.code_base, &mut Some(before_read),
        )?;
        let mut source_words: Vec<_> = words.into_iter()
            .map(|(address, word)| word.map(|word| (address, word))).collect::<Option<_>>()
            .ok_or("compute image descriptor source unreadable")?;
        source_words.sort_unstable();
        raw_reads.extend(scalar_reads.ok_or("compute image scalar read range unresolved")?);
        raw_reads.push((launch.code_base, size));
        raw_reads.sort_unstable();
        raw_reads.dedup();

        let mut images = Vec::new();
        let mut views = vec![None; descriptors.len()];
        let mut samplers = vec![None; descriptors.len()];
        for (index, (resource, descriptor)) in analysis.resources.iter().zip(descriptors).enumerate() {
            let descriptor = descriptor.ok_or("compute image descriptor unreadable")?;
            if resource.kind == ResKind::Image {
                let descriptor = descriptor.try_into().map_err(|_| "incomplete T#")?;
                views[index] = Some(descriptor);
                images.push(ComputeImageUse { index, descriptor, read: resource.read, written: resource.written });
            } else {
                samplers[index] = Some(descriptor.try_into().map_err(|_| "incomplete S#")?);
            }
        }
        if images.is_empty() {
            return Err("compute image source has no image".into());
        }
        Ok(Self { images, views, samplers, raw_reads, source_words })
    }

    pub fn images(&self) -> &[ComputeImageUse] { &self.images }

    pub fn descriptors(&self) -> DescriptorSnapshots<'_> {
        DescriptorSnapshots { images: &self.views, samplers: &self.samplers, ..Default::default() }
    }

    pub fn raw_reads(&self) -> &[(u64, u64)] { &self.raw_reads }

    /// Recheck the T#/S# and every pointer dword used to derive them and the
    /// scalar payload ranges. The caller supplies a read under final mapping
    /// exclusion and separately checks code identity and raw GPU currentness.
    pub fn descriptor_sources_match(&self, mut read: impl FnMut(u64) -> Option<u32>) -> bool {
        self.source_words.iter().all(|&(address, word)| read(address) == Some(word))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu_backend::{FlipItem, MemBudget, PresentResult};
    use rdna::reenc::{ComputeHostImageTableProof, ComputeLaunch, prepare_compute_host_images};
    use std::collections::HashMap;
    use std::sync::Arc;

    struct Host {
        code: Arc<[u32]>,
        memory: HashMap<u64, u32>,
    }

    impl NativeHost for Host {
        fn read_u32(&self, va: u64) -> Option<u32> { self.memory.get(&va).copied() }
        fn program(&self, _: u64) -> Option<Arc<[u32]>> { Some(self.code.clone()) }
        fn present(&self, _: &FlipItem) -> PresentResult { PresentResult::Failed }
        fn budget(&self) -> MemBudget { MemBudget::default() }
        fn refuse(&self, reason: &str) -> ! { panic!("unexpected refusal: {reason}") }
    }

    #[test]
    #[ignore = "CPU-only replay using the local RGBA16F_MIP_CS capture"]
    fn captured_rgba16f_mip_proves_image_and_scalar_sources() {
        let code = std::fs::read(std::env::var_os("RGBA16F_MIP_CS").unwrap()).unwrap();
        assert_eq!(code.len(), 448);
        assert_eq!(code.iter().fold(0xcbf29ce484222325u64,
            |h, &byte| (h ^ u64::from(byte)).wrapping_mul(0x100000001b3)), 0xd0fb55883ad173a5);
        let words: Arc<[u32]> = code[..144].chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap())).collect();
        let launch = ComputeLaunch { code_base: 0x308962c00, rsrc1: 0x402c0081, rsrc2: 0x984, wave: 64, host: NativeGfx::Gfx11 };
        let plan = ComputePlan::new(&words, launch).unwrap();
        let params = 0x4d14001d0u64;
        let nested = 0x4d1400150u64;
        let sampler = 0x30ed7fcb0u64;
        let dispatch = Dispatch { code_va: launch.code_base, rsrc1: launch.rsrc1, rsrc2: launch.rsrc2,
            rsrc3: 0, threads: [16, 16, 1], groups: [3, 2, 1], tmpring: 0, initiator: 0x41,
            user: vec![params as u32, (params >> 32) as u32] };
        let read = [0x0391a800, 0xc4700000, 0x00b3c13f, 0x90944fac, 0, 0x00700050, 0, 0];
        let write = [0x0391a800, 0xc4700000, 0x00b3c13f, 0x90955fac, 0, 0x00700050, 0, 0];
        let mut memory = HashMap::new();
        for (base, values) in [
            (params, &[nested as u32, (nested >> 32) as u32, sampler as u32, (sampler >> 32) as u32][..]),
            (nested + 0x20, &read), (nested + 0x60, &write),
            (sampler + 0xb0, &[0x08060400, 0x00fff000, 0x0af00000, 0x40000000]),
        ] {
            memory.extend(values.iter().enumerate().map(|(i, &word)| (base + i as u64 * 4, word)));
        }
        let mut host = Host { code: words.clone(), memory };
        let mut checked = Vec::new();
        let sources = ComputeImageSources::inspect(&host, &plan, &dispatch, &mut |base, size| {
            checked.push((base, size));
            Ok(())
        }).unwrap();
        assert_eq!(checked[0], (launch.code_base, 144));
        for span in [(params, 16), (nested + 8, 8), (nested + 16, 4), (nested + 0x20, 32), (nested + 0x60, 32), (sampler + 0xb0, 16)] {
            assert!(sources.raw_reads().contains(&span), "missing scalar read {span:x?}");
        }
        assert_eq!(sources.images(), &[
            ComputeImageUse { index: 0, descriptor: read, read: true, written: false },
            ComputeImageUse { index: 2, descriptor: write, read: false, written: true },
        ]);
        let proof = ComputeHostImageTableProof { resources: &[true, false, true], writable_resources: &[false, false, true] };
        assert_eq!(prepare_compute_host_images(&plan, sources.descriptors(), proof).unwrap().table_slots, 3);

        assert!(sources.descriptor_sources_match(|address| host.read_u32(address)));
        host.memory.insert(params, (nested + 32) as u32);
        assert!(!sources.descriptor_sources_match(|address| host.read_u32(address)));
        host.memory.insert(params, nested as u32);
        host.memory.remove(&(nested + 0x20));
        assert!(!sources.descriptor_sources_match(|address| host.read_u32(address)));
        assert!(ComputeImageSources::inspect(&host, &plan, &dispatch, &mut |_, _| Ok(())).is_err());
        host.code = Arc::from([0xbf810000]);
        assert_eq!(ComputeImageSources::inspect(&host, &plan, &dispatch, &mut |_, _| Ok(())).unwrap_err(), "compute image program changed");
    }
}
