//! Tessellated draws (patch lists) run in two passes (`Spec::tess`, packed by [`Tess`]).
//!
//! The console runs a patch draw as a merged LS-HS stage (the vertex stage of the patches'
//! control points fused with the hull stage), the fixed-function tessellator and the domain
//! stage as the NGG vertex stage. The hull stage writes its outputs to two guest-memory rings
//! through descriptors of its own: the patches' control points and constants to the off-chip
//! ring (one slot per threadgroup, the slot's offset in s2) and the tessellation factors to the
//! factor ring (s4). The domain stage reads the off-chip ring at its slot (s4) and patch
//! (relative patch id in v7) at the tessellator's (u, v) in v5/v6.
//!
//! Here the merged LS-HS program runs as a compute stage ([`MODE_HS`]: one workgroup per
//! threadgroup of `ppt` patches, with the merged stage's registers: s2/s3/s4, v0-v5), then the
//! domain program as the vertex stage of a non-indexed triangle list ([`MODE_DS`]): each patch is
//! drawn at tessellation factor 1 (a quad as two triangles, a triangle as itself), its vertex
//! index giving the patch and the corner. The pass's parameters reach both stages in user
//! SGPRs after the program's own ([`Tess::param_sgpr`]): HS first patch, patches, the index
//! buffer's address (low, high) and the base vertex; DS the first patch and the factor ring's
//! address. A draw of several instances numbers its patches through all of them, as the console
//! fills its threadgroups: patch g is patch g % n of instance g / n, n (the patches an instance has)
//! being one more parameter of both stages ([`Tess::instanced`]). The tessellator discards a patch with an outer factor that is not above zero (how
//! hull programs cull; such a patch's outputs may never have been written): the domain pass reads
//! its patch's outer factors and gives a discarded one three times the same corner.

/// The merged LS-HS program as a compute stage.
pub const MODE_HS: u32 = 1;
/// The domain program as the vertex stage of the patches' triangles.
pub const MODE_DS: u32 = 2;

/// Domain types (VGT_TF_PARAM.TYPE).
pub const DOMAIN_ISOLINE: u32 = 0;
pub const DOMAIN_TRI: u32 = 1;
pub const DOMAIN_QUAD: u32 = 2;

/// Parameter SGPRs of a pass (after the program's user SGPRs).
pub const HS_PARAMS: u32 = 5;
pub const DS_PARAMS: u32 = 1;
/// The factor ring's address (low, high), after [`DS_PARAMS`] where [`Tess::cull`] is set.
pub const DS_CULL_PARAMS: u32 = 2;
/// The patches an instance has, last, where [`Tess::instanced`] is set.
pub const INSTANCE_PARAMS: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Tess {
    pub mode: u32,
    /// Patches per threadgroup (VGT_LS_HS_CONFIG.NUM_PATCHES).
    pub ppt: u32,
    /// Input and output control points per patch.
    pub in_cp: u32,
    pub out_cp: u32,
    pub domain: u32,
    /// Index size in bytes: 0 (not indexed), 2 or 4.
    pub index_size: u32,
    /// First SGPR of the pass's parameters.
    pub param_sgpr: u32,
    /// log2 of an off-chip slot's bytes.
    pub slot_log2: u32,
    /// Tessellation factor bytes per patch.
    pub tf_bytes: u32,
    /// Triangles wound counter-clockwise (VGT_TF_PARAM.TOPOLOGY 3) rather than clockwise.
    pub ccw: bool,
    /// Domain pass: patches the hull stage discarded are left out (the ring's address is known).
    pub cull: bool,
    /// The draw has several instances ([`INSTANCE_PARAMS`]).
    pub instanced: bool,
}

impl Tess {
    pub fn pack(&self) -> u64 {
        (self.mode as u64 & 3)
            | (self.ppt as u64 & 0xFF) << 2
            | (self.in_cp as u64 & 0x3F) << 10
            | (self.out_cp as u64 & 0x3F) << 16
            | (self.domain as u64 & 3) << 22
            | (self.index_size as u64 & 7) << 24
            | (self.param_sgpr as u64 & 0x7F) << 27
            | (self.slot_log2 as u64 & 0x1F) << 34
            | ((self.tf_bytes / 4) as u64 & 0xF) << 39
            | (self.ccw as u64) << 43
            | (self.cull as u64) << 44
            | (self.instanced as u64) << 45
    }

    pub fn unpack(v: u64) -> Option<Tess> {
        let t = Tess {
            mode: (v & 3) as u32,
            ppt: ((v >> 2) & 0xFF) as u32,
            in_cp: ((v >> 10) & 0x3F) as u32,
            out_cp: ((v >> 16) & 0x3F) as u32,
            domain: ((v >> 22) & 3) as u32,
            index_size: ((v >> 24) & 7) as u32,
            param_sgpr: ((v >> 27) & 0x7F) as u32,
            slot_log2: ((v >> 34) & 0x1F) as u32,
            tf_bytes: ((v >> 39) & 0xF) as u32 * 4,
            ccw: (v >> 43) & 1 != 0,
            cull: (v >> 44) & 1 != 0,
            instanced: (v >> 45) & 1 != 0,
        };
        (matches!(t.mode, MODE_HS | MODE_DS) && t.ppt > 0 && t.in_cp > 0 && t.out_cp > 0).then_some(t)
    }

    /// SGPRs the pass's parameters take.
    pub fn params(&self) -> u32 {
        let own = match self.mode {
            MODE_HS => HS_PARAMS,
            _ => DS_PARAMS + if self.cull { DS_CULL_PARAMS } else { 0 },
        };
        own + if self.instanced { INSTANCE_PARAMS } else { 0 }
    }

    /// The SGPR with the patches an instance has (`instanced`).
    pub fn per_instance_sgpr(&self) -> Option<u32> {
        self.instanced.then(|| self.param_sgpr + self.params() - 1)
    }

    /// Outer factors of a patch, the first ones of its record in the factor ring.
    pub fn outer_factors(&self) -> u32 {
        if self.domain == DOMAIN_TRI { 3 } else { 4 }
    }

    /// Vertices drawn per patch at factor 1: a triangle's three, a quad's two triangles.
    pub fn verts_per_patch(&self) -> u32 {
        if self.domain == DOMAIN_TRI { 3 } else { 6 }
    }

    /// Threads of a threadgroup: the larger of its LS (input control points) and HS (output
    /// control points) threads, whole waves.
    pub fn threads(&self, wave: u32) -> u32 {
        let n = (self.ppt * self.in_cp).max(self.ppt * self.out_cp).max(1);
        n.div_ceil(wave) * wave
    }

    /// The (u, v) of corner `c` of a patch's triangles, wound as VGT_TF_PARAM says.
    pub fn corners(&self) -> Vec<(f32, f32)> {
        let mut v: Vec<(f32, f32)> = if self.domain == DOMAIN_TRI {
            vec![(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)]
        } else {
            vec![(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
        };
        if !self.ccw {
            for t in v.chunks_mut(3) {
                t.swap(1, 2);
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_round_trip() {
        let t = Tess { mode: MODE_HS, ppt: 46, in_cp: 22, out_cp: 1, domain: DOMAIN_QUAD, index_size: 2, param_sgpr: 17, slot_log2: 15, tf_bytes: 24, ccw: true, cull: false, instanced: false };
        assert_eq!(Tess::unpack(t.pack()), Some(t));
        let d = Tess { mode: MODE_DS, ccw: false, param_sgpr: 14, cull: true, ..t };
        assert_eq!(Tess::unpack(d.pack()), Some(d));
        assert_eq!((t.params(), d.params(), Tess { cull: false, ..d }.params()), (5, 3, 1));
        // Several instances: one more parameter, the last, and no other bit moves.
        let (ti, di) = (Tess { instanced: true, ..t }, Tess { instanced: true, ..d });
        assert_eq!((Tess::unpack(ti.pack()), Tess::unpack(di.pack())), (Some(ti), Some(di)));
        assert_eq!(ti.pack() ^ t.pack(), 1 << 45);
        assert_eq!((ti.params(), di.params()), (6, 4));
        assert_eq!((t.per_instance_sgpr(), ti.per_instance_sgpr(), di.per_instance_sgpr()), (None, Some(22), Some(17)));
        assert_eq!(Tess::unpack(0), None);
    }

    #[test]
    fn corners_and_threads() {
        let q = Tess { mode: MODE_DS, ppt: 4, in_cp: 22, out_cp: 1, domain: DOMAIN_QUAD, ccw: true, ..Default::default() };
        assert_eq!(q.verts_per_patch(), 6);
        assert_eq!(q.corners()[..3], [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]);
        let cw = Tess { ccw: false, ..q };
        assert_eq!(cw.corners()[..3], [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)]);
        assert_eq!(q.threads(64), 128);
        let t = Tess { domain: DOMAIN_TRI, ..q };
        assert_eq!(t.corners().len(), 3);
    }
}
