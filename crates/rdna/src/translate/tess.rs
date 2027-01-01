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
//! domain program as the vertex stage of a non-indexed triangle list ([`MODE_DS`]), its vertex
//! index giving the patch, the cell and the corner. A quad patch is drawn as a grid of cells of two
//! triangles each, as many a side as the hull stage's factors ask for, up to [`Tess::level`]: the
//! draw has the vertices of a full grid, those past the patch's own are points without area. Both
//! edges of a direction and its inside get the largest of their three factors, rounded up. A
//! triangle patch is drawn as itself (factor 1).
//! The pass's parameters reach both stages in user
//! SGPRs after the program's own ([`Tess::param_sgpr`]): HS first patch, patches, the index
//! buffer's address (low, high) and the base vertex; DS the first patch and the factor ring's
//! address / 256. A draw of several instances numbers its patches through all of them, as the console
//! fills its threadgroups: patch g is patch g % n of instance g / n, n being the patches an instance
//! has ([`Tess::instanced`]): one more HS parameter, and in the DS's first one, beside the first
//! patch's number within its instance ([`ds_first`]; a domain program with 30 user SGPRs of its own,
//! one title's fire, leaves room for two). A stage whose user SGPRs leave
//! no room for them (a hull stage of more than 16 - 5 words, the compute registers' 16; a domain
//! stage of 32) takes them as words appended to its data instead ([`Tess::appended`]), read at
//! the program's start like the SGPRs would be. The tessellator discards a patch with an outer factor that is not above zero (how
//! hull programs cull; such a patch's outputs may never have been written): the domain pass reads
//! its patch's outer factors and gives a discarded one three times the same corner.
//!
//! A domain program with a geometry stage behind it (`Spec::fused_back`) is a mesh stage
//! (`Spec::ngg_mesh`), as such pairs are in other draws: the geometry half takes its triangle's
//! vertices from LDS. Its subgroups lie in one patch each ([`Tess::subgroup`]) and have the patch's
//! own triangles alone. As a vertex stage it had neither LDS nor a triangle: Black Flag's terrain
//! recorded its corners' numbers for the ray trees as what lay in the registers.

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
/// The factor ring's address / 256 (it starts on such a boundary, VGT_TF_MEMORY_BASE), after
/// [`DS_PARAMS`] where [`Tess::cull`] is set.
pub const DS_CULL_PARAMS: u32 = 1;
/// The patches an instance has, the HS pass's last parameter where [`Tess::instanced`] is set.
pub const INSTANCE_PARAMS: u32 = 1;
/// The most patches an instance may have where a draw has several ([`ds_first`]).
pub const MOST_PER_INSTANCE: u32 = 0xFFFF;

/// The DS pass's first parameter: the pass's first patch; of a draw of several instances, its
/// number within its instance [15:0] and the patches an instance has [31:16].
pub fn ds_first(first: u32, per_instance: Option<u32>) -> u32 {
    match per_instance {
        Some(n) => first % n | n << 16,
        None => first,
    }
}

/// The factor ring's address as the DS pass gets it, where it can have it so.
pub fn ds_ring(ring: u64) -> Option<u32> {
    if ring == 0 || ring & 0xFF != 0 { None } else { u32::try_from(ring >> 8).ok() }
}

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
    /// Domain pass of quads: the most cells a side of a patch is split into; 0 or 1: one cell,
    /// whatever the factors say. Above 1 needs the ring's address (`cull`).
    pub level: u32,
    /// The parameters are words appended to the stage's data (`translate::tess_params_at`), not
    /// SGPRs after its user SGPRs (`param_sgpr` unused): its user SGPRs leave no room for them.
    pub appended: bool,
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
            | (self.level as u64 & 0x3F) << 46
            | (self.appended as u64) << 52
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
            level: ((v >> 46) & 0x3F) as u32,
            appended: (v >> 52) & 1 != 0,
        };
        (matches!(t.mode, MODE_HS | MODE_DS) && t.ppt > 0 && t.in_cp > 0 && t.out_cp > 0).then_some(t)
    }

    /// SGPRs the pass's parameters take.
    pub fn params(&self) -> u32 {
        match self.mode {
            MODE_HS => HS_PARAMS + if self.instanced { INSTANCE_PARAMS } else { 0 },
            _ => DS_PARAMS + if self.cull { DS_CULL_PARAMS } else { 0 },
        }
    }

    /// The HS pass's parameter with the patches an instance has (`instanced`): its index among the pass's.
    pub fn per_instance_param(&self) -> Option<u32> {
        (self.instanced && self.mode == MODE_HS).then(|| self.params() - 1)
    }

    /// Outer factors of a patch, the first ones of its record in the factor ring.
    pub fn outer_factors(&self) -> u32 {
        if self.domain == DOMAIN_TRI { 3 } else { 4 }
    }

    /// Cells a side of a patch in the domain pass's grid.
    pub fn side(&self) -> u32 {
        if self.domain == DOMAIN_QUAD && self.cull { self.level.max(1) } else { 1 }
    }

    /// Vertices drawn per patch: a triangle's three, two triangles for each cell of a quad's grid.
    pub fn verts_per_patch(&self) -> u32 {
        if self.domain == DOMAIN_TRI { 3 } else { 6 * self.side() * self.side() }
    }

    /// Triangles of a mesh stage's subgroup in the domain pass, at most `most`: a divisor of a
    /// patch's, so that every subgroup lies in one patch.
    pub fn subgroup(&self, most: u32) -> u32 {
        let n = self.verts_per_patch() / 3;
        (1..=most.clamp(1, n)).rev().find(|k| n % k == 0).unwrap_or(1)
    }

    /// Threads of a threadgroup: the larger of its LS (input control points) and HS (output
    /// control points) threads, whole waves.
    pub fn threads(&self, wave: u32) -> u32 {
        let n = (self.ppt * self.in_cp).max(self.ppt * self.out_cp).max(1);
        n.div_ceil(wave) * wave
    }

    /// The (u, v) of corner `c` of a patch's triangles, wound as VGT_TF_PARAM says. The
    /// hardware's TRIANGLE_CCW is counter-clockwise with v pointing down (the domain's origin in
    /// its upper left), a negative signed area in (u, v) with v up; TRIANGLE_CW a positive one.
    /// (A Vulkan driver sets TRIANGLE_CCW for a ccw domain with the upper-left origin and the other
    /// one with the lower-left origin.) Wound the other way, every triangle of a patch that faces
    /// the camera is culled as a back face.
    pub fn corners(&self) -> Vec<(f32, f32)> {
        let mut v: Vec<(f32, f32)> = if self.domain == DOMAIN_TRI {
            vec![(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)]
        } else {
            vec![(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)]
        };
        if self.ccw {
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
        let t = Tess { mode: MODE_HS, ppt: 46, in_cp: 22, out_cp: 1, domain: DOMAIN_QUAD, index_size: 2, param_sgpr: 17, slot_log2: 15, tf_bytes: 24, ccw: true, cull: false, instanced: false, level: 0, appended: false };
        assert_eq!(Tess::unpack(t.pack()), Some(t));
        let d = Tess { mode: MODE_DS, ccw: false, param_sgpr: 14, cull: true, ..t };
        assert_eq!(Tess::unpack(d.pack()), Some(d));
        assert_eq!((t.params(), d.params(), Tess { cull: false, ..d }.params()), (5, 2, 1));
        // Several instances: one more HS parameter, the last, none for the DS, and no other bit moves.
        let (ti, di) = (Tess { instanced: true, ..t }, Tess { instanced: true, ..d });
        assert_eq!((Tess::unpack(ti.pack()), Tess::unpack(di.pack())), (Some(ti), Some(di)));
        assert_eq!(ti.pack() ^ t.pack(), 1 << 45);
        assert_eq!((ti.params(), di.params()), (6, 2));
        assert_eq!((t.per_instance_param(), ti.per_instance_param(), di.per_instance_param()), (None, Some(5), None));
        let l = Tess { level: 9, ..di };
        assert_eq!((Tess::unpack(l.pack()), l.pack() ^ di.pack()), (Some(l), 9 << 46));
        // Parameters appended to the data: one bit, nothing else moves.
        let ta = Tess { appended: true, ..ti };
        assert_eq!((Tess::unpack(ta.pack()), ta.pack() ^ ti.pack()), (Some(ta), 1 << 52));
        assert_eq!(Tess::unpack(0), None);
    }

    #[test]
    fn a_subgroup_lies_in_one_patch() {
        let t = |domain, level| Tess { mode: MODE_DS, domain, level, cull: true, ..Tess::default() };
        assert_eq!(t(DOMAIN_QUAD, 9).subgroup(21), 18);
        assert_eq!(t(DOMAIN_QUAD, 8).subgroup(21), 16);
        assert_eq!((t(DOMAIN_QUAD, 1).subgroup(21), t(DOMAIN_TRI, 1).subgroup(21)), (2, 1));
        assert_eq!((t(DOMAIN_QUAD, 9).subgroup(0), t(DOMAIN_QUAD, 9).subgroup(1)), (1, 1));
        for level in 1..=16 {
            let t = t(DOMAIN_QUAD, level);
            assert_eq!(t.verts_per_patch() / 3 % t.subgroup(21), 0);
        }
    }

    #[test]
    fn domain_parameters_fit_a_register_each() {
        assert_eq!((ds_first(130, None), ds_first(130, Some(1)), ds_first(130, Some(50))), (130, 1 << 16, 30 | 50 << 16));
        assert_eq!(ds_first(0xFFFE, Some(MOST_PER_INSTANCE)), 0xFFFF_FFFE);
        // A title's own ring; none, one off the boundary and one too high for a register.
        assert_eq!(ds_ring(0x50_0001_1000), Some(0x5000_0110));
        assert_eq!((ds_ring(0), ds_ring(0x1080), ds_ring(1 << 40)), (None, None, None));
    }

    #[test]
    fn corners_and_threads() {
        let q = Tess { mode: MODE_DS, ppt: 4, in_cp: 22, out_cp: 1, domain: DOMAIN_QUAD, ccw: true, ..Default::default() };
        assert_eq!(q.verts_per_patch(), 6);
        // A grid only for a quad whose factors can be read.
        assert_eq!(Tess { level: 9, cull: true, ..q }.verts_per_patch(), 486);
        assert_eq!(Tess { level: 9, ..q }.verts_per_patch(), 6);
        assert_eq!(Tess { level: 9, cull: true, domain: DOMAIN_TRI, ..q }.verts_per_patch(), 3);
        assert_eq!(q.corners()[..3], [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)]);
        let cw = Tess { ccw: false, ..q };
        assert_eq!(cw.corners()[..3], [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]);
        // Every triangle of either domain: TRIANGLE_CCW (topology 3) negative in (u, v), CW positive.
        let area = |t: &[(f32, f32)]| (t[1].0 - t[0].0) * (t[2].1 - t[0].1) - (t[2].0 - t[0].0) * (t[1].1 - t[0].1);
        for domain in [DOMAIN_TRI, DOMAIN_QUAD] {
            for ccw in [true, false] {
                let c = Tess { domain, ccw, ..q }.corners();
                assert!(c.chunks(3).all(|t| (area(t) < 0.0) == ccw), "domain {domain}, ccw {ccw}: {c:?}");
            }
        }
        assert_eq!(q.threads(64), 128);
        let t = Tess { domain: DOMAIN_TRI, ..q };
        assert_eq!(t.corners().len(), 3);
    }
}
