//! H.264 syntax and picture management for hardware decoding (ITU-T H.264, 2016-2024 text).
//!
//! VA-API decodes the slice data on the card, but it leaves everything above the slice
//! data to the application: the parameter sets reach the driver as parsed structures, and each
//! picture comes with its picture order count, frame number, and the list of the reference
//! pictures held in the decoded picture buffer. This module is that part of a decoder, written
//! against the standard's clauses so each step can be checked against it:
//!
//! - [`Bits`]: RBSP reading (7.2: emulation prevention removed, Exp-Golomb codes 9.1);
//! - [`Sps`], [`Pps`]: sequence and picture parameter sets (7.3.2.1, 7.3.2.2), with scaling
//!   lists resolved through the fall-back rules (Table 7-2) so the driver gets explicit ones;
//! - [`SliceHeader`]: the slice header (7.3.3), including the active reference lists,
//!   weights and the location of the compressed macroblock data;
//! - [`PocState`]: picture order count, types 0, 1 and 2 (8.2.1);
//! - [`Dpb`]: reference marking (8.2.5: sliding window, adaptive MMCO, frame-num gaps) and
//!   output in display order by "bumping" (C.4.4, C.4.5) — the same pictures in the same
//!   order a conforming decoder outputs.
//!
//! Scope: progressive streams (frame pictures; `frame_mbs_only_flag` 1, which is every
//! profile's movie encode in practice), 8-bit 4:2:0, one slice group. Field pictures are
//! refused at parsing ([`SliceHeader::parse`] errors), so the caller falls back to software.

use std::collections::HashMap;

/// A parsing failure (the caller falls back to the software decoder).
pub type R<T> = Result<T, String>;

/// NAL unit types this decoder acts on (Table 7-1).
pub mod nal {
    pub const SLICE: u8 = 1;
    pub const IDR: u8 = 5;
    pub const SPS: u8 = 7;
    pub const PPS: u8 = 8;
}

/// The NAL units of an Annex-B byte stream (start-code delimited), without their start codes.
/// Trailing zero bytes before the next start code (`trailing_zero_8bits`) are dropped.
pub fn nal_units(stream: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 2 < stream.len() {
        if stream[i] == 0 && stream[i + 1] == 0 && stream[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(starts.len());
    for (k, &s) in starts.iter().enumerate() {
        let mut e = starts.get(k + 1).map_or(stream.len(), |&n| n - 3);
        while e > s && stream[e - 1] == 0 {
            e -= 1;
        }
        if e > s {
            out.push(&stream[s..e]);
        }
    }
    out
}

/// A NAL unit's payload as an RBSP: `emulation_prevention_three_byte`s (0x000003) removed.
pub fn rbsp(nal_payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal_payload.len());
    let mut zeros = 0;
    for &b in nal_payload {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

/// Bit reader over an RBSP (big-endian bit order, 7.2).
pub struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Bits { data, pos: 0 }
    }

    /// `u(n)`, n <= 32.
    pub fn u(&mut self, n: u32) -> R<u32> {
        let mut v = 0u64;
        for _ in 0..n {
            let byte = *self
                .data
                .get(self.pos / 8)
                .ok_or("bitstream ends inside a header")?;
            v = v << 1 | u64::from(byte >> (7 - self.pos % 8) & 1);
            self.pos += 1;
        }
        Ok(v as u32)
    }

    pub fn flag(&mut self) -> R<bool> {
        Ok(self.u(1)? == 1)
    }

    /// `ue(v)` (9.1).
    pub fn ue(&mut self) -> R<u32> {
        let mut zeros = 0;
        while !self.flag()? {
            zeros += 1;
            if zeros > 31 {
                return Err("Exp-Golomb code too long".into());
            }
        }
        Ok(((1u64 << zeros) - 1 + u64::from(self.u(zeros)?)) as u32)
    }

    /// `se(v)` (9.1.1).
    pub fn se(&mut self) -> R<i32> {
        let k = i64::from(self.ue()?);
        Ok(if k & 1 == 1 { (k + 1) / 2 } else { -(k / 2) } as i32)
    }

    /// `more_rbsp_data()` (7.2): bits remain before the `rbsp_stop_one_bit`.
    pub fn more_rbsp_data(&self) -> bool {
        let Some(last) = self.data.iter().rposition(|&b| b != 0) else {
            return false;
        };
        let stop = last * 8 + 7 - self.data[last].trailing_zeros() as usize;
        self.pos < stop
    }
}

/// Default scaling lists (Table 7-3, 7-4), in the scan order lists are coded in.
const DEFAULT_4X4_INTRA: [u8; 16] = [
    6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42,
];
const DEFAULT_4X4_INTER: [u8; 16] = [
    10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34,
];
const DEFAULT_8X8_INTRA: [u8; 64] = [
    6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23, 23, 23, 23, 23, 23, 25, 25, 25,
    25, 25, 25, 25, 27, 27, 27, 27, 27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31, 31, 31,
    31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
];
const DEFAULT_8X8_INTER: [u8; 64] = [
    9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21, 21, 21, 21, 21, 21, 22, 22, 22,
    22, 22, 22, 22, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27, 27,
    27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
];

/// The effective scaling matrices of a sequence or picture (after the fall-back rules), in
/// coded (zig-zag) order: six 4x4 lists (Y/Cb/Cr intra, Y/Cb/Cr inter) and six 8x8 ones (Y
/// intra, Y inter, then Cb and Cr for 4:4:4).
#[derive(Clone, Debug, PartialEq)]
pub struct ScalingLists {
    pub l4: [[u8; 16]; 6],
    pub l8: [[u8; 64]; 6],
}

impl ScalingLists {
    pub fn flat() -> Self {
        ScalingLists {
            l4: [[16; 16]; 6],
            l8: [[16; 64]; 6],
        }
    }

    /// Reads `count` lists (7.3.2.1.1.1) and applies fall-back rule A (`fallback` None: a
    /// sequence's lists, or a picture's in a sequence without them) or B (`fallback` the
    /// sequence's lists) for those not sent.
    fn parse(b: &mut Bits, count: usize, fallback: Option<&ScalingLists>) -> R<Self> {
        fn list(b: &mut Bits, out: &mut [u8], default: &[u8]) -> R<()> {
            let (mut last, mut next) = (8i32, 8i32);
            for j in 0..out.len() {
                if next != 0 {
                    let delta = b.se()?;
                    next = (i64::from(last) + i64::from(delta)).rem_euclid(256) as i32;
                    if j == 0 && next == 0 {
                        // useDefaultScalingMatrixFlag
                        out.copy_from_slice(default);
                        return Ok(());
                    }
                }
                out[j] = if next == 0 { last } else { next } as u8;
                last = i32::from(out[j]);
            }
            Ok(())
        }
        let mut s = ScalingLists::flat();
        for i in 0..12 {
            let present = i < count && b.flag()?;
            if i < 6 {
                let default = if i < 3 {
                    &DEFAULT_4X4_INTRA
                } else {
                    &DEFAULT_4X4_INTER
                };
                if present {
                    list(b, &mut s.l4[i], default)?;
                } else if i == 0 || i == 3 {
                    s.l4[i] = fallback.map_or(*default, |f| f.l4[i]);
                } else {
                    s.l4[i] = s.l4[i - 1];
                }
            } else {
                let j = i - 6;
                let default = if j % 2 == 0 {
                    &DEFAULT_8X8_INTRA
                } else {
                    &DEFAULT_8X8_INTER
                };
                if present {
                    list(b, &mut s.l8[j], default)?;
                } else if j < 2 {
                    s.l8[j] = fallback.map_or(*default, |f| f.l8[j]);
                } else {
                    s.l8[j] = s.l8[j - 2];
                }
            }
        }
        Ok(s)
    }
}

/// A sequence parameter set (7.3.2.1.1), the fields decoding and output depend on.
#[derive(Clone, Debug, PartialEq)]
pub struct Sps {
    pub profile_idc: u8,
    /// constraint_set0..5 flags, set0 in bit 0.
    pub constraints: u8,
    pub level_idc: u8,
    pub id: u8,
    pub chroma_format_idc: u8,
    pub separate_colour_plane: bool,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub qpprime_y_zero_transform_bypass: bool,
    /// The sequence's scaling matrices (`seq_scaling_matrix_present_flag`), resolved.
    pub scaling: Option<ScalingLists>,
    pub log2_max_frame_num_minus4: u8,
    pub poc_type: u8,
    pub log2_max_poc_lsb_minus4: u8,
    pub delta_pic_order_always_zero: bool,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub offset_for_ref_frame: Vec<i32>,
    pub max_num_ref_frames: u8,
    pub gaps_allowed: bool,
    pub pic_width_in_mbs_minus1: u32,
    pub pic_height_in_map_units_minus1: u32,
    pub frame_mbs_only: bool,
    pub mb_adaptive_frame_field: bool,
    pub direct_8x8_inference: bool,
    /// frame_crop_{left,right,top,bottom}_offset, when `frame_cropping_flag`.
    pub crop: Option<[u32; 4]>,
    pub vui_present: bool,
    /// VUI bitstream restriction: max_num_reorder_frames, max_dec_frame_buffering.
    pub reorder: Option<(u32, u32)>,
}

impl Sps {
    /// Parses a SPS NAL unit (header byte included, emulation prevention still in place).
    pub fn parse(nal_unit: &[u8]) -> R<Sps> {
        let data = rbsp(nal_unit.get(1..).ok_or("empty SPS")?);
        let b = &mut Bits::new(&data);
        let profile_idc = b.u(8)? as u8;
        let flags = b.u(8)? as u8;
        let constraints = (0..6).fold(0u8, |a, i| a | ((flags >> (7 - i)) & 1) << i);
        let level_idc = b.u(8)? as u8;
        let id = b.ue()?;
        if id > 31 {
            return Err(format!("SPS id {id}"));
        }
        let (
            mut chroma_format_idc,
            mut separate_colour_plane,
            mut bdl,
            mut bdc,
            mut bypass,
            mut scaling,
        ) = (1, false, 0, 0, false, None);
        if matches!(
            profile_idc,
            100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
        ) {
            chroma_format_idc = b.ue()?;
            if chroma_format_idc == 3 {
                separate_colour_plane = b.flag()?;
            }
            bdl = b.ue()?;
            bdc = b.ue()?;
            bypass = b.flag()?;
            if b.flag()? {
                scaling = Some(ScalingLists::parse(
                    b,
                    if chroma_format_idc != 3 { 8 } else { 12 },
                    None,
                )?);
            }
        }
        let log2_max_frame_num_minus4 = b.ue()?;
        let poc_type = b.ue()?;
        let (mut log2_max_poc_lsb_minus4, mut always_zero, mut non_ref, mut t2b, mut cycle) =
            (0, false, 0, 0, Vec::new());
        match poc_type {
            0 => log2_max_poc_lsb_minus4 = b.ue()?,
            1 => {
                always_zero = b.flag()?;
                non_ref = b.se()?;
                t2b = b.se()?;
                let n = b.ue()?;
                if n > 255 {
                    return Err(format!("{n} frames in the POC cycle"));
                }
                for _ in 0..n {
                    cycle.push(b.se()?);
                }
            }
            2 => {}
            t => return Err(format!("POC type {t}")),
        }
        if log2_max_frame_num_minus4 > 12 || log2_max_poc_lsb_minus4 > 12 {
            return Err("frame number or POC field too wide".into());
        }
        let max_num_ref_frames = b.ue()?;
        if max_num_ref_frames > 16 {
            return Err(format!("{max_num_ref_frames} reference frames"));
        }
        let gaps_allowed = b.flag()?;
        let w = b.ue()?;
        let h = b.ue()?;
        if w >= 512 || h >= 512 {
            return Err("AVC coded picture is too large".into());
        }
        let frame_mbs_only = b.flag()?;
        let mb_adaptive_frame_field = !frame_mbs_only && b.flag()?;
        let direct_8x8_inference = b.flag()?;
        let crop = if b.flag()? {
            Some([b.ue()?, b.ue()?, b.ue()?, b.ue()?])
        } else {
            None
        };
        let vui_present = b.flag()?;
        let reorder = if vui_present {
            Self::vui_reorder(b).unwrap_or(None)
        } else {
            None
        };
        Ok(Sps {
            profile_idc,
            constraints,
            level_idc,
            id: id as u8,
            chroma_format_idc: chroma_format_idc.min(3) as u8,
            separate_colour_plane,
            bit_depth_luma_minus8: bdl.min(8) as u8,
            bit_depth_chroma_minus8: bdc.min(8) as u8,
            qpprime_y_zero_transform_bypass: bypass,
            scaling,
            log2_max_frame_num_minus4: log2_max_frame_num_minus4 as u8,
            poc_type: poc_type as u8,
            log2_max_poc_lsb_minus4: log2_max_poc_lsb_minus4 as u8,
            delta_pic_order_always_zero: always_zero,
            offset_for_non_ref_pic: non_ref,
            offset_for_top_to_bottom_field: t2b,
            offset_for_ref_frame: cycle,
            max_num_ref_frames: max_num_ref_frames as u8,
            gaps_allowed,
            pic_width_in_mbs_minus1: w,
            pic_height_in_map_units_minus1: h,
            frame_mbs_only,
            mb_adaptive_frame_field,
            direct_8x8_inference,
            crop,
            vui_present,
            reorder,
        })
    }

    /// The VUI's bitstream restriction (E.1.1), skipping what comes before it. A VUI that
    /// cannot be read leaves the defaults (the level's buffer size), never an error.
    fn vui_reorder(b: &mut Bits) -> R<Option<(u32, u32)>> {
        if b.flag()? {
            // aspect_ratio_info: Extended_SAR carries its size.
            if b.u(8)? == 255 {
                b.u(32)?;
            }
        }
        if b.flag()? {
            b.flag()?; // overscan_appropriate
        }
        if b.flag()? {
            b.u(4)?; // video_format, full_range
            if b.flag()? {
                b.u(24)?;
            }
        }
        if b.flag()? {
            b.ue()?;
            b.ue()?;
        }
        if b.flag()? {
            b.u(32)?;
            b.u(32)?;
            b.flag()?;
        }
        let hrd = |b: &mut Bits| -> R<()> {
            let count = b.ue()? + 1;
            b.u(8)?;
            for _ in 0..count {
                b.ue()?;
                b.ue()?;
                b.flag()?;
            }
            b.u(20)?;
            Ok(())
        };
        let nal_hrd = b.flag()?;
        if nal_hrd {
            hrd(b)?;
        }
        let vcl_hrd = b.flag()?;
        if vcl_hrd {
            hrd(b)?;
        }
        if nal_hrd || vcl_hrd {
            b.flag()?; // low_delay_hrd
        }
        b.flag()?; // pic_struct_present
        if b.flag()? {
            b.flag()?;
            for _ in 0..4 {
                b.ue()?;
            }
            let reorder = b.ue()?;
            let dec_buffering = b.ue()?;
            return Ok(Some((reorder.min(16), dec_buffering.min(16))));
        }
        Ok(None)
    }

    pub fn max_frame_num(&self) -> u32 {
        1 << (self.log2_max_frame_num_minus4 + 4)
    }

    pub fn width_mbs(&self) -> u32 {
        self.pic_width_in_mbs_minus1 + 1
    }

    /// FrameHeightInMbs (7-18).
    pub fn height_mbs(&self) -> u32 {
        (2 - u32::from(self.frame_mbs_only)) * (self.pic_height_in_map_units_minus1 + 1)
    }

    /// The coded size in luma samples (whole macroblocks).
    pub fn coded_size(&self) -> (u32, u32) {
        (self.width_mbs() * 16, self.height_mbs() * 16)
    }

    /// The cropped picture: (left, top, width, height) in luma samples (7-19 .. 7-22).
    pub fn visible(&self) -> (u32, u32, u32, u32) {
        let (w, h) = self.coded_size();
        let Some([l, r, t, bt]) = self.crop else {
            return (0, 0, w, h);
        };
        let (sub_w, sub_h): (u32, u32) = match (self.chroma_format_idc, self.separate_colour_plane)
        {
            (1, false) => (2, 2),
            (2, false) => (2, 1),
            _ => (1, 1),
        };
        let (cx, cy) = if self.chroma_format_idc == 0 || self.separate_colour_plane {
            (1, 2 - u32::from(self.frame_mbs_only))
        } else {
            (sub_w, sub_h * (2 - u32::from(self.frame_mbs_only)))
        };
        let (l, t) = (cx.saturating_mul(l).min(w), cy.saturating_mul(t).min(h));
        (
            l,
            t,
            w.saturating_sub(l.saturating_add(cx.saturating_mul(r))),
            h.saturating_sub(t.saturating_add(cy.saturating_mul(bt))),
        )
    }

    /// MaxDpbFrames for the stream's level (A.3.1 h, Table A-1), at most 16.
    pub fn level_dpb_frames(&self) -> u32 {
        let mbs = match self.level_idc {
            9 => 396,
            10 => 396,
            11 if self.constraints & 8 != 0 && matches!(self.profile_idc, 66 | 77 | 88) => 396, // level 1b
            11 => 900,
            12 | 13 | 20 => 2376,
            21 => 4752,
            22 | 30 => 8100,
            31 => 18000,
            32 => 20480,
            40 | 41 => 32768,
            42 => 34816,
            50 => 110400,
            51 | 52 => 184320,
            _ => 696320, // 6.0 .. 6.2 (and beyond: the largest)
        };
        (mbs / (self.width_mbs() * self.height_mbs())).clamp(1, 16)
    }

    /// The DPB size output is judged by (C.4.5.3): `max_dec_frame_buffering` when the VUI
    /// gives it, else the level's; never below the reference frames it must hold.
    pub fn dpb_frames(&self) -> u32 {
        let n = self
            .reorder
            .map_or_else(|| self.level_dpb_frames(), |(_, d)| d);
        n.max(u32::from(self.max_num_ref_frames)).clamp(1, 16)
    }

    /// The most pictures held back for reordering (E.2.1 max_num_reorder_frames; inferred as
    /// the DPB size, or 0 for intra-only profiles, when absent).
    pub fn num_reorder_frames(&self) -> u32 {
        match self.reorder {
            Some((r, _)) => r.min(self.dpb_frames()),
            None if self.constraints & 8 != 0
                && matches!(self.profile_idc, 44 | 86 | 100 | 110 | 122 | 244) =>
            {
                0
            }
            None => self.dpb_frames(),
        }
    }

    /// ChromaArrayType (7.4.2.1.1).
    pub fn chroma_array_type(&self) -> u8 {
        if self.separate_colour_plane {
            0
        } else {
            self.chroma_format_idc
        }
    }
}

/// A picture parameter set (7.3.2.2).
#[derive(Clone, Debug, PartialEq)]
pub struct Pps {
    pub id: u8,
    pub sps_id: u8,
    pub entropy_coding_mode: bool,
    pub bottom_field_pic_order_in_frame_present: bool,
    pub num_ref_idx_l0_default_minus1: u8,
    pub num_ref_idx_l1_default_minus1: u8,
    pub weighted_pred: bool,
    pub weighted_bipred_idc: u8,
    pub pic_init_qp_minus26: i8,
    pub pic_init_qs_minus26: i8,
    pub chroma_qp_index_offset: i8,
    pub deblocking_filter_control_present: bool,
    pub constrained_intra_pred: bool,
    pub redundant_pic_cnt_present: bool,
    pub transform_8x8_mode: bool,
    /// The picture's own scaling matrices (`pic_scaling_matrix_present_flag`), resolved.
    pub scaling: Option<ScalingLists>,
    pub second_chroma_qp_index_offset: i8,
}

impl Pps {
    /// Parses a PPS NAL unit; its trailing part (8x8 transform, scaling lists) depends on the
    /// SPS it names, looked up in `sps`.
    pub fn parse(nal_unit: &[u8], sps: &HashMap<u8, Sps>) -> R<Pps> {
        let data = rbsp(nal_unit.get(1..).ok_or("empty PPS")?);
        let b = &mut Bits::new(&data);
        let id = b.ue()?;
        let sps_id = b.ue()?;
        if id > 255 || sps_id > 31 {
            return Err(format!("PPS {id} for SPS {sps_id}"));
        }
        let entropy_coding_mode = b.flag()?;
        let bottom = b.flag()?;
        if b.ue()? != 0 {
            return Err("slice groups (FMO)".into());
        }
        let l0 = b.ue()?;
        let l1 = b.ue()?;
        if l0 > 31 || l1 > 31 {
            return Err("reference index count".into());
        }
        let weighted_pred = b.flag()?;
        let weighted_bipred_idc = b.u(2)? as u8;
        let qp = b.se()?;
        let qs = b.se()?;
        let cqp = b.se()?;
        let deblocking = b.flag()?;
        let constrained_intra_pred = b.flag()?;
        let redundant = b.flag()?;
        let (mut transform_8x8_mode, mut scaling, mut second) = (false, None, cqp);
        if b.more_rbsp_data() {
            let seq = sps
                .get(&(sps_id as u8))
                .ok_or_else(|| format!("PPS {id} names SPS {sps_id}, not seen"))?;
            transform_8x8_mode = b.flag()?;
            if b.flag()? {
                let count = 6 + if transform_8x8_mode {
                    if seq.chroma_format_idc != 3 { 2 } else { 6 }
                } else {
                    0
                };
                // (Rule B, from the sequence's lists, when the sequence has them; else rule A.)
                scaling = Some(ScalingLists::parse(b, count, seq.scaling.as_ref())?);
            }
            second = b.se()?;
        }
        Ok(Pps {
            id: id as u8,
            sps_id: sps_id as u8,
            entropy_coding_mode,
            bottom_field_pic_order_in_frame_present: bottom,
            num_ref_idx_l0_default_minus1: l0 as u8,
            num_ref_idx_l1_default_minus1: l1 as u8,
            weighted_pred,
            weighted_bipred_idc,
            pic_init_qp_minus26: qp.clamp(-128, 127) as i8,
            pic_init_qs_minus26: qs.clamp(-128, 127) as i8,
            chroma_qp_index_offset: cqp.clamp(-12, 12) as i8,
            deblocking_filter_control_present: deblocking,
            constrained_intra_pred,
            redundant_pic_cnt_present: redundant,
            transform_8x8_mode,
            scaling,
            second_chroma_qp_index_offset: second.clamp(-12, 12) as i8,
        })
    }
}

/// A memory management control operation (7.4.3.3, Table 7-9).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mmco {
    /// 1: a short-term picture (difference_of_pic_nums_minus1) unused.
    ShortUnused(u32),
    /// 2: a long-term picture (long_term_pic_num) unused.
    LongUnused(u32),
    /// 3: a short-term picture to long-term index.
    ShortToLong(u32, u32),
    /// 4: max_long_term_frame_idx_plus1.
    MaxLong(u32),
    /// 5: everything unused, numbering restarts.
    Reset,
    /// 6: the current picture long-term at an index.
    CurrentLong(u32),
}

/// `dec_ref_pic_marking()` (7.3.3.3).
#[derive(Clone, Debug, PartialEq)]
pub enum Marking {
    /// Not a reference picture (nal_ref_idc 0).
    None,
    Idr {
        no_output_of_prior_pics: bool,
        long_term: bool,
    },
    SlidingWindow,
    Adaptive(Vec<Mmco>),
}

impl Marking {
    pub fn has_reset(&self) -> bool {
        matches!(self, Marking::Adaptive(ops) if ops.contains(&Mmco::Reset))
    }
}

/// A slice header (7.3.3), through the reference marking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ListModification {
    ShortSubtract(u32),
    ShortAdd(u32),
    Long(u32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weight {
    pub luma: Option<[i16; 2]>,
    pub chroma: Option<[[i16; 2]; 2]>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SliceData {
    pub direct_spatial_mv_pred: bool,
    pub ref_count_minus1: [u8; 2],
    pub list_modifications: [Vec<ListModification>; 2],
    pub weight_denom: [u8; 2],
    pub weights: [Vec<Weight>; 2],
    pub cabac_init_idc: u8,
    pub qp_delta: i8,
    pub disable_deblocking_idc: u8,
    pub alpha_offset_div2: i8,
    pub beta_offset_div2: i8,
    pub bit_offset: u16,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SliceHeader {
    pub nal_ref_idc: u8,
    pub idr: bool,
    pub first_mb: u32,
    /// slice_type modulo 5: 0 P, 1 B, 2 I, 3 SP, 4 SI.
    pub slice_type: u8,
    pub pps_id: u8,
    pub frame_num: u32,
    pub idr_pic_id: u32,
    pub poc_lsb: u32,
    pub delta_poc_bottom: i32,
    pub delta_poc: [i32; 2],
    pub marking: Marking,
    pub data: SliceData,
}

impl SliceHeader {
    /// Parses the header of a slice NAL unit (type 1 or 5, header byte included).
    pub fn parse(
        nal_unit: &[u8],
        sps: &HashMap<u8, Sps>,
        pps: &HashMap<u8, Pps>,
    ) -> R<SliceHeader> {
        let head = *nal_unit.first().ok_or("empty slice")?;
        let (nal_ref_idc, idr) = (head >> 5 & 3, head & 0x1f == nal::IDR);
        // (The header is short: a few hundred bytes cover any reference marking.)
        let data = rbsp(&nal_unit[1..nal_unit.len().min(1024)]);
        let b = &mut Bits::new(&data);
        let first_mb = b.ue()?;
        let slice_type = b.ue()?;
        if slice_type > 9 {
            return Err("slice type is out of range".into());
        }
        let slice_type = (slice_type % 5) as u8;
        let pps_id = b.ue()?;
        let pps_key: u8 = pps_id
            .try_into()
            .map_err(|_| "slice PPS identifier out of range")?;
        let p = pps
            .get(&pps_key)
            .ok_or_else(|| format!("slice names PPS {pps_id}, not seen"))?;
        let s = sps
            .get(&p.sps_id)
            .ok_or_else(|| format!("PPS {pps_id} names SPS {}, not seen", p.sps_id))?;
        if s.separate_colour_plane {
            b.u(2)?;
        }
        let frame_num = b.u(u32::from(s.log2_max_frame_num_minus4) + 4)?;
        if !s.frame_mbs_only && b.flag()? {
            return Err("field pictures (interlaced) are not decoded in hardware".into());
        }
        let idr_pic_id = if idr { b.ue()? } else { 0 };
        let (mut poc_lsb, mut delta_poc_bottom, mut delta_poc) = (0, 0, [0, 0]);
        if s.poc_type == 0 {
            poc_lsb = b.u(u32::from(s.log2_max_poc_lsb_minus4) + 4)?;
            if p.bottom_field_pic_order_in_frame_present {
                delta_poc_bottom = b.se()?;
            }
        }
        if s.poc_type == 1 && !s.delta_pic_order_always_zero {
            delta_poc[0] = b.se()?;
            if p.bottom_field_pic_order_in_frame_present {
                delta_poc[1] = b.se()?;
            }
        }
        if p.redundant_pic_cnt_present && b.ue()? != 0 {
            return Err("redundant pictures".into());
        }
        let direct_spatial_mv_pred = slice_type == 1 && b.flag()?;
        let (mut l0, mut l1) = (
            u32::from(p.num_ref_idx_l0_default_minus1),
            u32::from(p.num_ref_idx_l1_default_minus1),
        );
        if matches!(slice_type, 0 | 1 | 3) && b.flag()? {
            l0 = b.ue()?;
            if slice_type == 1 {
                l1 = b.ue()?;
            }
        }
        if l0 > 31 || l1 > 31 {
            return Err("reference index count".into());
        }
        let mut data = SliceData {
            direct_spatial_mv_pred,
            ref_count_minus1: [l0 as u8, l1 as u8],
            ..SliceData::default()
        };
        // ref_pic_list_modification (7.3.3.1)
        for (list, operations) in data.list_modifications.iter_mut().enumerate() {
            if matches!(slice_type, 0 | 1 | 3) && (list == 0 || slice_type == 1) && b.flag()? {
                loop {
                    let operation = match b.ue()? {
                        0 => ListModification::ShortSubtract(b.ue()?),
                        1 => ListModification::ShortAdd(b.ue()?),
                        2 => ListModification::Long(b.ue()?),
                        3 => break,
                        op => return Err(format!("list modification {op}")),
                    };
                    if operations.len() == 32 {
                        return Err("too many reference list modifications".into());
                    }
                    operations.push(operation);
                }
            }
        }
        // pred_weight_table (7.3.3.2)
        if (p.weighted_pred && matches!(slice_type, 0 | 3))
            || (p.weighted_bipred_idc == 1 && slice_type == 1)
        {
            let luma = b.ue()?;
            let chroma = s.chroma_array_type() != 0;
            let chroma_denom = if chroma { b.ue()? } else { 0 };
            if luma > 7 || chroma_denom > 7 {
                return Err("unsupported prediction weight denominator".into());
            }
            data.weight_denom = [luma as u8, chroma_denom as u8];
            for (list, count) in [(0, l0), (1, l1)] {
                if list == 1 && slice_type != 1 {
                    break;
                }
                let pair = |b: &mut Bits<'_>| -> R<[i16; 2]> {
                    let value = |b: &mut Bits<'_>| -> R<i16> {
                        let v = b.se()?;
                        if !(-128..=127).contains(&v) {
                            return Err("prediction weight or offset out of range".into());
                        }
                        Ok(v as i16)
                    };
                    Ok([value(b)?, value(b)?])
                };
                for _ in 0..=count {
                    let luma = if b.flag()? { Some(pair(b)?) } else { None };
                    let chroma = if chroma && b.flag()? {
                        Some([pair(b)?, pair(b)?])
                    } else {
                        None
                    };
                    data.weights[list].push(Weight { luma, chroma });
                }
            }
        }
        let marking = if nal_ref_idc == 0 {
            Marking::None
        } else if idr {
            Marking::Idr {
                no_output_of_prior_pics: b.flag()?,
                long_term: b.flag()?,
            }
        } else if b.flag()? {
            let mut ops = Vec::new();
            loop {
                ops.push(match b.ue()? {
                    0 => break,
                    1 => Mmco::ShortUnused(b.ue()?),
                    2 => Mmco::LongUnused(b.ue()?),
                    3 => Mmco::ShortToLong(b.ue()?, b.ue()?),
                    4 => Mmco::MaxLong(b.ue()?),
                    5 => Mmco::Reset,
                    6 => Mmco::CurrentLong(b.ue()?),
                    op => return Err(format!("MMCO {op}")),
                });
                if ops.len() > 66 {
                    return Err("too many MMCOs".into());
                }
            }
            Marking::Adaptive(ops)
        } else {
            Marking::SlidingWindow
        };
        if matches!(slice_type, 3 | 4) {
            return Err("SP and SI slices are not supported".into());
        }
        if p.entropy_coding_mode && slice_type != 2 {
            let cabac = b.ue()?;
            if cabac > 2 {
                return Err("invalid cabac_init_idc".into());
            }
            data.cabac_init_idc = cabac as u8;
        }
        data.qp_delta = b
            .se()?
            .try_into()
            .map_err(|_| "slice QP delta out of range")?;
        if p.deblocking_filter_control_present {
            let disable = b.ue()?;
            if disable > 2 {
                return Err("invalid deblocking filter control".into());
            }
            data.disable_deblocking_idc = disable as u8;
            if disable != 1 {
                let alpha = b.se()?;
                let beta = b.se()?;
                if !(-6..=6).contains(&alpha) || !(-6..=6).contains(&beta) {
                    return Err("deblocking offsets out of range".into());
                }
                data.alpha_offset_div2 = alpha as i8;
                data.beta_offset_div2 = beta as i8;
            }
        }
        // VA-API counts from the NAL header including its eight bits, with
        // emulation-prevention bytes removed as they are for this bit reader.
        data.bit_offset = (8 + b.pos)
            .try_into()
            .map_err(|_| "slice header too long")?;
        Ok(SliceHeader {
            nal_ref_idc,
            idr,
            first_mb,
            slice_type,
            pps_id: pps_id as u8,
            frame_num,
            idr_pic_id,
            poc_lsb,
            delta_poc_bottom,
            delta_poc,
            marking,
            data,
        })
    }
}

/// Picture order count state carried from picture to picture (8.2.1).
#[derive(Clone, Debug, Default)]
pub struct PocState {
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    prev_frame_num_offset: i32,
    prev_frame_num: u32,
}

impl PocState {
    /// The current picture's [TopFieldOrderCnt, BottomFieldOrderCnt] as decoded (8.2.1.1 ..
    /// 8.2.1.3), and the state moved on past it. A picture with MMCO 5 is decoded with these
    /// counts; [`Dpb`] then keeps it with its counts lowered by the smaller (8.2.1).
    pub fn next(&mut self, sps: &Sps, sh: &SliceHeader) -> [i32; 2] {
        let reset = sh.marking.has_reset();
        let max_frame_num = sps.max_frame_num() as i32;
        let frame_num = sh.frame_num as i32;
        let frame_num_offset = if sh.idr {
            0
        } else if self.prev_frame_num as i32 > frame_num {
            self.prev_frame_num_offset + max_frame_num
        } else {
            self.prev_frame_num_offset
        };
        let poc = match sps.poc_type {
            0 => {
                let (prev_msb, prev_lsb) = if sh.idr {
                    (0, 0)
                } else {
                    (self.prev_poc_msb, self.prev_poc_lsb)
                };
                let max_lsb = 1i32 << (sps.log2_max_poc_lsb_minus4 + 4);
                let lsb = sh.poc_lsb as i32;
                let msb = if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
                    prev_msb + max_lsb
                } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
                    prev_msb - max_lsb
                } else {
                    prev_msb
                };
                let top = msb + lsb;
                let bottom = top + sh.delta_poc_bottom;
                if sh.nal_ref_idc != 0 {
                    // (After MMCO 5 the next picture counts from this one's lowered top count.)
                    (self.prev_poc_msb, self.prev_poc_lsb) = if reset {
                        (0, top - top.min(bottom))
                    } else {
                        (msb, lsb)
                    };
                }
                [top, bottom]
            }
            1 => {
                let n = sps.offset_for_ref_frame.len() as i32;
                let mut abs = if n != 0 {
                    frame_num_offset + frame_num
                } else {
                    0
                };
                if sh.nal_ref_idc == 0 && abs > 0 {
                    abs -= 1;
                }
                let mut expected = 0;
                if abs > 0 {
                    let per_cycle: i32 = sps.offset_for_ref_frame.iter().sum();
                    let (cycles, in_cycle) = ((abs - 1) / n, (abs - 1) % n);
                    expected = cycles * per_cycle
                        + sps.offset_for_ref_frame[..=in_cycle as usize]
                            .iter()
                            .sum::<i32>();
                }
                if sh.nal_ref_idc == 0 {
                    expected += sps.offset_for_non_ref_pic;
                }
                let top = expected + sh.delta_poc[0];
                [
                    top,
                    top + sps.offset_for_top_to_bottom_field + sh.delta_poc[1],
                ]
            }
            _ => {
                let t = if sh.idr {
                    0
                } else if sh.nal_ref_idc == 0 {
                    2 * (frame_num_offset + frame_num) - 1
                } else {
                    2 * (frame_num_offset + frame_num)
                };
                [t, t]
            }
        };
        // (After MMCO 5 the picture's frame_num counts as 0, and so does its offset.)
        (self.prev_frame_num_offset, self.prev_frame_num) = if reset {
            (0, 0)
        } else {
            (frame_num_offset, sh.frame_num)
        };
        poc
    }
}

/// A frame in the decoded picture buffer: a reference picture, one waiting to be output, or
/// both. `T` is the decoded picture's payload (its pixels), which output hands back.
#[derive(Debug)]
pub struct Frame<T> {
    /// The decoder's own picture number (decode order), for the caller's bookkeeping (which
    /// hardware slot holds it).
    pub id: u64,
    pub frame_num: u32,
    /// [TopFieldOrderCnt, BottomFieldOrderCnt].
    pub poc: [i32; 2],
    /// Marked "used for short-term reference".
    pub short_term: bool,
    /// LongTermFrameIdx when marked "used for long-term reference".
    pub long_term: Option<u32>,
    /// A frame inferred for a gap in frame_num (8.2.5.2): no pixels, never output.
    pub non_existing: bool,
    /// The pixels, while the frame waits to be output.
    pub output: Option<T>,
}

impl<T> Frame<T> {
    pub fn is_reference(&self) -> bool {
        self.short_term || self.long_term.is_some()
    }

    fn order(&self) -> i32 {
        self.poc[0].min(self.poc[1])
    }
}

/// The decoded picture buffer: reference marking (8.2.5) and output order (C.4).
#[derive(Debug)]
pub struct Dpb<T> {
    pub frames: Vec<Frame<T>>,
    /// MaxLongTermFrameIdx (None: "no long-term frame indices").
    max_long_term_idx: Option<u32>,
    /// PrevRefFrameNum (7.4.3).
    prev_ref_frame_num: u32,
    next_id: u64,
}

impl<T> Default for Dpb<T> {
    fn default() -> Self {
        Dpb {
            frames: Vec::new(),
            max_long_term_idx: None,
            prev_ref_frame_num: 0,
            next_id: 0,
        }
    }
}

/// What [`Dpb::start`] decided for the picture about to be decoded.
pub struct Start {
    /// The picture's id (its [`Frame::id`] once stored).
    pub id: u64,
    /// The ids of frames inferred for a frame_num gap (no pixels).
    pub inferred: Vec<u64>,
}

impl<T> Dpb<T> {
    /// Before decoding a picture: frames inferred for a gap in frame_num (8.2.5.2), marked as
    /// short-term references by the sliding window, and the picture's id.
    pub fn start(&mut self, sps: &Sps, sh: &SliceHeader) -> Start {
        let max = sps.max_frame_num();
        let mut inferred = Vec::new();
        if !sh.idr
            && sh.frame_num != self.prev_ref_frame_num
            && sh.frame_num != (self.prev_ref_frame_num + 1) % max
        {
            // (Only from a reference picture on; a stream without the gaps flag has lost
            // pictures, and the same frames stand in for them: error concealment.)
            let mut n = (self.prev_ref_frame_num + 1) % max;
            let mut guard = 0;
            while n != sh.frame_num && guard < max {
                self.prev_ref_frame_num = n;
                self.sliding_window(sps);
                let id = self.new_id();
                inferred.push(id);
                self.frames.push(Frame {
                    id,
                    frame_num: n,
                    poc: [0, 0],
                    short_term: true,
                    long_term: None,
                    non_existing: true,
                    output: None,
                });
                n = (n + 1) % max;
                guard += 1;
            }
        }
        Start {
            id: self.new_id(),
            inferred,
        }
    }

    fn new_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    /// The reference frames the current picture may predict from (non-existing ones included:
    /// the caller decides how to present them).
    pub fn references(&self) -> impl Iterator<Item = &Frame<T>> {
        self.frames.iter().filter(|f| f.is_reference())
    }

    /// FrameNumWrap (8-27) of a short-term frame, seen from the current frame_num.
    fn wrap(frame_num: u32, current: u32, max: u32) -> i64 {
        if frame_num > current {
            i64::from(frame_num) - i64::from(max)
        } else {
            i64::from(frame_num)
        }
    }

    /// The sliding window (8.2.5.3): with the reference frames at the limit, the short-term one
    /// with the smallest FrameNumWrap stops being a reference.
    fn sliding_window(&mut self, sps: &Sps) {
        let limit = usize::from(sps.max_num_ref_frames.max(1));
        while self.references().count() >= limit {
            let cur = self.prev_ref_frame_num;
            let max = sps.max_frame_num();
            let Some(oldest) = self
                .frames
                .iter_mut()
                .filter(|f| f.short_term)
                .min_by_key(|f| Self::wrap(f.frame_num, cur, max))
            else {
                break;
            };
            oldest.short_term = false;
        }
        self.frames
            .retain(|f| f.is_reference() || f.output.is_some());
    }

    /// After decoding a picture: marks references (8.2.5), stores the picture with its pixels
    /// (`pixels`), and returns the pictures due for output now, in display order (C.4.4, C.4.5).
    pub fn finish(
        &mut self,
        sps: &Sps,
        sh: &SliceHeader,
        id: u64,
        poc: [i32; 2],
        pixels: T,
    ) -> Vec<T> {
        let mut out = Vec::new();
        let max = sps.max_frame_num();
        let mut cur = Frame {
            id,
            frame_num: sh.frame_num,
            poc,
            short_term: false,
            long_term: None,
            non_existing: false,
            output: Some(pixels),
        };
        // C.4.4: an IDR picture or MMCO 5 empties the buffer, every waiting picture output
        // first (no_output_of_prior_pics_flag is not honoured: every picture of a movie is
        // shown, as the software decoder does).
        let reset = sh.idr || sh.marking.has_reset();
        if reset {
            self.bump_all(&mut out);
        }
        match &sh.marking {
            Marking::None => {}
            Marking::Idr { long_term, .. } => {
                self.frames
                    .iter_mut()
                    .for_each(|f| (f.short_term, f.long_term) = (false, None));
                if *long_term {
                    cur.long_term = Some(0);
                    self.max_long_term_idx = Some(0);
                } else {
                    cur.short_term = true;
                    self.max_long_term_idx = None;
                }
            }
            Marking::SlidingWindow => {
                self.prev_ref_frame_num = sh.frame_num;
                self.sliding_window(sps);
                cur.short_term = true;
            }
            Marking::Adaptive(ops) => {
                let pic_num = |f: &Frame<T>| Self::wrap(f.frame_num, sh.frame_num, max);
                let curr = i64::from(sh.frame_num);
                for op in ops {
                    match *op {
                        Mmco::ShortUnused(d) => {
                            let x = curr - (i64::from(d) + 1);
                            self.frames
                                .iter_mut()
                                .filter(|f| f.short_term && pic_num(f) == x)
                                .for_each(|f| f.short_term = false);
                        }
                        Mmco::LongUnused(n) => self
                            .frames
                            .iter_mut()
                            .filter(|f| f.long_term == Some(n))
                            .for_each(|f| f.long_term = None),
                        Mmco::ShortToLong(d, idx) => {
                            let x = curr - (i64::from(d) + 1);
                            self.frames
                                .iter_mut()
                                .filter(|f| {
                                    f.long_term == Some(idx) && !(f.short_term && pic_num(f) == x)
                                })
                                .for_each(|f| f.long_term = None);
                            if let Some(f) = self
                                .frames
                                .iter_mut()
                                .find(|f| f.short_term && pic_num(f) == x)
                            {
                                f.short_term = false;
                                f.long_term = Some(idx);
                            }
                        }
                        Mmco::MaxLong(plus1) => {
                            self.max_long_term_idx = plus1.checked_sub(1);
                            self.frames
                                .iter_mut()
                                .filter(|f| {
                                    f.long_term.is_some_and(|i| plus1 == 0 || i > plus1 - 1)
                                })
                                .for_each(|f| f.long_term = None);
                        }
                        Mmco::Reset => {
                            self.frames
                                .iter_mut()
                                .for_each(|f| (f.short_term, f.long_term) = (false, None));
                            self.max_long_term_idx = None;
                        }
                        Mmco::CurrentLong(idx) => {
                            self.frames
                                .iter_mut()
                                .filter(|f| f.long_term == Some(idx))
                                .for_each(|f| f.long_term = None);
                            cur.long_term = Some(idx);
                        }
                    }
                }
                if cur.long_term.is_none() {
                    cur.short_term = true;
                }
            }
        }
        if sh.marking.has_reset() {
            // (8.2.1: the picture's counts relative to the smaller; its frame_num counts as 0.)
            let t = cur.poc[0].min(cur.poc[1]);
            cur.poc = [cur.poc[0] - t, cur.poc[1] - t];
            cur.frame_num = 0;
        }
        if sh.nal_ref_idc != 0 {
            self.prev_ref_frame_num = cur.frame_num;
            // (A stream over its limit after MMCOs: the oldest short-term frames go.)
            let limit = usize::from(sps.max_num_ref_frames.max(1));
            while self.references().count() >= limit + usize::from(!cur.is_reference())
                && self.frames.iter().any(|f| f.short_term)
            {
                let c = sh.frame_num;
                if let Some(f) = self
                    .frames
                    .iter_mut()
                    .filter(|f| f.short_term)
                    .min_by_key(|f| Self::wrap(f.frame_num, c, max))
                {
                    f.short_term = false;
                }
            }
        }
        // C.4.5: free the frames neither referenced nor waiting; with the buffer full, output
        // ("bump") the waiting picture shown first until there is room. A non-reference
        // picture shown before every waiting one goes out at once (C.4.5.2).
        self.frames
            .retain(|f| f.is_reference() || f.output.is_some());
        let size = sps.dpb_frames() as usize;
        if !cur.is_reference()
            && self.frames.len() >= size
            && self
                .frames
                .iter()
                .filter(|f| f.output.is_some())
                .all(|f| f.order() > cur.order())
        {
            out.extend(cur.output.take());
        } else {
            // (Not while only references fill it: a stream over its stated buffer then holds
            // one more, rather than showing pictures out of order.)
            while self.frames.len() >= size
                && self
                    .frames
                    .iter()
                    .any(|f| f.output.is_some() && !f.is_reference())
                && self.bump(&mut out)
            {}
            self.frames.push(cur);
        }
        // E.2.1: at most max_num_reorder_frames pictures wait.
        let reorder = sps.num_reorder_frames() as usize;
        while self.frames.iter().filter(|f| f.output.is_some()).count() > reorder
            && self.bump(&mut out)
        {}
        out
    }

    /// Outputs the waiting picture with the smallest POC (C.4.5.3); false: none waits.
    fn bump(&mut self, out: &mut Vec<T>) -> bool {
        let Some(i) = self
            .frames
            .iter()
            .enumerate()
            .filter(|(_, f)| f.output.is_some())
            .min_by_key(|(_, f)| f.order())
            .map(|(i, _)| i)
        else {
            return false;
        };
        out.extend(self.frames[i].output.take());
        if !self.frames[i].is_reference() {
            self.frames.remove(i);
        }
        true
    }

    fn bump_all(&mut self, out: &mut Vec<T>) {
        while self.bump(out) {}
    }

    /// The end of the stream: every waiting picture, in display order; the buffer emptied.
    pub fn flush(&mut self) -> Vec<T> {
        let mut out = Vec::new();
        self.bump_all(&mut out);
        self.frames.clear();
        self.max_long_term_idx = None;
        self.prev_ref_frame_num = 0;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    // Parameter sets and slice headers of two 4K movies (SAROS's logos: Main with B-frames,
    // level 5.2; its opening: High, level 6.0, 16 reference frames, weighted prediction).
    // Expected values are from ffmpeg's trace_headers on the same bytes.
    const LOGOS_SPS: &str = "674d4034eca01e0021f602dc04040500000300010002bf200f183196";
    const LOGOS_PPS: &str = "68ebe0432c80";
    const OT_SPS: &str = "6764003cac7204403c0043ec05b808080a000003000200000300f01e1008308c00";
    const OT_PPS: &str = "68e84385cb22c0";

    fn sets(sps: &str, pps: &str) -> (HashMap<u8, Sps>, HashMap<u8, Pps>) {
        let s = Sps::parse(&hex(sps)).unwrap();
        let mut sm = HashMap::new();
        sm.insert(s.id, s);
        let p = Pps::parse(&hex(pps), &sm).unwrap();
        let mut pm = HashMap::new();
        pm.insert(p.id, p);
        (sm, pm)
    }

    #[test]
    fn exp_golomb_and_emulation_prevention() {
        // 1 | 010 | 011 | 00100 | 00101 -> ue 0, 1, 2, 3, 4; se of 1..4 is 1, -1, 2, -2.
        let d = [0b1010_0110, 0b0100_0010, 0b1000_0000];
        let mut b = Bits::new(&d);
        assert_eq!(
            [
                b.ue().unwrap(),
                b.ue().unwrap(),
                b.ue().unwrap(),
                b.ue().unwrap(),
                b.ue().unwrap()
            ],
            [0, 1, 2, 3, 4]
        );
        let d = [0b0100_1100, 0b1000_0101, 0b1000_0000];
        let mut b = Bits::new(&d);
        assert_eq!(
            [
                b.se().unwrap(),
                b.se().unwrap(),
                b.se().unwrap(),
                b.se().unwrap()
            ],
            [1, -1, 2, -2]
        );
        assert_eq!(
            rbsp(&[0, 0, 3, 1, 0, 0, 3, 0, 0, 0, 3]),
            vec![0, 0, 1, 0, 0, 0, 0, 0]
        );
        // more_rbsp_data: only the stop bit and alignment remain.
        let d = [0b1000_0000];
        let b = Bits::new(&d);
        assert!(!b.more_rbsp_data());
        let d = [0b0100_0000];
        let mut b = Bits::new(&d);
        assert!(b.more_rbsp_data());
        b.u(1).unwrap();
        assert!(!b.more_rbsp_data());
        assert!(Bits::new(&[0, 0]).ue().is_err());
    }

    #[test]
    fn nal_units_split_at_start_codes() {
        let s = [
            0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 0, 0, 0, 0, 1, 0x65, 4,
        ];
        assert_eq!(
            nal_units(&s),
            vec![&[0x67, 1, 2][..], &[0x68, 3][..], &[0x65, 4][..]]
        );
    }

    #[test]
    fn main_profile_sets() {
        let (sm, pm) = sets(LOGOS_SPS, LOGOS_PPS);
        let s = &sm[&0];
        assert_eq!(
            (
                s.profile_idc,
                s.constraints,
                s.level_idc,
                s.chroma_format_idc
            ),
            (77, 0b10, 52, 1)
        );
        assert_eq!(
            (
                s.log2_max_frame_num_minus4,
                s.poc_type,
                s.log2_max_poc_lsb_minus4,
                s.max_num_ref_frames
            ),
            (0, 0, 2, 4)
        );
        assert_eq!(
            (
                s.coded_size(),
                s.visible(),
                s.frame_mbs_only,
                s.direct_8x8_inference
            ),
            ((3840, 2160), (0, 0, 3840, 2160), true, true)
        );
        assert_eq!(
            (s.reorder, s.dpb_frames(), s.num_reorder_frames()),
            (Some((2, 4)), 4, 2)
        );
        assert!(s.scaling.is_none() && s.vui_present && s.crop.is_none());
        let p = &pm[&0];
        assert_eq!(
            (
                p.entropy_coding_mode,
                p.num_ref_idx_l0_default_minus1,
                p.num_ref_idx_l1_default_minus1
            ),
            (true, 2, 0)
        );
        assert_eq!(
            (
                p.weighted_pred,
                p.weighted_bipred_idc,
                p.pic_init_qp_minus26,
                p.chroma_qp_index_offset
            ),
            (true, 2, -16, -2)
        );
        assert_eq!(
            (
                p.deblocking_filter_control_present,
                p.transform_8x8_mode,
                p.second_chroma_qp_index_offset
            ),
            (true, false, -2)
        );
    }

    #[cfg(all(target_os = "linux", target_endian = "little"))]
    #[test]
    fn affected_radeon_rejects_corrupt_weighted_avc_at_any_size_but_keeps_main_profile() {
        use crate::video_decode::vaapi::corrupt_reference_path;
        let (mut sm, mut pm) = sets(OT_SPS, OT_PPS);
        let s = sm.get_mut(&0).unwrap();
        let p = pm.get_mut(&0).unwrap();
        assert!(corrupt_reference_path(true, s, p));
        assert!(!corrupt_reference_path(false, s, p));
        s.level_idc = 52; // AvPlayer caps the stream before decode.
        assert!(corrupt_reference_path(true, s, p));
        p.weighted_pred = false;
        assert!(!corrupt_reference_path(true, s, p));
        p.weighted_pred = true;
        p.num_ref_idx_l0_default_minus1 = 14;
        assert!(!corrupt_reference_path(true, s, p));
        p.num_ref_idx_l0_default_minus1 = 15;
        s.max_num_ref_frames = 15;
        assert!(!corrupt_reference_path(true, s, p));
        s.max_num_ref_frames = 4;
        p.num_ref_idx_l0_default_minus1 = 3;
        assert!(!corrupt_reference_path(true, s, p));
        // Not only at 4K: the same stream coded at 1920x1080 (120x68 macroblocks) is guarded too,
        // and still only with 16 weighted references.
        s.max_num_ref_frames = 16;
        p.num_ref_idx_l0_default_minus1 = 15;
        s.pic_width_in_mbs_minus1 = 119;
        s.pic_height_in_map_units_minus1 = 67;
        assert_eq!(s.coded_size(), (1920, 1088));
        assert!(corrupt_reference_path(true, s, p));
        assert!(!corrupt_reference_path(false, s, p));
        p.weighted_pred = false;
        assert!(!corrupt_reference_path(true, s, p));
        let (sm, pm) = sets(LOGOS_SPS, LOGOS_PPS);
        assert!(!corrupt_reference_path(true, &sm[&0], &pm[&0]));
    }

    #[test]
    fn high_profile_level_6_sets() {
        let (sm, pm) = sets(OT_SPS, OT_PPS);
        let s = &sm[&0];
        assert_eq!(
            (
                s.profile_idc,
                s.constraints,
                s.level_idc,
                s.bit_depth_luma_minus8
            ),
            (100, 0, 60, 0)
        );
        assert_eq!(
            (
                s.log2_max_frame_num_minus4,
                s.poc_type,
                s.log2_max_poc_lsb_minus4,
                s.max_num_ref_frames
            ),
            (2, 0, 3, 16)
        );
        assert_eq!((s.width_mbs(), s.height_mbs()), (240, 135));
        assert_eq!(
            (
                s.reorder,
                s.dpb_frames(),
                s.num_reorder_frames(),
                s.level_dpb_frames()
            ),
            (Some((2, 16)), 16, 2, 16)
        );
        let p = &pm[&0];
        assert_eq!(
            (
                p.num_ref_idx_l0_default_minus1,
                p.weighted_pred,
                p.weighted_bipred_idc,
                p.pic_init_qp_minus26
            ),
            (15, true, 2, -5)
        );
        assert_eq!(
            (
                p.transform_8x8_mode,
                p.scaling.is_none(),
                p.second_chroma_qp_index_offset
            ),
            (true, true, -2)
        );
    }

    #[test]
    fn slice_headers() {
        let (sm, pm) = sets(LOGOS_SPS, LOGOS_PPS);
        let sh = |h: &str| SliceHeader::parse(&hex(h), &sm, &pm).unwrap();
        let i = sh("658884006ffef41b3f029bab6f703bb62828c15addc6e5bb");
        assert_eq!(
            (
                i.idr,
                i.nal_ref_idc,
                i.slice_type,
                i.frame_num,
                i.idr_pic_id,
                i.poc_lsb
            ),
            (true, 3, 2, 0, 0, 0)
        );
        assert_eq!(
            i.marking,
            Marking::Idr {
                no_output_of_prior_pics: false,
                long_term: false
            }
        );
        // P with a weight table; reference B; non-reference B.
        let p = sh("419a246c46fffeb52a800000030000030000030000030000");
        assert_eq!(
            (
                p.idr,
                p.nal_ref_idc,
                p.slice_type,
                p.frame_num,
                p.poc_lsb,
                p.marking.clone()
            ),
            (false, 2, 0, 1, 8, Marking::SlidingWindow)
        );
        let b = sh("419e42789fff000003000003000003000003000003000003");
        assert_eq!(
            (b.slice_type, b.frame_num, b.poc_lsb, b.marking.clone()),
            (1, 2, 4, Marking::SlidingWindow)
        );
        let b = sh("019e61744bff000003000003000003000003000003000003");
        assert_eq!(
            (
                b.nal_ref_idc,
                b.slice_type,
                b.frame_num,
                b.poc_lsb,
                b.marking.clone()
            ),
            (0, 1, 3, 2, Marking::None)
        );
        let (sm, pm) = sets(OT_SPS, OT_PPS);
        let sh = |h: &str| SliceHeader::parse(&hex(h), &sm, &pm).unwrap();
        let p = sh("419a092d8877fffeaa550000030000030000030000030000");
        assert_eq!(
            (p.slice_type, p.frame_num, p.poc_lsb, p.marking.clone()),
            (0, 1, 18, Marking::SlidingWindow)
        );
        let b = sh("019e18668847ff0000030000030000030000030000030000");
        assert_eq!(
            (b.nal_ref_idc, b.slice_type, b.frame_num, b.poc_lsb),
            (0, 1, 3, 6)
        );
    }

    fn sps(poc_type: u8) -> Sps {
        let (mut sm, _) = sets(LOGOS_SPS, LOGOS_PPS);
        let mut s = sm.remove(&0).unwrap();
        s.poc_type = poc_type;
        s
    }

    fn header(idr: bool, ref_idc: u8, frame_num: u32, poc_lsb: u32) -> SliceHeader {
        SliceHeader {
            nal_ref_idc: ref_idc,
            idr,
            first_mb: 0,
            slice_type: 0,
            pps_id: 0,
            frame_num,
            idr_pic_id: 0,
            poc_lsb,
            delta_poc_bottom: 0,
            delta_poc: [0, 0],
            data: SliceData::default(),
            marking: if ref_idc == 0 {
                Marking::None
            } else if idr {
                Marking::Idr {
                    no_output_of_prior_pics: false,
                    long_term: false,
                }
            } else {
                Marking::SlidingWindow
            },
        }
    }

    #[test]
    fn poc_type_0_wraps_its_lsb() {
        // log2_max_pic_order_cnt_lsb 6: lsb counts 0..63.
        let s = sps(0);
        let mut st = PocState::default();
        assert_eq!(st.next(&s, &header(true, 3, 0, 0)), [0, 0]);
        assert_eq!(st.next(&s, &header(false, 2, 1, 30)), [30, 30]);
        assert_eq!(st.next(&s, &header(false, 2, 2, 60)), [60, 60]);
        // Past the wrap: 4 after 60 is 68.
        assert_eq!(st.next(&s, &header(false, 2, 3, 4)), [68, 68]);
        // A non-reference picture does not move the reference point.
        assert_eq!(st.next(&s, &header(false, 0, 4, 2)), [66, 66]);
        assert_eq!(st.next(&s, &header(false, 2, 4, 8)), [72, 72]);
        // Backwards across the wrap: 50 after 8 (more than half the range up) is 50.
        assert_eq!(st.next(&s, &header(false, 2, 5, 50)), [50, 50]);
        // MMCO 5: the next picture counts from the lowered one.
        let mut r = header(false, 2, 6, 54);
        r.marking = Marking::Adaptive(vec![Mmco::Reset]);
        assert_eq!(st.next(&s, &r), [54, 54]);
        assert_eq!(st.next(&s, &header(false, 2, 1, 6)), [6, 6]);
    }

    #[test]
    fn poc_type_2_follows_frame_num() {
        let s = sps(2);
        let mut st = PocState::default();
        assert_eq!(st.next(&s, &header(true, 3, 0, 0)), [0, 0]);
        assert_eq!(st.next(&s, &header(false, 2, 1, 0)), [2, 2]);
        assert_eq!(st.next(&s, &header(false, 0, 2, 0)), [3, 3]);
        assert_eq!(st.next(&s, &header(false, 2, 2, 0)), [4, 4]);
        // frame_num wraps at 16: the offset grows.
        for f in 3..16 {
            st.next(&s, &header(false, 2, f, 0));
        }
        assert_eq!(st.next(&s, &header(false, 2, 0, 0)), [32, 32]);
    }

    #[test]
    fn poc_type_1_uses_the_cycle() {
        let mut s = sps(1);
        s.offset_for_ref_frame = vec![4, 2];
        s.offset_for_non_ref_pic = -3;
        s.offset_for_top_to_bottom_field = 1;
        let mut st = PocState::default();
        assert_eq!(st.next(&s, &header(true, 3, 0, 0)), [0, 1]);
        // absFrameNum 1: one entry of the cycle; 2: both; 3: a cycle and one.
        assert_eq!(st.next(&s, &header(false, 2, 1, 0)), [4, 5]);
        assert_eq!(st.next(&s, &header(false, 2, 2, 0)), [6, 7]);
        // Non-reference: absFrameNum 3 - 1 = 2, then offset_for_non_ref_pic.
        assert_eq!(st.next(&s, &header(false, 0, 3, 0)), [3, 4]);
        assert_eq!(st.next(&s, &header(false, 2, 3, 0)), [10, 11]);
    }

    /// Decode-order (frame_num, poc_lsb, ref) of an IBBP-like pyramid, played through the DPB.
    fn play(s: &Sps, pics: &[(u32, u32, u8, bool)]) -> Vec<i32> {
        let mut st = PocState::default();
        let mut dpb = Dpb::<i32>::default();
        let mut shown = Vec::new();
        for &(fnum, lsb, r, idr) in pics {
            let h = header(idr, r, fnum, lsb);
            let poc = st.next(s, &h);
            let start = dpb.start(s, &h);
            assert!(start.inferred.is_empty());
            shown.extend(dpb.finish(s, &h, start.id, poc, poc[0]));
        }
        shown.extend(dpb.flush());
        shown
    }

    #[test]
    fn output_is_in_display_order() {
        // logos' first pictures: I0 P8 B4(ref) b2 b6 P16 ...
        let mut s = sps(0);
        s.reorder = Some((2, 6));
        let pics = [
            (0, 0, 3, true),
            (1, 8, 2, false),
            (2, 4, 2, false),
            (3, 2, 0, false),
            (3, 6, 0, false),
            (3, 16, 2, false),
            (4, 12, 2, false),
            (5, 10, 0, false),
            (5, 14, 0, false),
            (0, 0, 3, true),
            (1, 4, 2, false),
            (2, 2, 0, false),
        ];
        assert_eq!(
            play(&s, &pics),
            vec![0, 2, 4, 6, 8, 10, 12, 14, 16, 0, 2, 4]
        );
    }

    #[test]
    fn output_waits_for_reordering_only() {
        // num_reorder_frames 2: after I0 P8 B4 the first picture is due.
        let s = sps(0);
        let mut st = PocState::default();
        let mut dpb = Dpb::<i32>::default();
        let mut step = |f, l, r, idr| {
            let h = header(idr, r, f, l);
            let poc = st.next(&s, &h);
            let id = dpb.start(&s, &h).id;
            dpb.finish(&s, &h, id, poc, poc[0])
        };
        assert!(step(0, 0, 3, true).is_empty());
        assert!(step(1, 8, 2, false).is_empty());
        assert_eq!(step(2, 4, 2, false), vec![0]);
        assert_eq!(step(3, 2, 0, false), vec![2]);
    }

    #[test]
    fn sliding_window_keeps_the_newest_references() {
        let s = sps(0); // 4 reference frames
        let mut st = PocState::default();
        let mut dpb = Dpb::<i32>::default();
        for (i, f) in (0..7).enumerate() {
            let h = header(i == 0, 2 + u8::from(i == 0), f, 2 * f);
            let poc = st.next(&s, &h);
            let id = dpb.start(&s, &h).id;
            dpb.finish(&s, &h, id, poc, 0);
        }
        let mut refs: Vec<u32> = dpb.references().map(|f| f.frame_num).collect();
        refs.sort();
        assert_eq!(refs, vec![3, 4, 5, 6]);
    }

    #[test]
    fn mmco_marks_and_long_terms() {
        let s = sps(0);
        let mut st = PocState::default();
        let mut dpb = Dpb::<i32>::default();
        let run = |st: &mut PocState, dpb: &mut Dpb<i32>, h: SliceHeader| {
            let poc = st.next(&s, &h);
            let id = dpb.start(&s, &h).id;
            dpb.finish(&s, &h, id, poc, 0);
        };
        run(&mut st, &mut dpb, header(true, 3, 0, 0));
        run(&mut st, &mut dpb, header(false, 2, 1, 2));
        // Frame 2: drop frame 0 (picNum 2 - 2 = 0), make frame 1 long-term index 0.
        let mut h = header(false, 2, 2, 4);
        h.marking = Marking::Adaptive(vec![
            Mmco::MaxLong(1),
            Mmco::ShortUnused(1),
            Mmco::ShortToLong(0, 0),
        ]);
        run(&mut st, &mut dpb, h);
        let refs: Vec<(u32, bool, Option<u32>)> = dpb
            .references()
            .map(|f| (f.frame_num, f.short_term, f.long_term))
            .collect();
        assert_eq!(refs, vec![(1, false, Some(0)), (2, true, None)]);
        // Frame 3: MMCO 5 clears everything, the picture's count drops to 0.
        let mut h = header(false, 2, 3, 6);
        h.marking = Marking::Adaptive(vec![Mmco::Reset]);
        run(&mut st, &mut dpb, h);
        let refs: Vec<(u32, [i32; 2])> = dpb.references().map(|f| (f.frame_num, f.poc)).collect();
        assert_eq!(refs, vec![(0, [0, 0])]);
    }

    #[test]
    fn a_frame_num_gap_infers_frames() {
        let mut s = sps(0);
        s.gaps_allowed = true;
        let mut st = PocState::default();
        let mut dpb = Dpb::<i32>::default();
        let h = header(true, 3, 0, 0);
        let poc = st.next(&s, &h);
        let id = dpb.start(&s, &h).id;
        dpb.finish(&s, &h, id, poc, 0);
        let h = header(false, 2, 3, 6);
        let start = dpb.start(&s, &h);
        assert_eq!(start.inferred.len(), 2);
        assert_eq!(
            dpb.references()
                .filter(|f| f.non_existing)
                .map(|f| f.frame_num)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
    }

    #[test]
    fn scaling_list_fallbacks() {
        // A High SPS with seq_scaling_matrix_present and every list absent: rule A defaults.
        let mut b = Vec::new();
        // 8 flags of 0, then padding.
        b.push(0b0000_0000);
        b.push(0b1000_0000);
        let s = ScalingLists::parse(&mut Bits::new(&b), 8, None).unwrap();
        assert_eq!(
            (s.l4[0], s.l4[2], s.l4[3], s.l4[5]),
            (
                DEFAULT_4X4_INTRA,
                DEFAULT_4X4_INTRA,
                DEFAULT_4X4_INTER,
                DEFAULT_4X4_INTER
            )
        );
        assert_eq!((s.l8[0], s.l8[1]), (DEFAULT_8X8_INTRA, DEFAULT_8X8_INTER));
        // List 0 sent as all 16s (delta 8 then 0s: se(8) = 0001 0000 0, then 15 x se(0) = 1).
        // Bits: 1 (present) 000010000 then 15 ones, then 7 flags of 0.
        let bits = "1000010000111111111111111".to_string() + "0000000" + "1";
        let mut bytes = vec![0u8; bits.len().div_ceil(8)];
        for (i, c) in bits.chars().enumerate() {
            if c == '1' {
                bytes[i / 8] |= 0x80 >> (i % 8);
            }
        }
        let s = ScalingLists::parse(&mut Bits::new(&bytes), 8, None).unwrap();
        assert_eq!(
            (s.l4[0], s.l4[1], s.l4[3]),
            ([16; 16], [16; 16], DEFAULT_4X4_INTER)
        );
        // Rule B: absent lists 0/3/6/7 come from the sequence.
        let seq = ScalingLists {
            l4: [[7; 16]; 6],
            l8: [[9; 64]; 6],
        };
        let s = ScalingLists::parse(&mut Bits::new(&[0, 0x80]), 8, Some(&seq)).unwrap();
        assert_eq!((s.l4[0], s.l4[4], s.l8[1]), ([7; 16], [7; 16], [9; 64]));
    }
}
