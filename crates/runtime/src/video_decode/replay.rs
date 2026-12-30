use super::{HardwarePicture, Layout, Picture, Software, h264};
use std::collections::{BTreeMap, VecDeque};

/// Compressed access units from the current random-access point. Keep the
/// preceding GOP until its last delayed picture has been delivered.
/// The fallback can then reconstruct both the references and frames
/// still waiting in the hardware decoder without repeating emitted frames.
#[derive(Default)]
pub(super) struct Replay {
    groups: VecDeque<Gop>,
    parameter_sets: BTreeMap<(u8, u32), Vec<u8>>,
}

struct Gop {
    id: u64,
    headers: Vec<u8>,
    units: History,
    emitted: usize,
    pictures: usize,
    bytes: usize,
    packets: usize,
}

impl Replay {
    #[cfg(test)]
    pub(super) fn simulate_full_history(&mut self) {
        self.groups.back_mut().unwrap().packets = 4096;
    }

    #[cfg(test)]
    pub fn record(&mut self, unit: &[u8]) -> Result<u64, String> {
        self.record_tagged(unit, 0)
    }

    pub fn record_tagged(&mut self, unit: &[u8], tag: u64) -> Result<u64, String> {
        // Open GOP streams may never send another IDR. Switch to software
        // while replay is still complete, including the unrecorded current
        // packet. Bound both tmpfs consumption and the work of catching up.
        const MAX_BYTES: usize = 128 * 1024 * 1024;
        const MAX_PACKETS: usize = 4096;
        let bytes: usize = self.groups.iter().map(|g| g.bytes).sum();
        let packets: usize = self.groups.iter().map(|g| g.packets).sum();
        if bytes.saturating_add(unit.len()) > MAX_BYTES || packets >= MAX_PACKETS {
            return Err("H.264 replay limit reached without a new random-access point".into());
        }
        let nals = h264::nal_units(unit);
        let idr = nals.iter().any(|nal| nal[0] & 0x1f == h264::nal::IDR);
        if self.groups.is_empty()
            || (idr && self.groups.back().is_some_and(|gop| gop.pictures != 0))
        {
            let headers = self
                .parameter_sets
                .values()
                .flat_map(|nal| [0, 0, 0, 1].into_iter().chain(nal.iter().copied()))
                .collect::<Vec<_>>();
            self.groups.push_back(Gop {
                id: self.groups.back().map_or(0, |gop| gop.id + 1),
                headers,
                units: History::default(),
                emitted: 0,
                pictures: 0,
                bytes: 0,
                packets: 0,
            });
        }
        let gop = self.groups.back_mut().unwrap();
        let mut has_picture = false;
        for nal in nals {
            let kind = nal[0] & 0x1f;
            if matches!(kind, h264::nal::SLICE | h264::nal::IDR) {
                has_picture = true;
            } else if matches!(kind, h264::nal::SPS | h264::nal::PPS) && nal.len() <= 4096 {
                let rbsp = h264::rbsp(&nal[1..]);
                let mut bits = h264::Bits::new(&rbsp);
                if kind == h264::nal::SPS && bits.u(24).is_err() {
                    continue;
                }
                if let Ok(id) = bits.ue()
                    && id <= if kind == h264::nal::SPS { 31 } else { 255 }
                {
                    self.parameter_sets.insert((kind, id), nal.to_vec());
                }
            }
        }
        gop.units
            .push(unit, tag)
            .map_err(|err| format!("record H.264 replay: {err}"))?;
        // A picture may have many slices. Parameter-only units contribute none.
        gop.pictures += usize::from(has_picture);
        gop.bytes += unit.len();
        gop.packets += 1;
        Ok(gop.id)
    }

    pub fn output(&mut self, frames: Vec<HardwarePicture>) -> Vec<Picture> {
        let pictures = frames
            .into_iter()
            .map(|frame| {
                while self.groups.front().is_some_and(|gop| gop.id < frame.gop) {
                    self.groups.pop_front();
                }
                if let Some(group) = self.groups.front_mut().filter(|gop| gop.id == frame.gop) {
                    group.emitted += 1;
                }
                frame.picture
            })
            .collect();
        // An IDR can flush the old pictures before producing its own. The
        // new GOP already has its parameter sets, so a failure on the next
        // packet need not replay the entire preceding GOP.
        while self.groups.len() > 1 && self.groups[0].emitted == self.groups[0].pictures {
            self.groups.pop_front();
        }
        pictures
    }

    pub fn restart(
        &mut self,
        software: &mut Software,
        layout: Layout,
    ) -> Result<Vec<Picture>, String> {
        software.skip = self.groups.iter().map(|gop| gop.emitted).sum();
        let mut frames = Vec::new();
        if let Some(first) = self.groups.front().filter(|gop| !gop.headers.is_empty()) {
            software.decode(&first.headers, layout, 0)?;
        }
        let mut error = None;
        for gop in self.groups.drain(..) {
            gop.units
                .replay(|unit, tag| match software.decode(unit, layout, tag) {
                    Ok(decoded) => frames.extend(decoded),
                    Err(err) => {
                        error.get_or_insert(err);
                    }
                })
                .map_err(|err| format!("read H.264 replay: {err}"))?;
        }
        if frames.is_empty()
            && let Some(err) = error
        {
            return Err(err);
        }
        Ok(frames)
    }
}

/// Most GOPs stay in memory. A large GOP spills into a private temporary
/// file so an unusually long stream can continue to decode in hardware.
enum History {
    Memory {
        packets: Vec<(u64, Vec<u8>)>,
        bytes: usize,
    },
    #[cfg(target_os = "linux")]
    Disk {
        file: std::fs::File,
        packets: usize,
    },
}

impl Default for History {
    fn default() -> Self {
        Self::Memory {
            packets: Vec::new(),
            bytes: 0,
        }
    }
}

impl History {
    fn push(&mut self, packet: &[u8], tag: u64) -> std::io::Result<()> {
        self.push_with_limit(packet, tag, 32 * 1024 * 1024)
    }

    fn push_with_limit(&mut self, packet: &[u8], tag: u64, _limit: usize) -> std::io::Result<()> {
        #[cfg(target_os = "linux")]
        if let Self::Memory { packets, bytes } = self
            && bytes.saturating_add(packet.len()) > _limit
        {
            let mut file = tempfile::tempfile()?;
            for (old_tag, old) in packets.iter() {
                Self::write_packet(&mut file, *old_tag, old)?;
            }
            *self = Self::Disk {
                file,
                packets: packets.len(),
            };
        }
        match self {
            Self::Memory { packets, bytes } => {
                packets.push((tag, packet.to_vec()));
                *bytes += packet.len();
            }
            #[cfg(target_os = "linux")]
            Self::Disk { file, packets } => {
                // A partial append is outside the recorded packet count.
                Self::write_packet(file, tag, packet)?;
                *packets += 1;
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn write_packet(mut file: &std::fs::File, tag: u64, packet: &[u8]) -> std::io::Result<()> {
        use std::io::Write;
        file.write_all(&tag.to_le_bytes())?;
        file.write_all(&(packet.len() as u64).to_le_bytes())?;
        file.write_all(packet)
    }

    fn replay(self, mut consume: impl FnMut(&[u8], u64)) -> std::io::Result<()> {
        match self {
            Self::Memory { packets, .. } => {
                for (tag, packet) in packets {
                    consume(&packet, tag);
                }
            }
            #[cfg(target_os = "linux")]
            Self::Disk { mut file, packets } => {
                use std::io::{Read, Seek};
                file.rewind()?;
                let mut packet = Vec::new();
                for _ in 0..packets {
                    let mut tag = [0; 8];
                    file.read_exact(&mut tag)?;
                    let mut length = [0; 8];
                    file.read_exact(&mut length)?;
                    let length = usize::try_from(u64::from_le_bytes(length)).map_err(|_| {
                        std::io::Error::other("H.264 replay packet length overflows")
                    })?;
                    packet.resize(length, 0);
                    file.read_exact(&mut packet)?;
                    consume(&packet, u64::from_le_bytes(tag));
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn release_closed_gop_after_last_delayed_picture() {
        let mut replay = Replay::default();
        let picture = || HardwarePicture {
            gop: 0,
            picture: Picture {
                tag: 0,
                width: 2,
                height: 2,
                nv12: vec![0; 6],
            },
        };
        let idr = &[0, 0, 1, 0x65, 0x80, 0, 0, 1, 0x65, 0x40];
        replay.record(&[0, 0, 1, 0x09, 0x10]).unwrap();
        replay.record(idr).unwrap();
        replay.record(&[0, 0, 1, 0x41, 0x80]).unwrap();
        assert_eq!(replay.groups[0].pictures, 2);
        replay.record(idr).unwrap();
        replay.output(vec![picture()]);
        assert_eq!(replay.groups.len(), 2);
        replay.output(vec![picture()]);
        assert_eq!(replay.groups.len(), 1);
        assert_eq!(replay.groups[0].id, 1);
        assert_eq!(replay.groups[0].emitted, 0);
    }

    #[test]
    fn replay_limits_reject_before_recording() {
        let mut replay = Replay::default();
        replay.record(&[1]).unwrap();
        replay.groups[0].bytes = 128 * 1024 * 1024;
        assert!(replay.record(&[2]).is_err());
        replay.groups[0].bytes = 1;
        replay.groups[0].packets = 4096;
        assert!(replay.record(&[3]).is_err());
        let mut restored = Vec::new();
        replay
            .groups
            .pop_front()
            .unwrap()
            .units
            .replay(|p, _| restored.extend_from_slice(p))
            .unwrap();
        assert_eq!(restored, [1]);
    }

    #[test]
    fn replay_spills_to_disk_without_reordering_packets() {
        let mut history = History::default();
        let packets = [
            b"first".as_slice(),
            b"second".as_slice(),
            b"third".as_slice(),
        ];
        for (i, packet) in packets.iter().enumerate() {
            history.push_with_limit(packet, 1000 + i as u64, 8).unwrap();
        }
        assert!(matches!(history, History::Disk { packets: 3, .. }));
        let mut restored = Vec::new();
        history
            .replay(|packet, tag| restored.push((tag, packet.to_vec())))
            .unwrap();
        assert_eq!(restored, packets.iter().enumerate().map(|(i, p)| (1000 + i as u64, p.to_vec())).collect::<Vec<_>>());
    }
}
