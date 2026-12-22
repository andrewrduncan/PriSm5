//! E-alias D (R2 09:03/09:05, MEM 09:04): who last wrote a guest page, in GPU order, when a
//! written shadow goes back over pages that changed since it took them.
//!
//! A write-back keeps the guest's page only if that page's last writer is later in GPU order
//! than the shadow's writer; the shadow's bytes win if its writer is later. Anything that
//! cannot be ordered (an unknown writer, two queues, an equal ticket of another writer, a
//! writer covering only part of the page) is ambiguous: the next reader refuses, never picks.

#[allow(unused_imports)]
use crate::sync::{QueueId, Ticket};

/// The last known writer of a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(super) enum PageWriter {
    /// A GPU writer this backend submitted (kept after its list retires, until consumed).
    Gpu { ticket: Ticket, whole: bool },
    /// Changed with no writer recorded (the CPU, a CP/DMA write, an unannounced shader write).
    Unknown,
}

/// What a write-back does with one changed page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(super) enum PageChoice {
    /// The guest's page is newer: keep it.
    KeepGuest,
    /// The shadow's writer is newer: its bytes go back over the page.
    TakeShadow,
    /// No order: the page is left as it is and the next reader of it refuses.
    Ambiguous,
}

/// `shadow`: the ticket of the list that wrote the shadow; `page`: the page's last writer.
#[allow(dead_code)]
pub(super) fn choose(shadow: Ticket, page: PageWriter) -> PageChoice {
    match page {
        PageWriter::Unknown => PageChoice::Ambiguous,
        PageWriter::Gpu { whole: false, .. } => PageChoice::Ambiguous,
        PageWriter::Gpu { ticket, whole: true } => {
            // (seq 0 is sync.rs's "nothing": no order, MEM 09:06.)
            if ticket.queue != shadow.queue || ticket.seq == shadow.seq || ticket.seq == 0 || shadow.seq == 0 {
                PageChoice::Ambiguous
            } else if ticket.seq > shadow.seq {
                PageChoice::KeepGuest
            } else {
                PageChoice::TakeShadow
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(queue: u32, seq: u64) -> Ticket {
        Ticket { queue: QueueId(queue as u8), seq }
    }

    /// R2 09:03: S1 written at ticket 10 goes back over pages an alias S2 wrote at 5 (published
    /// first): S1's bytes; S2 at 11: S2's. MEM 09:04: a retired writer still counts (its ticket
    /// is kept until consumed), and ties, other queues, partial pages and unknown writers stay
    /// ambiguous.
    #[test]
    fn a_page_keeps_its_latest_writer_in_gpu_order() {
        let s1 = t(0, 10);
        assert_eq!(choose(s1, PageWriter::Gpu { ticket: t(0, 5), whole: true }), PageChoice::TakeShadow);
        assert_eq!(choose(s1, PageWriter::Gpu { ticket: t(0, 11), whole: true }), PageChoice::KeepGuest);
        // Retired S2 (its list done long ago): the kept ticket still orders it.
        assert_eq!(choose(s1, PageWriter::Gpu { ticket: t(0, 1), whole: true }), PageChoice::TakeShadow);
        // Another writer at the same ticket, another queue, part of the page, nobody known.
        assert_eq!(choose(s1, PageWriter::Gpu { ticket: t(0, 10), whole: true }), PageChoice::Ambiguous);
        assert_eq!(choose(s1, PageWriter::Gpu { ticket: t(1, 5), whole: true }), PageChoice::Ambiguous);
        assert_eq!(choose(s1, PageWriter::Gpu { ticket: t(1, 11), whole: true }), PageChoice::Ambiguous);
        assert_eq!(choose(s1, PageWriter::Gpu { ticket: t(0, 5), whole: false }), PageChoice::Ambiguous);
        assert_eq!(choose(s1, PageWriter::Unknown), PageChoice::Ambiguous);
        assert_eq!(choose(s1, PageWriter::Gpu { ticket: t(0, 0), whole: true }), PageChoice::Ambiguous);
        assert_eq!(choose(t(0, 0), PageWriter::Gpu { ticket: t(0, 5), whole: true }), PageChoice::Ambiguous);
    }
}
