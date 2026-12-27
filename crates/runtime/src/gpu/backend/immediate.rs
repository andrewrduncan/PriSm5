//! Vulkan's private immediate submission executor. It retains the look-ahead, held work and
//! rewind strategy over the raw IB chain until the independent work-list path is qualified.

use crate::gpu::{
    AtomicU64, Ctl, GFX, Ordering, Queue, SNAP, SNAP_STATS, Submission, buffer_copy, buffer_hash, cp,
    forward, frameprobe, labelhold, pace, prio, replay, shaders, snap_hash, snap_range, throttle,
    timeline, trace_submit, waits_for_completion,
};

pub(in crate::gpu) fn run(q: &'static Queue, name: &str) {
    let mut cp = cp::Cp::new(name, q.id != GFX);
    if q.id == GFX {
        forward::enable_here();
        prio::set_main();
    } else if forward::compute_reads() {
        // (Reads only: the graphics queue alone makes entries.)
        forward::enable_here();
    }
    shaders::set_compute_queue(q.id != GFX);
    if q.id != GFX {
        prio::set_compute(q.id);
    }
    cp.wait_flag = Some(&q.cp_waiting);
    // (A title submission: never a replay's control entry, which a stretch
    // held past a run or label wait must not run into.)
    cp.more_follows = Some(Box::new(move || q.pending.lock().front().is_some_and(|b| b.ctl.is_none())));
    // (Up to a replay's control entry. While kept submissions run again (`run_kept`) those between
    // are missing: a scan then prepares from older registers, at worst for nothing.)
    cp.queued_bufs = Some(Box::new(move || {
        let g = q.pending.lock();
        g.iter().take_while(|b| b.ctl.is_none()).flat_map(|b| b.bufs.iter().copied()).take(cp::SCAN_BUFFERS_MAX as usize).collect()
    }));
    // Register states kept for a frame replay (`Ctl::Save`).
    let mut saved: [Option<cp::ChunkState>; 2] = [None, None];
    // Submissions a stretch past a label wait runs through.
    let mut kept: Vec<Kept> = Vec::new();
    loop {
        prio::apply();
        let batch = {
            let mut g = q.pending.lock();
            let mut idle = None;
            #[cfg(gpu_metal)]
            let mut idle_profile = None;
            let mut since: Option<std::time::Instant> = None;
            let b = loop {
                if let Some(b) = g.pop_front() {
                    break b;
                }
                idle = idle.or_else(timeline::mark);
                #[cfg(gpu_metal)]
                if idle_profile.is_none() && crate::gpu::cpu_profile::active() {
                    idle_profile = Some((
                        crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::Wait),
                        std::time::Instant::now(),
                    ));
                }
                if cp.holds_across() {
                    // (Recording past a run or a label wait with no title
                    // submission to go on with: what it holds waits too.)
                    let t = *since.get_or_insert_with(std::time::Instant::now);
                    if q.cv.wait_for(&mut g, std::time::Duration::from_secs(1)).timed_out() && t.elapsed() > std::time::Duration::from_secs(2) && since.is_some() {
                        crate::warn!("gpu[{name}]: no title submission for 2 s while recording past a run or label wait (its held work waits too)");
                        since = None;
                    }
                } else {
                    q.cv.wait(&mut g);
                }
            };
            #[cfg(gpu_metal)]
            if let Some((profile, started)) = idle_profile {
                let ns = started.elapsed().as_nanos() as u64;
                drop(profile);
                if crate::gpu::cpu_profile::active() {
                    crate::gpu::cpu_profile::note_wait("idle: no title submission", ns);
                }
            }
            timeline::end(name, idle, || "idle: no title submission".into());
            b
        };
        if let Some(c) = batch.ctl {
            match c {
                Ctl::Finish => cp.finish(),
                Ctl::Save(k) => {
                    let state = cp.chunk_state();
                    if k == 0 {
                        replay::input_regs(q.id, &state);
                    }
                    saved[k] = Some(state);
                }
                Ctl::Restore(k) => {
                    if let Some(s) = &saved[k] {
                        cp.set_chunk_state(s);
                    }
                }
            }
            let _g = q.pending.lock();
            q.done.fetch_add(1, Ordering::SeqCst);
            q.done_cv.notify_all();
            continue;
        }
        if q.id == GFX && frameprobe::on() {
            frameprobe::submission(&batch.bufs);
        }
        // Recording past a label wait runs on through submissions: they are
        // kept until it settles, to run again from the wait if what was
        // recorded past it is dropped (`Cp::take_rewind_sub`).
        if cp.holds_across() {
            kept.push(Kept { index: batch.index, bufs: batch.bufs.clone(), at: batch.at });
        }
        // (Timelines: how long the submission waited in the queue, how many
        // more wait behind it, and its run: what a planner ahead of the
        // command processor would have to work on, `tools/sublag.py`.)
        let tl_sub = timeline::mark();
        if tl_sub.is_some() {
            let behind = q.pending.lock().len();
            let dwords: u64 = batch.bufs.iter().map(|b| b.1 as u64).sum();
            timeline::span_back(&format!("{name} queued"), batch.at.elapsed(), || format!("sub {} queued ({} buffers, {dwords} dwords, {behind} behind)", batch.index, batch.bufs.len()));
        }
        if q.id == GFX {
            pace::started(batch.at.elapsed());
        }
        let snap = (q.id == GFX && snap_range().is_some()).then(|| (SNAP.lock().as_mut().and_then(|m| m.remove(&batch.index)), snap_hash()));
        if q.id == GFX {
            crate::gpu::wait_compute_before(&batch.after);
        }
        run_submission(&mut cp, &batch, name);
        // (`tune gfx_after_compute`: what this compute submission recorded is numbered before
        // 'done' tells a waiting graphics submission it may go.)
        if q.id != GFX && crate::gpu::tune::gfx_after_compute() {
            crate::gpu::note_compute_pushed(cp.push_for_graphics());
        }
        labelhold::sub_done(name, batch.index);
        if let Some((Some(h_sub), h_begin)) = snap {
            let h_end = snap_hash();
            SNAP_STATS[0].fetch_add(1, Ordering::Relaxed);
            let before = h_begin != h_sub;
            let during = h_end != h_begin;
            if before {
                SNAP_STATS[1].fetch_add(1, Ordering::Relaxed);
            }
            if during {
                SNAP_STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if (before || during) && LOGGED.fetch_add(1, Ordering::Relaxed) < 400 {
                crate::info!(
                    "snap check: submission {} ({} buffers) at flip {}: the range changed {} ({} ms after its submission)",
                    batch.index,
                    batch.bufs.len(),
                    crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed),
                    match (before, during) {
                        (true, true) => "before and during its recording",
                        (true, false) => "before its recording",
                        _ => "during its recording",
                    },
                    batch.at.elapsed().as_millis()
                );
            }
        }
        timeline::end(&format!("{name} subs"), tl_sub, || format!("sub {} run", batch.index));
        while let Some((s, buf, addr, end)) = cp.take_rewind_sub() {
            let Some(k) = kept.iter().position(|x| x.index == s) else {
                crate::error!("gpu[{name}]: a stretch past a label wait or run was dropped but submission {s} is not kept; going on");
                break;
            };
            // (They stay kept while they run again: a stretch recorded there
            // may be dropped again, back into one of them.)
            static REWINDS: AtomicU64 = AtomicU64::new(0);
            if REWINDS.fetch_add(1, Ordering::Relaxed) < 40 {
                crate::info!("gpu[{name}]: going back into submission {s} at {addr:#x} (buffer {buf}; {} submissions kept, from {})", kept.len(), kept.first().map_or(0, |x| x.index));
            }
            let again: Vec<Kept> = kept[k..].to_vec();
            for (j, x) in again.iter().enumerate() {
                let from = if j == 0 { Some((buf, addr, end)) } else { None };
                run_kept(&mut cp, x, from, name);
                if cp.rewind_sub_pending() {
                    break;
                }
            }
        }
        if cp.holds_across() {
            if !kept.iter().any(|x| x.index == batch.index) {
                kept.push(Kept { index: batch.index, bufs: batch.bufs.clone(), at: batch.at });
            }
        } else {
            kept.clear();
        }
        if throttle() || waits_for_completion(&batch.bufs) {
            cp.finish();
        }
        let _g = q.pending.lock();
        let d = q.done.fetch_add(1, Ordering::SeqCst) + 1;
        q.done_cv.notify_all();
        if trace_submit() {
            crate::info!("submit trace: queue {:#x} #{d} completed ({} ms after submission)", q.id, batch.at.elapsed().as_millis());
        }
    }
}

/// A submission kept while the graphics command processor records past a
/// label wait or a run (its number, command buffers and arrival).
#[derive(Clone)]
struct Kept {
    index: u64,
    bufs: Vec<(u64, u32)>,
    at: std::time::Instant,
}

/// Runs a kept submission again, from buffer `from.0` at address `from.1`
/// (a stretch past a label wait was dropped), or whole.
fn run_kept(cp: &mut cp::Cp, k: &Kept, from: Option<(usize, u64, u64)>, name: &str) {
    cp.submitted_at = Some(k.at);
    cp.sub_index = k.index;
    cp.new_submission();
    let nbufs = k.bufs.len();
    cp.sub_bufs.clone_from(&k.bufs);
    let (mut i, mut at) = match from {
        Some((b, a, e)) => (b, Some((a, e))),
        None => (0, None),
    };
    while i < nbufs {
        let (addr, size) = k.bufs[i];
        cp.next_in_submission = i + 1 < nbufs;
        cp.cur_buf = i;
        match at.take() {
            // (From the place to its region's end, the buffer's or one it chained to
            // (`Cp::region`); the end itself too: a run gone past that ended there.)
            Some((a, e)) if a <= e => cp.run(a, ((e - a) / 4) as u32),
            Some((a, e)) => {
                crate::error!("gpu[{name}]: rewind to {a:#x} past its region's end {e:#x}");
                cp.run(addr, size)
            }
            None => cp.run(addr, size),
        }
        if cp.rewind_sub_pending() {
            return;
        }
        if let Some((j, a, e)) = cp.take_rewind() {
            i = j;
            at = Some((a, e));
            continue;
        }
        i += 1;
    }
}

/// Runs a title submission's command buffers.
fn run_submission(cp: &mut cp::Cp, batch: &Submission, name: &str) {
    cp.submitted_at = Some(batch.at);
    cp.sub_index = batch.index;
    cp.new_submission();
    let nbufs = batch.bufs.len();
    cp.sub_bufs.clone_from(&batch.bufs);
    // (Recording past a parallel run may go back to an earlier buffer of
    // the submission: `Cp::take_rewind`.)
    let mut i = 0usize;
    let mut from: Option<(u64, u64)> = None;
    {
        while i < nbufs {
            let (addr, size) = batch.bufs[i];
            cp.next_in_submission = i + 1 < nbufs;
            cp.cur_buf = i;
            if trace_submit() && size == 277 {
                // Bink decode command buffers: their counter (dword 272) and
                // dword 159 at submission and now, and the label the first
                // packet waits for.
                let rd = |k: u64| if cp::guest_readable(addr + 4 * k, 4) { unsafe { *(::platform::guestspace::host(((addr + 4 * k)) as u64) as *const u32) } } else { 0 };
                let sub = batch.copies.get(i).map(|w| (w.get(271).copied().unwrap_or(0), w.get(158).copied().unwrap_or(0))).unwrap_or((0, 0));
                let label = (rd(8) as u64) | ((rd(9) as u64) << 32);
                let lv = if cp::guest_readable(label, 8) { unsafe { *(::platform::guestspace::host(label as u64) as *const u64) } } else { 0 };
                crate::info!("bink trace: {addr:#x} start: [272] {:#x} (submitted {:#x}) [159] {:#x} (submitted {:#x}), waits [{label:#x}] >= {:#x} (now {lv:#x}), {} ms after submission", rd(272), sub.0, rd(159), sub.1, rd(10), batch.at.elapsed().as_millis());
            }
            if let Some(&h) = batch.hashes.get(i) {
                if buffer_hash(addr, size) != h {
                    crate::warn!("gpu[{name}]: command buffer {addr:#x} ({size} dwords) changed between its submission and its execution ({} ms later)", batch.at.elapsed().as_millis());
                }
            }
            match from.take() {
                // (From the place to its region's end: `Cp::region`.)
                Some((a, e)) if a <= e => cp.run(a, ((e - a) / 4) as u32),
                Some((a, e)) => {
                    crate::error!("gpu[{name}]: rewind to {a:#x} past its region's end {e:#x}");
                    cp.run(addr, size)
                }
                None => cp.run(addr, size),
            }
            if cp.rewind_sub_pending() {
                return;
            }
            if let Some((j, a, e)) = cp.take_rewind() {
                i = j;
                from = Some((a, e));
                continue;
            }
            if let Some(&h) = batch.hashes.get(i) {
                if buffer_hash(addr, size) != h {
                    let now = buffer_copy(addr, size);
                    let diffs: Vec<String> = batch.copies.get(i).map(|old| old.iter().zip(&now).enumerate().filter(|(_, (a, b))| a != b).take(6).map(|(k, (a, b))| format!("[{k}] {a:#x}->{b:#x}")).collect()).unwrap_or_default();
                    crate::warn!("gpu[{name}]: command buffer {addr:#x} ({size} dwords) changed during its execution ({} ms after submission): {}", batch.at.elapsed().as_millis(), diffs.join(" "));
                }
            }
            i += 1;
        }
    }
}
