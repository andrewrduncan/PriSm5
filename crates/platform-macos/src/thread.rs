//! Thread priority and idle timing on macOS.

/// How long a job worker that found no work sleeps before it looks again, in microseconds.
/// macOS's timer slack makes a requested 500 us sleep last about 600-700; Demon's Souls mixes its
/// sound in job-worker jobs, and at 500 the mixing job started late enough to underrun audio
/// (a 45 s gameplay test: underruns 38% -> 2-5% at 100; 50 cost frame rate). Long play still
/// degrades as the mix grows: the mixing job itself is slow (mac-recomp-v0 notes). Linux keeps 500.
pub const JOB_IDLE_SLEEP_US: u64 = 100;

/// Raises the calling thread to user-interactive QoS (the class of the thread that draws the
/// UI), so the scheduler keeps it on a performance core and wakes it promptly. For threads that
/// feed a real-time device: the audio pusher. Returns the call's result (0: done).
pub fn user_interactive() -> i32 {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos: u32, relative: i32) -> i32;
    }
    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
    unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) }
}
