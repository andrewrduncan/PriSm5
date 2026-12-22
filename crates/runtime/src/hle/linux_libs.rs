//! Shared library HLE connected to Linux host services, including AGC and video output.

#[path = "libs/acm.rs"]
pub mod acm;
#[path = "libs/acm_conv.rs"]
pub mod acm_conv;
#[path = "libs/acm_fft.rs"]
pub mod acm_fft;
#[path = "libs/agc.rs"]
pub mod agc;
#[path = "libs/agc_cmd.rs"]
pub mod agc_cmd;
#[path = "libs/agc_defaults.rs"]
pub mod agc_defaults;
#[path = "libs/ajm.rs"]
pub mod ajm;
#[path = "libs/ampr.rs"]
pub mod ampr;
#[path = "libs/app.rs"]
pub mod app;
#[path = "libs/audio2.rs"]
pub mod audio2;
#[path = "libs/devices.rs"]
pub mod devices;
#[path = "libs/avplayer.rs"]
pub mod avplayer;
#[path = "libs/audio_propagation.rs"]
pub mod audio_propagation;
#[path = "libs/fiber.rs"]
pub mod fiber;
#[path = "libs/libc_internal.rs"]
pub mod libc_internal;
#[path = "libs/missing.rs"]
pub mod missing;
#[path = "libs/ngs2.rs"]
pub mod ngs2;
#[path = "libs/offline.rs"]
pub mod offline;
#[path = "libs/online.rs"]
pub mod online;
#[path = "libs/ps5svc.rs"]
pub mod ps5svc;
#[path = "libs/random.rs"]
pub mod random;
#[path = "libs/rtc.rs"]
pub mod rtc;
#[path = "libs/savedata.rs"]
pub mod savedata;
#[path = "libs/sysmodule.rs"]
pub mod sysmodule;

pub fn register(r: &mut super::Registry) {
    sysmodule::register(r);
    libc_internal::register(r);
    ampr::register(r);
    agc::register(r);
    agc_cmd::register(r);
    agcdriver::register(r);
    videoout::register(r);
    videodec2::register(r);
    usbd::register(r);
    jpegdec::register(r);
    missing::register(r);
    offline::register(r);
    ime_dialog::register(r);
    font::register(r);
    json2::register(r);
    fiber::register(r);
    audio2::register(r);
    ngs2::register(r);
    ps5svc::register(r);
    app::register(r);
    online::register(r);
    audio_propagation::register(r);
    avplayer::register(r);
    devices::register(r);
    ajm::register(r);
    acm::register(r);
    rtc::register(r);
    random::register(r);
    savedata::register(r);
}

#[path = "libs/agcdriver.rs"]
pub mod agcdriver;

#[path = "libs/videoout.rs"]
pub mod videoout;
#[path = "libs/videodec2.rs"]
pub mod videodec2;
#[path = "libs/usbd.rs"]
pub mod usbd;
#[path = "libs/jpegdec.rs"]
pub mod jpegdec;

#[path = "libs/ime_dialog.rs"]
pub mod ime_dialog;
#[path = "libs/font.rs"]
pub mod font;
#[path = "libs/font_raster.rs"]
pub mod font_raster;
#[path = "libs/guest_pool.rs"]
pub mod guest_pool;
#[path = "libs/json2.rs"]
pub mod json2;
#[path = "libs/json2_tree.rs"]
pub mod json2_tree;

#[cfg(test)]
mod list_tests {
    /// Linux keeps its own list of the libraries: one added to `libs/mod.rs` only is not served here.
    #[test]
    fn every_library_is_registered_on_linux_too() {
        let calls = |s: &str| s.lines().filter_map(|l| l.trim().strip_suffix("::register(r);").map(String::from)).collect::<Vec<_>>();
        let here = calls(include_str!("linux_libs.rs"));
        let missing: Vec<_> = calls(include_str!("libs/mod.rs")).into_iter().filter(|m| !here.contains(m)).collect();
        assert!(missing.is_empty(), "not registered in linux_libs.rs: {missing:?}");
    }
}
