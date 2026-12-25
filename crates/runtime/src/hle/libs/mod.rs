//! HLE for PS5 system libraries other than libkernel.

pub mod absent;
pub mod acm;
pub mod acm_conv;
pub mod acm_fft;
pub mod agc;
pub mod agc_cmd;
pub mod agc_defaults;
pub mod agcdriver;
pub mod ajm;
pub mod ampr;
pub mod audio2;
pub mod app;
pub mod devices;
pub mod fiber;
pub mod http_uri;
pub mod ime_dialog;
pub mod font;
pub mod font_raster;
pub mod guest_pool;
pub mod audio_propagation;
pub mod avplayer;
pub mod json2;
pub mod json2_tree;
pub mod libc_internal;
pub mod missing;
pub mod ngs2;
pub mod online;
pub mod ps5svc;
pub mod random;
pub mod rtc;
pub mod savedata;
pub mod sysmodule;
pub mod videoout;
pub mod videodec2;

use crate::hle::Registry;

pub fn register(r: &mut Registry) {
    sysmodule::register(r);
    libc_internal::register(r);
    ampr::register(r);
    agc::register(r);
    agc_cmd::register(r);
    agcdriver::register(r);
    fiber::register(r);
    audio2::register(r);
    ngs2::register(r);
    ps5svc::register(r);
    app::register(r);
    online::register(r);
    audio_propagation::register(r);
    avplayer::register(r);
    ime_dialog::register(r);
    font::register(r);
    json2::register(r);
    devices::register(r);
    ajm::register(r);
    acm::register(r);
    rtc::register(r);
    random::register(r);
    savedata::register(r);
    videoout::register(r);
    videodec2::register(r);
    missing::register(r);
    absent::register(r);
    http_uri::register(r);
}
