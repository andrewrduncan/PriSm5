//! System services a console may simply not offer a title, answered as such a console answers:
//! content delivered in parts (libSceFlexContent), the install dialog of a game that is fully
//! installed, launching another app, premium-membership events, the second-generation upscaler
//! (libScePsml_mfsr2). Nothing here signs in, buys, downloads or reports anything as owned.
//!
//! Names are those whose hash is the import's; the results come from public reading of the
//! system modules (docs/PROVENANCE.md), not from measurements on a console, except where noted.

use crate::hle::{Registry, stub_log};
use crate::{fixed, reg, sysv};
use std::sync::atomic::{AtomicI32, Ordering};

/// libSceFlexContent before its client exists; every call but Initialize answers it.
const FLEX_ERROR_NOT_INITIALIZED: i32 = 0x81B6_0001u32 as i32;
/// SCE_NP_ERROR_SIGNED_OUT.
const NP_ERROR_SIGNED_OUT: i32 = 0x8055_0006u32 as i32;
const APP_LAUNCHER_ERROR_NOT_INITIALIZED: i32 = 0x8055_3A02u32 as i32;
const APP_LAUNCHER_ERROR_INVALID_ARGUMENT: i32 = 0x8055_3A04u32 as i32;
/// MFSR2 calls on a console without the upscaler: Init says so, the others that Init never succeeded.
const MFSR2_ERROR_NOT_INITIALIZED: i32 = 0x8A8A_0001u32 as i32;
const CONVERT_KEYCODE_ERROR_INVALID_ADDRESS: i32 = 0x80BC_0031u32 as i32;
const USER_SERVICE_ERROR_INVALID_ARGUMENT: i32 = 0x8096_0005u32 as i32;
/// ESRCH as the kernel library returns it: the process has no write throttling.
const KERNEL_ERROR_ESRCH: i32 = 0x8002_0003u32 as i32;
const KERNEL_ERROR_EINVAL: i32 = 0x8002_0016u32 as i32;

const DIALOG_ERROR_NOT_INITIALIZED: i32 = 0x80B8_0003u32 as i32;
const DIALOG_ERROR_ALREADY_INITIALIZED: i32 = 0x80B8_0004u32 as i32;
const DIALOG_ERROR_ARG_NULL: i32 = 0x80B8_000Du32 as i32;

/// A system dialog's state: 0 none, 1 initialized, 3 finished (an opened one has nothing to wait
/// for and is finished at once).
pub(super) struct Dialog(AtomicI32);

impl Dialog {
    /// The message and browser dialogs' steps, which `online` and `missing` accept in any order.
    pub(super) fn set(&self, state: i32) -> i32 { self.0.store(state, Ordering::Relaxed); 0 }
    fn init(&self) -> i32 {
        self.0.compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed).map_or(DIALOG_ERROR_ALREADY_INITIALIZED, |_| 0)
    }
    fn open(&self, param: bool) -> i32 {
        if !param { return DIALOG_ERROR_ARG_NULL; }
        self.0.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |s| (s != 0).then_some(3)).map_or(DIALOG_ERROR_NOT_INITIALIZED, |_| 0)
    }
    fn status(&self) -> i32 { self.0.load(Ordering::Relaxed) }
    fn term(&self) -> i32 { if self.0.swap(0, Ordering::Relaxed) == 0 { DIALOG_ERROR_NOT_INITIALIZED } else { 0 } }
}

/// The install dialog (libScePlayGoDialog): the whole game is installed.
static INSTALL_DIALOG: Dialog = Dialog(AtomicI32::new(0));
pub(super) static MSG_DIALOG: Dialog = Dialog(AtomicI32::new(0));
pub(super) static WEB_DIALOG: Dialog = Dialog(AtomicI32::new(0));
static APP_LAUNCHER: AtomicI32 = AtomicI32::new(0);

/// `sceNpAppLauncherLaunchApp`'s answer: no other app is started, so the launcher is never ready.
fn launch_app(ready: bool, name: bool) -> i32 {
    if ready && !name { APP_LAUNCHER_ERROR_INVALID_ARGUMENT } else { APP_LAUNCHER_ERROR_NOT_INITIALIZED }
}

sysv! {
    fn sceMsgDialogGetStatus() -> i32 { MSG_DIALOG.status() }
    fn sceWebBrowserDialogGetStatus() -> i32 { WEB_DIALOG.status() }

    fn scePlayGoDialogInitialize() -> i32 { INSTALL_DIALOG.init() }
    fn scePlayGoDialogOpen(param: *const u8) -> i32 { INSTALL_DIALOG.open(!param.is_null()) }
    fn scePlayGoDialogGetStatus() -> i32 { INSTALL_DIALOG.status() }
    fn scePlayGoDialogUpdateStatus() -> i32 { INSTALL_DIALOG.status() }
    fn scePlayGoDialogTerminate() -> i32 { INSTALL_DIALOG.term() }

    fn sceNpAppLauncherInitialize(param: u64) -> i32 { APP_LAUNCHER.store(1, Ordering::Relaxed); 0 }
    fn sceNpAppLauncherTerminate() -> i32 { APP_LAUNCHER.store(0, Ordering::Relaxed); 0 }
    fn sceNpAppLauncherLaunchApp(kind: i32, name: *const u8, argument: *const u8) -> i32 {
        stub_log("sceNpAppLauncherLaunchApp (no other app is started)", APP_LAUNCHER_ERROR_NOT_INITIALIZED as i64);
        launch_app(APP_LAUNCHER.load(Ordering::Relaxed) != 0, !name.is_null() && *name != 0)
    }

    /// No keyboard: no key gives a character.
    fn sceConvertKeycodeGetCharacter(keycode: u16, state: u32, kind: u32, character: *mut u16) -> i32 {
        if character.is_null() { return CONVERT_KEYCODE_ERROR_INVALID_ADDRESS; }
        *character = 0;
        0
    }

    /// The user's place among the signed-on users, from 1: there is one.
    fn sceUserServiceGetUserNumber(user: i32, number: *mut i32) -> i32 {
        if number.is_null() || user != super::app::USER_ID { return USER_SERVICE_ERROR_INVALID_ARGUMENT; }
        *number = 1;
        0
    }

    fn sceKernelWriteThrottlingStatus(status: *mut u64) -> i32 {
        if status.is_null() { KERNEL_ERROR_EINVAL } else { KERNEL_ERROR_ESRCH }
    }
}

fixed! {
    // (Accepted: a title that starts it goes on; what it then asks answers as without a client.)
    sceFlexContentInitialize => 0,
    sceFlexContentTerminate => FLEX_ERROR_NOT_INITIALIZED,
    sceFlexContentMount => FLEX_ERROR_NOT_INITIALIZED,
    sceFlexContentGetDownloadProgress => FLEX_ERROR_NOT_INITIALIZED,
    sceFlexContentGetInstalledVersion => FLEX_ERROR_NOT_INITIALIZED,
    sceFlexContentGetLatestVersion => FLEX_ERROR_NOT_INITIALIZED,
    sceFlexContentDelete => FLEX_ERROR_NOT_INITIALIZED,
    flex_content_unnamed => FLEX_ERROR_NOT_INITIALIZED,
    // Signed out: no entitlement is looked up, no token is given, no membership changes.
    sceNpEntitlementAccessRequestUnifiedEntitlementInfo => NP_ERROR_SIGNED_OUT,
    sceNpEntitlementAccessPollUnifiedEntitlementInfo => NP_ERROR_SIGNED_OUT,
    sceNpAuthGetIdTokenV3 => NP_ERROR_SIGNED_OUT,
    sceNpRegisterPremiumEventCallback => 0,
    sceNpUnregisterPremiumEventCallback => 0,
    scePsmlMfsr2GetSharedResourcesInitRequirement => MFSR2_ERROR_NOT_INITIALIZED,
    scePsmlMfsr2CreateSharedResources => MFSR2_ERROR_NOT_INITIALIZED,
    scePsmlMfsr2GetContextInitRequirement => MFSR2_ERROR_NOT_INITIALIZED,
    scePsmlMfsr2ReleaseContext => MFSR2_ERROR_NOT_INITIALIZED,
    scePsmlMfsr2GetDispatchPacketsSizeInDwords => MFSR2_ERROR_NOT_INITIALIZED,
    scePsmlMfsr2GetDispatchPackets => MFSR2_ERROR_NOT_INITIALIZED,
    // Told to the system, nothing comes back.
    sceSystemServicePowerTick => 0,
    sceSystemServiceReportAbnormalTermination => 0,
    // SCE_SHARE_ERROR_NOT_SUPPORTED: no clip is recorded.
    sceShareCaptureVideoClip => 0x8196_0007u32 as i32,
    // Chat audio may play beside the title's: there is none.
    sceAudioOut2EnableChat => 0,
    sceAudioOut2DisableChat => 0,
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceFlexContent", [
        sceFlexContentInitialize, sceFlexContentTerminate, sceFlexContentMount, sceFlexContentGetDownloadProgress, sceFlexContentGetInstalledVersion,
        sceFlexContentGetLatestVersion, sceFlexContentDelete,
    ]);
    for (nid, name) in [
        ("7n4PI+iTKws", "7n4PI+iTKws (unnamed: flexible content)"),
        ("bgXJD9PYROo", "bgXJD9PYROo (unnamed: flexible content)"),
        ("EP5ByjgbB2Y", "EP5ByjgbB2Y (unnamed: flexible content)"),
    ] {
        r.func_nid("libSceFlexContent", nid, name, ::platform::guestspace::host(flex_content_unnamed as u64) as *const () as u64);
    }
    reg!(r, "libScePlayGoDialog", [scePlayGoDialogInitialize, scePlayGoDialogOpen, scePlayGoDialogGetStatus, scePlayGoDialogUpdateStatus, scePlayGoDialogTerminate]);
    reg!(r, "libSceNpAppLauncher", [sceNpAppLauncherInitialize, sceNpAppLauncherTerminate, sceNpAppLauncherLaunchApp]);
    reg!(r, "libSceNpEntitlementAccess", [sceNpEntitlementAccessRequestUnifiedEntitlementInfo, sceNpEntitlementAccessPollUnifiedEntitlementInfo]);
    reg!(r, "libSceNpAuth", [sceNpAuthGetIdTokenV3]);
    reg!(r, "libSceNpManager", [sceNpRegisterPremiumEventCallback, sceNpUnregisterPremiumEventCallback]);
    reg!(r, "libScePsml_mfsr2", [
        scePsmlMfsr2GetSharedResourcesInitRequirement, scePsmlMfsr2CreateSharedResources, scePsmlMfsr2GetContextInitRequirement,
        scePsmlMfsr2ReleaseContext, scePsmlMfsr2GetDispatchPacketsSizeInDwords, scePsmlMfsr2GetDispatchPackets,
    ]);
    reg!(r, "libSceConvertKeycode", [sceConvertKeycodeGetCharacter]);
    reg!(r, "libSceUserService", [sceUserServiceGetUserNumber]);
    reg!(r, "libkernel_write_throttling", [sceKernelWriteThrottlingStatus]);
    reg!(r, "libSceWebBrowserDialog", [sceWebBrowserDialogGetStatus]);
    reg!(r, "libSceMsgDialog", [sceMsgDialogGetStatus]);
    reg!(r, "libSceSystemService", [sceSystemServicePowerTick, sceSystemServiceReportAbnormalTermination]);
    reg!(r, "libSceShare", [sceShareCaptureVideoClip]);
    reg!(r, "libSceAudioOut2", [sceAudioOut2EnableChat, sceAudioOut2DisableChat]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn install_dialog_of_an_installed_game_is_finished_once_opened() {
        let d = Dialog(AtomicI32::new(0));
        assert_eq!((d.status(), d.open(true), d.term()), (0, DIALOG_ERROR_NOT_INITIALIZED, DIALOG_ERROR_NOT_INITIALIZED));
        assert_eq!((d.init(), d.init(), d.status()), (0, DIALOG_ERROR_ALREADY_INITIALIZED, 1));
        assert_eq!((d.open(false), d.status()), (DIALOG_ERROR_ARG_NULL, 1));
        assert_eq!((d.open(true), d.status(), d.open(true), d.term(), d.status()), (0, 3, 0, 0, 0));
    }

    #[test]
    fn no_other_app_is_ever_launched() {
        for (ready, name) in [(false, false), (false, true), (true, false), (true, true)] { assert_ne!(launch_app(ready, name), 0); }
    }

    /// A dialog's state read before it was opened is not "finished". (x86_64 only: it calls the
    /// registered entry points with the guest's calling convention, which an arm64 host lacks.)
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_dialog_is_finished_only_once_opened() {
        let call = |nid: &str, lib: &str| {
            let f: extern "sysv64" fn(u64) -> i64 = unsafe { std::mem::transmute(crate::hle::registry().lookup(lib, nid).unwrap().addr as usize) };
            f(0) as i32
        };
        let web = "libSceWebBrowserDialog";
        let status = || call("CFTG6a8TjOU", web);
        assert_eq!(status(), 0);
        WEB_DIALOG.set(1);
        assert_eq!(status(), 1);
        WEB_DIALOG.set(3);
        assert_eq!(status(), 3);
        WEB_DIALOG.set(0);
        assert_eq!(status(), 0);
        MSG_DIALOG.set(0);
        assert_eq!(call("CWVW78Qc3fI", "libSceMsgDialog.native"), 0);
    }

    /// Each import as titles name it (library and hash) finds its function here.
    #[test]
    fn the_imports_are_served() {
        for (lib, nid) in [
            ("libSceFlexContent", "Os9s+YM2BlQ"), ("libSceFlexContent", "UTIj2o+UE9w"), ("libSceFlexContent", "AN0DG2VtJSw"), ("libSceFlexContent", "EIQfFck8v34"), ("libSceFlexContent", "Rg3Je3XJrbw"),
            ("libSceFlexContent", "7n4PI+iTKws"), ("libSceFlexContent", "bgXJD9PYROo"), ("libSceFlexContent", "EP5ByjgbB2Y"),
            ("libScePlayGoDialog", "fECamTJKpsM"), ("libScePlayGoDialog", "kHd72ukqbxw"), ("libScePlayGoDialog", "NOAMxY2EGS0"), ("libScePlayGoDialog", "Yb60K7BST48"),
            ("libScePlayGoDialog", "okgIGdr5Iz0"), ("libSceNpAppLauncher", "od0pFsDoez0"), ("libSceNpAppLauncher", "sy3PioM8TPE"), ("libSceNpAppLauncher", "GbayQ7DO8jA"),
            ("libSceNpEntitlementAccess", "jautSRs4OdQ"), ("libSceNpEntitlementAccess", "M4XlLFnzQaQ"), ("libSceNpAuth", "RdsFVsgSpZY"),
            ("libSceNpManager", "+yqjab2fUJA"), ("libSceNpManager", "-Rjp3-YViXc"), ("libScePsml_mfsr2", "1ic5q-kdOsc"), ("libScePsml_mfsr2", "5z2gBlqxJ+0"),
            ("libScePsml_mfsr2", "Kyy1baXgaVU"), ("libScePsml_mfsr2", "ZLL31lzzxr4"), ("libScePsml_mfsr2", "gMduXCLYrNg"), ("libScePsml_mfsr2", "lrJwpLjKXRc"),
            ("libSceConvertKeycode", "QjGCaJbRib4"), ("libSceUserService", "qbwy0Ub8b3M"), ("libkernel_write_throttling", "YFC3dBBipj8"),
            ("libSceWebBrowserDialog", "CFTG6a8TjOU"), ("libSceMsgDialog.native", "CWVW78Qc3fI"), ("libSceSystemService", "XbbJC3E+L5M"), ("libSceSystemService", "3s8cHiCBKBE"),
            ("libSceShare", "4jt8pMDudgk"), ("libSceAudioOut2", "oiOi7vgPfAY"), ("libSceAudioOut2", "vzvznsnpjKM"), ("libScePlayGo", "g4AZyxpSAlA"), ("libScePosix", "6O8EwYOgH9Y"),
            ("libSceJson2", "WVZBP4IyM+E"),
        ] {
            assert!(crate::hle::registry().lookup(lib, nid).is_some(), "{lib} {nid}");
        }
    }
}
