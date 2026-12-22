//! Calls Madden 27 imports and no other module serves (list from the Metal port, PR #4), answered
//! as in `missing`: an offline console that does not record or stream and has no store. A call
//! with a result to write writes it or fails.

use crate::hle::{Registry, stub_log};
use crate::{fixed, reg, sysv};

const NET_ERROR_EBADF: u32 = 0x8041_0109;
const NET_ERROR_ENETDOWN: u32 = 0x8041_0132;
/// SCE_COMMON_DIALOG_ERROR_RESULT_NONE
const DIALOG_RESULT_NONE: u32 = 0x80B8_0006;

sysv! {
    /// Every language's chunks are here.
    fn scePlayGoGetLanguageMask(handle: i32, mask: *mut u64) -> i32 {
        if mask.is_null() { return 0x80B2_000Au32 as i32; }
        *mask = u64::MAX;
        0
    }
    fn sceHttpGetLastErrno(request: i32, errno: *mut i32) -> i32 {
        if !errno.is_null() { *errno = 0; }
        0
    }
    /// A title restarting itself as another program: not done, so it is said each time.
    fn sceSystemServiceLoadExec(path: *const u8, argv: *const u64) -> i32 {
        crate::error!("sceSystemServiceLoadExec('{}'): not implemented, the title goes on", crate::hle::cstr(path));
        0
    }
}

fixed! {
    sceVideoRecordingOpen => 0,
    sceVideoRecordingClose => 0,
    sceVideoRecordingStart => 0,
    sceVideoRecordingStop => 0,
    sceVideoRecordingSetInfo => 0,
    sceVideoRecordingGetStatus => 0,
    sceVideoRecordingQueryMemSize => 0x1000,
    sceGameLiveStreamingTerminate => 0,
    sceNpCommerceDialogClose => 0,
    sceNpCommerceDialogGetStatus => 3, // finished, as sceNpCommerceDialogUpdateStatus says
    sceNpCommerceDialogGetResult => DIALOG_RESULT_NONE,
    sceNpCommerceShowPsStoreIcon => 0,
    sceNpCommerceHidePsStoreIcon => 0,
    sceMsgDialogClose => 0,
    sceWebBrowserDialogClose => 0,
    sceNpCheckNpReachability => 0,
    sceNpUnregisterNpReachabilityStateCallback => 0,
    sceNpGetUserIdByAccountId => 0x8055_0003u32,
    sceNpAuthAbortRequest => 0,
    sceNetResolverAbort => 0,
    sceNetResolverGetError => NET_ERROR_ENETDOWN,
    sceNetGetSockInfo => NET_ERROR_EBADF,
    sceNetGetpeername => NET_ERROR_EBADF,
    sceHttpSetResolveRetry => 0,
    sceHttpSetResolveTimeOut => 0,
    sceHttpsSetSslVersion => 0,
    sceHttpsUnloadCert => 0,
    sceAppContentAddcontMount => 0x80D9_0005u32, // no add-on content
    sceAppContentAddcontUnmount => 0,
    sceSaveDataLoadIcon => 0x809F_0008u32, // no icon
    scePlayGoPrefetchOptionalChunk => 0,
    // (No microphone: the ports fail, as sceVoiceCreatePort does.)
    sceVoiceGetResourceInfo => 0x8082_0001u32,
    sceVoiceSetThreadsParams => 0,
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceVideoRecordingP", [
        sceVideoRecordingOpen, sceVideoRecordingClose, sceVideoRecordingStart, sceVideoRecordingStop, sceVideoRecordingSetInfo,
        sceVideoRecordingGetStatus, sceVideoRecordingQueryMemSize,
    ]);
    reg!(r, "libSceGameLiveStreaming", [sceGameLiveStreamingTerminate]);
    reg!(r, "libSceNpCommerce", [
        sceNpCommerceDialogClose, sceNpCommerceDialogGetStatus, sceNpCommerceDialogGetResult, sceNpCommerceShowPsStoreIcon,
        sceNpCommerceHidePsStoreIcon,
    ]);
    reg!(r, "libSceMsgDialog", [sceMsgDialogClose]);
    reg!(r, "libSceWebBrowserDialog", [sceWebBrowserDialogClose]);
    reg!(r, "libSceNpManager", [sceNpCheckNpReachability, sceNpUnregisterNpReachabilityStateCallback, sceNpGetUserIdByAccountId]);
    reg!(r, "libSceNpAuth", [sceNpAuthAbortRequest]);
    reg!(r, "libSceNet", [sceNetResolverAbort, sceNetResolverGetError, sceNetGetSockInfo, sceNetGetpeername]);
    reg!(r, "libSceHttp", [sceHttpGetLastErrno, sceHttpSetResolveRetry, sceHttpSetResolveTimeOut, sceHttpsSetSslVersion, sceHttpsUnloadCert]);
    reg!(r, "libSceAppContent", [sceAppContentAddcontMount, sceAppContentAddcontUnmount]);
    reg!(r, "libSceSaveData", [sceSaveDataLoadIcon]);
    reg!(r, "libScePlayGo", [scePlayGoPrefetchOptionalChunk, scePlayGoGetLanguageMask]);
    reg!(r, "libSceSystemService", [sceSystemServiceLoadExec]);
    reg!(r, "libSceVoice", [sceVoiceGetResourceInfo, sceVoiceSetThreadsParams]);
}
