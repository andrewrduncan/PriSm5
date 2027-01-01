//! Imports no other module serves: kept so that titles which resolve every import strictly
//! load. Each one is either a small real implementation or a documented minimal one, a fixed
//! result that is logged the first time it is returned (`stub_log`).
//!
//! The fixed results describe a console that is offline, has no camera, microphone or
//! keyboard attached, does not share, invite or chat, and has no PS5 upscaler: success where the
//! caller only needs the call to succeed, the subsystem's "unavailable" error where a later
//! read would otherwise take data the call never wrote.

use crate::hle::{Registry, stub_log};
use crate::{fixed, reg, sysv};
use parking_lot::Mutex;

/// SCE_CONTENT_EXPORT_ERROR_CANCELED: the user "cancelled" every export (nothing is exported to
/// a media gallery).
const CONTENT_EXPORT_CANCELED: i32 = 0x809D_3001u32 as i32;

/// Equeues registered for flip events (sceVideoOutAddFlipEvent): (equeue handle, udata).
static FLIP_QUEUES: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Video-out events' filter (EVFILT_VIDEO_OUT) and the flip event's ident.
const EVFILT_VIDEO_OUT: i16 = crate::hle::kernel::equeue::EVFILT_DISPLAY;
const VIDEO_OUT_EVENT_FLIP: u64 = 0;

/// Once a flip completes: every registered queue gets a flip event (data = the flip count).
pub fn flip_events(count: u64) {
    let qs = FLIP_QUEUES.lock().clone();
    for (h, udata) in qs {
        if let Some(q) = unsafe { crate::hle::kernel::equeue::from_handle(h as _) } {
            q.trigger(VIDEO_OUT_EVENT_FLIP, EVFILT_VIDEO_OUT, Some(count), Some(udata));
        }
    }
}

/// Equeues registered for vblank events (sceVideoOutAddVblankEvent): equeue handles.
static VBLANK_QUEUES: Mutex<Vec<u64>> = Mutex::new(Vec::new());
const VIDEO_OUT_EVENT_VBLANK: u64 = 1;
/// (No title has shown the console's number for it; the event is never sent.)
const VIDEO_OUT_EVENT_OUTPUT_MODE: u64 = 8;

/// At each vblank of the port: every registered queue gets a vblank event (data = the vblank
/// count). Titles pace their frame loop with it.
pub fn vblank_events(count: u64) {
    let qs = VBLANK_QUEUES.lock().clone();
    for h in qs {
        if let Some(q) = unsafe { crate::hle::kernel::equeue::from_handle(h as _) } {
            q.trigger(VIDEO_OUT_EVENT_VBLANK, EVFILT_VIDEO_OUT, Some(count), None);
        }
    }
}

sysv! {
    // (Madden 27.) Every PlayGo language is present.
    fn scePlayGoGetLanguageMask(handle: i32, mask: *mut u64) -> i32 {
        if !mask.is_null() { *mask = u64::MAX; }
        0
    }

    /// Registers a vblank event on equeue `eq` (`vblank_events`).
    fn sceVideoOutAddVblankEvent(eq: u64, _handle: i32, udata: u64) -> i32 {
        let Some(q) = crate::hle::kernel::equeue::from_handle(eq as _) else { return 0x8029_0001u32 as i32 };
        q.add(VIDEO_OUT_EVENT_VBLANK, EVFILT_VIDEO_OUT, crate::hle::kernel::equeue::EV_CLEAR, udata);
        let mut g = VBLANK_QUEUES.lock();
        if !g.contains(&eq) { g.push(eq); }
        0
    }
    /// The console sends an event at each change of the output mode. Here the mode stays as it is: the
    /// event is taken, 0, and never comes.
    fn sceVideoOutAddOutputModeEvent(eq: u64, _handle: i32, udata: u64) -> i32 {
        let Some(q) = crate::hle::kernel::equeue::from_handle(eq as _) else { return 0x8029_0001u32 as i32 };
        q.add(VIDEO_OUT_EVENT_OUTPUT_MODE, EVFILT_VIDEO_OUT, crate::hle::kernel::equeue::EV_CLEAR, udata);
        0
    }
    fn sceVideoOutDeleteVblankEvent(eq: u64, _handle: i32) -> i32 {
        if let Some(q) = crate::hle::kernel::equeue::from_handle(eq as _) { q.remove(VIDEO_OUT_EVENT_VBLANK, EVFILT_VIDEO_OUT); }
        VBLANK_QUEUES.lock().retain(|&x| x != eq);
        0
    }
    fn sceVideoOutDeleteFlipEvent(eq: u64, _handle: i32) -> i32 {
        if let Some(q) = crate::hle::kernel::equeue::from_handle(eq as _) { q.remove(VIDEO_OUT_EVENT_FLIP, EVFILT_VIDEO_OUT); }
        FLIP_QUEUES.lock().retain(|x| x.0 != eq);
        0
    }
    /// A video-out event's kind (its ident: 0 flip, 1 vblank); not a video-out event: error.
    fn sceVideoOutGetEventId(ev: *const u8) -> i32 {
        if ev.is_null() { return 0x8029_0001u32 as i32; } // SCE_VIDEO_OUT_ERROR_INVALID_VALUE
        if *(ev.add(8) as *const i16) != EVFILT_VIDEO_OUT { return 0x8029_0007u32 as i32; } // INVALID_EVENT
        *(::platform::guestspace::host(ev as u64) as *const u64) as i32
    }
    /// A video-out event's data (the flip or vblank count).
    fn sceVideoOutGetEventData(ev: *const u8, data: *mut i64) -> i32 {
        if ev.is_null() || data.is_null() { return 0x8029_0001u32 as i32; }
        if *(ev.add(8) as *const i16) != EVFILT_VIDEO_OUT { return 0x8029_0007u32 as i32; }
        *data = *(ev.add(16) as *const i64);
        0
    }
    /// Registers a flip event on equeue `eq` (one registration per queue; registering again
    /// replaces it). Triggered on every flip (`flip_events`).
    fn sceVideoOutAddFlipEvent(eq: u64, _handle: i32, udata: u64) -> i32 {
        let Some(q) = crate::hle::kernel::equeue::from_handle(eq as _) else { return 0x8029_0001u32 as i32 };
        q.add(VIDEO_OUT_EVENT_FLIP, EVFILT_VIDEO_OUT, crate::hle::kernel::equeue::EV_CLEAR, udata);
        let mut g = FLIP_QUEUES.lock();
        g.retain(|x| x.0 != eq);
        g.push((eq, udata));
        0
    }
    fn sceVideoOutDeleteOutputModeEvent(eq: u64, _handle: i32) -> i32 {
        if let Some(q) = crate::hle::kernel::equeue::from_handle(eq as _) { q.remove(VIDEO_OUT_EVENT_OUTPUT_MODE, EVFILT_VIDEO_OUT); }
        0
    }
    /// Share Play's connection: none (status and mode 0; the names after them are not written).
    fn sceSharePlayGetCurrentConnectionInfoA(info: *mut u32) -> i32 {
        if !info.is_null() { *info = 0; *info.add(1) = 0; }
        0
    }
    /// A share feature's state: not running (one flag).
    fn sceShareGetCurrentStatus(_feature: u32, status: *mut u8) -> i32 {
        if !status.is_null() { *status = 0; }
        0
    }
    /// The PSN servers' reachability for a user: unavailable.
    fn sceNpGetNpReachabilityState(_user: i32, state: *mut i32) -> i32 {
        if state.is_null() { return 0x8055_0003u32 as i32; } // SCE_NP_ERROR_INVALID_ARGUMENT
        *state = 0;
        0
    }
    /// Why the network was lost: not connected.
    fn sceNetCtlGetResult(_event: i32, error: *mut i32) -> i32 {
        if error.is_null() { return 0x8041_2107u32 as i32; } // SCE_NET_CTL_ERROR_INVALID_ADDR
        *error = 0x8041_2108u32 as i32;
        0
    }
    /// A 16-byte ID for this console: fixed.
    fn sceKernelGetOpenPsId(id: *mut u8) -> i32 {
        if id.is_null() { return 0x8002_0016u32 as i32; }
        let v = *b"PriSm5-OpenPsId\0";
        std::ptr::copy_nonoverlapping(v.as_ptr(), id, 16);
        0
    }
    /// Wakes `thread` waiting on `cond`. Minimal: every waiter is woken (they recheck their
    /// predicate), as a broadcast.
    fn scePthreadCondSignalto(cond: *mut u64, _thread: u64) -> i32 {
        stub_log("scePthreadCondSignalto (wakes all waiters)", 0);
        crate::hle::kernel::sync::cond_broadcast(cond)
    }
    /// Sleeps for `req` ({i64 sec, i64 nsec}); `rem` gets 0.
    fn _nanosleep(req: *const i64, rem: *mut i64) -> i32 {
        if req.is_null() { return -1; }
        let (s, ns) = (*req, *req.add(1));
        if s < 0 || !(0..1_000_000_000).contains(&ns) { return -1; }
        std::thread::sleep(std::time::Duration::new(s as u64, ns as u32));
        if !rem.is_null() { *rem = 0; *rem.add(1) = 0; }
        0
    }
    /// Direct-memory block information. Minimal: no block is reported (EACCES), which callers
    /// take as "nothing more at or after this offset".
    fn sceKernelDirectMemoryQuery(offset: i64, _flags: i32, info: *mut u8, size: u64) -> i32 {
        if info.is_null() || offset < 0 || size < 20 { return 0x8002_0016u32 as i32; }
        stub_log("sceKernelDirectMemoryQuery (no block reported)", 0x8002_000D);
        0x8002_000Du32 as i32
    }
    /// Media-gallery export: always "cancelled" (see CONTENT_EXPORT_CANCELED); the output path,
    /// when given, is cleared.
    fn sceContentExportFromData(_param: u64, _data: u64, _size: u64, out_path: *mut u8) -> i32 {
        if !out_path.is_null() { *out_path = 0; }
        stub_log("sceContentExportFromData (cancelled: no media gallery)", CONTENT_EXPORT_CANCELED as i64);
        CONTENT_EXPORT_CANCELED
    }
    /// A dialog's result: {i32 mode, i32 result, ...}; nothing was shown, so "cancelled" (1).
    fn sceMsgDialogGetResult(result: *mut i32) -> i32 {
        if result.is_null() { return 0x80ED_0003u32 as i32; }
        *result.add(1) = 1;
        0
    }
}

fixed! {
    // libkernel, as libc.prx uses them: no real file attributes, page locking or futex
    // operations are needed by the host-backed libc paths.
    sceKernelInternalMemoryGetModuleSegmentInfo => 0x8002_0016u32,
    sceKernelMlock => 0,
    sceKernelDebugWriteCppExceptionInfo => 0,
    _sceKernelRtldThreadAtexitIncrement => 0,
    _sceKernelRtldThreadAtexitDecrement => 0,
    sceKernelUtimes => 0,
    sceKernelChmod => 0,
    // Http / Http2 / Ssl (offline: requests are never sent).
    sceHttpSetChunkedTransferEnabled => 0,
    sceHttpAbortRequest => 0,
    sceHttpUriEscape => 0x8043_1003u32,
    sceHttp2SendRequest => 0x8043_1001u32,
    sceHttp2ReadData => 0x8043_1001u32,
    sceHttp2SslEnableOption => 0,
    // (The title's certificates for an Ssl context; no connection is made.)
    sceSslLoadCert => 0,
    sceSslGetSerialNumber => 0x8095_F001u32,
    sceSslUnloadCert => 0,
    // AudioIn: no microphone.
    sceAudioInHqOpen => 0x8026_0007u32,
    sceAudioInGetSilentState => 0,
    sceAudioInIsPadEmbeddedMic => 0,
    // Share.
    sceShareUnregisterContentEventCallback => 0,
    sceShareTerminate => 0,
    sceShareFeatureProhibit => 0,
    sceShareFeaturePermit => 0,
    sceShareCaptureScreenshotExtended => 0,
    sceShareCaptureScreenshot => 0,
    // ContentExport (exports are cancelled, see sceContentExportFromData).
    sceContentExportFinish => 0,
    sceContentExportStart => 0,
    sceContentExportTerm => 0,
    // PngDec / PngEnc: not implemented; creation fails, so callers take their no-image path.
    scePngDecParseHeader => 0x8069_0001u32,
    scePngDecDelete => 0,
    scePngDecQueryMemorySize => 0x8069_0001u32,
    scePngDecCreate => 0x8069_0001u32,
    scePngDecDecode => 0x8069_0001u32,
    scePngEncDelete => 0,
    scePngEncEncode => 0x8069_1001u32,
    scePngEncCreate => 0x8069_1001u32,
    scePngEncQueryMemorySize => 0x8069_1001u32,
    // NpGameIntent: no intents (ReceiveIntent: none pending).
    sceNpGameIntentReceiveIntent => 0x8055_3001u32,
    sceNpGameIntentGetPropertyValueString => 0x8055_3001u32,
    sceNpGameIntentTerminate => 0,
    // PlayerInvitationDialog: never opened.
    scePlayerInvitationDialogInitialize => 0,
    scePlayerInvitationDialogOpen => 0x80B8_0005u32, // SCE_COMMON_DIALOG_ERROR_INVALID_STATE
    scePlayerInvitationDialogUpdateStatus => 0,
    scePlayerInvitationDialogClose => 0,
    scePlayerInvitationDialogTerminate => 0,
    scePlayerInvitationDialogGetResult => 0,
    // ErrorDialog: closed by the user as soon as it opens (3: finished).
    sceErrorDialogInitialize => 0,
    sceErrorDialogOpen => 0,
    sceErrorDialogUpdateStatus => 3,
    sceErrorDialogTerminate => 0,
    sceErrorDialogClose => 0,
    // WebBrowserDialog: closed by the user as soon as it opens (3: finished), so that a title
    // waiting for its end does not wait for good.
    sceWebBrowserDialogInitialize => crate::hle::libs::absent::WEB_DIALOG.set(1),
    sceWebBrowserDialogOpen => crate::hle::libs::absent::WEB_DIALOG.set(3),
    sceWebBrowserDialogUpdateStatus => 3,
    sceWebBrowserDialogGetResult => 0,
    sceWebBrowserDialogTerminate => crate::hle::libs::absent::WEB_DIALOG.set(0),
    // The user's use of a paid online feature, told to the system.
    sceNpNotifyPremiumFeature => 0,
    // LibcInternalExt diagnostics hooks.
    sceLibcInternalBacktraceForGame => 0,
    sceLibcInternalHeapErrorReportForGame => 0,
    // ConvertKeycode: no keyboard.
    sceConvertKeycodeGetImeKeyboardType => 0,
    sceConvertKeycodeGetVirtualKeycode => 0,
    // Shutdown hooks.
    sceRemoteplayInitialize => 0,
    sceRemoteplayTerminate => 0,
    sceSharePlayInitialize => 0,
    sceSharePlayTerminate => 0,
    // (Unnamed: one flag, 0 or 1; as sceSharePlaySetProhibition.)
    ds_share_play_set_flag => 0,
    // NpWebApi2 push events and responses (offline).
    sceNpWebApi2PushEventUnregisterCallback => 0,
    sceNpWebApi2PushEventStartPushContextCallback => 0,
    sceNpWebApi2PushEventRegisterPushContextCallback => 1,
    sceNpWebApi2PushEventDeleteFilter => 0,
    sceNpWebApi2PushEventCreatePushContext => 0,
    sceNpWebApi2GetHttpResponseHeaderValueLength => 0x8055_2A09u32,
    sceNpWebApi2AbortRequest => 0,
    sceNpWebApi2GetHttpResponseHeaderValue => 0x8055_2A09u32,
    // NpUniversalDataSystem (events are dropped).
    sceNpUniversalDataSystemEventPropertyObjectSetInt64 => 0,
    sceNpUniversalDataSystemEventPropertyObjectSetBool => 0,
    sceNpUniversalDataSystemEventPropertyObjectSetFloat32 => 0,
    sceNpUniversalDataSystemDestroyContext => 0,
    sceNpUniversalDataSystemTerminate => 0,
    sceNpUniversalDataSystemAbortHandle => 0,
    // VoiceChat: initialises, every request succeeds and nothing happens.
    sceVoiceChatRequestCreateGameSessionVoiceChatChannel => 0,
    sceVoiceChatRequestRegisterSession => 0,
    sceVoiceChatRequestDeleteGameSessionVoiceChatChannel => 0,
    sceVoiceChatDeleteRequest => 0,
    sceVoiceChatRequestDeletePlayerSessionVoiceChatChannel => 0,
    sceVoiceChatRegisterMicEventHandler => 0,
    sceVoiceChatRequestLeavePlayerSessionVoiceChatChannel => 0,
    sceVoiceChatCreateRequest => 1,
    sceVoiceChatRequestJoinPlayerSessionVoiceChatChannel => 0,
    sceVoiceChatRequestLeaveGameSessionVoiceChatChannel => 0,
    sceVoiceChatRegisterHandlers => 0,
    sceVoiceChatRequestUnregisterSession => 0,
    sceVoiceChatRequestCreatePlayerSessionVoiceChatChannel => 0,
    sceVoiceChatRequestJoinGameSessionVoiceChatChannel => 0,
    sceVoiceChatInitialize => 0,
    sceVoiceChatTerminate => 0,
    // Voice quality-of-service for chat: no voice chat offline; set up for the title to tear down.
    sceVoiceQoSInit => 0,
    sceVoiceQoSEnd => 0,
    sceVoiceChatProcessEvent => 0,
    // Psml (MFSR/PSSR upscaler): unavailable. Init fails, so titles keep their own upscaling;
    // the rest succeed with nothing to do.
    scePsmlMfsrInit => 0x80B0_0001u32,
    scePsmlMfsrGetSharedResourcesInitRequirement => 0x80B0_0001u32,
    scePsmlMfsrCreateSharedResources => 0x80B0_0001u32,
    scePsmlMfsrReleaseSharedResources => 0,
    scePsmlMfsrGetContextBufferRequirement800M3_2 => 0x80B0_0001u32,
    scePsmlMfsrCreateContext800M3_2 => 0x80B0_0001u32,
    scePsmlMfsrReleaseContext => 0,
    scePsmlMfsrGetDispatchMfsrPacketSizeInDwords => 0,
    scePsmlMfsrGetDispatchMfsrPacket900 => 0,
    scePsmlMfsrGetMipmapBias => 0,
    scePsmlMfsrRequestCapture => 0,
    scePsmlMfsrIsCaptureInProgress => 0,
    scePsmlMfsrSelectConfig => 0,
    scePsmlMfsr2Init => 0x80B0_0001u32,
    scePsmlMfsr2CreateContext => 0x80B0_0001u32,
    // Rudp (offline: contexts are made, nothing is sent or received).
    sceRudpCreateContext => 1,
    sceRudpWrite => 0x8077_0013u32,
    sceRudpInitiate => 0x8077_0013u32,
    sceRudpBind => 0,
    sceRudpSetOption => 0,
    sceRudpGetContextStatus => 0,
    sceRudpRead => 0x8077_0013u32,
    // NpSessionSignaling (no peers).
    sceNpSessionSignalingDestroyContext => 0,
    sceNpSessionSignalingCreateContext2 => 0,
    sceNpSessionSignalingGetConnectionStatus => 0,
    sceNpSessionSignalingActivateSession => 0,
    sceNpSessionSignalingTerminate => 0,
    sceNpSessionSignalingGetConnectionInfo => 0x8055_2C04u32,
    sceNpSessionSignalingDeactivate => 0,
    sceNpSessionSignalingGetLocalNetInfo => 0x8055_2C04u32,
    // Madden 27's imports. Recording, live streaming and the store: none here.
    sceVideoRecordingOpen => 0,
    sceVideoRecordingClose => 0,
    sceVideoRecordingStart => 0,
    sceVideoRecordingStop => 0,
    sceVideoRecordingSetInfo => 0,
    sceVideoRecordingGetStatus => 0,
    sceVideoRecordingQueryMemSize => 0x1000,
    sceGameLiveStreamingTerminate => 0,
    sceWebBrowserDialogClose => 0,
    sceNpCommerceDialogClose => 0,
    sceNpCommerceDialogGetStatus => 3,
    sceNpCommerceDialogGetResult => 0,
    sceNpCommerceShowPsStoreIcon => 0,
    sceNpCommerceHidePsStoreIcon => 0,
    sceMsgDialogClose => 0,
    // No dialog is drawn: its progress bar has nothing to show.
    sceMsgDialogProgressBarSetValue => 0,
    sceMsgDialogProgressBarSetMsg => 0,
    // Signed out, offline: reachability unchanged, no account lookups, no address resolution.
    sceNpCheckNpReachability => 0,
    sceNpUnregisterNpReachabilityStateCallback => 0,
    sceNpGetUserIdByAccountId => 0x8055_0003u32,
    sceNpAuthAbortRequest => 0,
    sceNetResolverAbort => 0,
    sceNetResolverGetError => 0x8041_0101u32,
    sceNetGetSockInfo => 0x8041_0116u32,
    sceNetGetpeername => 0x8041_0116u32,
    sceHttpGetLastErrno => 0,
    sceHttpSetResolveRetry => 0,
    sceHttpSetResolveTimeOut => 0,
    sceHttpsSetSslVersion => 0,
    sceHttpsUnloadCert => 0,
    // The save icon is never there.
    sceSaveDataLoadIcon => 0x809F_0008u32,
    scePlayGoPrefetchOptionalChunk => 0,
    sceSystemServiceLoadExec => 0,
    sceVoiceGetResourceInfo => 0,
    sceVoiceSetThreadsParams => 0,
}

/// SCE_KERNEL_ERROR_ENODEV: no such device.
const NO_DEVICE: i32 = 0x8002_0013u32 as i32;

sysv! {
    /// libSceHmd2 (the VR headset library) export c812oYs7Vsc, name not known: called first, with a
    /// zeroed 16-byte block, right after the title loads the headset's system module.
    /// A non-zero result takes the title's no-headset path (flat-screen setup); the
    /// block is read only on success. No headset is attached: "no such device", logged once.
    fn hmd2_first_call(param: *mut u8) -> i32 {
        stub_log("libSceHmd2 c812oYs7Vsc (no VR headset attached: no such device)", NO_DEVICE as i64);
        NO_DEVICE
    }
}

sysv! {
    /// libSceDeviceService (external devices: wheels, headsets) export 84fDxStrG44, name not
    /// known, nor what the arguments (3, 0) of its one start-up call mean or the console returns; the
    /// result is not read. Here: 0, no external device is attached and nothing is reported later.
    fn device_service_84fdx(_a: u64, _b: u64) -> i32 {
        stub_log("libSceDeviceService 84fDxStrG44 (accepted; no external devices attached)", 0);
        0
    }
}

// Start-up calls for devices, sharing and touch. Their names are not known. What the console returns
// is known only as far as their caller's code tells it, said at each; the answer here is the one that
// caller reads as "nothing attached, nothing happened". Each is logged once.
sysv! {
    /// libSceDeviceService 9ddRUOV8Q5A(kind): polled every 60 frames; the caller tests bits 0-1 of
    /// the result for "the attached devices changed" and lists them only then. Nothing changes.
    fn device_service_changes(_kind: u32) -> u32 {
        stub_log("libSceDeviceService 9ddRUOV8Q5A (no device changes)", 0);
        0
    }
    /// libSceDeviceService UNMEa+5lrUA(type, _, _, list, max, *count, *other, entry size): lists the
    /// attached devices of one type; the caller skips on a negative result and reads the list only
    /// when *count > 0. No external devices: success, both counts 0.
    fn device_service_list(_kind: u32, _a: u64, _b: u64, _list: u64, _max: u32, count: *mut u32, other: *mut u32, _size: u64) -> i32 {
        stub_log("libSceDeviceService UNMEa+5lrUA (device list: none attached)", 0);
        for p in [count, other] {
            if !p.is_null() {
                unsafe { p.write_unaligned(0) };
            }
        }
        0
    }
    /// libSceBluetoothHid tul3-GzejQc: the library's start (after its system module loads); a
    /// non-zero result abandons the wheel library's set-up. The library is there; no device is paired.
    fn bt_hid_start(_a: u64, _b: u64, _c: u64) -> i32 {
        stub_log("libSceBluetoothHid tul3-GzejQc (started; no devices paired)", 0);
        0
    }
    /// libSceBluetoothHid 4Ypfo9RIwfM(callback, 0, param): registers the connection callback, which
    /// the console calls when a device connects (its own result: 0 for success). Here: 0, and the
    /// callback is never called, as nothing connects.
    fn bt_hid_callback(_cb: u64, _a: u64, _param: u64) -> i32 {
        stub_log("libSceBluetoothHid 4Ypfo9RIwfM (callback registered, never called)", 0);
        0
    }
    /// libSceBluetoothHid 4FUZ+c52d2k(vendor, product): called once per supported device model
    /// (vendor 0x44f first), 0 for success. Here: 0, and no device ever matches.
    fn bt_hid_model(_vendor: u32, _product: u32) -> i32 {
        stub_log("libSceBluetoothHid 4FUZ+c52d2k (device model accepted; none present)", 0);
        0
    }
    /// libSceShare T64o-315wbg(name, a, b, c): a sharing setting, between two of the feature calls;
    /// the result is not read, the console's not known. Nothing is shared here: 0.
    fn share_setting(_name: u64, _a: u32, _b: u32, _c: u32) -> i32 {
        stub_log("libSceShare T64o-315wbg (sharing setting accepted)", 0);
        0
    }
    /// libSceShare crFxyW3HdK0(*state): the sharing state, polled; the caller reads the word only on
    /// success and acts on bits 2-5. Nothing is being shared or recorded: 0, the word 0.
    fn share_state(state: *mut u32) -> i32 {
        stub_log("libSceShare crFxyW3HdK0 (sharing state: idle)", 0);
        if !state.is_null() {
            unsafe { state.write_unaligned(0) };
        }
        0
    }
    /// libSceSystemGesture 1MMK0W-kMgA(handle, recognizer): called after each touch recognizer is
    /// created; the result is not read, the console's not known. No touch input is mapped here: 0.
    fn gesture_recognizer_set(_h: i32, _rec: u64) -> i32 {
        stub_log("libSceSystemGesture 1MMK0W-kMgA (recognizer accepted; no touch input)", 0);
        0
    }
    /// libSceSystemGesture wPJGwI2RM2I(handle): each frame after the primitive touch update; the
    /// result is not read and the recognizers' event counts (served) stay 0.
    fn gesture_frame(_h: i32) -> i32 {
        stub_log("libSceSystemGesture wPJGwI2RM2I (no touch events)", 0);
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceVideoOut", [sceVideoOutAddFlipEvent, sceVideoOutAddVblankEvent, sceVideoOutDeleteVblankEvent, sceVideoOutDeleteFlipEvent, sceVideoOutGetEventId, sceVideoOutGetEventData, sceVideoOutAddOutputModeEvent, sceVideoOutDeleteOutputModeEvent]);
    reg!(r, "libSceOpenPsId", [sceKernelGetOpenPsId]);
    reg!(r, "libkernel", [
        scePthreadCondSignalto, _nanosleep, sceKernelDirectMemoryQuery, sceKernelInternalMemoryGetModuleSegmentInfo,
        sceKernelMlock, sceKernelDebugWriteCppExceptionInfo, _sceKernelRtldThreadAtexitIncrement,
        _sceKernelRtldThreadAtexitDecrement, sceKernelUtimes, sceKernelChmod,
    ]);
    reg!(r, "libSceHttp", [sceHttpSetChunkedTransferEnabled, sceHttpAbortRequest, sceHttpUriEscape]);
    reg!(r, "libSceHttp2", [sceHttp2SendRequest, sceHttp2ReadData, sceHttp2SslEnableOption]);
    reg!(r, "libSceSsl", [sceSslGetSerialNumber, sceSslLoadCert, sceSslUnloadCert]);
    reg!(r, "libSceAudioIn", [sceAudioInHqOpen, sceAudioInGetSilentState, sceAudioInIsPadEmbeddedMic]);
    reg!(r, "libSceShare", [sceShareUnregisterContentEventCallback, sceShareTerminate, sceShareFeatureProhibit, sceShareFeaturePermit, sceShareCaptureScreenshotExtended, sceShareCaptureScreenshot, sceShareGetCurrentStatus]);
    reg!(r, "libSceContentExport", [sceContentExportFromData, sceContentExportFinish, sceContentExportStart, sceContentExportTerm]);
    reg!(r, "libScePngDec", [scePngDecParseHeader, scePngDecDelete, scePngDecQueryMemorySize, scePngDecCreate, scePngDecDecode]);
    reg!(r, "libScePngEnc", [scePngEncDelete, scePngEncEncode, scePngEncCreate, scePngEncQueryMemorySize]);
    reg!(r, "libSceMsgDialog", [sceMsgDialogGetResult]);
    reg!(r, "libSceNpGameIntent", [sceNpGameIntentReceiveIntent, sceNpGameIntentGetPropertyValueString, sceNpGameIntentTerminate]);
    reg!(r, "libScePlayerInvitationDialog", [scePlayerInvitationDialogInitialize, scePlayerInvitationDialogOpen, scePlayerInvitationDialogUpdateStatus, scePlayerInvitationDialogClose, scePlayerInvitationDialogTerminate, scePlayerInvitationDialogGetResult]);
    reg!(r, "libSceLibcInternalExt", [sceLibcInternalBacktraceForGame, sceLibcInternalHeapErrorReportForGame]);
    reg!(r, "libSceConvertKeycode", [sceConvertKeycodeGetImeKeyboardType, sceConvertKeycodeGetVirtualKeycode]);
    reg!(r, "libSceRemoteplay", [sceRemoteplayInitialize, sceRemoteplayTerminate]);
    reg!(r, "libSceVideoRecordingP", [sceVideoRecordingOpen, sceVideoRecordingClose, sceVideoRecordingStart, sceVideoRecordingStop, sceVideoRecordingSetInfo, sceVideoRecordingGetStatus, sceVideoRecordingQueryMemSize]);
    reg!(r, "libSceGameLiveStreaming", [sceGameLiveStreamingTerminate]);
    reg!(r, "libSceWebBrowserDialog", [sceWebBrowserDialogInitialize, sceWebBrowserDialogTerminate, sceWebBrowserDialogOpen, sceWebBrowserDialogClose, sceWebBrowserDialogUpdateStatus, sceWebBrowserDialogGetResult]);
    reg!(r, "libSceNpCommerce", [sceNpCommerceDialogClose, sceNpCommerceDialogGetStatus, sceNpCommerceDialogGetResult, sceNpCommerceShowPsStoreIcon, sceNpCommerceHidePsStoreIcon]);
    reg!(r, "libSceMsgDialog", [sceMsgDialogClose, sceMsgDialogProgressBarSetValue, sceMsgDialogProgressBarSetMsg]);
    reg!(r, "libSceNpManager", [sceNpGetNpReachabilityState, sceNpNotifyPremiumFeature, sceNpCheckNpReachability, sceNpUnregisterNpReachabilityStateCallback, sceNpGetUserIdByAccountId]);
    reg!(r, "libSceNpAuth", [sceNpAuthAbortRequest]);
    reg!(r, "libSceNet", [sceNetResolverAbort, sceNetResolverGetError, sceNetGetSockInfo, sceNetGetpeername]);
    reg!(r, "libSceNetCtl", [sceNetCtlGetResult]);
    reg!(r, "libSceHttp", [sceHttpGetLastErrno, sceHttpSetResolveRetry, sceHttpSetResolveTimeOut, sceHttpsSetSslVersion, sceHttpsUnloadCert]);
    reg!(r, "libSceSaveData", [sceSaveDataLoadIcon]);
    reg!(r, "libScePlayGo", [scePlayGoPrefetchOptionalChunk, scePlayGoGetLanguageMask]);
    reg!(r, "libSceSystemService", [sceSystemServiceLoadExec]);
    reg!(r, "libSceVoice", [sceVoiceGetResourceInfo, sceVoiceSetThreadsParams]);
    reg!(r, "libSceSharePlay", [sceSharePlayInitialize, sceSharePlayTerminate, sceSharePlayGetCurrentConnectionInfoA]);
    r.func_nid("libSceSharePlay", "FzQS6DREDfk", "FzQS6DREDfk (unnamed: a flag)", ds_share_play_set_flag as *const () as u64);
    reg!(r, "libSceErrorDialog", [sceErrorDialogInitialize, sceErrorDialogOpen, sceErrorDialogUpdateStatus, sceErrorDialogTerminate, sceErrorDialogClose]);
    reg!(r, "libScePsml_mfsr2", [scePsmlMfsr2Init, scePsmlMfsr2CreateContext]);
    reg!(r, "libSceNpWebApi2", [
        sceNpWebApi2PushEventUnregisterCallback, sceNpWebApi2PushEventStartPushContextCallback, sceNpWebApi2PushEventRegisterPushContextCallback,
        sceNpWebApi2PushEventDeleteFilter, sceNpWebApi2PushEventCreatePushContext, sceNpWebApi2GetHttpResponseHeaderValueLength,
        sceNpWebApi2AbortRequest, sceNpWebApi2GetHttpResponseHeaderValue,
    ]);
    reg!(r, "libSceNpUniversalDataSystem", [
        sceNpUniversalDataSystemEventPropertyObjectSetInt64, sceNpUniversalDataSystemEventPropertyObjectSetBool,
        sceNpUniversalDataSystemEventPropertyObjectSetFloat32,
        sceNpUniversalDataSystemDestroyContext, sceNpUniversalDataSystemTerminate, sceNpUniversalDataSystemAbortHandle,
    ]);
    reg!(r, "libSceVoiceChat", [
        sceVoiceChatRequestCreateGameSessionVoiceChatChannel, sceVoiceChatRequestRegisterSession, sceVoiceChatRequestDeleteGameSessionVoiceChatChannel,
        sceVoiceChatDeleteRequest, sceVoiceChatRequestDeletePlayerSessionVoiceChatChannel, sceVoiceChatRegisterMicEventHandler,
        sceVoiceChatRequestLeavePlayerSessionVoiceChatChannel, sceVoiceChatCreateRequest, sceVoiceChatRequestJoinPlayerSessionVoiceChatChannel,
        sceVoiceChatRequestLeaveGameSessionVoiceChatChannel, sceVoiceChatRegisterHandlers, sceVoiceChatRequestUnregisterSession,
        sceVoiceChatRequestCreatePlayerSessionVoiceChatChannel, sceVoiceChatRequestJoinGameSessionVoiceChatChannel, sceVoiceChatInitialize,
        sceVoiceChatTerminate, sceVoiceChatProcessEvent,
    ]);
    reg!(r, "libSceVoiceQoS", [sceVoiceQoSInit, sceVoiceQoSEnd]);
    r.func_nid("libSceHmd2", "c812oYs7Vsc", "Hmd2 c812oYs7Vsc", hmd2_first_call as *const () as usize as u64);
    r.func_nid("libSceDeviceService", "84fDxStrG44", "DeviceService 84fDxStrG44", device_service_84fdx as *const () as usize as u64);
    r.func_nid("libSceDeviceService", "9ddRUOV8Q5A", "DeviceService 9ddRUOV8Q5A", device_service_changes as *const () as usize as u64);
    r.func_nid("libSceDeviceService", "UNMEa+5lrUA", "DeviceService UNMEa+5lrUA", device_service_list as *const () as usize as u64);
    r.func_nid("libSceBluetoothHid", "tul3-GzejQc", "BluetoothHid tul3-GzejQc", bt_hid_start as *const () as usize as u64);
    r.func_nid("libSceBluetoothHid", "4Ypfo9RIwfM", "BluetoothHid 4Ypfo9RIwfM", bt_hid_callback as *const () as usize as u64);
    r.func_nid("libSceBluetoothHid", "4FUZ+c52d2k", "BluetoothHid 4FUZ+c52d2k", bt_hid_model as *const () as usize as u64);
    r.func_nid("libSceShare", "T64o-315wbg", "Share T64o-315wbg", share_setting as *const () as usize as u64);
    r.func_nid("libSceShare", "crFxyW3HdK0", "Share crFxyW3HdK0", share_state as *const () as usize as u64);
    r.func_nid("libSceSystemGesture", "1MMK0W-kMgA", "SystemGesture 1MMK0W-kMgA", gesture_recognizer_set as *const () as usize as u64);
    r.func_nid("libSceSystemGesture", "wPJGwI2RM2I", "SystemGesture wPJGwI2RM2I", gesture_frame as *const () as usize as u64);
    reg!(r, "libScePsml", [
        scePsmlMfsrInit, scePsmlMfsrGetSharedResourcesInitRequirement, scePsmlMfsrCreateSharedResources, scePsmlMfsrReleaseSharedResources,
        scePsmlMfsrGetContextBufferRequirement800M3_2, scePsmlMfsrCreateContext800M3_2, scePsmlMfsrReleaseContext,
        scePsmlMfsrGetDispatchMfsrPacketSizeInDwords, scePsmlMfsrGetDispatchMfsrPacket900, scePsmlMfsrGetMipmapBias,
        scePsmlMfsrRequestCapture, scePsmlMfsrIsCaptureInProgress, scePsmlMfsrSelectConfig,
    ]);
    reg!(r, "libSceRudp", [sceRudpCreateContext, sceRudpWrite, sceRudpInitiate, sceRudpBind, sceRudpSetOption, sceRudpGetContextStatus, sceRudpRead]);
    reg!(r, "libSceNpSessionSignaling", [
        sceNpSessionSignalingDestroyContext, sceNpSessionSignalingCreateContext2, sceNpSessionSignalingGetConnectionStatus,
        sceNpSessionSignalingActivateSession, sceNpSessionSignalingTerminate, sceNpSessionSignalingGetConnectionInfo,
        sceNpSessionSignalingDeactivate, sceNpSessionSignalingGetLocalNetInfo,
    ]);
}

#[cfg(test)]
mod tests {
    /// Every import the census found unserved now resolves, by name, to the NIDs titles use.
    #[test]
    fn census_imports_resolve() {
        let mut r = crate::hle::Registry::default();
        super::register(&mut r);
        // (_umtx_op, 04AjkP0jO9U, is the kernel's futex now: `kernel::sync`.)
        crate::hle::kernel::sync::register(&mut r);
        crate::hle::kernel::addrsync::register(&mut r);
        for (lib, nid) in [
            ("libScePsml", "3WVD91e12ZQ"), ("libSceVoiceChat", "spdS-hedavE"), ("libkernel", "04AjkP0jO9U"), ("libSceVideoOut", "HXzjK9yI30k"), ("libSceVideoOut", "kmSe30JTs+E"),
            ("libSceOpenPsId", "DLORcroUqbc"), ("libSceMsgDialog", "Lr8ovHH9l6A"), ("libScePngDec", "WC216DD3El4"), ("libSceRudp", "rZqWV3eXgOA"),
            ("libSceSsl", "Ab7+DH+gYyM"), ("libSceSsl", "UQ+3Qu7v3cA"), ("libSceSharePlay", "+MCXJlWdi+s"), ("libSceSharePlay", "FzQS6DREDfk"),
            ("libSceShare", "QNop2YAtIDE"), ("libSceErrorDialog", "M2ZF-ClLhgY"), ("libScePlayerInvitationDialog", "rKPTlHwGa4k"),
            ("libSceNpManager", "e-ZuhGEoeC4"), ("libSceNpManager", "P6piso307SE"), ("libSceNpUniversalDataSystem", "lbPlT4+QVcE"),
            ("libSceNetCtl", "0cBgduPRR+M"), ("libSceWebBrowserDialog", "FraP7debcdg"), ("libScePsml_mfsr2", "o+NM86gEwFE"),
            ("libkernel", "Hc4CaR6JBL0"), ("libkernel", "B2n8aDorSH4"), ("libkernel", "PZQhiiLXRFs"), ("libkernel", "q2y-wDIVWZA"),
            ("libSceHmd2", "c812oYs7Vsc"), ("libSceDeviceService", "84fDxStrG44"),
            ("libSceDeviceService", "9ddRUOV8Q5A"), ("libSceDeviceService", "UNMEa+5lrUA"), ("libSceBluetoothHid", "tul3-GzejQc"), ("libSceBluetoothHid", "4Ypfo9RIwfM"), ("libSceBluetoothHid", "4FUZ+c52d2k"), ("libSceShare", "T64o-315wbg"), ("libSceShare", "crFxyW3HdK0"), ("libSceSystemGesture", "1MMK0W-kMgA"), ("libSceSystemGesture", "wPJGwI2RM2I"),
        ] {
            assert!(r.lookup(lib, nid).is_some(), "{lib} {nid}");
        }
    }

    /// The VR headset's first call reports no device, so a title takes its flat-screen path.
    #[test]
    fn hmd2_reports_no_headset() {
        let mut block = [0u8; 16];
        assert_eq!(unsafe { super::hmd2_first_call(block.as_mut_ptr()) }, super::NO_DEVICE);
        assert_eq!(block, [0u8; 16], "nothing is written into the title's block");
    }

    /// The device service's start-up call is accepted.
    #[test]
    fn device_service_start_call_is_accepted() {
        assert_eq!(unsafe { super::device_service_84fdx(3, 0) }, 0);
    }

    /// Start-up calls get the answers their callers read as "nothing attached, nothing
    /// shared, no touch": success, and every count or state word they read written as 0.
    #[test]
    fn start_up_calls_report_nothing_attached() {
        unsafe {
            assert_eq!(super::device_service_changes(1), 0);
            let (mut count, mut other) = (7u32, 9u32);
            assert_eq!(super::device_service_list(0x7001, 0, 0, 0, 1, &mut count, &mut other, 0x70), 0);
            assert_eq!((count, other), (0, 0));
            assert_eq!(super::device_service_list(0x7001, 0, 0, 0, 1, std::ptr::null_mut(), std::ptr::null_mut(), 0x70), 0);
            assert_eq!(super::bt_hid_start(0, 0, 0x14), 0);
            assert_eq!(super::bt_hid_callback(0, 0, 0), 0);
            assert_eq!(super::bt_hid_model(0x44f, 0x1000), 0);
            assert_eq!(super::share_setting(0, 0, 0, 9), 0);
            let mut state = 0x3cu32;
            assert_eq!(super::share_state(&mut state), 0);
            assert_eq!(state, 0, "no sharing bits");
            assert_eq!(super::gesture_recognizer_set(1, 0), 0);
            assert_eq!(super::gesture_frame(1), 0);
        }
    }
}
