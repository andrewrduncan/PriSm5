//! TODO(census 15): real propagation (rooms, portals, materials) so propagated sound is heard.
//!
//! libSceAudioPropagation (PS5 acoustic ray tracing: rooms, portals, materials and sources whose
//! sound paths the library computes), as a console with no propagation result: every call
//! succeeds and writes nothing. The library's structures are not public, so outputs (memory
//! sizes, handles, ray and path counts) are left as the caller set them; with handles left 0,
//! the title's later calls name system 0, as on the lenient import path, which Astro Bot ran
//! with for minutes. Sources then render with no propagation applied.

use crate::hle::Registry;
use crate::{fixed, reg};

fixed! {
    sceAudioPropagationSystemQueryMemory => 0,
    sceAudioPropagationSystemCreate => 0,
    sceAudioPropagationSystemDestroy => 0,
    sceAudioPropagationSystemSetAttributes => 0,
    sceAudioPropagationSystemRegisterMaterial => 0,
    sceAudioPropagationSystemUnregisterMaterial => 0,
    sceAudioPropagationSystemSetRays => 0,
    sceAudioPropagationSystemGetRays => 0,
    sceAudioPropagationRoomCreate => 0,
    sceAudioPropagationRoomDestroy => 0,
    sceAudioPropagationPortalCreate => 0,
    sceAudioPropagationPortalDestroy => 0,
    sceAudioPropagationPortalSetAttributes => 0,
    sceAudioPropagationSourceCreate => 0,
    sceAudioPropagationSourceDestroy => 0,
    sceAudioPropagationSourceSetAttributes => 0,
    sceAudioPropagationSourceSetAudioPaths => 0,
    sceAudioPropagationSourceGetRays => 0,
    sceAudioPropagationSourceCalculateAudioPaths => 0,
    sceAudioPropagationSourceGetAudioPathCount => 0,
    sceAudioPropagationSourceGetAudioPath => 0,
    sceAudioPropagationSourceRender => 0,
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceAudioPropagation", [
        sceAudioPropagationSystemQueryMemory, sceAudioPropagationSystemCreate, sceAudioPropagationSystemDestroy,
        sceAudioPropagationSystemSetAttributes, sceAudioPropagationSystemRegisterMaterial,
        sceAudioPropagationSystemUnregisterMaterial, sceAudioPropagationSystemSetRays, sceAudioPropagationSystemGetRays,
        sceAudioPropagationRoomCreate, sceAudioPropagationRoomDestroy, sceAudioPropagationPortalCreate,
        sceAudioPropagationPortalDestroy, sceAudioPropagationPortalSetAttributes, sceAudioPropagationSourceCreate,
        sceAudioPropagationSourceDestroy, sceAudioPropagationSourceSetAttributes, sceAudioPropagationSourceSetAudioPaths,
        sceAudioPropagationSourceGetRays, sceAudioPropagationSourceCalculateAudioPaths,
        sceAudioPropagationSourceGetAudioPathCount, sceAudioPropagationSourceGetAudioPath, sceAudioPropagationSourceRender,
    ]);
}
