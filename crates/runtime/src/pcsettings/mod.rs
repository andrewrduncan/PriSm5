//! The port's settings: translation variables our layer applies to how the game runs (render
//! and output size, upscaler, sharpness, window mode, HUD size, frame generation, and the game's
//! own render values through `convar`), kept in local-data/pcsettings.txt (`store`). The catalog
//! here (`items`, `graphics_items`, `game_items`: each setting's name, choices and default) is
//! what the window's Settings (Advanced Settings) and the setup app offer.
//!
//! The port adds no content to the game (the policy of 2026-12-10): until then it built a PC tab
//! into the title's own SETTINGS screen from edited copies of its UI files, answered the title's
//! lookups of its keys, added a trophy pop-up to its HUD, an Exit Game item to its title menu,
//! keyboard and Xbox glyphs to its prompts and wide-screen layouts to its UI files (removed in
//! the commit that adds this note; the history has them).

pub mod convar;
pub mod saves;
pub mod store;

/// A setting's key in the store: FNV-1a over the name in upper case (the title's own hash of a
/// setting name, eboot+0xdd45d0, which the store kept when it answered the title's lookups).
pub fn setting_hash(name: &str) -> u32 {
    name.to_ascii_uppercase().bytes().fold(0x811c_9dc5u32, |h, b| (h ^ b as u32).wrapping_mul(0x0100_0193))
}

/// A setting the port offers.
pub struct Item {
    /// `Setting_PC_<id>` is its key in pcsettings.txt.
    pub id: String,
    pub label: String,
    pub tooltip: String,
    pub kind: ItemKind,
}

pub enum ItemKind {
    /// Off and On (the title's own `BOOL_OFF` and `BOOL_ON` text, in every language), an int
    /// setting of 0 or 1: the title's choice item, whose value shows from the first frame.
    Toggle(bool),
    /// Options and the default's index.
    Choice(Vec<String>, u32),
    Slider { min: f32, max: f32, default: f32 },
    /// The audio output device: the system's default, then Windows' active devices (live).
    AudioDevice,
    /// The monitor (0), fullscreen resolution (1) or refresh rate (2): lists made at the start
    /// (`crate::display`; live, kept in display.txt).
    Display(u8),
    /// Anti-Aliasing: the title's TAA, Off, then the upscalers ready in this session (`aa_list`;
    /// the choice kept by its code, `AA_*`).
    AntiAliasing,
}

impl Item {
    pub fn key(&self) -> String {
        format!("Setting_PC_{}", self.id)
    }
    /// The options' labels, in value order (none for a slider).
    pub fn options(&self) -> Vec<String> {
        match &self.kind {
            ItemKind::Toggle(_) => vec!["Off".into(), "On".into()],
            ItemKind::Choice(opts, _) => opts.clone(),
            ItemKind::Slider { .. } => Vec::new(),
            ItemKind::AudioDevice => std::iter::once("System Default".to_string()).chain(crate::audio::output_devices().iter().map(|(_, name)| name.clone())).collect(),
            ItemKind::AntiAliasing => aa_list().iter().map(|(_, o)| o.to_string()).collect(),
            ItemKind::Display(k) => match k {
                0 => crate::display::monitor_options(),
                1 => crate::display::resolution_options(),
                _ => crate::display::refresh_options(),
            },
        }
    }
    fn def(&self) -> store::Def {
        let (kind, default, live) = match &self.kind {
            ItemKind::Toggle(on) => (store::Kind::Int, *on as u32, None),
            ItemKind::Choice(_, d) => (store::Kind::Int, *d, None),
            ItemKind::Slider { default, .. } => (store::Kind::Float, default.to_bits(), None),
            ItemKind::AudioDevice => (store::Kind::Int, 0, Some(store::Live::AudioDevice)),
            ItemKind::Display(k) => (store::Kind::Int, 0, Some(store::Live::Display(*k))),
            ItemKind::AntiAliasing => (store::Kind::Int, AA_TAA, Some(store::Live::AntiAliasing)),
        };
        store::Def { name: self.key(), kind, default, live }
    }
}

/// The Render Scale choice's percentages (of the window's or screen's resolution), its options
/// 1-9; option 0, the default, is the title's own render size (the Visual Mode's).
pub const RENDER_SCALES: [u32; 9] = [50, 60, 67, 75, 85, 100, 125, 150, 200];

/// The Upscaling modes' factors, the screen's size over the render size per side, x100 (the
/// vendors' own: Native AA 1, Quality 1.5, Balanced 1.72, Performance 2, Ultra Performance 3).
pub const UPSCALE_FACTORS: [u32; 5] = [100, 150, 172, 200, 300];

/// The PC tab's items, in order (each one works: what it changes is in `apply`). The tab shows
/// 11 rows (rows past them are reached but never drawn: the four list openers were, 2026-11-13):
/// these 7, then the openers of the Graphics & Display, Controls, Sound & Saves, Key Bindings
/// and Controller Bindings lists. (Upscaling took Motion Blur Fix's row, 2026-11-26 evening:
/// that one is in the Graphics & Display list now.)
pub fn items() -> Vec<Item> {
    let s = |v: &str| v.to_string();
    vec![
        Item {
            id: s("WindowMode"),
            label: s("Window Mode"),
            tooltip: s("A window or fullscreen. F11, Alt+Enter, Ctrl+F or Cmd+F on a Mac switch too."),
            kind: ItemKind::Choice(vec![s("Windowed"), s("Borderless Fullscreen"), s("Fullscreen")], 0),
        },
        Item {
            id: s("Resolution"),
            label: s("Resolution"),
            tooltip: s("The screen's resolution in Fullscreen mode."),
            kind: ItemKind::Display(1),
        },
        Item {
            id: s("RenderScale"),
            label: s("Render Scale"),
            tooltip: s("Lower runs faster, higher looks sharper. With an upscaler (DLSS, FSR, XeSS or MetalFX), Upscaling sets it instead."),
            kind: ItemKind::Choice(std::iter::once(s("Visual Mode")).chain(RENDER_SCALES.iter().map(|p| format!("{p}%"))).collect(), 0),
        },
        Item {
            id: s("AntiAliasing"),
            label: s("Anti-Aliasing / Upscaler"),
            tooltip: s("The game's TAA, or an upscaler in its place: DLSS, FSR or XeSS on Windows, MetalFX on a Mac."),
            kind: ItemKind::AntiAliasing,
        },
        Item {
            id: s("UpscaleMode"),
            label: s("Upscaling"),
            tooltip: s("How far below the screen's resolution the upscaler renders. Performance runs faster, Quality looks sharper."),
            kind: ItemKind::Choice(vec![s("Native AA"), s("Quality"), s("Balanced"), s("Performance"), s("Ultra Performance")], 1),
        },
        Item {
            id: s("FrameRateLimit"),
            label: s("Frame Rate Limit"),
            tooltip: s("60 FPS is the original. Uncapped shows frames as soon as they are ready. Automatic keeps 60 where this computer holds it and 30 where it does not, for even pacing."),
            kind: ItemKind::Choice(vec![s("30 FPS"), s("60 FPS"), s("Uncapped"), s("Automatic")], 1),
        },
    ]
}

/// Sharpness's amounts per option (the presenter's pass; 0 off, as the original).
pub const SHARPNESS: [f32; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

/// Shadow Distance's caps per option on the sun shadows' reach (`sunShadowMaxDistance`, in the
/// title's units, metres; `None`: the title's own, 250 in World 1-1 with its last cascade ending
/// at 100). At a heavy Castlewall view 60 runs x1.03, 40 x1.08 and 25 x1.11 (FINDINGS.md
/// 2026-11-17 late night): the static items' draws into the cascades are the largest block of
/// commands there.
pub const SHADOW_REACH: [Option<f32>; 4] = [None, Some(60.0), Some(40.0), Some(25.0)];

/// The Graphics & Display list's items (a scrolling list opened from the PC tab: `GRAPHICS_LIST`).
pub fn graphics_items() -> Vec<Item> {
    let s = |v: &str| v.to_string();
    let toggle = |id: &str, label: &str, tooltip: &str, on| Item { id: s(id), label: s(label), tooltip: s(tooltip), kind: ItemKind::Toggle(on) };
    let items = vec![
        Item {
            id: s("GeometryDetail"),
            label: s("Geometry Detail"),
            tooltip: s("How finely stone and walls are shaped. Higher costs more."),
            kind: ItemKind::Choice(vec![s("Visual Mode"), s("Low"), s("Standard"), s("High"), s("Very High"), s("Ultra")], 0),
        },
        Item {
            id: s("ShadowDistance"),
            label: s("Shadow Distance"),
            tooltip: s("How far the sun's shadows reach. Shorter runs faster."),
            kind: ItemKind::Choice(vec![s("Full"), s("60 m"), s("40 m"), s("25 m")], 0),
        },
        Item {
            id: s("TextureFiltering"),
            label: s("Texture Filtering"),
            tooltip: s("Sharper textures at an angle."),
            kind: ItemKind::Choice(vec![s("As Original"), s("8x Anisotropic"), s("16x Anisotropic")], 0),
        },
        Item {
            id: s("TextureMemory"),
            label: s("Texture Memory"),
            // (`gpu::images::MIP_DROP`: large textures made without their first one or two
            // levels, which then never draw sharper than the next. Textures loaded after a change.)
            tooltip: s("Less memory for large textures, for computers with 16 GB of memory. Reduced (about 1.6 GB less) and Low (about 2 GB less) draw them a little softer up close and cost up to about 1 fps. Applies to textures loaded from now on."),
            kind: ItemKind::Choice(vec![s("Full"), s("Reduced"), s("Low")], 0),
        },
        Item {
            id: s("Sharpness"),
            label: s("Sharpening"),
            tooltip: s("Sharpens the image. Off is the original."),
            kind: ItemKind::Choice(vec![s("Off"), s("25%"), s("50%"), s("75%"), s("100%")], 0),
        },
        #[cfg(windows)]
        Item {
            id: s("FrameGeneration"),
            label: s("Frame Generation"),
            tooltip: s("Shows generated frames between the game's on RTX 40 and 50 cards. 3x and 4x need an RTX 50."),
            kind: ItemKind::Choice(vec![s("Off"), s("2x"), s("3x"), s("4x")], 0),
        },
        Item {
            id: s("MouseMotionBlur"),
            label: s("Motion Blur Fix"),
            // (Named by what each gives: "Off" read as no blur and gave the game's full blur to a
            // player who saw every camera move smear, issue #6, 2026-11-25. The values stay.)
            tooltip: s("No Blur keeps plants sharp while the camera moves. Game's Blur uses the game's Motion Blur."),
            kind: ItemKind::Choice(vec![s("Game's Blur"), s("Reduced Blur"), s("No Blur")], 2),
        },
        toggle("Bloom", "Bloom", "The glow around bright lights.", true),
        toggle("Vignette", "Vignette", "The darkening toward the image's edges.", true),
        #[cfg(all(unix, not(gpu_metal)))]
        Item {
            id: s("FrameGeneration"),
            label: s("Frame Generation (Experimental)"),
            tooltip: s("FSR3 inserts an intermediate frame at native resolution. Adds latency. Requires the optional Linux FSR3 library and a restart after installing it."),
            kind: ItemKind::Choice(vec![s("Off"), s("FSR3 2x")], 0),
        },
        #[cfg(gpu_metal)]
        Item {
            id: s("FrameGeneration"),
            label: s("Frame Generation"),
            tooltip: s("MetalFX inserts an interpolated frame between the game's frames: about twice the frames on screen for about a tenth of the game's frame rate. Controls respond at the game's own rate."),
            kind: ItemKind::Choice(vec![s("Off"), s("MetalFX 2x")], FG_DEFAULT),
        },
        #[cfg(windows)]
        Item {
            id: s("HdrOutput"),
            label: s("HDR"),
            tooltip: s("HDR when Windows' HDR is on. Display Adjustment sets its brightness."),
            kind: ItemKind::Choice(vec![s("Automatic"), s("Off")], 0),
        },
        Item {
            id: s("AspectRatio"),
            label: s("Aspect Ratio"),
            tooltip: s("The picture's shape, from the next start."),
            kind: ItemKind::Choice(vec![s("Automatic"), s("16:9"), s("16:10")], 1),
        },
        Item {
            id: s("Monitor"),
            label: s("Monitor"),
            tooltip: s("The monitor the game shows on."),
            kind: ItemKind::Display(0),
        },
        Item {
            id: s("RefreshRate"),
            label: s("Refresh Rate"),
            tooltip: s("The screen's refresh rate in Fullscreen mode (Automatic keeps motion even)."),
            kind: ItemKind::Display(2),
        },
        Item {
            id: s("PerfOverlay"),
            label: s("Performance Overlay"),
            // (Players' suggestion of 2026-11-26 evening: `crate::perfhud`.)
            tooltip: s("Shows the frame rate and the PC's load in the bottom-right corner."),
            kind: ItemKind::Choice(vec![s("Off"), s("Frame Rate"), s("Full")], 0),
        },
    ];
    // (Frame Generation only where the game has it: `framegen::enabled`, not in 0.1.10.)
    // (Linux keeps its own FSR3 row, `crate::gpu::framegen`; the filter is for the Streamline one.)
    #[cfg(windows)]
    return items.into_iter().filter(|i| i.id != "FrameGeneration" || crate::gpu::upscale::framegen::enabled()).collect();
    #[cfg(not(windows))]
    items
}

/// The window's Advanced Settings panel (`crate::panel`): the catalog's settings it offers, in
/// its order (the owner's list of 2026-12-10: the frame rate limit, the render size, the output,
/// the upscaler and its mode, sharpening). The game's own settings and the key and button
/// bindings are not in it. `panel_items` takes these from the catalog and keeps those this
/// platform has (`panel_offers`).
pub const PANEL_IDS: [&str; 10] = ["FrameRateLimit", "RenderScale", "WindowMode", "Monitor", "Resolution", "RefreshRate", "AntiAliasing", "UpscaleMode", "Sharpness", "TextureMemory"];

/// The platforms the panel tells apart.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Platform {
    Windows,
    Linux,
    MacOS,
}

impl Platform {
    pub const fn this() -> Self {
        if cfg!(windows) {
            Platform::Windows
        } else if cfg!(target_os = "macos") {
            Platform::MacOS
        } else {
            Platform::Linux
        }
    }
}

/// What this session has that the panel's choices depend on: an upscaler ready beyond the
/// game's TAA (DLSS, FSR, XeSS or MetalFX) and the monitor's lists (Windows' exclusive mode).
#[derive(Clone, Copy, Debug)]
pub struct PanelHost {
    pub platform: Platform,
    pub upscaler: bool,
}

impl PanelHost {
    pub fn now() -> Self {
        PanelHost { platform: Platform::this(), upscaler: aa_list().iter().any(|(c, _)| *c >= AA_DLSS) }
    }
}

/// Whether the panel offers the setting `id` of options `options` on `host`: the monitor,
/// fullscreen resolution and refresh rate only on Windows (the only window with an exclusive
/// mode and a monitor choice) and only with more than one choice; the Upscaling mode only with
/// an upscaler ready (Linux has none yet).
pub fn panel_offers(id: &str, options: usize, host: PanelHost) -> bool {
    match id {
        "Monitor" | "Resolution" | "RefreshRate" => host.platform == Platform::Windows && options > 1,
        "UpscaleMode" => host.upscaler,
        _ => true,
    }
}

/// How many of a setting's options (a prefix) the panel offers on `platform`: Linux's window
/// has windowed and borderless fullscreen, not Windows' exclusive mode; macOS has all three
/// (borderless: fullscreen in its own Space; Fullscreen: the display taken directly, no Space:
/// `platform::unix::window::set_window_mode`).
pub fn panel_option_count(id: &str, options: usize, platform: Platform) -> usize {
    match (id, platform) {
        ("WindowMode", Platform::Linux) => options.min(2),
        _ => options,
    }
}

/// The panel's settings on this platform, in `PANEL_IDS` order, from the catalog.
pub fn panel_items() -> Vec<Item> {
    let host = PanelHost::now();
    let mut all: Vec<Item> = items().into_iter().chain(graphics_items()).collect();
    PANEL_IDS
        .iter()
        .filter_map(|id| {
            let item = all.swap_remove(all.iter().position(|i| i.id == *id)?);
            let n = item.options().len();
            (matches!(item.kind, ItemKind::Slider { .. }) || panel_offers(id, n, host)).then_some(item)
        })
        .collect()
}

/// Geometry Detail's tessellation per option (density, fade-out start, smallest edge): None for
/// the Visual Mode's own; Low as the title's PS4 Pro config (misc/renderconfig_ps4_neo.txt),
/// Standard to Very High as its PS5 modes', Ultra beyond them.
pub const GEOMETRY_DETAIL: [Option<(f32, f32, f32)>; 6] =
    [None, Some((5.0, 9.0, 0.05)), Some((8.0, 12.0, 0.04)), Some((13.0, 13.0, 0.04)), Some((18.0, 15.0, 0.02)), Some((24.0, 18.0, 0.015))];

/// The Controls, Sound & Saves list's items (`GAME_LIST`).
pub fn game_items() -> Vec<Item> {
    let s = |v: &str| v.to_string();
    let toggle = |id: &str, label: &str, tooltip: &str, on| Item { id: s(id), label: s(label), tooltip: s(tooltip), kind: ItemKind::Toggle(on) };
    vec![
        Item {
            id: s("UiSize"),
            label: s("Menu & HUD Size"),
            tooltip: s("The size of menus and the HUD. The native AMD backend always uses 100%."),
            kind: ItemKind::Choice(UI_SIZES.iter().map(|p| format!("{p}%")).collect(), 0),
        },
        Item {
            id: s("HudMargin"),
            label: s("HUD Margin"),
            tooltip: s("Moves the HUD in from the screen's edges."),
            kind: ItemKind::Choice(vec![s("None"), s("5%"), s("10%"), s("15%"), s("20%")], 0),
        },
        Item {
            id: s("HudArea"),
            label: s("HUD Area"),
            tooltip: s("Keeps the HUD in the middle of a wide screen, from the next start."),
            kind: ItemKind::Choice(vec![s("Full Width"), s("16:9"), s("21:9")], 0),
        },
        Item {
            id: s("AudioOutput"),
            label: s("Audio Output"),
            tooltip: s("Headphones, speakers, surround or spatial sound."),
            kind: ItemKind::Choice(vec![s("Automatic"), s("Headphones"), s("Stereo Speakers"), s("5.1 Surround"), s("7.1 Surround"), s("Windows Sonic / Atmos")], 0),
        },
        Item {
            id: s("AudioDevice"),
            label: s("Audio Device"),
            tooltip: s("The device the sound plays on."),
            kind: ItemKind::AudioDevice,
        },
        toggle("PadSpeaker", "Pad Speaker", "Plays the controller speaker's sounds with the game's.", false),
        toggle("SkipIntro", "Skip Intro Logos", "Skips the logos when the game starts.", false),
        // (Issue #29: every release holds the text of 25 languages and offers its region's list:
        // `region_param`.)
        Item {
            id: s("LanguageRegion"),
            label: s("Language Region"),
            tooltip: s("Picks the language list of Settings > Language, from the next start. Asia has Thai, Korean and Chinese."),
            kind: ItemKind::Choice(vec![s("Game's Own"), s("Americas"), s("Europe"), s("Japan"), s("Asia")], 0),
        },
        Item {
            id: s("SaveFolder"),
            label: s("Save Folder"),
            tooltip: s("Where the game keeps its saves, from the next start."),
            kind: ItemKind::Choice(saves::FOLDERS.iter().map(|f| s(f)).collect(), 0),
        },
        Item {
            id: s("ImportSaves"),
            label: s("Import PS5 Saves"),
            tooltip: s("Imports the saves put in the PS5 Saves folder at the next start."),
            kind: ItemKind::Choice(vec![s("No"), s("At Next Start")], 0),
        },
    ]
}


/// Applies the PC settings to the title (its console variables, while the game runs) and to
/// the port; at start and after every change. Settings at their defaults leave the title's own.
pub fn apply() {
    let get = |id: &str| store::value(&format!("Setting_PC_{id}"));
    let aniso = match get("TextureFiltering") {
        Some(1) => 8,
        Some(2) => 16,
        _ => 0,
    };
    crate::gpu::images::ANISO.store(aniso, std::sync::atomic::Ordering::Relaxed);
    // Texture Memory: Full, Reduced (large textures without their first level), Low (two).
    crate::gpu::images::MIP_DROP.store(get("TextureMemory").unwrap_or(0).min(2), std::sync::atomic::Ordering::Relaxed);
    // Sharpening: the presenter's pass (amount x2: 1.00 moves a pixel twice its difference
    // from its neighbours' mean, within their range).
    let sharpen = SHARPNESS.get(get("Sharpness").unwrap_or(0) as usize).copied().unwrap_or(0.0);
    crate::gpu::present::SHARPEN.store((sharpen * 2.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
    MOUSE_BLUR.store(get("MouseMotionBlur").unwrap_or(2).min(2) as u8, std::sync::atomic::Ordering::Relaxed);
    crate::perfhud::set_mode(get("PerfOverlay").unwrap_or(0).min(2) as u8);
    let geo = GEOMETRY_DETAIL.get(get("GeometryDetail").unwrap_or(0) as usize).copied().flatten();
    convar::want("r_tessellationDensity", geo.map(|g| convar::float(g.0)));
    convar::want("r_tessellationFadeOutStart", geo.map(|g| convar::float(g.1)));
    convar::want("r_tessellationSmallestEdgeLength", geo.map(|g| convar::float(g.2)));
    convar::want_capped("sunShadowMaxDistance", SHADOW_REACH.get(get("ShadowDistance").unwrap_or(0) as usize).copied().flatten());
    // Anti-Aliasing by its code: the title's TAA, Off (r_aaMethod: EAAMethods::Off 0, TAA 1), or
    // an upscaler in the TAA's place (the TAA stays on: its dispatch is what they replace, its
    // jitter what they need). The upscaler stays chosen while it is not ready yet: these settings
    // are first applied at the start, before the device that readies XeSS and FSR, and DLSS on a
    // thread of its own a second or so after it; the title's TAA runs until then, and for good if
    // it never is (`upscale::active`). Until 0.1.6 a code whose upscaler was not ready fell back to
    // the TAA here, which at the start it always was: a saved DLSS, FSR or XeSS never took effect
    // after a restart, while the menu still showed it (players' "DLSS not working", 2026-11-25).
    let aa = store::raw_value("Setting_PC_AntiAliasing").unwrap_or(AA_TAA);
    // Frame generation interpolates from the TAA pass's depth, motion vectors and camera: with
    // the TAA off it has no inputs and stops (a player's session, 2026-11-25: Anti-Aliasing Off
    // mid-game, and every frame after it real only). While it is on, Off keeps the TAA.
    #[cfg(unix)]
    let fg = crate::gpu::framegen::wanted(get("FrameGeneration").unwrap_or(FG_DEFAULT));
    #[cfg(not(unix))]
    let fg = false;
    if aa == AA_OFF && fg {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::info!("pc settings: Anti-Aliasing Off keeps the title's TAA while Frame Generation is on (its inputs are the TAA's)");
        }
    }
    convar::want("r_aaMethod", (aa == AA_OFF && !fg).then_some(0));
    // (`DS_UPSCALER` decides in development runs.)
    if std::env::var_os("DS_UPSCALER").is_none() { crate::gpu::upscale::set_choice(match aa {
        AA_DLSS => "dlss",
        AA_FSR => "fsr",
        AA_XESS => "xess",
        AA_METALFX => "metalfx",
        _ => "off",
    }); }
    convar::want("r_bloomEnable", (get("Bloom") == Some(0)).then_some(0));
    let vignette_off = get("Vignette") == Some(0);
    convar::want("r_vignetteOverrideEnable", vignette_off.then_some(1));
    convar::want("r_vignetteScale", vignette_off.then(|| convar::float(0.0)));
    crate::hle::libs::audio2::OUTPUT_CHOICE.store(get("AudioOutput").unwrap_or(0).min(5), std::sync::atomic::Ordering::Relaxed);
    crate::hle::libs::audio2::PAD_SPEAKER.store(get("PadSpeaker") == Some(1), std::sync::atomic::Ordering::Relaxed);
    // Frame Rate Limit: 0 30 FPS (`tune frame_cap` 30), 1 60 FPS (the original's: the title
    // flips at every 59.94 Hz vblank), 2 Uncapped (`tune uncapped`), 3 Automatic (60 or 30 as
    // the machine holds it: `framecap`, which sets `tune frame_cap`). Set when it changes (at
    // start only away from the default), and as defaults: DS_FRAME_CAP and DS_UNCAPPED, and
    // scripts' `tune` lines, still decide where they are given.
    static FRAME_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
    #[cfg(unix)]
    crate::gpu::framegen::set_choice(get("FrameGeneration").unwrap_or(FG_DEFAULT));
    let limit = get("FrameRateLimit").unwrap_or(1).min(3);
    let was = FRAME_LIMIT.swap(limit, std::sync::atomic::Ordering::Relaxed);
    if was != limit && !(was == u32::MAX && limit == 1) {
        crate::gpu::tune::set_default("uncapped", (limit == 2) as u64);
        if limit == 3 {
            crate::framecap::set_auto(true);
        } else {
            crate::framecap::set_auto(false);
            crate::gpu::tune::set_default("frame_cap", if limit == 0 { 30 } else { 0 });
        }
        crate::info!("pc settings: Frame Rate Limit {}", ["30 FPS", "60 FPS", "Uncapped", "Automatic"][limit as usize]);
        // (In exclusive fullscreen at the Automatic refresh rate the mode follows the limit:
        // a whole multiple of 60 Hz while limited, the highest rate uncapped: `display`.)
        let uncapped_changed = if was == u32::MAX { limit == 2 } else { (was == 2) != (limit == 2) };
        if uncapped_changed && crate::gpu::window::window_mode() == 2 {
            crate::gpu::window::reapply_mode();
        }
    }
    UI_SIZE.store(UI_SIZES.get(get("UiSize").unwrap_or(0) as usize).copied().unwrap_or(100), std::sync::atomic::Ordering::Relaxed);
    // Option 0: the title's own render size (0); 1-9 the percentages.
    let scale = get("RenderScale").unwrap_or(0).checked_sub(1).and_then(|i| RENDER_SCALES.get(i as usize).copied()).unwrap_or(0);
    crate::dispmode::SCALE_PCT.store(scale, std::sync::atomic::Ordering::Relaxed);
    // While DLSS, FSR or XeSS replaces the TAA, the Upscaling mode sets the render size instead:
    // the screen's over the mode's factor, the upscaler's output at the screen's (`dispmode::tick`).
    // Until 2026-11-26 evening only Render Scale set it, by default the title's 1440 lines: at a
    // 1440p or 1080p screen the upscalers only anti-aliased, at a cost (players' "DLSS gives no
    // frames").
    let factor = UPSCALE_FACTORS.get(get("UpscaleMode").unwrap_or(1) as usize).copied().unwrap_or(150);
    crate::dispmode::UPSCALE_FACTOR.store(factor, std::sync::atomic::Ordering::Relaxed);
    // Frame Generation (`upscale::framegen`): Off or the multiplier (the card's largest at most).
    if crate::gpu::upscale::framegen::enabled() {
        crate::gpu::upscale::framegen::set_player_choice(get("FrameGeneration").unwrap_or(0) + 1);
    }
    // The window: applied when it changes (the window opens with it, `window_mode`).
    // `DS_FULLSCREEN` (0, 1 or 2; test runs) holds over the setting for the whole run, not only
    // at the window's opening: until 2026-12-01 the first application here turned a test's
    // window (`DS_FULLSCREEN=0`) into the dev settings' exclusive fullscreen on the user's screen.
    // `PRISM5_START_FULLSCREEN` (PriSm5 OS's Start games fullscreen) only chooses the mode the
    // game opens in: a fullscreen one (the player's own fullscreen kind, else borderless) or the
    // window. It becomes the setting, so the panel shows it and the player changes it as ever.
    // (Until 2026-12-18 PriSm5 OS gave DS_FULLSCREEN, which held, and Window Mode did nothing.)
    static WINDOW_MODE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
    let forced = std::env::var("DS_FULLSCREEN").ok().and_then(|v| v.trim().parse::<u32>().ok());
    if forced.is_none() && WINDOW_MODE.load(std::sync::atomic::Ordering::Relaxed) == u32::MAX {
        if let Some(start) = std::env::var("PRISM5_START_FULLSCREEN").ok().map(|v| v.trim() == "1") {
            let own = get("WindowMode").unwrap_or(0);
            let m = start_mode(start, own);
            if m != own {
                let _ = store::set_by_name("Setting_PC_WindowMode", &m.to_string());
            }
        }
    }
    if let Some(m) = forced.or_else(|| get("WindowMode")) {
        if WINDOW_MODE.swap(m, std::sync::atomic::Ordering::Relaxed) != m {
            crate::gpu::window::set_window_mode(m.min(2));
        }
    }
}

/// Motion Blur Fix (`MouseMotionBlur`): 0 Game's Blur (the game's own Motion Blur; "Off" until
/// 2026-11-25), 1 Reduced Blur (MOUSE_BLUR_REDUCED of it), 2 No Blur ("On" until then; no motion
/// blur: the default; at the game's default a mouse
/// turn of 1,500 counts a second kept 10% of a still frame's detail, a tenth of the blur 49%,
/// none 54%; at 4,000 a second 9%, 16% and 63%: FINDINGS.md 2026-11-07). With every device since
/// 2026-11-13 night (the user: on by default with a controller too; mouse and keyboard only before).
pub static MOUSE_BLUR: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
/// Reduced Blur: the share of the game's Motion Blur kept.
pub const MOUSE_BLUR_REDUCED: f32 = 0.1;

/// Each flip (the vblank thread, before `convar::tick`): the game's motion blur scaled by the
/// Motion Blur Fix, whatever the device in use.
pub fn mouse_blur_tick() {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    // (Demon's Souls' `r_motionBlurAmount`: nothing to scale in another game.)
    if !crate::game::is_demons_souls() {
        return;
    }
    static LAST: AtomicU8 = AtomicU8::new(u8::MAX);
    let state = MOUSE_BLUR.load(Relaxed);
    if LAST.swap(state, Relaxed) == state {
        return;
    }
    let factor = match state {
        1 => Some(MOUSE_BLUR_REDUCED),
        2 => Some(0.0),
        _ => None,
    };
    convar::want_scaled("r_motionBlurAmount", factor);
    crate::info!(
        "pc settings: motion blur {} (Motion Blur Fix)",
        match state {
            1 => "reduced",
            2 => "off",
            _ => "as the game's setting",
        }
    );
}

/// The window mode the window opens with (the PC tab's; `None`: the window's own default).
/// Anti-Aliasing codes (what pcsettings.txt keeps).
pub const AA_TAA: u32 = 0;
pub const AA_OFF: u32 = 1;
pub const AA_DLSS: u32 = 2;
pub const AA_FSR: u32 = 3;
pub const AA_XESS: u32 = 4;
/// MetalFX's temporal upscaler (Macs; `gpu::upscale` on Metal).
pub const AA_METALFX: u32 = 5;

/// The Anti-Aliasing list of this session: TAA, Off, then each upscaler ready when the menu is
/// first made (codes and labels).
pub fn aa_list() -> &'static [(u32, &'static str)] {
    static L: std::sync::OnceLock<Vec<(u32, &'static str)>> = std::sync::OnceLock::new();
    L.get_or_init(|| {
        let mut v = vec![(AA_TAA, "TAA"), (AA_OFF, "Off")];
        for (code, name, label) in [(AA_DLSS, "dlss", "DLSS"), (AA_FSR, "fsr", "FSR"), (AA_XESS, "xess", "XeSS"), (AA_METALFX, "metalfx", "MetalFX")] {
            if crate::gpu::upscale::offered(name) {
                v.push((code, label));
            }
        }
        crate::info!("pc settings: Anti-Aliasing offers {}", v.iter().map(|(_, l)| *l).collect::<Vec<_>>().join(", "));
        v
    })
}

/// HDR output allowed (the PC tab's HDR: Automatic): the title is told the output is HDR while
/// Windows' HDR is on for the window's monitor.
pub fn hdr_allowed() -> bool {
    store::value("Setting_PC_HdrOutput").unwrap_or(0) == 0
}

/// The menu and HUD size factor (the PC tab's Menu & HUD Size; 1.0: the original's).
pub fn ui_size() -> f32 {
    // Settings load before Linux chooses the backend. Resolve at use time so
    // auto falling back to Vulkan still honours the saved preference.
    effective_ui_size(UI_SIZE.load(std::sync::atomic::Ordering::Relaxed), crate::gpu::backend::native())
}

fn effective_ui_size(percent: u32, native: bool) -> f32 {
    // Native runs the guest composite with its original UI layer. There is
    // no replacement layer to blit, and scaling scanout would shrink the scene too.
    if native { 1.0 } else { percent as f32 / 100.0 }
}

#[test]
fn native_keeps_the_original_ui_layer_for_every_saved_size() {
    for (percent, scale) in UI_SIZES.into_iter().zip([1.0, 0.9, 0.8, 0.7]) {
        assert_eq!(effective_ui_size(percent, true), 1.0);
        assert_eq!(effective_ui_size(percent, false), scale);
    }
}

/// Menu & HUD Size's percentages (option 0 the original's).
pub const UI_SIZES: [u32; 4] = [100, 90, 80, 70];

/// The size now, in percent (`apply`; read per frame by `gpu::uiscale`).
static UI_SIZE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(100);

/// The display safe area for the PC tab's HUD Margin (None: the whole screen).
pub fn safe_area() -> Option<f32> {
    let v = store::raw_value("Setting_PC_HudMargin")?;
    HUD_MARGINS.get(v as usize).copied().filter(|r| *r < 1.0)
}

/// HUD Margin's safe-area ratios (the title draws its HUD inside that part of the screen).
pub const HUD_MARGINS: [f32; 5] = [1.0, 0.95, 0.9, 0.85, 0.8];

/// HUD Area's shapes (issue #33): the whole width, 16:9, 21:9 (the Aspect Ratio option's 21:9).
pub const HUD_AREAS: [f32; 3] = [0.0, 16.0 / 9.0, 64.0 / 27.0];

/// The share of the output's width the HUD keeps to (HUD Area, read when the HUD file loads);
/// None when it has the whole width (Full Width, or an output no wider than the area).
fn hud_area_fraction() -> Option<f32> {
    let a = *HUD_AREAS.get(store::value("Setting_PC_HudArea").unwrap_or(0) as usize)?;
    let (w, h) = crate::dispmode::output_size();
    let k = a / (w as f32 / h as f32);
    (a > 0.0 && k < 0.99).then_some(k)
}

/// The region value the game reads as `userDefinedParam1` once at boot (its release's own from
/// param.json, `own`: 2 in the European release), which picks the language list of its Language
/// settings (issue #29, each value's list read in its menu on 2026-12-01): 1 English, French,
/// Portuguese (Brazil), Spanish (Latin America); 2 English (UK) and 14 European languages and
/// Arabic; 3 English (UK), Japanese; 4 English (UK), Thai, Korean, Simplified and Traditional
/// Chinese. The PC tab's Language Region chooses one (Game's Own: the release's).
/// `DS_APP_PARAM1=<n>` (a test) answers n.
pub fn region_param(own: i32) -> i32 {
    if let Some(v) = std::env::var("DS_APP_PARAM1").ok().and_then(|v| v.trim().parse::<i32>().ok()) {
        return v;
    }
    match store::value("Setting_PC_LanguageRegion") {
        Some(v @ 1..=4) => v as i32,
        _ => own,
    }
}

/// The mode a game opens in when PriSm5 OS says fullscreen or not (`start`): the player's
/// own fullscreen kind (borderless or exclusive), else borderless; or the window.
fn start_mode(start: bool, own: u32) -> u32 {
    match (start, own) {
        (false, _) => 0,
        (true, 1 | 2) => own,
        (true, _) => 1,
    }
}

/// The PC tab's Window Mode (0 windowed, 1 borderless, 2 exclusive fullscreen).
pub fn window_mode() -> Option<u32> {
    store::value("Setting_PC_WindowMode")
}

/// Tests (`pcstate`): each PC setting's stored value and what is in effect, then the title's
/// console variables.
pub fn state_report() {
    use std::sync::atomic::Ordering::Relaxed;
    let v = |id: &str| store::value(&format!("Setting_PC_{id}")).map_or("-".to_string(), |x| x.to_string());
    let up = crate::gpu::upscale::choice();
    let lines = [
        format!("WindowMode {} (window in mode {})", v("WindowMode"), crate::gpu::window::window_mode()),
        format!("HdrOutput {} (HDR allowed {}, output range {})", v("HdrOutput"), hdr_allowed(), crate::hle::libs::videoout::dynamic_range()),
        format!("AspectRatio {} (output {:?})", v("AspectRatio"), crate::dispmode::output_size()),
        format!("RenderScale {} (scale {}%)", v("RenderScale"), crate::dispmode::SCALE_PCT.load(Relaxed)),
        format!("UpscaleMode {} (factor {:.2}, upscaler in use {}, output {:?}, render {:?})", v("UpscaleMode"), crate::dispmode::UPSCALE_FACTOR.load(Relaxed) as f32 / 100.0, crate::gpu::upscale::active(), crate::dispmode::upscale_output(), crate::dispmode::render_size()),
        format!("Sharpness {} (amount {:.2})", v("Sharpness"), f32::from_bits(crate::gpu::present::SHARPEN.load(Relaxed))),
        format!("AudioOutput {} (in effect {})", v("AudioOutput"), crate::hle::libs::audio2::OUTPUT_CHOICE.load(Relaxed)),
        format!("GeometryDetail {}", v("GeometryDetail")),
        format!("ShadowDistance {} (cap {:?})", v("ShadowDistance"), SHADOW_REACH.get(store::value("Setting_PC_ShadowDistance").unwrap_or(0) as usize).copied().flatten()),
        format!("TextureFiltering {} (anisotropy {})", v("TextureFiltering"), crate::gpu::images::ANISO.load(Relaxed)),
        format!("AntiAliasing {:?} (upscaler {up:?})", store::raw_value("Setting_PC_AntiAliasing")),
        format!("Bloom {} / Vignette {}", v("Bloom"), v("Vignette")),
        format!("FrameRateLimit {} (frame cap {}, uncapped {})", v("FrameRateLimit"), crate::gpu::tune::frame_cap(), crate::gpu::tune::uncapped()),
        format!("MouseMotionBlur {} (in effect {})", v("MouseMotionBlur"), MOUSE_BLUR.load(Relaxed)),
        format!("PerfOverlay {} ({})", v("PerfOverlay"), crate::perfhud::status()),
        format!("UiSize {} (scale {:.2})", v("UiSize"), ui_size()),
        format!("HudMargin {} (safe area {:?}), HudArea {} (fraction {:?})", v("HudMargin"), safe_area(), v("HudArea"), hud_area_fraction()),
        format!("SkipIntro {} / PadSpeaker {} / SaveFolder {} / ImportSaves {} / LanguageRegion {}", v("SkipIntro"), v("PadSpeaker"), v("SaveFolder"), v("ImportSaves"), v("LanguageRegion")),
    ];
    crate::info!("pc settings: state: {}", lines.join("; "));
    convar::report();
}

/// The PC settings' values (local-data/pcsettings.txt).
pub fn init(path: std::path::PathBuf, safe: bool) {
    // The audio device chosen before (its endpoint id), when Windows still lists it.
    if let Some(Ok(id)) = (!safe).then(|| std::fs::read_to_string(path.with_file_name("audio-device.txt"))) {
        let id = id.trim().to_string();
        if !id.is_empty() && crate::audio::output_devices().iter().any(|d| d.0 == id) {
            crate::audio::set_output_device(Some(id));
        }
    }
    let mut defs: Vec<store::Def> = items().iter().map(Item::def).collect();
    defs.extend(graphics_items().iter().chain(game_items().iter()).map(Item::def));
    if safe {
        // (HDR off besides the defaults: an HDR swapchain is the display path most likely to
        // differ between drivers.)
        store::init_session(defs, &[("Setting_PC_HdrOutput", 1)]);
    } else {
        store::init(path, defs);
    }
    apply();
}

#[cfg(test)]
mod frame_generation_tests {
    /// PriSm5 OS's Start games fullscreen keeps the player's fullscreen kind; off, the window.
    #[test]
    fn start_mode_keeps_the_players_fullscreen_kind() {
        assert_eq!(super::start_mode(true, 0), 1);
        assert_eq!(super::start_mode(true, 1), 1);
        assert_eq!(super::start_mode(true, 2), 2);
        assert_eq!(super::start_mode(false, 2), 0);
    }

    /// Linux keeps its FSR3 row whatever the Streamline side says (`gpu::framegen`; the 0.1.10
    /// merge's filter hid it, and the bench replays ran without frame generation).
    #[test]
    #[cfg(all(unix, not(gpu_metal)))]
    fn linux_keeps_its_fsr3_row() {
        let rows: Vec<_> = super::graphics_items().into_iter().filter(|i| i.id == "FrameGeneration").collect();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].label.contains("Experimental"));
    }
    /// Frame generation is left out of 0.1.10: no row for it unless `DS_FRAMEGEN` puts it in the
    /// game (`framegen::enabled`).
    #[test]
    #[cfg(windows)]
    fn frame_generation_row_only_with_the_switch() {
        if std::env::var_os("DS_FRAMEGEN").is_none() {
            assert!(super::graphics_items().iter().all(|i| i.id != "FrameGeneration"));
        }
    }
}

/// Frame generation's setting before the player chose one: off.
#[cfg(unix)]
const FG_DEFAULT: u32 = 0;
