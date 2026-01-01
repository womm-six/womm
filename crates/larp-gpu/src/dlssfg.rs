//! Frame generation between the title's presented frames, by one of two
//! generators: NVIDIA's DLSS frame generation, or AMD's FSR frame
//! generation ([`crate::fsrfg`]). How many frames are generated to each of
//! the title's (none, or one to five: 2x to 6x) and by which
//! generator are asked for at any time ([`ask`], [`ask_generator`], from the
//! layer's settings: at the start and from its menu), within what the
//! generator offers ([`offered`]: DLSS up to five, FSR one); off until
//! asked. Unless one is named, DLSS generates where NGX offers frame
//! generation, else FSR where AMD's runtime does. Either generator works
//! with either of the layer's upscalers: both answer the title's upscaler
//! dispatch, which gives frame generation its inputs.
//!
//! DittoSR's generator ([`Generator::Ditto`]) is the FSR path
//! ([`crate::fsrfg`]) on DittoSR's runtime ([`crate::ffx::Library::Ditto`]),
//! one frame to each of the title's. It is named, never the default.
//!
//! DLSS's feature is NGX's frame generation, made and evaluated through the
//! same core the upscaler uses ([`crate::dlss`]); nothing of NVIDIA's is
//! linked. FSR's context is made and driven through AMD's runtime
//! ([`crate::ffx`]). Both write into the same pictures of ours, and need
//! the same three things of each of the title's frames:
//!
//! - its depth and motion vectors, which the title names in its upscaler
//!   dispatch and may write again before its present: [`dispatched`] copies
//!   them, in the title's list where the dispatch stands, into textures of
//!   ours;
//! - its camera, read from the title's viewport record at the same point
//!   (through what `apps/larp` set with [`set_camera_source`]);
//! - its final picture, which is what the title presents: [`present`].
//!
//! The title records a frame's dispatch, submits its lists and presents on
//! different threads, and it records the next frame while this one is still
//! to be presented; so what [`dispatched`] gathers waits by title list until
//! that list is submitted ([`submitted`], on the thread that also presents).
//!
//! At a present the frames between the last picture and this one are
//! generated on a list of ours and the first is shown at once; the others
//! and the title's own picture, kept in a texture of ours, are shown at
//! even steps of the title's frame time by a thread of ours ([`pacer`]).
//! The title's present call never waits for any of it.
//!
//! Where the title presents more planes than its picture (`crate::planes`:
//! its interface, of another size), frames are generated from the picture
//! alone, at its own size. The other planes are copied into textures of
//! ours at the present, since the title draws into its own again before
//! the last of the frame's pictures is shown, and every picture shown is
//! drawn over the window with those copies blended over it: the generated
//! ones carry the interface of the frame they lead up to, and no interface
//! goes through the generation.
//!
//! A count asked for is taken at the title's next present ([`switch`]),
//! the one point where nothing of ours is between two of its frames but
//! what still waits to be shown of the last, which every present catches
//! up with:
//!
//! - on: the presenting side ([`Presenting`]) is made there and the pacer
//!   started; inputs gathered before are let go, so the first frame
//!   generated to is one whose dispatch was copied after; the feature is
//!   made at the first frame with inputs;
//! - off: what waits of the last frame is caught up with, our lists are
//!   waited for, and the presenting side, the feature, our pictures and
//!   input copies are released; the title's presents go the plain way, as
//!   in a run that never had frame generation;
//! - from one count to another: the feature stays, since the count is
//!   given to it with each evaluation (`DLSSG.MultiFrameCount`), not at its
//!   making; our pictures are made again for the new count and its next
//!   evaluation starts anew;
//! - from one generator to the other: the other's feature is made at the
//!   next frame with inputs, and the one before goes once the lists that
//!   named it have run; the generation starts anew.
//!
//! A generator given up after failures ([`give_up`]) goes off at the next
//! present and stays off: a count asked of it later is not taken, and
//! [`offered`] says why; unless one is named, the other generates if it
//! can. A feature a generator refuses to make is not asked of it again
//! for the same picture, render size and flags; it steps aside meanwhile,
//! and the other does not take over.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES, ID3D12CommandAllocator, ID3D12Fence,
    ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;
use windows::Win32::System::Threading::{CreateEventW, ResetEvent, SetEvent, WaitForMultipleObjects, WaitForSingleObject};
use windows::core::Interface;

use crate::dlss::{Map, Params, init_result_text, result_text, succeeded};
use crate::fgqueue::{self, Did, LANES};
use crate::host::{Host, HostList, transition};
use crate::object::This;

/// `NVSDK_NGX_Feature_FrameGeneration`.
const NGX_FEATURE_FRAME_GENERATION: i32 = 11;

/// The most frames generated to one of the title's (a 6x rate).
const MOST_GENERATED: u32 = 5;

/// The state our input copies are in between the lists that use them.
const INPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// The state our pictures (the kept frame and the generated ones) are in
/// between the lists that use them: the two they are shown from, a copy
/// where a picture has the window's size and nothing lies over it, a draw
/// where not.
const PICTURE_REST: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0);

/// [`PICTURE_REST`], or where the generation's lists may be compute lists
/// (`crate::fgqueue`, `LARP_FG_EVAL_QUEUE=compute`) the two read states such
/// a list may name: a picture drawn from is then taken to the pixel
/// shaders' read and back around the draw ([`Presenting::show`]).
fn picture_rest() -> D3D12_RESOURCE_STATES {
    if fgqueue::evaluation_is_compute() {
        D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0)
    } else {
        PICTURE_REST
    }
}

/// The state our copies of the planes over the picture are in between the
/// lists that use them: the one they are drawn from.
const OVER_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

/// Evaluations that fail in a row before a generator is given up for the
/// run.
const FAILURES_TO_GIVE_UP: u32 = 8;

/// The frames FSR generates to one of the title's: the one between two of
/// them (`frame-interpolation.md`).
const FSR_MOST: u32 = 1;

/// What generates the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generator {
    /// NVIDIA's, through NGX.
    Dlss,
    /// AMD's, through its FidelityFX runtime ([`crate::fsrfg`]).
    Fsr,
    /// The layer's own, from the title's motion vectors ([`crate::mvfg`]).
    Mvfg,
    /// DittoSR's, through its runtime, on the same path as AMD's.
    Ditto,
}

impl Generator {
    const ALL: [Generator; 4] = [Generator::Dlss, Generator::Fsr, Generator::Mvfg, Generator::Ditto];

    fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Generator::Dlss => "DLSS",
            Generator::Fsr => "FSR",
            Generator::Mvfg => "MVFG",
            Generator::Ditto => "DittoSR",
        }
    }

    /// What the card's time in its generation goes under
    /// (`crate::cardzones`).
    fn card_name(self) -> &'static str {
        match self {
            Generator::Dlss => "layer: DLSS frame generation",
            Generator::Fsr => "layer: FSR frame generation",
            Generator::Mvfg => "layer: MVFG frame generation",
            Generator::Ditto => "layer: DittoSR frame generation",
        }
    }

    /// The FidelityFX runtime of a generator on the FSR path.
    fn library(self) -> crate::ffx::Library {
        match self {
            Generator::Ditto => crate::ffx::Library::Ditto,
            _ => crate::ffx::Library::Amd,
        }
    }
}

/// The count last given to [`ask`].
static ASKED: AtomicU32 = AtomicU32::new(0);

/// The generator last given to [`ask_generator`]: 1 DLSS, 2 FSR, 3 MVFG,
/// 4 DittoSR, 0 the default.
static ASKED_GENERATOR: AtomicU32 = AtomicU32::new(0);

/// [`prepare`]'s findings by generator: the raw hardware/driver most frames
/// each generates to one of the title's, or why it is not there.
/// (`crate::mfg::effective_max_generated` is applied dynamically so late
/// `nvngx_dlssg.dll` loads on Ada/Blackwell are never frozen at 2x.)
static OFFERED: [OnceLock<Result<u32, String>>; 4] = [const { OnceLock::new() }; 4];

/// The versions of FSR frame generation AMD's runtime offers on the card,
/// newest first; and the one it runs for the last context made.
static FSR_VERSIONS: OnceLock<Vec<String>> = OnceLock::new();
static FSR_RUNS: Mutex<Option<String>> = Mutex::new(None);

/// Why a generator was given up for the run, once it was.
static GAVE_UP: [OnceLock<String>; 4] = [const { OnceLock::new() }; 4];

/// Frame generation does without [`prepare`] only where the layer does not
/// answer the title's upscaler.
const NO_UPSCALER: &str =
    "the layer does not answer the title's upscaler, and the frame's depth and motion vectors come from its dispatch";

const NO_CAMERA_HOOK: &str = "no hook for this build (the title's viewport records): no camera";

/// Why `generator` has no answer of [`prepare`]'s: the layer does not answer
/// the title's upscaler. Where that is because the generator's own runtime
/// is not there (no `fsr\` or `dlss\` folder, as with an UPDATE package
/// extracted alone), that is what is said: it is what the user can mend.
fn not_prepared(generator: Generator) -> String {
    let upscaler = match generator {
        Generator::Dlss => Some(crate::dlss::DLSS),
        Generator::Fsr => Some(crate::dlss::FSR),
        Generator::Ditto => Some(crate::dlss::DITTO),
        Generator::Mvfg => None,
    };
    no_upscaler(upscaler.and_then(crate::dlss::why_missing))
}

/// [`not_prepared`]'s words, by why the generator's runtime is not there.
fn no_upscaler(runtime: Option<&str>) -> String {
    match runtime {
        Some(why) => format!("its runtime is not there ({why}), so the layer does not answer the title's upscaler"),
        None => NO_UPSCALER.to_owned(),
    }
}

/// `generator` can generate in this run.
fn can(generator: Generator) -> bool {
    GAVE_UP[generator.index()].get().is_none() && matches!(OFFERED[generator.index()].get(), Some(Ok(_)))
}

/// The most frames `generator` can generate to one of the title's, or why
/// it cannot in this run.
fn offered_by(generator: Generator) -> Result<u32, String> {
    if let Some(why) = GAVE_UP[generator.index()].get() {
        return Err(format!("given up for the rest of the run: {why}"));
    }
    let raw = OFFERED[generator.index()].get().cloned().unwrap_or_else(|| Err(not_prepared(generator)))?;
    Ok(match generator {
        Generator::Dlss => crate::mfg::effective_max_generated(raw).clamp(1, MOST_GENERATED),
        _ => raw,
    })
}

/// The generator [`ask_generator`] named; unless it named one, DLSS where it
/// can generate, else FSR where it can.
fn chosen() -> Generator {
    match ASKED_GENERATOR.load(Relaxed) {
        1 => Generator::Dlss,
        2 => Generator::Fsr,
        3 => Generator::Mvfg,
        4 => Generator::Ditto,
        _ if !can(Generator::Dlss) && can(Generator::Fsr) => Generator::Fsr,
        _ => Generator::Dlss,
    }
}

/// The generator that generates when frames are asked for, and the most
/// frames it can generate to one of the title's (DLSS 1 to 3, FSR 1); or
/// why there is no frame generation in this run (no upscaler of the
/// layer's, no camera hook, an old driver, no AMD runtime, given up after
/// failures, ...).
pub fn offered() -> Result<(Generator, u32), String> {
    let generator = chosen();
    offered_by(generator).map(|most| (generator, most)).map_err(|why| {
        if ASKED_GENERATOR.load(Relaxed) == 0 {
            let fsr = offered_by(Generator::Fsr).err().unwrap_or_default();
            format!("DLSS: {why}; FSR: {fsr}")
        } else {
            format!("{}: {why}", generator.name())
        }
    })
}

/// Asks for `count` frames generated to each of the title's (0: off), from
/// any thread at any time; taken at the title's next present. What will be
/// generated: `count` within what [`offered`] says, 0 where it offers none.
pub fn ask(count: u32) -> u32 {
    ASKED.store(count.min(MOST_GENERATED), Relaxed);
    wanted().1
}

/// Asks for a generator (1 DLSS, 2 FSR, 3 MVFG, 4 DittoSR; `None`: the
/// default, DLSS where it can generate, else FSR), from any thread at any
/// time; taken at the title's next present.
pub fn ask_generator(which: Option<u32>) {
    ASKED_GENERATOR.store(
        match which {
            Some(n @ (1..=4)) => n,
            _ => 0,
        },
        Relaxed,
    );
}

/// For the settings menu: how frame generation stands against what was
/// asked for, and which generator generates; empty while none is asked for.
pub fn status() -> String {
    let asked = asked();
    if asked == 0 {
        return String::new();
    }
    if let Some(said) = crate::slfg::status() {
        return said;
    }
    let (generator, most) = match offered() {
        Ok(found) => found,
        Err(why) => return larp_core::i18n::format("status.not_there", &[&why]),
    };
    // The layer's upscaler, whose dispatch gives the inputs: as the title
    // was last told, without fixing what it is told first.
    if !crate::dlss::on() {
        return larp_core::i18n::text("status.fg_needs_upscaler").to_owned();
    }
    let count = asked.min(most);
    let mut said = if (running(), generated_each()) != (Some(generator), count) {
        larp_core::i18n::format("status.fg_next_present", &[&generator.name()])
    } else {
        match generator {
            Generator::Dlss => larp_core::i18n::format("status.fg_dlss_active", &[&count, &(count + 1)]),
            Generator::Fsr => larp_core::i18n::format("status.fg_fsr_active", &[&count, &(count + 1), &fsr_version()]),
            Generator::Mvfg => larp_core::i18n::format("status.fg_mvfg_active", &[&count, &(count + 1)]),
            Generator::Ditto => larp_core::i18n::format("status.fg_ditto_active", &[&count, &(count + 1)]),
        }
    };
    if asked > most {
        said.push(' ');
        said.push_str(&larp_core::i18n::format("status.fg_most", &[&(most + 1)]));
    }
    if generator == Generator::Dlss
        && let Some(note) = crate::mfg::status_note()
    {
        said.push(' ');
        said.push_str(&note);
    }
    said
}

/// The version of FSR frame generation that runs: the one AMD's runtime
/// named for the last context made, else the newest it offers, which it
/// makes unless told otherwise.
fn fsr_version() -> String {
    held(&FSR_RUNS).clone().unwrap_or_else(|| {
        FSR_VERSIONS.get().and_then(|v| v.first()).map_or_else(|| "?".to_owned(), |v| format!("{v} (offered)"))
    })
}

/// What was asked for.
fn asked() -> u32 {
    ASKED.load(Relaxed)
}

/// The generator asked for, and the count asked for within what it offers.
fn wanted() -> (Generator, u32) {
    let generator = chosen();
    match offered_by(generator) {
        Ok(most) if can(generator) => (generator, asked().min(most)),
        _ => (generator, 0),
    }
}

/// The frames generated to each of the title's as of its last present (0:
/// off), and the generator (its index and one; 0: off); changed only by
/// [`switch`], under the lock of [`PRESENTING`], which holds a presenting
/// side exactly while they are not 0.
static GENERATED_EACH: AtomicU32 = AtomicU32::new(0);
static RUNNING: AtomicU32 = AtomicU32::new(0);

/// The frames generated to each of the title's now (0: off).
pub fn generated_each() -> u32 {
    GENERATED_EACH.load(Relaxed)
}

/// The generator that generates now.
pub fn running() -> Option<Generator> {
    Generator::ALL.into_iter().find(|g| g.index() as u32 + 1 == RUNNING.load(Relaxed))
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's camera for the frame it is drawing: its camera matrix (rows
/// right, up, back and position in the world; a point of the camera's
/// space times the matrix is the point in the world) and its projection's
/// near and far distance, vertical field of view in degrees and aspect.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub matrix: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    pub aspect: f32,
}

static CAMERA_SOURCE: OnceLock<fn() -> Option<Camera>> = OnceLock::new();

/// Sets what reads the title's camera on the thread that records its
/// upscaler dispatch. Without one no frame is generated.
pub fn set_camera_source(source: fn() -> Option<Camera>) {
    let _ = CAMERA_SOURCE.set(source);
}

/// Asks each generator whether it is there, and keeps the answers for
/// [`offered`]: NGX, once [`crate::dlss::prepare`] made it ready, and AMD's
/// runtime, once [`crate::ffx::prepare`] loaded it. The lines to print:
/// each generator's answer, and what frame generation starts with.
pub fn prepare() -> Vec<String> {
    let mut lines = Vec::new();
    for generator in Generator::ALL {
        let _ = OFFERED[generator.index()].get_or_init(|| match generator {
            Generator::Dlss => available_dlss(),
            Generator::Fsr => available_fsr(),
            Generator::Mvfg => available_mvfg(),
            Generator::Ditto => available_ditto(),
        });
        let found = offered_by(generator);
        let name = generator.name();
        lines.push(match found {
            Ok(most) => format!(
                "frame generation by {name} available: at most {most} generated to each frame of the title ({}x){}",
                most + 1,
                match generator {
                    Generator::Dlss | Generator::Mvfg | Generator::Ditto => String::new(),
                    Generator::Fsr => format!("; versions {}", FSR_VERSIONS.get().map_or(String::new(), |v| v.join(", "))),
                }
            ),
            Err(why) => format!("frame generation by {name} not there: {why}"),
        });
    }
    let ((generator, start), asked) = (wanted(), asked());
    let name = generator.name();
    lines.push(format!(
        "frame generation {}; changed in the layer's menu, made at the first present it is on for",
        match start {
            0 => "off at the start".to_owned(),
            n if n < asked => format!("by {name} at the start, {n} generated to each frame ({}x; asked {}x)", n + 1, asked + 1),
            n => format!("by {name} at the start, {n} generated to each frame ({}x)", n + 1),
        },
    ));
    lines
}

/// The most frames NGX's feature generates to one of the title's, or why
/// it is not there.
fn available_dlss() -> Result<u32, String> {
    let ngx = crate::dlss::ngx().ok_or("NGX is not ready (DLSS's line says why)")?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let _held = crate::dlss::lock();
    let mut caps = std::ptr::null_mut();
    // SAFETY: the core's export; it writes the map's pointer.
    let result = unsafe { (ngx.capability)(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!(
            "NGX gave no capability parameters ({})",
            result_text(result)
        ));
    }
    let map = Map { params: caps, layout: ngx.layout };
    let available = map.get_i32(c"FrameGeneration.Available");
    let old_driver = map.get_i32(c"FrameGeneration.NeedsUpdatedDriver");
    let init_result = map.get_i32(c"FrameGeneration.FeatureInitResult");
    let driver = (map.get_u32(c"FrameGeneration.MinDriverVersionMajor"), map.get_u32(c"FrameGeneration.MinDriverVersionMinor"));
    let most = map.get_u32(c"DLSSG.MultiFrameCountMax");
    // SAFETY: a map from the capability call, which the caller destroys.
    unsafe { (ngx.destroy)(caps) };
    if old_driver.is_some_and(|v| v != 0) {
        return Err(format!("frame generation needs a newer driver (at least {:?}.{:?})", driver.0, driver.1));
    }
    if available != Some(1) {
        return Err(format!(
            "frame generation is not available (FrameGeneration.Available {available:?}, FeatureInitResult \
             {}; the model nvngx_dlssg.dll is looked for in {})",
            init_result_text(init_result),
            models_place(crate::dlss::model_folder().is_some())
        ));
    }
    if let Some(note) = count_note(most, crate::dlss::model_folder().is_some(), dlssg_version) {
        tracing::info!("{note}");
    }
    crate::mfg::try_unlock_loaded_providers();
    Ok(most.unwrap_or(1).clamp(1, MOST_GENERATED))
}

/// Where NGX looks for the model `nvngx_dlssg.dll`, as a message says it:
/// `folder_named` is whether `LARP_DLSS_PATH` names a model folder
/// (`crate::dlss::model_folder`); without one NGX has the program's own.
fn models_place(folder_named: bool) -> &'static str {
    let named = folder_named;
    if named {
        "the model folder LARP_DLSS_PATH"
    } else {
        "larp.exe's folder, as LARP_DLSS_PATH names no model folder"
    }
}

/// What is said where NGX reports no maximum of generated frames and 1 is
/// taken: `most` is its `DLSSG.MultiFrameCountMax`, none where it has none.
/// Nothing where it reports one. `folder_named` is as for [`models_place`];
/// `dlssg_version` gives what is said of the model's version
/// ([`dlssg_version`]), and is asked only for a note.
fn count_note(
    most: Option<u32>,
    folder_named: bool,
    dlssg_version: impl FnOnce() -> String,
) -> Option<String> {
    most.is_none().then(|| {
        format!(
            "frame generation by DLSS: NGX reports no maximum number of generated frames \
             (DLSSG.MultiFrameCountMax), so at most 1 is generated to each frame of the title (2x)\n  3x and 4x may \
             need a newer nvngx_dlssg.dll in {}; {}",
            models_place(folder_named),
            dlssg_version()
        )
    })
}

/// The file version of a program file (a DLL), as its version resource
/// holds it: major, minor, build and revision. Read from the resource's
/// `VS_FIXEDFILEINFO`, found by its signature with the structure version
/// 1.0 behind it (`verrsrc.h`); the signature alone is also in the code of
/// a file that reads version resources itself.
fn file_version(file: &[u8]) -> Option<[u16; 4]> {
    // The signature, then the structure's version where the whole is sought.
    let start = [0xFEEF_04BD_u32.to_le_bytes(), 0x0001_0000_u32.to_le_bytes()].concat();
    let at = file.windows(start.len()).position(|w| w == start)?;
    let u32_at = |at: usize| Some(u32::from_le_bytes(file.get(at..at + 4)?.try_into().ok()?));
    let (most, least) = (u32_at(at + 8)?, u32_at(at + 12)?);
    Some([
        (most >> 16) as u16,
        most as u16,
        (least >> 16) as u16,
        least as u16,
    ])
}

/// What a message says of the version of DLSS frame generation's model,
/// `nvngx_dlssg.dll`: `loaded` is the version of the file the process has
/// loaded by that name, `in_folder` that of the file in the model folder.
/// NGX may load a model from elsewhere (one it downloaded, under a name of
/// its own), so only a loaded file's version is said to be the one in use.
fn dlssg_version_said(loaded: Option<[u16; 4]>, in_folder: Option<[u16; 4]>) -> String {
    let dotted = |v: [u16; 4]| format!("{}.{}.{}.{}", v[0], v[1], v[2], v[3]);
    match (loaded, in_folder) {
        (Some(version), _) => format!("the nvngx_dlssg.dll loaded is version {}", dotted(version)),
        (None, Some(version)) => format!(
            "the nvngx_dlssg.dll in the model folder is version {}; NGX may have loaded another",
            dotted(version)
        ),
        (None, None) => {
            "no nvngx_dlssg.dll is loaded by that name or in the model folder: its version is not known".to_owned()
        }
    }
}

/// [`dlssg_version_said`] of this process and its model folder; the
/// folder's file is read only where none is loaded.
fn dlssg_version() -> String {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    const FILE: &str = "nvngx_dlssg.dll";
    let loaded = || {
        let name: Vec<u16> = FILE.encode_utf16().chain(Some(0)).collect();
        // SAFETY: a terminated name.
        let module = unsafe { GetModuleHandleW(name.as_ptr()) };
        if module.is_null() {
            return None;
        }
        let mut path = [0u16; 1024];
        // SAFETY: a module's handle and a buffer of the length given.
        let length =
            unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
        // The whole buffer: a path cut short.
        let path = path
            .get(..length)
            .filter(|p| !p.is_empty() && p.len() < 1024)?;
        file_version(&std::fs::read(std::ffi::OsString::from_wide(path)).ok()?)
    };
    let in_folder = || {
        let folder = crate::dlss::model_folder()?;
        file_version(&std::fs::read(std::path::Path::new(&folder).join(FILE)).ok()?)
    };
    let loaded = loaded();
    let in_folder = if loaded.is_none() { in_folder() } else { None };
    dlssg_version_said(loaded, in_folder)
}

#[cfg(test)]
mod dlssg_version_tests {
    use super::{NO_UPSCALER, count_note, dlssg_version, dlssg_version_said, file_version, models_place, no_upscaler};

    /// A `VS_FIXEDFILEINFO` up to its file version.
    fn fixed(structure: u32, version: [u16; 4]) -> Vec<u8> {
        let [major, minor, build, revision] = version.map(u32::from);
        [
            0xFEEF_04BD,
            structure,
            (major << 16) | minor,
            (build << 16) | revision,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
    }

    /// #4191: with no `fsr\` folder the menu said only that the layer does
    /// not answer the title's upscaler, not that the runtime is missing.
    #[test]
    fn a_generator_not_prepared_says_why_its_runtime_is_not_there() {
        let said = no_upscaler(Some("no fsr/amd_fidelityfx_loader_dx12.dll"));
        assert!(said.starts_with("its runtime is not there (no fsr/amd_fidelityfx_loader_dx12.dll)"), "{said}");
        assert_eq!(no_upscaler(None), NO_UPSCALER);
    }

    #[test]
    fn a_file_version_is_read_from_the_version_resource() {
        let mut file = vec![0x4D, 0x5A, 0x90, 0x00, 0x03];
        file.extend(fixed(0x0001_0000, [310, 2, 1, 0]));
        file.extend([0u8; 16]);
        assert_eq!(file_version(&file), Some([310, 2, 1, 0]));
    }

    /// The driver's `nvngx_dlssg.dll` 310.2.1 has the signature three times
    /// in its code before its resource, each with other bytes behind it.
    #[test]
    fn the_signature_in_code_before_the_resource_is_passed_over() {
        let mut file = fixed(0x00D8_850F, [442, 0, 18432, 0]);
        file.extend([0xCC; 3]);
        file.extend(fixed(0x0001_0000, [310, 9, 16, 0]));
        assert_eq!(file_version(&file), Some([310, 9, 16, 0]));
    }

    #[test]
    fn a_file_without_a_version_resource_has_no_version() {
        assert_eq!(file_version(b"MZ, and nothing of a version"), None);
        assert_eq!(file_version(&fixed(0x00D8_850F, [442, 0, 18432, 0])), None);
        // The resource cut short of its version.
        assert_eq!(
            file_version(&fixed(0x0001_0000, [310, 2, 1, 0])[..12]),
            None
        );
        assert_eq!(file_version(&[]), None);
    }

    #[test]
    fn the_loaded_file_is_the_one_whose_version_is_said_to_be_in_use() {
        let said = dlssg_version_said(Some([310, 2, 1, 0]), Some([310, 9, 16, 0]));
        assert_eq!(said, "the nvngx_dlssg.dll loaded is version 310.2.1.0");
    }

    #[test]
    fn the_folders_file_is_not_said_to_be_the_one_in_use() {
        let said = dlssg_version_said(None, Some([310, 9, 16, 0]));
        assert_eq!(
            said,
            "the nvngx_dlssg.dll in the model folder is version 310.9.16.0; NGX may have loaded another"
        );
    }

    #[test]
    fn no_file_found_is_said_so() {
        let said = dlssg_version_said(None, None);
        assert_eq!(
            said,
            "no nvngx_dlssg.dll is loaded by that name or in the model folder: its version is not known"
        );
    }

    /// Whatever this process and its environment have, one of the three is said.
    #[test]
    fn something_is_said_of_this_process() {
        let said = dlssg_version();
        assert!(said.contains("nvngx_dlssg.dll"), "{said}");
    }

    #[test]
    fn a_missing_most_count_is_noted_with_the_models_version() {
        let note = count_note(None, true, || {
            "the nvngx_dlssg.dll loaded is version 310.2.1.0".to_owned()
        })
        .expect("a note");
        assert!(
            note.contains("at most 1 is generated to each frame of the title (2x)"),
            "{note}"
        );
        assert!(note.starts_with("frame generation by DLSS: "), "{note}");
        assert!(note.contains("DLSSG.MultiFrameCountMax"), "{note}");
        assert!(
            note.contains("3x and 4x may need a newer nvngx_dlssg.dll"),
            "{note}"
        );
        assert!(
            note.ends_with(
                "in the model folder LARP_DLSS_PATH; the nvngx_dlssg.dll loaded is version 310.2.1.0"
            ),
            "{note}"
        );
    }

    #[test]
    fn without_a_model_folder_the_note_names_the_programs_own() {
        let note =
            count_note(None, false, || "its version is not known".to_owned()).expect("a note");
        assert!(
            note.ends_with(
                "nvngx_dlssg.dll in larp.exe's folder, as LARP_DLSS_PATH names no model folder; its version is not known"
            ),
            "{note}"
        );
        assert!(!note.contains("the model folder LARP_DLSS_PATH"), "{note}");
    }

    #[test]
    fn the_models_place_is_the_folder_named_or_the_programs_own() {
        assert_eq!(models_place(true), "the model folder LARP_DLSS_PATH");
        assert_eq!(
            models_place(false),
            "larp.exe's folder, as LARP_DLSS_PATH names no model folder"
        );
    }

    #[test]
    fn a_most_count_ngx_reports_is_not_noted_and_no_file_is_read() {
        for most in [1, 3] {
            assert_eq!(
                count_note(Some(most), true, || panic!("the version was asked for")),
                None
            );
            assert_eq!(
                count_note(Some(most), false, || panic!("the version was asked for")),
                None
            );
        }
    }
}

/// The most frames FSR generates to one of the title's, or why it is not
/// there: AMD's runtime, and a version of its frame generation for the card.
/// The layer's own generator needs only the frame's inputs, which come with the title's upscaler dispatch.
fn available_mvfg() -> Result<u32, String> {
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    Ok(crate::mvfg::MOST)
}

fn available_fsr() -> Result<u32, String> {
    let amd = crate::ffx::Library::Amd;
    crate::ffx::prepare(amd).map_err(|why| format!("AMD's FidelityFX runtime is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let versions: Vec<String> =
        crate::ffx::versions(amd, crate::ffx::CREATE_FRAMEGENERATION).into_iter().map(|(_, name)| name).collect();
    if versions.is_empty() {
        return Err("AMD's FidelityFX runtime offers no frame generation on this card".to_owned());
    }
    let _ = FSR_VERSIONS.set(versions);
    Ok(FSR_MOST)
}

/// The most frames DittoSR generates to one of the title's, or why it is
/// not there: its runtime. It lists no frame generation versions; whether
/// it makes a context (its ini's `frame_gen=1`) is found when one is made.
fn available_ditto() -> Result<u32, String> {
    crate::ffx::prepare(crate::ffx::Library::Ditto).map_err(|why| format!("DittoSR is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    Ok(FSR_MOST)
}

/// What the layer's answer to the title's upscaler dispatch (DLSS's or
/// FSR's) knows of the frame.
pub(crate) struct Dispatched {
    /// The title's depth and motion vector textures.
    pub depth: This,
    pub vectors: This,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    /// As passed to the upscaler, in render pixels.
    pub jitter: [f32; 2],
    pub reset: bool,
    /// The two plane distances of the description (the title swaps them
    /// when its depth is inverted) and its vertical field of view, radians.
    pub planes: [f32; 2],
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
}

/// Our copies of a frame's depth and motion vectors. Whoever names them in
/// a list holds a share until the list has run.
struct InputCopies {
    depth: ID3D12Resource,
    vectors: ID3D12Resource,
    /// Width, height and format of the title's two textures.
    made_for: [(u64, u32, i32); 2],
}

/// A frame's inputs, from its dispatch to its present.
struct Inputs {
    copies: Arc<InputCopies>,
    render: [u32; 2],
    /// The part of the motion vector texture the frame uses.
    vectors_size: [u32; 2],
    vectors_scale: [f32; 2],
    jitter: [f32; 2],
    reset: bool,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    vectors_jittered: bool,
    vectors_at_output: bool,
    camera: Option<Camera>,
}

static COPIES: Mutex<Option<Arc<InputCopies>>> = Mutex::new(None);

/// Inputs by the title list their dispatch was recorded into, until that
/// list is submitted; and whether there are any.
static PENDING: Mutex<Vec<(usize, Inputs)>> = Mutex::new(Vec::new());
static PENDING_ANY: AtomicBool = AtomicBool::new(false);

/// The inputs of the dispatch last submitted, until a present takes them.
static SUBMITTED: Mutex<Option<Inputs>> = Mutex::new(None);

// Since the last report.
/// By generator ([`Generator::index`]).
static GENERATED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static PRESENTED: AtomicU64 = AtomicU64::new(0);
static TITLE_FRAMES: AtomicU64 = AtomicU64::new(0);
/// By generator.
static FAILED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static NO_INPUTS: AtomicU64 = AtomicU64::new(0);
static NO_CAMERA: AtomicU64 = AtomicU64::new(0);
static STEPPED_ASIDE: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static UNSUBMITTED: AtomicU64 = AtomicU64::new(0);
/// Since the start; by generator.
static FEATURES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static COPIES_MADE: AtomicU64 = AtomicU64::new(0);

fn describe(texture: &ID3D12Resource) -> (D3D12_RESOURCE_DESC, (u64, u32, i32)) {
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    (desc, (desc.Width, desc.Height, desc.Format.0))
}

/// A texture of ours like `desc`, in `state`.
pub(crate) fn texture(desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    match unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) } {
        Ok(()) => made.inspect(|t| {
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t);
            crate::residency::set_resource(&host.device, t, crate::residency::Priority::Critical);
        }),
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    error = %e,
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    "frame generation: a texture of ours could not be made (said once)"
                );
            }
            None
        }
    }
}

/// Our copies for a depth and a motion vector texture of the title: the
/// ones there are if they fit, else new ones.
fn input_copies(depth: &ID3D12Resource, vectors: &ID3D12Resource) -> Option<Arc<InputCopies>> {
    let (depth_desc, depth_key) = describe(depth);
    let (vectors_desc, vectors_key) = describe(vectors);
    let mut slot = held(&COPIES);
    if let Some(copies) = slot.as_ref().filter(|c| c.made_for == [depth_key, vectors_key]) {
        return Some(copies.clone());
    }
    // As the title's, less what only its own use needs: a copy is written
    // by copies and read by the feature.
    let like = |mut desc: D3D12_RESOURCE_DESC| {
        desc.Alignment = 0;
        desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        desc
    };
    let made = Arc::new(InputCopies {
        depth: texture(&like(depth_desc), INPUT_REST)?,
        vectors: texture(&like(vectors_desc), INPUT_REST)?,
        made_for: [depth_key, vectors_key],
    });
    COPIES_MADE.fetch_add(1, Relaxed);
    tracing::debug!(
        depth = format_args!("{}x{} format {}", depth_key.0, depth_key.1, depth_key.2),
        motion_vectors = format_args!("{}x{} format {}", vectors_key.0, vectors_key.1, vectors_key.2),
        "frame generation: copies of the frame's depth and motion vectors made"
    );
    *slot = Some(made.clone());
    Some(made)
}

/// What the card's time in [`dispatched`]'s copies goes under
/// (`crate::cardzones`).
pub(crate) const CARD_INPUTS: &str = "layer: frame generation's copies of depth and motion vectors";

/// The title's upscaler dispatch was answered on `list`, the host side of
/// `title_list`: the frame's depth and motion vectors are copied where the
/// dispatch stands, and its camera is read.
pub(crate) fn dispatched(list: &HostList, title_list: This, d: &Dispatched) {
    // Streamline's frame generation (`crate::slfg`) tags the same copies.
    if generated_each() == 0 && !(crate::slfg::live() && asked() != 0) {
        return;
    }
    let _zone = larp_tracy::zone!("frame generation: copy the frame's inputs");
    let (Some(depth), Some(vectors)) = (crate::resource::host_resource(d.depth), crate::resource::host_resource(d.vectors)) else {
        return;
    };
    let Some(copies) = input_copies(depth, vectors) else { return };
    const COPY_SOURCE: u32 = 0x800;
    crate::list::uses(list, d.depth, COPY_SOURCE);
    crate::list::uses(list, d.vectors, COPY_SOURCE);
    crate::cardzones::own(list, CARD_INPUTS);
    // SAFETY: an open host list; the title's two textures in the layouts
    // it hands them to its upscaler in, which shaders read and so a copy
    // may (`crate::barriers`); our two, which every list leaves in their
    // state of rest.
    unsafe {
        list.list.ResourceBarrier(&[
            transition(&copies.depth, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
            transition(&copies.vectors, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.list.CopyResource(&copies.depth, depth);
        list.list.CopyResource(&copies.vectors, vectors);
        list.list.ResourceBarrier(&[
            transition(&copies.depth, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
            transition(&copies.vectors, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
        ]);
    }
    list.hold(Box::new(copies.clone()));
    // Where the generation runs on a queue of its own, the list's
    // submission goes behind the generation that still reads the copies.
    list.mark_frame_inputs();
    COPIED.fetch_add(1, Relaxed);
    let inputs = Inputs {
        copies,
        render: d.render,
        vectors_size: if d.vectors_at_output { d.upscale } else { d.render },
        vectors_scale: d.vectors_scale,
        jitter: d.jitter,
        reset: d.reset,
        planes: d.planes,
        fov: d.fov,
        depth_inverted: d.depth_inverted,
        vectors_jittered: d.vectors_jittered,
        vectors_at_output: d.vectors_at_output,
        camera: CAMERA_SOURCE.get().and_then(|read| read()),
    };
    // (The list the submission will name: with calls written down, not the
    // title's, `crate::list::thin`.)
    let key = crate::list::submitted_as(title_list) as usize;
    let mut pending = held(&PENDING);
    // A list may record another upscaler dispatch before it is submitted.
    pending.retain(|(k, _)| *k != key);
    if pending.len() >= 8 {
        pending.remove(0);
        UNSUBMITTED.fetch_add(1, Relaxed);
    }
    pending.push((key, inputs));
    PENDING_ANY.store(true, Relaxed);
}

fn take_pending<T>(pending: &mut Vec<(usize, T)>, list: usize) -> Option<T> {
    let index = pending.iter().position(|(key, _)| *key == list)?;
    Some(pending.remove(index).1)
}

/// The title discards this recording on list reset or destruction. Inputs
/// already moved to SUBMITTED still belong to the upcoming present.
pub(crate) fn discard_recording(list: This) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    let _ = take_pending(&mut pending, list as usize);
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

/// The title submits `lists`, in this order, on the thread that presents:
/// on the card's queue now, or held by their queue and run by the next
/// present at the latest (`crate::queue::release_held`).
pub(crate) fn submitted(lists: &[This]) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    for &list in lists {
        if let Some(mut inputs) = take_pending(&mut pending, list as usize) {
            let mut submitted = held(&SUBMITTED);
            // A dispatch no present took: its reset still counts.
            inputs.reset |= submitted.as_ref().is_some_and(|earlier| earlier.reset);
            *submitted = Some(inputs);
        }
    }
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

#[cfg(test)]
#[test]
fn a_discarded_recording_has_no_inputs_when_its_list_is_reused() {
    let mut pending = vec![(1, "discarded recording"), (2, "another list")];
    assert_eq!(take_pending(&mut pending, 1), Some("discarded recording"));
    assert_eq!(take_pending(&mut pending, 1), None);
    assert_eq!(take_pending(&mut pending, 2), Some("another list"));
}

type M4 = [[f64; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn single(m: &M4) -> [[f32; 4]; 4] {
    m.map(|row| row.map(|v| v as f32))
}

/// A camera as the feature wants it. Vectors are rows and a matrix stands
/// to their right, as in the title: translation in the fourth row.
#[derive(Clone, Copy)]
struct View {
    /// Camera space to the world, and back.
    to_world: M4,
    from_world: M4,
    /// Camera space to clip space without jitter, and back.
    to_clip: M4,
    from_clip: M4,
    near: f32,
    far: f32,
    /// Radians.
    fov: f32,
    aspect: f32,
}

impl View {
    /// From the title's camera, if it is one: finite, its axes of length
    /// one and at right angles, and its projection the one the dispatch
    /// names.
    fn of(camera: &Camera, inputs: &Inputs) -> Option<View> {
        View::of_dispatch(camera, inputs.planes, inputs.fov, inputs.depth_inverted)
    }

    /// [`View::of`], from what it reads of the dispatch: its two planes, its
    /// field of view in radians and whether its depth is inverted.
    fn of_dispatch(camera: &Camera, planes: [f32; 2], dispatch_fov: f32, depth_inverted: bool) -> Option<View> {
        let m = camera.matrix;
        let axis = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
        let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let all = [right, up, back, at];
        if !all.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let unit = |a: [f64; 3]| (dot(a, a) - 1.0).abs() < 0.02;
        let square = |a: [f64; 3], b: [f64; 3]| dot(a, b).abs() < 0.02;
        if !(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right)) {
            return None;
        }
        // Whichever way round the record has them (the title swaps the
        // dispatch's two when its depth is inverted).
        let (near, far) = (f64::from(camera.near.min(camera.far)), f64::from(camera.near.max(camera.far)));
        let fov = f64::from(camera.fov_degrees).to_radians();
        let aspect = f64::from(camera.aspect);
        if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
            return None;
        }
        // The dispatch's planes and field of view come from this record.
        let (least, most) = (f64::from(planes[0].min(planes[1])), f64::from(planes[0].max(planes[1])));
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs());
        if !(close(near, least) && close(far, most) && close(fov, f64::from(dispatch_fov))) {
            return None;
        }
        let to_world = [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [back[0], back[1], back[2], 0.0],
            [at[0], at[1], at[2], 1.0],
        ];
        // The inverse of a rotation and a translation.
        let from_world = [
            [right[0], up[0], back[0], 0.0],
            [right[1], up[1], back[1], 0.0],
            [right[2], up[2], back[2], 0.0],
            [-dot(at, right), -dot(at, up), -dot(at, back), 1.0],
        ];
        // The camera looks down its negative third axis; depth runs from 0
        // at the near plane to 1 at the far one, or the other way round.
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = if depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View { to_world, from_world, to_clip, from_clip, near: near as f32, far: far as f32, fov: fov as f32, aspect: aspect as f32 })
    }

    /// This camera's clip space to `other`'s.
    fn clip_to_clip_of(&self, other: &View) -> M4 {
        mul(&mul(&mul(&self.from_clip, &self.to_world), &other.from_world), &other.to_clip)
    }

    /// The camera in the world: its right, up and forward axes and its
    /// position.
    fn axes(&self) -> [[f32; 3]; 4] {
        let row = |i: usize, sign: f64| [0, 1, 2].map(|j| (self.to_world[i][j] * sign) as f32);
        [row(0, 1.0), row(1, 1.0), row(2, -1.0), row(3, 1.0)]
    }
}

/// A list of ours and its allocator, the value of its queue's fence behind
/// its last run (our fence on the graphics queue, or the fence of a queue
/// of our own: `crate::fgqueue`), and that run's marks for the card's time.
struct OwnList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
    zones: crate::cardzones::OwnerLanded,
}

/// What the card's time goes under (`crate::cardzones`) in the list that
/// generates, before the generation; and in a list that shows a picture.
const CARD_KEPT: &str = "layer: frame generation's copies of the title's picture";
const CARD_SHOWN: &str = "layer: frame generation's pictures into the window";

/// Of lists whose last runs our fence was signalled `sent` behind (0: never
/// run), the places of those that have run by the fence's value `finished`,
/// in the order they ran.
fn ran_in_order(sent: impl Iterator<Item = u64>, finished: u64) -> Vec<usize> {
    let mut ran: Vec<(u64, usize)> = sent
        .enumerate()
        .filter(|&(_, sent)| sent != 0 && sent <= finished)
        .map(|(place, sent)| (sent, place))
        .collect();
    ran.sort_unstable();
    ran.into_iter().map(|(_, place)| place).collect()
}

/// The pictures of ours a frame goes through: the title's own, kept until
/// it is shown, and the generated ones; and our copies of the planes the
/// title lays over its picture, each with the format it is read in.
struct Pictures {
    kept: ID3D12Resource,
    generated: Vec<ID3D12Resource>,
    over: Vec<(ID3D12Resource, DXGI_FORMAT)>,
    made_for: (u32, u32, i32),
    /// Width, height and format of each of the title's planes over it.
    over_for: Vec<(u64, u32, i32)>,
}

/// What a generator's feature is made for: one is made again when any of
/// it changes.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Made {
    generator: Generator,
    /// The pictures' width, height and format.
    picture: (u32, u32, i32),
    render: [u32; 2],
    /// FSR's creation flags ([`crate::fsrfg::flags`]); 0 for DLSS.
    flags: u32,
}

/// A generator's feature: NGX's, or AMD's context.
struct Feature {
    of: Of,
    made_for: Made,
}

enum Of {
    Ngx(NgxFeature),
    Fsr(crate::fsrfg::Context),
    Mvfg(crate::mvfg::Context),
}

/// NGX's feature and the map it is evaluated with.
struct NgxFeature {
    handle: usize,
    params: usize,
}

impl Drop for NgxFeature {
    fn drop(&mut self) {
        let Some(ngx) = crate::dlss::ngx() else { return };
        let _held = crate::dlss::lock();
        // SAFETY: a handle and a map from the core; every list of ours that
        // evaluated the feature has run ([`Presenting::retire`], or waited
        // for when frame generation goes off: [`switch`]).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = %result_text(result), "DLSS frame generation: the feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
    }
}

// What waits to be shown and in what order, apart from the card and the
// window: `crate::fgpace` (its tests run it over frames no card ran).
use crate::fgpace::{self, Frame, Shown, Waits};

/// A set of our pictures, and the lists that last used it: what orders our
/// lists where they run on more than one queue (`crate::fgqueue`). A list
/// runs behind the last one on another queue that wrote what it reads, or
/// reads what it writes.
///
/// One set, written anew at each of the title's presents; or with
/// `LARP_FG_PICTURE_SETS=2` two, taken in turn, so that a frame's pictures
/// are still there to show after the title's next present
/// ([`picture_sets`]).
#[derive(Default)]
struct Set {
    pictures: Option<Arc<Pictures>>,
    /// Our fence's value behind the graphics queue's list that last wrote
    /// the kept picture and the planes over it.
    kept_at: u64,
    /// The list that generated last into the set, which reads the kept
    /// picture, the input copies and the colour without the interface and
    /// writes the generated pictures: its lane, and its queue's fence's
    /// value behind it.
    made_at: (usize, u64),
    /// The list that generated the first of those frames: the same list,
    /// or where the generation runs in two lists
    /// (`crate::fgqueue::evaluation_split`) the first of them, which the
    /// first generated picture's show stands behind.
    first_made_at: (usize, u64),
    /// The list that last put one of the set's pictures into the window's
    /// buffer: its lane and its queue's fence's value behind it.
    shown_at: (usize, u64),
}

/// The sets of our pictures: one, or with `LARP_FG_PICTURE_SETS=2` two.
///
/// With one set a frame's pictures have to be shown before the title's
/// next present, whose keeping writes them again: the pictures that wait
/// are let go or shown at once there ([`Presenting::catch_up`]), and the
/// steps between them cannot start later than a step after the present
/// ([`anchor_wait_cap`]). On a card that is the limit, the title presents
/// about half a frame before the card has run the frame, and the
/// generation ends later still: the first generated pictures then reach the
/// window together, and a gap of two steps and more follows the title's
/// own (`LARP_FG_STATS` says how the card had them).
///
/// With two sets, taken in turn, a frame's pictures stay as they are until
/// the present after the next: the steps start when the card has generated
/// the frame's first picture, however long after the present, each picture
/// follows the one before by a whole step, and the title's own is shown
/// three steps after the first, after the title's next present where that
/// is where it falls. No generated picture's list is then sent before the
/// card has generated it (the first one's neither: it waits with the
/// others), so the pictures keep their order on the queue. Meant for the
/// pictures on a queue of their own (`LARP_FG_SHOW_QUEUE`), where a list
/// runs when it is sent; on the graphics queue each still stands behind
/// what the title sent before it.
/// Two unless `LARP_FG_PICTURE_SETS=1`.
fn picture_sets() -> usize {
    static SETS: OnceLock<usize> = OnceLock::new();
    *SETS.get_or_init(|| if std::env::var("LARP_FG_PICTURE_SETS").is_ok_and(|v| v.trim() == "1") { 1 } else { 2 })
}

/// Says once which of frame generation's queue switches are on
/// (`crate::fgqueue`, [`picture_sets`], [`pace_from_made`]).
fn switches_said() {
    static SAID: Once = Once::new();
    SAID.call_once(|| {
        tracing::info!(
            "frame generation's queue switches: {}; LARP_FG_PICTURE_SETS={} LARP_FG_PACE_MADE={} LARP_FG_PACE_EACH={} \
             LARP_FG_PRESENT_UNLOCKED={}",
            fgqueue::switches(),
            picture_sets(),
            u8::from(pace_from_made()),
            u8::from(pace_each()),
            u8::from(present_unlocked()),
        );
    });
}

/// What waits to be shown, for `crate::fgqueue`'s watchdog: never blocks
/// (a lock held while it looks is said as such).
fn describe_waiting() -> String {
    let presenting = match PRESENTING.try_lock() {
        Ok(held) => held,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            return "the pictures' lock is held (a present, a list's submission or a wait of ours may be stuck)".into();
        }
    };
    let Some(p) = presenting.as_ref() else { return "frame generation is not presenting".into() };
    let now = Instant::now();
    let waiting = p
        .waiting
        .iter()
        .take(6)
        .map(|(at, shown, frame)| {
            let ms = if *at >= now { (*at - now).as_secs_f32() * 1e3 } else { -((now - *at).as_secs_f32() * 1e3) };
            format!("{shown:?} of frame {} set {} in {ms:.1} ms", frame.number, frame.set)
        })
        .collect::<Vec<_>>()
        .join("; ");
    let sets = (0..picture_sets())
        .map(|i| {
            let set = &p.sets[i];
            format!(
                "set {i}: kept graphics {}, made {:?}, first made {:?}, shown {:?}",
                set.kept_at, set.made_at, set.first_made_at, set.shown_at
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    format!(
        "frames {}, last list of ours {:?}, anchors {:?}, {} waiting [{waiting}], sets (lane, value) [{sets}]",
        p.frames,
        p.last_at,
        p.anchors,
        p.waiting.len()
    )
}

/// What a list on `lane` has to wait for on the other queues: of the
/// lists `behind` which it runs (each by its lane and its queue's fence's
/// value behind it), for each other lane the highest value the card has
/// not reached (`finished`: the values it has), 0 for none. Lists on its
/// own lane stand before it on the queue anyway.
fn waits_of(lane: usize, behind: &[(usize, u64)], finished: &[u64; LANES]) -> [u64; LANES] {
    let mut need = [0u64; LANES];
    for &(other, value) in behind {
        if other != lane && value > finished[other] {
            need[other] = need[other].max(value);
        }
    }
    need
}

#[cfg(test)]
#[test]
fn a_list_waits_only_for_lists_on_other_queues_the_card_has_not_run() {
    use fgqueue::{EVALUATION, GRAPHICS, SHOWN};
    // All on the graphics queue: no wait, whatever stands before.
    assert_eq!(waits_of(GRAPHICS, &[(GRAPHICS, 7), (GRAPHICS, 9)], &[3, u64::MAX, u64::MAX]), [0, 0, 0]);
    // The generation on its own queue behind the keeping (graphics, 12, not
    // run) and the last show (run already): one wait, for the keeping.
    assert_eq!(waits_of(EVALUATION, &[(GRAPHICS, 12), (SHOWN, 40)], &[11, 40, 5]), [12, 0, 0]);
    // A show behind the keeping (run) and the generation (not run).
    assert_eq!(waits_of(SHOWN, &[(GRAPHICS, 12), (EVALUATION, 6)], &[12, 40, 5]), [0, 0, 6]);
    // Two lists on one other queue: the later one.
    assert_eq!(waits_of(SHOWN, &[(GRAPHICS, 12), (GRAPHICS, 14)], &[11, 0, 0]), [14, 0, 0]);
    // The next keeping behind the last frame's show and generation, both run: none.
    assert_eq!(waits_of(GRAPHICS, &[(SHOWN, 40), (EVALUATION, 6)], &[12, 41, 6]), [0, 0, 0]);
    // ... and where the title's picture was shown late: behind that show.
    assert_eq!(waits_of(GRAPHICS, &[(SHOWN, 42), (EVALUATION, 6)], &[12, 41, 6]), [0, 42, 0]);
}

/// Everything the presenting side has, under one lock: the thread that
/// presents the title's frames and [`pacer`] take turns.
struct Presenting {
    swap_chain: IDXGISwapChain3,
    /// The size and format of the swap chain's buffers.
    window: ([u32; 2], DXGI_FORMAT),
    /// Signalled behind each list of ours on the graphics queue.
    fence: ID3D12Fence,
    /// The value last signalled behind a list of ours on the graphics queue.
    sent: u64,
    /// Auto-reset Win32 event signalled when `fence` reaches `sent`.
    event: HANDLE,
    /// Our lists, by the queue they run on (`crate::fgqueue`'s lanes): all
    /// on the graphics queue unless asked otherwise.
    lists: [Vec<OwnList>; LANES],
    /// Our pictures, a set a frame; one set unless [`picture_sets`] says two.
    sets: [Set; 2],
    /// The title's frames our lists ran for: the next one's set is this
    /// count's remainder by the sets.
    frames: u64,
    feature: Option<Arc<Feature>>,
    /// What a feature that could not be made was asked for: not asked again.
    refused: Option<Made>,
    /// Things lists of ours name, each until every queue's fence has passed
    /// the value last signalled on it when the thing was let go.
    retiring: Vec<([u64; LANES], Box<dyn std::any::Any + Send>)>,
    /// The list of ours that ran last, whatever it did: its lane and its
    /// queue's fence's value behind it.
    last_at: (usize, u64),
    /// The first generated picture of the title's last frame waits with
    /// the others (it is not shown at the title's present), and is counted
    /// as shown when it is: where no generated picture's list is sent
    /// before the card has generated it ([`pacer`]). That is with two sets
    /// of pictures ([`picture_sets`]), and where the generation ran on a
    /// queue of its own and the pictures are shown on the graphics queue: a
    /// wait for it there would hold the title's next frame behind the
    /// generation.
    first_waits: bool,
    /// `LARP_FG_CAPTURE`: the generated frames still to go by before our
    /// pictures of one are saved ([`Presenting::capture`]); 0: none asked.
    capture_in: u32,
    /// The pictures still to show, with their times: of the title's last
    /// frame, and with two sets of pictures those still to show of the frame
    /// before it, ahead of them.
    waiting: VecDeque<Waits>,
    /// The title's last present, and the time between its presents.
    last: Option<Instant>,
    interval: Duration,
    /// The last frame's camera, if the frame before this one was generated to.
    earlier: Option<View>,
    /// The next evaluation starts anew: the frame before it was not given
    /// to the feature.
    anew: bool,
    /// The time between the title's last two presents.
    step: Duration,
    failures: u32,
    /// The first generated picture of the title's last frame, until the card
    /// has made it: the lane of the list that shows it (where it waits with
    /// the others, [`Presenting::first_waits`]: that generates it), its
    /// queue's fence's value behind it, the title's present, and the
    /// frame's count.
    /// The frame's pictures that wait are shown at their steps from when it
    /// is made ([`pacer`]), not from the present: it is shown the moment it
    /// is made, a generation's time after the present, and the title's own
    /// picture, ready long before its time, would otherwise follow it by
    /// that much less than a step (short and long steps in turn).
    /// One a frame whose steps have not started, in their order, with
    /// [`pace_each`]; else at most the last frame's.
    anchors: VecDeque<fgpace::Anchor>,
    /// Every picture [`Self::show`] presents, from the title's present (the first generated
    /// one, and the title's own when generation fails) and from [`pacer`] (the rest).
    meter: ShownMeter,
}

// SAFETY: host objects that are free-threaded (a swap chain, a fence, lists
// used by whoever holds the lock) and plain values.
unsafe impl Send for Presenting {}
// SAFETY: two integers that name NGX objects, used under `crate::dlss::lock`.
unsafe impl Send for NgxFeature {}
// SAFETY: as above.
unsafe impl Sync for NgxFeature {}

static PRESENTING: Mutex<Option<Presenting>> = Mutex::new(None);

/// Told when [`Presenting::waiting`] gains a picture.
static WAITING: Condvar = Condvar::new();

/// Auto-reset Win32 event handle stored as `usize`, signalled when a new present arrives
/// so [`pacer`] wakes immediately from fence-event waits too.
fn pacer_wake_event() -> Option<HANDLE> {
    static WAKE: OnceLock<Option<usize>> = OnceLock::new();
    (*WAKE.get_or_init(|| {
        // SAFETY: plain auto-reset event creation.
        unsafe { CreateEventW(None, false, false, None) }
            .ok()
            .map(|h| h.0 as usize)
    }))
    .map(|raw| HANDLE(raw as *mut c_void))
}

fn wake_pacer() {
    if let Some(wake) = pacer_wake_event() {
        // SAFETY: live Win32 event handle created by `pacer_wake_event`.
        unsafe {
            let _ = SetEvent(wake);
        }
    }
    WAITING.notify_one();
}

/// Taken from before a picture of ours asks for the window's current
/// buffer until its Present has been made ([`Presenting::show_sent`],
/// [`Unpresented`]): the pictures' lists and Presents keep their order
/// whether or not the pictures' lock is held over the Present. Taken with
/// [`PRESENTING`] held, or alone by [`Unpresented`] (never the other way
/// round: no thread holding it waits for [`PRESENTING`]).
static SHOWING: Mutex<()> = Mutex::new(());

/// A picture of ours whose list was sent, and whose Present is to follow:
/// with [`SHOWING`] held until then.
struct Unpresented {
    swap_chain: IDXGISwapChain3,
    _order: MutexGuard<'static, ()>,
}

impl Unpresented {
    fn present(self, host: &Host) {
        let _zone = larp_tracy::zone!("frame generation: swap chain Present");
        let called = Instant::now();
        // Our swap chain, whose current buffer a list on its queue writes
        // (the graphics queue, or with the swap chain on a queue of our own
        // that queue, under its lock).
        crate::host::presented(host.present_swap_chain(&self.swap_chain, false));
        PRESENT_CALLS.add(called.elapsed());
        PRESENTED.fetch_add(1, Relaxed);
    }
}

/// Every Present of ours waited for, before the title's or a picture's own
/// is made ([`SHOWING`]): where nothing of ours waits to be shown any more,
/// before the caller presents the frame itself or the swap chain's buffers
/// are made again.
fn presents_made() {
    drop(held(&SHOWING));
}

/// `LARP_FG_PRESENT_UNLOCKED` (on unless `0`): [`pacer`] makes a picture's
/// Present without the pictures' lock ([`PRESENTING`]), which the title's
/// present then does not wait for behind it (only for the list being sent;
/// [`SHOWING`] keeps the order of the Presents). Off: the Present is made
/// under the lock, as before.
fn present_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_FG_PRESENT_UNLOCKED").map_or(true, |v| v.trim() != "0"))
}

/// Times summed for the 5-second line of what was shown ([`ShownMeter`]),
/// in microseconds: the sum, the most, how many.
struct Waited {
    sum: AtomicU64,
    most: AtomicU64,
    count: AtomicU64,
}

impl Waited {
    const fn new() -> Waited {
        Waited { sum: AtomicU64::new(0), most: AtomicU64::new(0), count: AtomicU64::new(0) }
    }

    fn add(&self, took: Duration) {
        let us = took.as_micros().min(u128::from(u64::MAX)) as u64;
        self.sum.fetch_add(us, Relaxed);
        self.most.fetch_max(us, Relaxed);
        self.count.fetch_add(1, Relaxed);
    }

    /// (sum, most, count) since the last take, and from 0 again.
    fn take(&self) -> (u64, u64, u64) {
        (self.sum.swap(0, Relaxed), self.most.swap(0, Relaxed), self.count.swap(0, Relaxed))
    }
}

/// How long the title's present waited for the pictures' lock.
static TITLE_WAITED: Waited = Waited::new();
/// How long a picture of ours waited for a Present of ours still being made.
static SHOWING_WAITED: Waited = Waited::new();
/// How long our pictures' Present calls took.
static PRESENT_CALLS: Waited = Waited::new();

impl Drop for Presenting {
    fn drop(&mut self) {
        if !self.event.is_invalid() {
            // SAFETY: `self.event` is owned by `Presenting` and unused after drop.
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }
}

impl Presenting {
    fn new(host: &Host, swap_chain: &IDXGISwapChain3, window: ([u32; 2], DXGI_FORMAT)) -> Option<Presenting> {
        // The queues of our own that are asked for, if not made with the swap chain.
        fgqueue::prepare(&host.device);
        // SAFETY: plain object creation.
        let fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        // SAFETY: plain auto-reset event creation.
        let event = unsafe { CreateEventW(None, false, false, None) }.ok()?;
        fgqueue::watch_graphics(&fence, describe_waiting);
        switches_said();
        Some(Presenting {
            swap_chain: swap_chain.clone(),
            window,
            fence,
            sent: 0,
            event,
            lists: Default::default(),
            sets: Default::default(),
            frames: 0,
            feature: None,
            refused: None,
            retiring: Vec::new(),
            last_at: (fgqueue::GRAPHICS, 0),
            first_waits: false,
            capture_in: 0,
            waiting: VecDeque::new(),
            last: None,
            interval: Duration::from_micros(33_333),
            earlier: None,
            anew: true,
            step: Duration::from_micros(33_333),
            failures: 0,
            anchors: VecDeque::new(),
            meter: ShownMeter::new(),
        })
    }

    /// The value of each lane's fence the card has reached (ours on the
    /// graphics queue; the highest there is for a lane not in use).
    fn finished(&self) -> [u64; LANES] {
        fgqueue::finished(&self.fence)
    }

    /// The value last signalled on each lane's fence.
    fn signalled(&self) -> [u64; LANES] {
        fgqueue::signalled(self.sent)
    }

    /// The fence of lane `lane`.
    fn fence_of(&self, lane: usize) -> &ID3D12Fence {
        fgqueue::own(lane).map_or(&self.fence, |own| own.fence())
    }

    /// With the card's time summed (`crate::cardzones::times`): every list
    /// of ours that has run lands its marks, in the order the lists ran.
    /// (A list landed already lands nothing.)
    fn land(&mut self) {
        if !crate::cardzones::times() {
            return;
        }
        // (Only the graphics queue's lists take marks.)
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        let lists = &mut self.lists[fgqueue::GRAPHICS];
        for place in ran_in_order(lists.iter().map(|l| l.sent), finished) {
            lists[place].zones.landed();
        }
    }

    /// Records with `record` into a list of ours whose last run has
    /// finished (a new one if none has), runs it on the queue of `lane`
    /// (`crate::fgqueue`: the graphics queue, or a queue of our own) and
    /// signals that queue's fence behind it: the value, or none if there
    /// was no list or it did not run. `behind`: lists the card has to have
    /// run before this one, each by its lane and its fence's value; for
    /// those on another queue that the card has not run yet, a wait is put
    /// on this list's queue ahead of it (those on its own queue stand
    /// before it anyway). The card's time in a list on the graphics queue
    /// goes under `name` up to where `record` marks another
    /// (`crate::cardzones::OwnerLanded::mark`); lists on our own queues
    /// take no marks.
    fn run(
        &mut self,
        host: &Host,
        lane: usize,
        behind: &[(usize, u64)],
        name: &'static str,
        record: impl FnOnce(&ID3D12GraphicsCommandList, &crate::cardzones::OwnerLanded),
    ) -> Option<u64> {
        let queue = fgqueue::own(lane);
        let lane = if queue.is_some() { lane } else { fgqueue::GRAPHICS };
        let graphics = queue.is_none();
        let finished = self.finished();
        self.retiring.retain(|(values, _)| values.iter().zip(&finished).any(|(value, finished)| value > finished));
        // (Behind the fence's reading: the list taken below has landed.)
        self.land();
        let kind = queue.map_or(D3D12_COMMAND_LIST_TYPE_DIRECT, |queue| queue.kind());
        let index = match self.lists[lane].iter().position(|l| l.sent <= finished[lane]) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(kind)?;
                        let list: ID3D12GraphicsCommandList = host.device.CreateCommandList(0, kind, &allocator, None)?;
                        list.Close()?;
                        Ok(OwnList {
                            allocator,
                            list,
                            sent: 0,
                            zones: Default::default(),
                        })
                    })()
                };
                match made {
                    Ok(list) => {
                        self.lists[lane].push(list);
                        self.lists[lane].len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no host list");
                        return None;
                    }
                }
            }
        };
        let need = waits_of(lane, behind, &finished);
        let after: Vec<(&ID3D12Fence, u64)> = (0..LANES)
            .filter(|&other| need[other] != 0)
            .map(|other| (fgqueue::own(other).map_or(&self.fence, |own| own.fence()), need[other]))
            .collect();
        let own = &mut self.lists[lane][index];
        // SAFETY: the list's last run has finished; `record` records into
        // an open list; the list is closed before it runs.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                if graphics {
                    own.zones.begin(&own.list, name);
                }
                record(&own.list, &own.zones);
                if graphics {
                    own.zones.close(host, &own.list);
                }
                own.list.Close()?;
                match queue {
                    Some(queue) => queue.run(&own.list, &after),
                    None => {
                        host.run_own_behind(&own.list, &self.fence, self.sent + 1, &after)?;
                        Ok(self.sent + 1)
                    }
                }
            })()
        };
        match ran {
            Ok(value) => {
                if graphics {
                    self.sent = value;
                    fgqueue::graphics_signalled(value);
                }
                own.sent = value;
                self.last_at = (lane, value);
                Some(value)
            }
            Err(e) => {
                own.zones.not_sent();
                tracing::warn!(error = %e, "frame generation: a list of ours did not run");
                None
            }
        }
    }

    /// Keeps `thing` until the lists of ours run last on every queue have
    /// finished.
    fn retire(&mut self, thing: Box<dyn std::any::Any + Send>) {
        self.retiring.push((self.signalled(), thing));
    }

    /// `LARP_FG_CAPTURE`: saves our pictures of the frame just generated
    /// (the title's own as kept and each generated one, as the card has
    /// them once the generation has run) into the capture folder, as
    /// `fg-<nnn>-kept.png` and `fg-<nnn>-g<i>.png`, at half size as every
    /// captured picture: what a frame comparison of a build that moves the
    /// generation or the pictures to other queues looks at. Read back on a
    /// list of the graphics queue behind the generation (for this one frame
    /// the queue waits for it), which is waited for here: a frame with a
    /// capture is a slow one.
    fn capture(&mut self, host: &Host, pictures: &Pictures, set: usize) {
        static SAVED: AtomicU32 = AtomicU32::new(0);
        let behind = [(fgqueue::GRAPHICS, self.sets[set].kept_at), self.sets[set].made_at];
        let mut read = Vec::new();
        let ran = self.run(host, fgqueue::GRAPHICS, &behind, CARD_KEPT, |list, _| {
            let named = std::iter::once(("kept".to_owned(), &pictures.kept))
                .chain(pictures.generated.iter().enumerate().map(|(i, g)| (format!("g{i}"), g)));
            for (name, texture) in named {
                // (Their state of rest is one a copy reads from.)
                if let Some(back) = crate::capture::read_back(&host.device, list, texture) {
                    read.push((name, back));
                }
            }
        });
        if ran.is_none() {
            return;
        }
        self.wait();
        let number = SAVED.fetch_add(1, Relaxed);
        for (name, (buffer, footprint)) in &read {
            crate::capture::save_read_back_as(&format!("fg-{number:03}-{name}"), buffer, footprint);
        }
        tracing::info!(number, pictures = read.len(), "frame generation: its pictures of a frame saved (LARP_FG_CAPTURE)");
    }

    /// Shows one of our pictures, of set `set`: put into the swap chain's
    /// buffer on a list of ours, with the planes over it, then presented.
    fn show(&mut self, host: &Host, shown: Shown, set: usize) {
        if let Some(sent) = self.show_sent(host, shown, set) {
            sent.present(host);
        }
    }

    /// [`Self::show`] up to its Present: the picture's list is sent, and the
    /// Present that is to follow it comes back, holding [`SHOWING`] (no other
    /// picture's list or Present comes between). [`pacer`] makes that call
    /// without the pictures' lock where [`present_unlocked`] says so.
    fn show_sent(&mut self, host: &Host, shown: Shown, set: usize) -> Option<Unpresented> {
        // Before the window's current buffer is asked for: a Present of ours
        // still being made moves it on.
        let asked = Instant::now();
        let order = held(&SHOWING);
        SHOWING_WAITED.add(asked.elapsed());
        let pictures = self.sets[set].pictures.clone()?;
        let source = match shown {
            Shown::Kept => &pictures.kept,
            Shown::Generated(i) => &pictures.generated[i],
        };
        // SAFETY: our swap chain.
        let back = unsafe {
            let index = self.swap_chain.GetCurrentBackBufferIndex();
            self.swap_chain.GetBuffer::<ID3D12Resource>(index)
        };
        let Ok(back) = back else { return None };
        let (size, format) = self.window;
        // Copied where it has the window's size, drawn stretched where not.
        let whole = [pictures.made_for.0, pictures.made_for.1] == size
            && !crate::planes::exposure_active()
            && crate::planes::aspect_viewport(size).is_none();
        // On the queue of the window's pictures (`crate::fgqueue`: the
        // graphics queue unless asked otherwise), behind the lists that
        // wrote what it reads where they ran on another: the keeping (the
        // kept picture and the planes over it), and for a generated picture
        // the generation. (On the graphics queue that wait is never put:
        // [`pacer`] sends a generated picture's list only once the card has
        // generated it, [`Presenting::first_waits`].)
        let lane = fgqueue::show_lane();
        let behind = [(fgqueue::GRAPHICS, self.sets[set].kept_at), self.made_for(shown, set)];
        let behind = if shown == Shown::Kept { &behind[..1] } else { &behind[..] };
        let rest = picture_rest();
        // The layer's panel over the picture, if one shows: its buffer.
        let mut panel = None;
        let ran = self.run(host, lane, behind, CARD_SHOWN, |list, _| {
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                if *state != next {
                    // SAFETY: an open list of ours and the swap chain's
                    // current buffer, in the state the list left it in.
                    unsafe { list.ResourceBarrier(&[transition(&back, *state, next)]) };
                    *state = next;
                }
            };
            // SAFETY: an open list of ours, the swap chain's current buffer
            // and textures of ours in their states of rest.
            unsafe {
                if whole {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    list.CopyResource(&back, source);
                }
                if !whole || !pictures.over.is_empty() {
                    to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if !whole {
                        // (Where the picture's state of rest is not one a draw reads from.)
                        let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
                        let moved = rest.0 & read.0 == 0;
                        if moved {
                            list.ResourceBarrier(&[transition(source, rest, read)]);
                        }
                        crate::planes::record(host, list, &back, size, format, source, DXGI_FORMAT(pictures.made_for.2), false);
                        if moved {
                            list.ResourceBarrier(&[transition(source, read, rest)]);
                        }
                    }
                    for (plane, viewed) in &pictures.over {
                        crate::planes::record(host, list, &back, size, format, plane, *viewed, true);
                    }
                }
                if crate::overlay::shown() {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    panel = crate::overlay::record(host, list, &back, format, size[0], size[1]);
                }
                to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
            }
        });
        if let Some(panel) = panel {
            // Until that list has run (or at once, if it did not).
            self.retire(Box::new(panel));
        }
        let value = ran?;
        self.sets[set].shown_at = (lane, value);
        // (Counted at the Present's call, which follows.)
        let now = Instant::now();
        // The first generated picture is counted when the card has made it
        // (`ShownMeter::anchored`), where the pacer waits for that and the
        // picture was shown at the title's present.
        if !(shown == Shown::Generated(0) && pace_from_made() && !self.first_waits) {
            self.meter.shown(shown, 0, now);
        }
        let did = if shown == Shown::Kept { Did::ShownKept } else { Did::ShownGenerated };
        fgqueue::watch(lane, self.fence_of(lane), value, did, self.last.unwrap_or(now));
        Some(Unpresented { swap_chain: self.swap_chain.clone(), _order: order })
    }

    /// The list that generated the picture `shown` of set `set`: its lane
    /// and its queue's fence's value behind it (for the title's own
    /// picture, which no list generates, the last generation's: not used).
    fn made_for(&self, shown: Shown, set: usize) -> (usize, u64) {
        if shown == Shown::Generated(0) { self.sets[set].first_made_at } else { self.sets[set].made_at }
    }

    /// The title's next frame is here, which writes the pictures of set
    /// `only` anew (`None`: nothing of ours may wait any longer, the frame
    /// is shown as it is or frame generation goes off): of what still
    /// waits of those sets, the generated pictures are let go and the
    /// title's own picture is shown now. With one set that is everything
    /// that waits; with two, the last frame's pictures go on waiting for
    /// their times.
    fn catch_up(&mut self, host: &Host, only: Option<usize>) {
        let (own, let_go) = fgpace::catch_up(&mut self.waiting, &mut self.anchors, only);
        DROPPED.fetch_add(let_go, Relaxed);
        for frame in own {
            LATE.fetch_add(1, Relaxed);
            self.show(host, Shown::Kept, frame.set);
        }
    }

    /// Waits until every list of ours has run, on every queue (bounded: a
    /// removed device never signals).
    fn wait(&self) {
        let until = Instant::now() + Duration::from_secs(2);
        // SAFETY: our fence.
        if unsafe { self.fence.GetCompletedValue() } < self.sent {
            // SAFETY: our fence and event; wait at most 2 seconds.
            if !self.event.is_invalid() && unsafe { self.fence.SetEventOnCompletion(self.sent, self.event) }.is_ok() {
                // SAFETY: live event handle with finite timeout.
                unsafe { WaitForSingleObject(self.event, 2000) };
            }
        }
        // (What is left: the graphics queue's without an event, and the
        // lists on queues of our own.)
        let signalled = self.signalled();
        while self.finished().iter().zip(&signalled).any(|(finished, signalled)| finished < signalled) && Instant::now() < until {
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// Our pictures of set `set` for a frame of this size and format, with
    /// `count` generated ones, and our copies for the planes `over` it.
    fn pictures_for(
        &mut self,
        set: usize,
        size: [u32; 2],
        format: DXGI_FORMAT,
        count: usize,
        over: &[Over],
    ) -> Option<Arc<Pictures>> {
        let key = (size[0], size[1], format.0);
        let (over_descs, over_for): (Vec<_>, Vec<_>) = over.iter().map(|plane| describe(&plane.0.texture)).unzip();
        if let Some(p) = self.sets[set]
            .pictures
            .as_ref()
            .filter(|p| p.made_for == key && p.generated.len() == count && p.over_for == over_for)
        {
            return Some(p.clone());
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let rest = picture_rest();
        let kept = texture(&desc, rest)?;
        let generated = (0..count).map(|_| texture(&desc, rest)).collect::<Option<Vec<_>>>()?;
        // As the title's, less what only its own use needs: a copy is
        // written by copies and read by the draw.
        let over = over_descs
            .into_iter()
            .zip(over)
            .map(|(mut desc, plane)| {
                desc.Alignment = 0;
                desc.Flags = D3D12_RESOURCE_FLAG_NONE;
                Some((texture(&desc, OVER_REST)?, plane.1))
            })
            .collect::<Option<Vec<_>>>()?;
        let made = Arc::new(Pictures { kept, generated, over, made_for: key, over_for });
        if let Some(old) = self.sets[set].pictures.replace(made.clone()) {
            self.retire(Box::new(old));
        }
        Some(made)
    }
}

/// Makes the feature `made` names (NGX's on `list`).
fn make_feature(list: &ID3D12GraphicsCommandList, made: Made) -> Option<Feature> {
    let _zone = larp_tracy::zone!("frame generation: make the feature");
    let (picture, render) = (made.picture, made.render);
    // (What the feature takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    memory("right before the frame generation feature is made");
    let of = match made.generator {
        Generator::Dlss => make_ngx(list, picture, render).map(Of::Ngx),
        generator @ (Generator::Fsr | Generator::Ditto) => match crate::fsrfg::Context::make(
            generator.library(),
            [picture.0, picture.1],
            DXGI_FORMAT(picture.2),
            render,
            made.flags,
        ) {
            Ok(context) => Some(Of::Fsr(context)),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    flags = format_args!("{:#x}", made.flags),
                    "{} frame generation: {why}; the title's frames are presented as they are",
                    generator.name()
                );
                None
            }
        },
        Generator::Mvfg => match crate::mvfg::Context::make([picture.0, picture.1], DXGI_FORMAT(picture.2), render) {
            Ok(context) => Some(Of::Mvfg(context)),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    "MVFG frame generation: {why}; the title's frames are presented as they are"
                );
                None
            }
        },
    };
    memory("right after the frame generation feature is made");
    let of = of?;
    FEATURES[made.generator.index()].fetch_add(1, Relaxed);
    match &of {
        Of::Ngx(_) => tracing::info!(
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            generated_each = generated_each(),
            "DLSS frame generation: feature made"
        ),
        Of::Fsr(context) => {
            if made.generator == Generator::Fsr {
                *held(&FSR_RUNS) = Some(context.provider.clone());
            }
            tracing::info!(
                picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                render = format_args!("{}x{}", render[0], render[1]),
                flags = format_args!("{:#x}", made.flags),
                version = %context.provider,
                card_memory_mb = context.memory / (1 << 20),
                "{} frame generation: context made",
                made.generator.name()
            );
        }
        Of::Mvfg(context) => tracing::info!(
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            card_memory_mb = context.memory / (1 << 20),
            generated_each = generated_each(),
            "MVFG frame generation: context made"
        ),
    }
    Some(Feature { of, made_for: made })
}

/// Makes NGX's feature on `list` for pictures of `picture` and inputs of
/// `render`.
fn make_ngx(list: &ID3D12GraphicsCommandList, picture: (u32, u32, i32), render: [u32; 2]) -> Option<NgxFeature> {
    let ngx = crate::dlss::ngx()?;
    let _held = crate::dlss::lock();
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        tracing::error!(result = %result_text(result), "DLSS frame generation: no parameter map");
        return None;
    }
    let map = Map { params, layout: ngx.layout };
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", picture.0);
    map.set_u32(c"Height", picture.1);
    map.set_u32(c"DLSSG.BackbufferFormat", picture.2 as u32);
    map.set_u32(c"DLSSG.InternalWidth", render[0]);
    map.set_u32(c"DLSSG.InternalHeight", render[1]);
    map.set_u32(c"DLSSG.DynamicResolution", 0);
    crate::mfg::try_unlock_loaded_providers();
    let mut handle = std::ptr::null_mut();
    // SAFETY: an open list of ours, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list.as_raw(), NGX_FEATURE_FRAME_GENERATION, params, &mut handle) };
    crate::mfg::try_unlock_loaded_providers();
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        tracing::error!(
            result = %result_text(result),
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            "DLSS frame generation: the feature could not be made; the title's frames are presented as they are"
        );
        if refused_at_any_size(result) {
            give_up(
                Generator::Dlss,
                format_args!("NGX would not make the feature ({})", result_text(result)),
                || {
                    to_try(
                        Generator::Dlss,
                        crate::dlss::model_folder().is_some(),
                        dlssg_version,
                    )
                },
            );
        }
        return None;
    }
    Some(NgxFeature { handle: handle as usize, params: params as usize })
}

/// Whether NGX's `result` for making the frame generation feature says this
/// system cannot run it at any size or format (`FeatureNotSupported`,
/// `FeatureNotFound`): then it is given up for the run, where other refusals
/// are kept for the pictures they were for, as other ones may be made.
fn refused_at_any_size(result: u32) -> bool {
    matches!(result, 0xBAD0_0001 | 0xBAD0_0004)
}

/// What one of NGX's evaluations is told, besides its index.
struct Evaluation<'a> {
    feature: &'a NgxFeature,
    pictures: &'a Pictures,
    inputs: &'a Inputs,
    view: &'a View,
    clip_to_earlier: [[f32; 4]; 4],
    earlier_to_clip: [[f32; 4]; 4],
    reset: bool,
    count: u32,
    /// The colour without the interface (`crate::hudless`), read as
    /// `DLSSG.HUDLess`; none: the input stays empty.
    hudless: Option<&'a ID3D12Resource>,
}

/// Evaluates NGX's generated frame `index` (from 1) on `list`; the result
/// code.
fn evaluate(list: &ID3D12GraphicsCommandList, e: &Evaluation, index: u32) -> u32 {
    let Some(ngx) = crate::dlss::ngx() else { return 0xBAD0_0000 };
    let map = Map { params: e.feature.params as *mut Params, layout: ngx.layout };
    let (inputs, view) = (e.inputs, e.view);
    let to_clip = single(&view.to_clip);
    let from_clip = single(&view.from_clip);
    let identity = single(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]);
    let [right, up, forward, at] = view.axes();
    let (width, height) = (inputs.render[0].max(1) as f32, inputs.render[1].max(1) as f32);
    let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
    let _held = crate::dlss::lock();
    map.set_resource(c"DLSSG.Backbuffer", e.pictures.kept.as_raw());
    map.set_resource(c"DLSSG.MVecs", inputs.copies.vectors.as_raw());
    map.set_resource(c"DLSSG.Depth", inputs.copies.depth.as_raw());
    map.set_resource(
        c"DLSSG.HUDLess",
        e.hudless.map_or(std::ptr::null_mut(), |t| t.as_raw() as *mut c_void),
    );
    map.set_resource(c"DLSSG.UI", std::ptr::null_mut());
    map.set_resource(c"DLSSG.UIAlpha", std::ptr::null_mut());
    map.set_resource(c"DLSSG.BidirectionalDistortionField", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputInterpolated", e.pictures.generated[index as usize - 1].as_raw());
    map.set_resource(c"DLSSG.OutputReal", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputDisableInterpolation", std::ptr::null_mut());
    map.set_u32(c"DLSSG.MultiFrameCount", e.count);
    map.set_u32(c"DLSSG.MultiFrameIndex", index);
    map.set_pointer(c"DLSSG.CameraViewToClip", to_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToCameraView", from_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToLensClip", identity.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToPrevClip", e.clip_to_earlier.as_ptr().cast());
    map.set_pointer(c"DLSSG.PrevClipToClip", e.earlier_to_clip.as_ptr().cast());
    // The upscaler's jitter is in render pixels; in clip space as the title
    // gives it to its shaders: twice it, with y down, over the size.
    map.set_f32(c"DLSSG.JitterOffsetX", 2.0 * inputs.jitter[0] / width);
    map.set_f32(c"DLSSG.JitterOffsetY", -2.0 * inputs.jitter[1] / height);
    map.set_f32(c"DLSSG.MvecScaleX", scale(inputs.vectors_scale[0]));
    map.set_f32(c"DLSSG.MvecScaleY", scale(inputs.vectors_scale[1]));
    map.set_f32(c"DLSSG.CameraPinholeOffsetX", 0.0);
    map.set_f32(c"DLSSG.CameraPinholeOffsetY", 0.0);
    for (names, v) in [
        ([c"DLSSG.CameraPosX", c"DLSSG.CameraPosY", c"DLSSG.CameraPosZ"], at),
        ([c"DLSSG.CameraUpX", c"DLSSG.CameraUpY", c"DLSSG.CameraUpZ"], up),
        ([c"DLSSG.CameraRightX", c"DLSSG.CameraRightY", c"DLSSG.CameraRightZ"], right),
        ([c"DLSSG.CameraFwdX", c"DLSSG.CameraFwdY", c"DLSSG.CameraFwdZ"], forward),
    ] {
        for (name, value) in names.into_iter().zip(v) {
            map.set_f32(name, value);
        }
    }
    map.set_f32(c"DLSSG.CameraNear", view.near);
    map.set_f32(c"DLSSG.CameraFar", view.far);
    map.set_f32(c"DLSSG.CameraFOV", view.fov);
    map.set_f32(c"DLSSG.CameraAspectRatio", view.aspect);
    map.set_u32(c"DLSSG.ColorBuffersHDR", u32::from(e.pictures.made_for.2 == DXGI_FORMAT_R16G16B16A16_FLOAT.0));
    map.set_u32(c"DLSSG.DepthInverted", u32::from(inputs.depth_inverted));
    map.set_u32(c"DLSSG.CameraMotionIncluded", 1);
    map.set_u32(c"DLSSG.Reset", u32::from(e.reset && index == 1));
    map.set_u32(c"DLSSG.NotRenderingGameFrames", 0);
    map.set_u32(c"DLSSG.OrthoProjection", 0);
    map.set_u32(c"DLSSG.MvecDilated", 0);
    map.set_u32(c"DLSSG.MvecJittered", u32::from(inputs.vectors_jittered));
    map.set_u32(c"DLSSG.MenuDetectionEnabled", 0);
    // The title's textures may be larger than the part a frame uses.
    for (base, size, used) in [
        ([c"DLSSG.MVecsSubrectBaseX", c"DLSSG.MVecsSubrectBaseY"], [c"DLSSG.MVecsSubrectWidth", c"DLSSG.MVecsSubrectHeight"], inputs.vectors_size),
        ([c"DLSSG.DepthSubrectBaseX", c"DLSSG.DepthSubrectBaseY"], [c"DLSSG.DepthSubrectWidth", c"DLSSG.DepthSubrectHeight"], inputs.render),
    ] {
        map.set_u32(base[0], 0);
        map.set_u32(base[1], 0);
        map.set_u32(size[0], used[0]);
        map.set_u32(size[1], used[1]);
    }
    // SAFETY: an open list of ours, a live feature and its map; the
    // matrices the map points to live until the call returns.
    unsafe { (ngx.evaluate)(list.as_raw(), e.feature.handle as *const c_void, map.params, std::ptr::null()) }
}

/// Why a generation failed where NGX's evaluation returned the failure
/// `result`.
fn evaluation_failure(result: u32) -> String {
    format!("an evaluation returned {}", result_text(result))
}

#[cfg(test)]
#[test]
fn a_failed_evaluation_names_its_result() {
    assert!(
        evaluation_failure(0xBAD0_0005)
            .starts_with("an evaluation returned 0xbad00005 (InvalidParameter: ")
    );
}

/// A plane the title lays over its picture (a title texture's host copy)
/// and the format it is read in.
pub(crate) type Over<'a> = (&'a crate::resource::HostTexture, DXGI_FORMAT);

/// The keeping of a present, recorded into `list` (on the graphics queue):
/// the title's picture `shown` copied into our kept one and each plane
/// `over` it into our copy of it. The kept picture is taken from `rest` and
/// left in `leave`.
///
/// # Safety
///
/// An open list of ours; the title's textures, read where the layouts they
/// have hold a copy's read or bracketed to where one does
/// (`crate::barriers::bracket`); our pictures and copies in their states of
/// rest.
unsafe fn keep(
    list: &ID3D12GraphicsCommandList,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    pictures: &Pictures,
    rest: D3D12_RESOURCE_STATES,
    leave: D3D12_RESOURCE_STATES,
) {
    // SAFETY: the caller's.
    unsafe {
        let (mut read, mut unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
        for plane in over {
            let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_COPY_SOURCE);
            read.extend(there);
            unread.extend(from);
        }
        crate::barriers::record_textures(list, &read);
        list.ResourceBarrier(&[transition(&pictures.kept, rest, D3D12_RESOURCE_STATE_COPY_DEST)]);
        list.CopyResource(&pictures.kept, &shown.texture);
        for ((ours, _), plane) in pictures.over.iter().zip(over) {
            list.ResourceBarrier(&[transition(ours, OVER_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.CopyResource(ours, &plane.0.texture);
            list.ResourceBarrier(&[transition(ours, D3D12_RESOURCE_STATE_COPY_DEST, OVER_REST)]);
        }
        crate::barriers::record_textures(list, &unread);
        list.ResourceBarrier(&[transition(&pictures.kept, D3D12_RESOURCE_STATE_COPY_DEST, leave)]);
    }
}

/// What a generation is told, besides its feature.
struct Generation<'a> {
    pictures: &'a Pictures,
    inputs: &'a Inputs,
    view: &'a View,
    /// The camera of the frame before.
    earlier: &'a View,
    reset: bool,
    /// The frames generated.
    each: u32,
    /// The colour without the interface (`crate::hudless`), if there is one.
    hudless: Option<&'a ID3D12Resource>,
    swap_chain: *mut c_void,
    frame_ms: f32,
    size: [u32; 2],
    format: DXGI_FORMAT,
}

/// The generation of a present, recorded into `list`: the frames between
/// the last kept picture and this one, by `feature` (none: no feature could
/// be made, and nothing is generated). The kept picture is taken from
/// `kept` to the state the generators read it in, and left in `rest`. Why
/// the generation failed, if it did.
///
/// `frames`: which of the frames (from 1) the list generates. All of them,
/// but where DLSS's generation runs on a queue of its own in two lists
/// (`crate::fgqueue::evaluation_split`): the first frame's, then the
/// others', so that the first picture is there to show a third of the
/// generation's time in. Each list takes the pictures it names from their
/// states of rest and leaves them there.
///
/// # Safety
///
/// An open list of ours, on a queue that runs it behind the keeping; our
/// pictures and copies in their states of rest (the kept picture in
/// `kept`), which they are left in.
unsafe fn generate(
    list: &ID3D12GraphicsCommandList,
    zones: &crate::cardzones::OwnerLanded,
    feature: Option<&Feature>,
    g: &Generation,
    frames: std::ops::RangeInclusive<u32>,
    kept: D3D12_RESOURCE_STATES,
    rest: D3D12_RESOURCE_STATES,
) -> Option<String> {
    let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let (pictures, inputs, view, hudless) = (g.pictures, g.inputs, g.view, g.hudless);
    // The generated pictures the list writes.
    let written = &pictures.generated[(*frames.start() as usize - 1).min(pictures.generated.len())
        ..(*frames.end() as usize).min(pictures.generated.len())];
    let mut failure = None;
    // SAFETY: the caller's.
    unsafe {
        if kept != read {
            list.ResourceBarrier(&[transition(&pictures.kept, kept, read)]);
        }
        if let Some(feature) = feature {
            let to_write: Vec<_> = written
                .iter()
                .map(|g| transition(g, rest, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
                .collect();
            list.ResourceBarrier(&to_write);
            // The colour without the interface, read by the evaluation
            // (ours, a copy's destination at rest).
            if let Some(hudless) = hudless {
                list.ResourceBarrier(&[transition(hudless, D3D12_RESOURCE_STATE_COPY_DEST, read)]);
            }
            zones.mark(list, feature.made_for.generator.card_name());
            match &feature.of {
                Of::Ngx(ngx) => {
                    let evaluation = Evaluation {
                        feature: ngx,
                        pictures,
                        inputs,
                        view,
                        clip_to_earlier: single(&view.clip_to_clip_of(g.earlier)),
                        earlier_to_clip: single(&g.earlier.clip_to_clip_of(view)),
                        reset: g.reset,
                        count: g.each,
                        hudless,
                    };
                    for index in frames.clone() {
                        let result = evaluate(list, &evaluation, index);
                        if !succeeded(result) {
                            failure = Some(evaluation_failure(result));
                            break;
                        }
                    }
                }
                Of::Fsr(context) => {
                    // DittoSR's generation ignores the picture without the
                    // interface its configuration names, and moves all it is
                    // given: it is given that picture, and the interface is
                    // put back over its frame, unmoved ([`crate::mvfg::interface`]).
                    let bare = hudless.filter(|h| {
                        context.library() == crate::ffx::Library::Ditto && crate::mvfg::interface_ready() && {
                            let (a, b) = (h.GetDesc(), pictures.kept.GetDesc());
                            (a.Width, a.Height, a.Format) == (b.Width, b.Height, b.Format)
                        }
                    });
                    let [right, up, forward, position] = view.axes();
                    let frame = crate::fsrfg::Frame {
                        swap_chain: g.swap_chain,
                        depth: &inputs.copies.depth,
                        vectors: &inputs.copies.vectors,
                        picture: bare.unwrap_or(&pictures.kept),
                        output: &pictures.generated[0],
                        size: g.size,
                        format: g.format,
                        render: inputs.render,
                        jitter: inputs.jitter,
                        vectors_scale: inputs.vectors_scale,
                        planes: inputs.planes,
                        fov: inputs.fov,
                        frame_ms: g.frame_ms,
                        reset: g.reset,
                        position,
                        up,
                        right,
                        forward,
                        hudless,
                    };
                    failure = context.generate(list, &frame).err();
                    if let (None, Some(bare)) = (&failure, bare) {
                        let generated = &pictures.generated[..1];
                        if let Err(why) = crate::mvfg::interface(list, &pictures.kept, bare, generated, g.size, g.format) {
                            static SAID: AtomicBool = AtomicBool::new(false);
                            if !SAID.swap(true, Relaxed) {
                                tracing::warn!("DittoSR frame generation: the interface not put back ({why})");
                            }
                        }
                    }
                }
                Of::Mvfg(context) => {
                    let frame = crate::mvfg::Frame {
                        depth: &inputs.copies.depth,
                        vectors: &inputs.copies.vectors,
                        picture: &pictures.kept,
                        outputs: &pictures.generated,
                        size: g.size,
                        format: g.format,
                        render: inputs.vectors_size,
                        vectors_scale: inputs.vectors_scale,
                        planes: inputs.planes,
                        depth_inverted: inputs.depth_inverted,
                        reset: g.reset,
                    };
                    failure = context.generate(list, &frame).err();
                }
            }
            let to_show: Vec<_> = written
                .iter()
                .map(|g| transition(g, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, rest))
                .collect();
            list.ResourceBarrier(&to_show);
            if let Some(hudless) = hudless {
                list.ResourceBarrier(&[transition(hudless, read, D3D12_RESOURCE_STATE_COPY_DEST)]);
            }
        }
        list.ResourceBarrier(&[transition(&pictures.kept, read, rest)]);
    }
    failure
}

/// `generator` goes off at the title's next present ([`switch`]) and stays
/// off: what failed would fail again.
///
/// `to_try` gives what the player can do about it, if anything; it is asked
/// only where this is the call that gives the generator up.
fn give_up(
    generator: Generator,
    why: std::fmt::Arguments,
    to_try: impl FnOnce() -> Option<String>,
) {
    let why = why.to_string();
    if GAVE_UP[generator.index()].set(why.clone()).is_ok() {
        let named = ASKED_GENERATOR.load(Relaxed) != 0;
        tracing::error!(
            "{}",
            give_up_line(generator, &why, named, to_try().as_deref())
        );
    }
}

/// The line that says `generator` is given up for the run: why, what
/// follows (`named`: a generator was asked for by name, so no other takes
/// over) and, on a line of its own, what to try.
fn give_up_line(generator: Generator, why: &str, named: bool, to_try: Option<&str>) -> String {
    let after = if named {
        "the title's frames are presented as they are"
    } else {
        "the other generator takes over where it can"
    };
    let to_try = to_try.map_or(String::new(), |what| format!("\n  to try: {what}"));
    format!(
        "{} frame generation is off for the rest of the run: {why}; {after}{to_try}",
        generator.name()
    )
}

/// Whether a generator is given up for the run, now that `failures` of its
/// generations failed in a row.
fn gives_up(failures: u32) -> bool {
    failures >= FAILURES_TO_GIVE_UP
}

/// Why a generator is given up after failures in a row, the last of them
/// for `why`.
fn failures_in_a_row(why: &str) -> String {
    format!("{FAILURES_TO_GIVE_UP} generations failed in a row, the last: {why}")
}

/// What a player can try once `generator` is given up after failed
/// generations: for DLSS, whose failures are NGX's refusals, another model
/// or another generator. `folder_named` is as for [`models_place`];
/// `dlssg_version` gives what is said of the model's version
/// ([`dlssg_version`]), and is asked only for DLSS.
fn to_try(
    generator: Generator,
    folder_named: bool,
    dlssg_version: impl FnOnce() -> String,
) -> Option<String> {
    (generator == Generator::Dlss).then(|| {
        format!(
            "another version of nvngx_dlssg.dll in {} ({}), or another generator: \
             LARP_FRAME_GENERATOR=fsr, mvfg or ditto, or the layer's menu (with none named, FSR takes over where it \
             can)",
            models_place(folder_named),
            dlssg_version()
        )
    })
}

#[cfg(test)]
mod give_up_tests {
    use super::{
        FAILURES_TO_GIVE_UP, Generator, failures_in_a_row, give_up_line, gives_up,
        refused_at_any_size, result_text, to_try,
    };

    #[test]
    fn dlss_is_given_up_only_where_ngx_refuses_the_feature_at_any_size() {
        for (result, name) in [
            (0xBAD0_0001, "FeatureNotSupported"),
            (0xBAD0_0004, "FeatureNotFound"),
        ] {
            assert!(refused_at_any_size(result), "{name}");
            assert!(
                result_text(result).contains(&format!("({name}: ")),
                "{name}"
            );
        }
        // A success, and refusals of a picture's size, format or memory.
        for result in [0x1, 0xBAD0_0000, 0xBAD0_0005, 0xBAD0_000D, 0xBAD0_000E] {
            assert!(!refused_at_any_size(result), "{}", result_text(result));
        }
    }

    #[test]
    fn a_generator_is_given_up_at_the_eighth_failure_in_a_row() {
        assert_eq!(FAILURES_TO_GIVE_UP, 8);
        assert!((0..8).all(|failures| !gives_up(failures)));
        assert!(gives_up(8) && gives_up(9));
    }

    #[test]
    fn the_reason_names_the_count_and_the_last_failure() {
        let why =
            failures_in_a_row("an evaluation returned 0xbad00005 (InvalidParameter: a parameter)");
        assert_eq!(
            why,
            "8 generations failed in a row, the last: an evaluation returned 0xbad00005 (InvalidParameter: a parameter)"
        );
    }

    #[test]
    fn what_to_try_is_said_for_dlss_with_the_models_version_and_the_other_generators() {
        let said = to_try(Generator::Dlss, true, || {
            "the nvngx_dlssg.dll loaded is version 310.2.1.0".to_owned()
        })
        .expect("advice");
        assert!(
            said.starts_with(
                "another version of nvngx_dlssg.dll in the model folder LARP_DLSS_PATH (the nvngx_dlssg.dll loaded \
                 is version 310.2.1.0), or another generator"
            ),
            "{said}"
        );
        assert!(
            said.contains("with none named, FSR takes over where it can"),
            "{said}"
        );
        assert!(
            said.contains("LARP_FRAME_GENERATOR=fsr, mvfg or ditto"),
            "{said}"
        );
    }

    #[test]
    fn without_a_model_folder_what_to_try_names_the_programs_own() {
        let said = to_try(Generator::Dlss, false, || {
            "its version is not known".to_owned()
        })
        .expect("advice");
        assert!(
            said.starts_with(
                "another version of nvngx_dlssg.dll in larp.exe's folder, as LARP_DLSS_PATH names no model folder (its \
                 version is not known), or another generator"
            ),
            "{said}"
        );
    }

    #[test]
    fn nothing_to_try_is_said_for_the_other_generators_and_no_file_is_read() {
        for generator in [Generator::Fsr, Generator::Mvfg, Generator::Ditto] {
            assert_eq!(
                to_try(generator, true, || panic!("the version was asked for")),
                None,
                "{generator:?}"
            );
        }
    }

    #[test]
    fn the_line_says_the_generator_why_and_what_follows() {
        assert_eq!(
            give_up_line(Generator::Fsr, "no fence", false, None),
            "FSR frame generation is off for the rest of the run: no fence; the other generator takes over where it can"
        );
        assert_eq!(
            give_up_line(Generator::Dlss, "no fence", true, None),
            "DLSS frame generation is off for the rest of the run: no fence; the title's frames are presented as they are"
        );
    }

    #[test]
    fn what_to_try_is_on_a_second_indented_line() {
        let line = give_up_line(
            Generator::Dlss,
            "8 failed, the last: 0xbad00005",
            true,
            Some("another model"),
        );
        let lines: Vec<&str> = line.lines().collect();
        assert_eq!(lines.len(), 2, "{line}");
        assert!(
            lines[0].contains("0xbad00005") && lines[0].ends_with("presented as they are"),
            "{line}"
        );
        assert_eq!(lines[1], "  to try: another model");
    }
}

/// Inputs gathered so far are let go: no present takes them.
fn forget_inputs() {
    {
        let mut pending = held(&PENDING);
        pending.clear();
        PENDING_ANY.store(false, Relaxed);
    }
    *held(&SUBMITTED) = None;
    *held(&COPIES) = None;
}

/// Takes up `wanted`, the generator and count asked for, at this present
/// of the title's where they are not the ones in use (the module's comment
/// says what each change does); the count in use after.
fn switch(
    presenting: &mut Option<Presenting>,
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    window: ([u32; 2], DXGI_FORMAT),
    (generator, wanted): (Generator, u32),
) -> u32 {
    let current = generated_each();
    if wanted == current && (wanted == 0 || running() == Some(generator)) {
        return current;
    }
    if wanted == 0 {
        if let Some(mut p) = presenting.take() {
            // The last frame's own picture before the caller presents this
            // one; then nothing of ours runs when all of it is released.
            p.catch_up(host, None);
            presents_made();
            p.wait();
            p.land();
        }
        forget_inputs();
        GENERATED_EACH.store(0, Relaxed);
        RUNNING.store(0, Relaxed);
        tracing::info!("frame generation: off; the title's frames are presented as they are");
        return 0;
    }
    match presenting {
        Some(p) => {
            p.anew = true;
            p.earlier = None;
            p.failures = 0;
        }
        None => {
            // Of frames before it was on, and maybe of one long before.
            forget_inputs();
            let Some(made) = Presenting::new(host, swap_chain, window) else {
                give_up(generator, format_args!("no fence"), || None);
                return 0;
            };
            *presenting = Some(made);
            static PACER: Once = Once::new();
            PACER.call_once(|| {
                let _ = std::thread::Builder::new().name("larp-frame-pacer".into()).spawn(pacer);
            });
        }
    }
    GENERATED_EACH.store(wanted, Relaxed);
    RUNNING.store(generator.index() as u32 + 1, Relaxed);
    tracing::info!(
        generated_each = wanted,
        "{} frame generation: on, {wanted} generated to each frame of the title ({}x)",
        generator.name(),
        wanted + 1
    );
    wanted
}

/// The title presents `shown` (a title texture's host copy of `size`)
/// with the planes `over` it, in a window of `window`; `format` is the
/// swap chain's, which fits `shown`. True: its picture is shown by us,
/// after the frames generated before it. False: the caller presents it as
/// it always did (`plain`: it has to, the frame is read back at once), and
/// nothing of ours waits to be shown.
///
/// womm hitch: why a frame got no generated pictures is followed over
/// stretches of frames ([`stretch`]), and a stretch of a second or more is
/// said when generation comes back.
#[allow(clippy::too_many_arguments)]
pub(crate) fn present(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
) -> bool {
    WHY_NONE.store(WHY_OFF, Relaxed);
    let ours = present_frame(host, swap_chain, shown, over, size, window, format, plain);
    stretch(WHY_NONE.load(Relaxed));
    ours
}

/// womm hitch: why the frame [`present`] is at got no generated
/// pictures ([`WHY_GENERATED`]: it did).
static WHY_NONE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
const WHY_GENERATED: u8 = 0;
/// Generation off, or being switched on or off ([`switch`]).
const WHY_OFF: u8 = 1;
const WHY_NO_INPUTS: u8 = 2;
const WHY_NO_CAMERA: u8 = 3;
const WHY_READ_BACK: u8 = 4;
const WHY_FAILED: u8 = 5;
const WHY_NAMES: [&str; 6] = [
    "generated",
    "generation off or switching",
    "no upscaler dispatch submitted for the frame (the title skipped its upscaler, or its inputs were not taken)",
    "no camera for the dispatch (viewport record)",
    "frame read back at once (capture)",
    "generation failed or had no pictures/list",
];

/// The stretch of frames without generated pictures under way: when it
/// began, the title's frames in it, by reason, and whether it was said still
/// going.
struct Stretch {
    began: std::time::Instant,
    by: [u64; WHY_NAMES.len()],
    said: bool,
}
static STRETCH: Mutex<Option<Stretch>> = Mutex::new(None);

/// womm hitch: one info line per stretch of a
/// second or more in which generation showed no pictures while the title
/// kept presenting, with its reasons, at most every 5 s (the others counted);
/// one more if a stretch lasts 30 s. A stretch opens only at a frame that
/// is not generated for a reason other than generation being off.
fn stretch(why: u8) {
    use std::time::{Duration, Instant};
    let mut st = held(&STRETCH);
    if why != WHY_GENERATED {
        if st.is_none() && why == WHY_OFF {
            return;
        }
        let s = st.get_or_insert_with(|| Stretch { began: Instant::now(), by: [0; WHY_NAMES.len()], said: false });
        s.by[usize::from(why).min(WHY_NAMES.len() - 1)] += 1;
        if !s.said && s.began.elapsed() >= Duration::from_secs(30) {
            s.said = true;
            tracing::info!(
                "womm hitch: frame generation has shown no generated pictures for 30 s while the title presents: {}",
                reasons(&s.by)
            );
        }
        return;
    }
    let Some(s) = st.take() else { return };
    drop(st);
    let lasted = s.began.elapsed();
    if lasted < Duration::from_secs(1) {
        return;
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    static QUIET: AtomicU64 = AtomicU64::new(0);
    static QUIET_MS: AtomicU64 = AtomicU64::new(0);
    let mut last = held(&LAST);
    if last.is_some_and(|l| l.elapsed() < Duration::from_secs(5)) {
        QUIET.fetch_add(1, Relaxed);
        QUIET_MS.fetch_add(lasted.as_millis() as u64, Relaxed);
        return;
    }
    *last = Some(Instant::now());
    let frames: u64 = s.by.iter().sum();
    tracing::info!(
        "womm hitch: frame generation showed no generated pictures for {:.2} s (ended now; {} title frames, {:.1}          a second): {}; since the last such line {} more stretches, {:.1} s",
        lasted.as_secs_f64(),
        frames,
        frames as f64 / lasted.as_secs_f64(),
        reasons(&s.by),
        QUIET.swap(0, Relaxed),
        QUIET_MS.swap(0, Relaxed) as f64 / 1e3,
    );
}

/// The reasons of a stretch's frames, most first.
fn reasons(by: &[u64; WHY_NAMES.len()]) -> String {
    let mut all: Vec<(u64, &str)> = by.iter().zip(WHY_NAMES).filter(|(n, _)| **n > 0).map(|(n, w)| (*n, w)).collect();
    all.sort_by(|a, b| b.0.cmp(&a.0));
    all.iter().map(|(n, w)| format!("{w} {n}")).collect::<Vec<_>>().join(", ")
}

#[allow(clippy::too_many_arguments)]
fn present_frame(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
) -> bool {
    // The frame's colour without the interface: this present's texture joins the
    // ring of textures the title presents, and the first copy submitted for it
    // since its last present, if any, is it (`crate::hudless`). Consumed
    // here whether or not this frame is generated: a copy of an earlier
    // frame's composite is never taken for a later one's.
    let hudless = crate::hudless::presented(&shown.texture);
    let target = wanted();
    if target.1 == 0 && generated_each() == 0 {
        // Off, and nothing of ours is left.
        return false;
    }
    let asked = Instant::now();
    let mut presenting = held(&PRESENTING);
    TITLE_WAITED.add(asked.elapsed());
    let _zone = larp_tracy::zone!("frame generation: present");
    let each = switch(&mut presenting, host, swap_chain, (window, format), target);
    if each == 0 {
        return false;
    }
    let generator = target.0;
    let Some(p) = presenting.as_mut() else { return false };
    if p.swap_chain != *swap_chain {
        p.swap_chain = swap_chain.clone();
    }
    // (A frame that steps aside below records no list of ours.)
    p.land();
    // The set of our pictures this frame is kept and generated into: what
    // still waits of it is shown in the window as it was when it was made
    // (with one set: everything that waits).
    let set = (p.frames % picture_sets() as u64) as usize;
    p.catch_up(host, Some(set));
    p.window = (window, format);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    let now = Instant::now();
    if let Some(last) = p.last.replace(now) {
        p.step = now.duration_since(last);
        // Half the last step and half the one before: one long frame does
        // not double the next frame's steps.
        let step = clamp_step(p.step);
        p.interval = (p.interval + step) / 2;
    }
    let inputs = held(&SUBMITTED).take();
    // Why this frame is presented as it is, if it is. (The caller's copy
    // shows it: nothing of an earlier frame may wait to be shown behind it.)
    let aside = |p: &mut Presenting, counter: &AtomicU64| {
        p.catch_up(host, None);
        // (The caller presents next: no Present of ours is still being made.)
        presents_made();
        counter.fetch_add(1, Relaxed);
        let why = if std::ptr::eq(counter, &NO_INPUTS) {
            WHY_NO_INPUTS
        } else if std::ptr::eq(counter, &NO_CAMERA) {
            WHY_NO_CAMERA
        } else if std::ptr::eq(counter, &STEPPED_ASIDE) {
            WHY_READ_BACK
        } else {
            WHY_FAILED
        };
        WHY_NONE.store(why, Relaxed);
        p.anew = true;
        p.earlier = None;
        false
    };
    if plain {
        // (A frame read back at once is a captured one: with
        // `LARP_FG_CAPTURE`, our pictures of the eighth frame generated
        // after it are saved too, when the generation has its history again.)
        if fg_capture() {
            p.capture_in = 8;
        }
        return aside(p, &STEPPED_ASIDE);
    }
    let Some(inputs) = inputs else { return aside(p, &NO_INPUTS) };
    let Some(view) = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                camera = ?inputs.camera,
                planes = ?inputs.planes,
                fov = inputs.fov,
                "frame generation: the title's viewport record is not the camera of its upscaler dispatch (no \
                 record, axes not of length one and at right angles, or other planes or field of view); such frames \
                 are presented as they are (said once; counted)"
            );
        }
        return aside(p, &NO_CAMERA);
    };
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                camera = ?inputs.camera,
                render = format_args!("{}x{}", inputs.render[0], inputs.render[1]),
                motion_vectors = format_args!("{}x{} scale {} {}", inputs.vectors_size[0], inputs.vectors_size[1], inputs.vectors_scale[0], inputs.vectors_scale[1]),
                jitter = format_args!("{} {}", inputs.jitter[0], inputs.jitter[1]),
                depth_inverted = inputs.depth_inverted,
                picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                window = format_args!("{}x{}", window[0], window[1]),
                planes_over = over.len(),
                "frame generation: the first frame with inputs"
            );
        }
    }
    let failed = &FAILED[generator.index()];
    let picture = (size[0], size[1], format.0);
    let wanted = Made {
        generator,
        picture,
        render: inputs.render,
        flags: match generator {
            Generator::Dlss | Generator::Mvfg => 0,
            Generator::Fsr | Generator::Ditto => {
                crate::fsrfg::flags(inputs.depth_inverted, inputs.vectors_jittered, inputs.vectors_at_output, format)
            }
        },
    };
    if p.refused == Some(wanted) {
        return aside(p, failed);
    }
    let Some(pictures) = p.pictures_for(set, size, format, each as usize, over) else {
        give_up(
            generator,
            format_args!("no textures for the generated frames"),
            || None,
        );
        return aside(p, failed);
    };
    let reset = p.anew || inputs.reset || p.earlier.is_none();
    let earlier = p.earlier.unwrap_or(view);
    let mut feature = p.feature.clone().filter(|f| f.made_for == wanted);
    let mut made = None;
    // Why the generation failed, if it did.
    let mut failure: Option<String> = None;
    // The colour without the interface is only wanted where the interface is no
    // plane of the present ([`crate::hudless`]).
    let hudless = if over.is_empty() { hudless } else { None };
    let generation = Generation {
        pictures: &pictures,
        inputs: &inputs,
        view: &view,
        earlier: &earlier,
        reset,
        each,
        hudless: hudless.as_ref(),
        swap_chain: p.swap_chain.as_raw(),
        frame_ms: p.step.as_secs_f32() * 1000.0,
        size,
        format,
    };
    // Where the generation runs: DLSS's on a queue of its own where one is
    // asked for (`crate::fgqueue`), else on the graphics queue.
    let lane = if generator == Generator::Dlss { fgqueue::evaluation_lane() } else { fgqueue::GRAPHICS };
    let rest = picture_rest();
    let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    // The keeping writes the set's kept picture and the planes over it:
    // behind the lists that read them on another queue, which are those of
    // the frame that had the set before.
    let behind_keeping = [p.sets[set].shown_at, p.sets[set].made_at];
    let ran = if lane == fgqueue::GRAPHICS {
        // One list on the graphics queue: the keeping, then the generation.
        let ran = p.run(host, lane, &behind_keeping, CARD_KEPT, |list, zones| {
            if feature.is_none() {
                made = Some(make_feature(list, wanted).map(Arc::new));
                feature = made.clone().flatten();
            }
            // SAFETY: an open list of ours; the title's textures, read where
            // the layouts they have hold a copy's read or bracketed to where
            // one does (`crate::barriers::bracket`); our pictures and copies in
            // their states of rest, which they are left in.
            unsafe {
                keep(list, shown, over, &pictures, rest, read);
                failure = generate(list, zones, feature.as_deref(), &generation, 1..=each, read, rest);
            }
        });
        if let Some(value) = ran {
            p.sets[set].kept_at = value;
            p.sets[set].made_at = (lane, value);
            p.sets[set].first_made_at = (lane, value);
            fgqueue::watch(lane, &p.fence, value, Did::Generated, now);
        }
        ran.is_some()
    } else {
        // Two lists. The keeping stays on the graphics queue: it reads the
        // title's textures, behind everything the title sent for the frame
        // (a feature NGX makes is made there too, as before).
        let kept = p.run(host, fgqueue::GRAPHICS, &behind_keeping, CARD_KEPT, |list, _| {
            if feature.is_none() {
                made = Some(make_feature(list, wanted).map(Arc::new));
                feature = made.clone().flatten();
            }
            // SAFETY: as above.
            unsafe { keep(list, shown, over, &pictures, rest, rest) };
        });
        if let Some(value) = kept {
            p.sets[set].kept_at = value;
            fgqueue::watch(fgqueue::GRAPHICS, &p.fence, value, Did::Kept, now);
        }
        match (kept, feature.as_deref()) {
            // The generation on its own queue: behind the keeping, and so
            // behind the title's lists that copied the frame's depth and
            // motion vectors and its colour without the interface; and
            // behind the shows of the pictures it writes anew.
            (Some(kept), Some(feature)) => {
                let behind = [(fgqueue::GRAPHICS, kept), p.sets[set].shown_at];
                // In one list, or in two (`crate::fgqueue::evaluation_split`):
                // the first frame's, then the others', each signalled for.
                let first = if fgqueue::evaluation_split() && each > 1 { 1 } else { each };
                let mut from = 1;
                for to in [first, each] {
                    if from > to || failure.is_some() {
                        break;
                    }
                    let ran = p.run(host, lane, &behind, CARD_KEPT, |list, zones| {
                        // SAFETY: an open list of ours; our pictures and copies
                        // in their states of rest, which they are left in.
                        failure = unsafe { generate(list, zones, Some(feature), &generation, from..=to, rest, rest) };
                    });
                    match ran {
                        Some(value) => {
                            p.sets[set].made_at = (lane, value);
                            if from == 1 {
                                p.sets[set].first_made_at = (lane, value);
                            }
                            fgqueue::generation_sent(value);
                            let did = if to == each { Did::Generated } else { Did::GeneratedFirst };
                            fgqueue::watch(lane, p.fence_of(lane), value, did, now);
                        }
                        // The title's picture is kept: the frame is shown from
                        // there, as where a generation fails.
                        None => failure = Some("its list did not run on the generation's own queue".to_owned()),
                    }
                    from = to + 1;
                }
                // (At the second failure in a row there, the generation
                // goes back to the graphics queue.)
                fgqueue::evaluation_ran(failure.is_some());
                true
            }
            (kept, _) => kept.is_some(),
        }
    };
    // What the list names, until it has run.
    p.retire(Box::new((pictures.clone(), inputs.copies.clone(), feature.clone(), hudless.clone())));
    match made {
        Some(Some(new)) => {
            if let Some(old) = p.feature.replace(new) {
                p.retire(Box::new(old));
            }
        }
        Some(None) => p.refused = Some(wanted),
        None => {}
    }
    if !ran {
        // Nothing of ours ran: the caller's copy shows the frame.
        give_up(
            generator,
            format_args!("a list of ours did not run"),
            || None,
        );
        return aside(p, failed);
    }
    // The frame is in the set: the next one takes the other, if there are two.
    let frame = Frame { number: p.frames, set };
    p.frames += 1;
    if feature.is_none() || failure.is_some() {
        failed.fetch_add(1, Relaxed);
        if let Some(why) = failure {
            static SAID: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];
            if !SAID[generator.index()].swap(true, Relaxed) {
                tracing::error!(
                    "{} frame generation: {why}; the frame is presented as it is (said once; counted)",
                    generator.name()
                );
            }
            p.failures += 1;
            if gives_up(p.failures) {
                give_up(
                    generator,
                    format_args!("{}", failures_in_a_row(&why)),
                    || {
                        to_try(
                            generator,
                            crate::dlss::model_folder().is_some(),
                            dlssg_version,
                        )
                    },
                );
            }
        }
        // The title's picture is in ours: shown from there, once, behind
        // what still waits of the frame before.
        WHY_NONE.store(WHY_FAILED, Relaxed);
        p.anew = true;
        p.earlier = None;
        p.catch_up(host, None);
        p.show(host, Shown::Kept, set);
        return true;
    }
    p.failures = 0;
    p.anew = false;
    p.earlier = Some(view);
    RESETS.fetch_add(u64::from(reset), Relaxed);
    GENERATED[generator.index()].fetch_add(u64::from(each), Relaxed);
    WHY_NONE.store(WHY_GENERATED, Relaxed);
    crate::host::frames_generated();
    if p.capture_in != 0 {
        p.capture_in -= 1;
        if p.capture_in == 0 {
            p.capture(host, &pictures, set);
        }
    }
    // No generated picture's list is sent before the card has generated the
    // picture ([`Presenting::first_waits`]), the first one's neither, which
    // then waits with the others, due at once: with two sets of pictures
    // (the frame before may still have pictures to show, which come first),
    // and where the generation ran on a queue of its own and the pictures
    // are shown on the graphics queue.
    let (made, first_made) = (p.sets[set].made_at, p.sets[set].first_made_at);
    let waits =
        picture_sets() == 2 || (made.0 != fgqueue::GRAPHICS && fgqueue::show_lane() == fgqueue::GRAPHICS);
    p.first_waits = waits;
    let anchored_by = if waits {
        // The steps start when the card has generated the first picture (`pacer`).
        first_made
    } else {
        // The first generated frame now; the others and the title's own at
        // even steps of its frame time. The steps start when the card has
        // made that picture (`pacer`).
        p.show(host, Shown::Generated(0), set);
        p.last_at
    };
    let step = p.interval / (each + 1);
    let anchored_by = pace_from_made().then_some(anchored_by);
    fgpace::presented(&mut p.waiting, &mut p.anchors, now, frame, each, step, waits, anchored_by, pace_each());
    drop(presenting);
    wake_pacer();
    true
}

/// The swap chain's buffers are about to be made again: nothing of ours
/// waits to be shown, and no list of ours that names a buffer still runs.
pub(crate) fn before_resize() {
    let mut presenting = held(&PRESENTING);
    let Some(p) = presenting.as_mut() else { return };
    DROPPED.fetch_add(p.waiting.len() as u64, Relaxed);
    p.waiting.clear();
    p.anchors.clear();
    p.anew = true;
    p.earlier = None;
    presents_made();
    p.wait();
}

/// `LARP_FG_CAPTURE=1`, with a capture folder (`LARP_CAPTURE`): after each
/// captured frame of the title's, our pictures of a generated frame are
/// saved too ([`Presenting::capture`]).
fn fg_capture() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| larp_core::switch::on("LARP_FG_CAPTURE")) && crate::capture::folder().is_some()
}

/// Whether the steps between shown pictures start when the card has made
/// the first generated one (`LARP_FG_PACE_MADE`, on unless `0`) or at the
/// title's present, as before.
fn pace_from_made() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_FG_PACE_MADE").map_or(true, |v| v.trim() != "0"))
}

/// `LARP_FG_PACE_EACH` (on unless `0`): every frame whose pictures wait
/// keeps an anchor of its own until its first generated picture is made
/// (`crate::fgpace::next`), and with two sets of pictures the wait for it
/// is capped by the set's reuse (`crate::fgpace::reuse_wait_cap`, about two
/// frames less its steps) instead of one frame; a frame's first picture
/// comes no sooner than half a step after the frame before's own. Off: one
/// anchor, the last frame's, as before (a frame not made by the title's
/// next present lost its anchor, and two of its generated pictures were let
/// go).
fn pace_each() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_FG_PACE_EACH").map_or(true, |v| v.trim() != "0"))
}

/// Whole-millisecond timeout for the event-driven pacer wait, capped at 250 ms.
/// Returns `None` for sub-millisecond remainders (< 1 ms) so we never force a
/// >= 1 ms blocking kernel wait that overshoots the quarter-frame deadline.
fn pacer_wait_ms(remaining: Duration) -> Option<u32> {
    let ms = remaining.as_millis();
    if ms == 0 {
        None
    } else {
        Some(ms.min(250) as u32)
    }
}

/// Clamps a measured title frame step before smoothing into `Presenting::interval`.
fn clamp_step(step: Duration) -> Duration {
    step.clamp(Duration::from_millis(4), Duration::from_millis(160))
}

/// What frame generation showed ([`Presenting::show`]), for a line every 5 s (release builds
/// too): how even the pictures reach the screen with frame generation on, which the title's
/// present times (the host's line) do not say. Kept in [`Presenting`], under the lock both
/// showing paths already hold: no lock of its own.
struct ShownMeter {
    since: Instant,
    last: Option<Instant>,
    /// Microseconds from the picture shown before, ending on a generated picture / on the
    /// title's own. Kept apart: short steps into one kind and long into the other are the
    /// uneven pacing players see (#1479, #607), which one list of all steps hides.
    into_generated: Vec<u32>,
    into_kept: Vec<u32>,
    skipped: u64,
    /// Microseconds from the title's present until the card had made the first generated
    /// picture ([`pacer`]'s anchor), and how many waits for it ended at the cap instead.
    made_after: Vec<u32>,
    capped: u32,
}

impl ShownMeter {
    const EVERY: Duration = Duration::from_secs(5);

    fn new() -> Self {
        ShownMeter {
            since: Instant::now(),
            last: None,
            into_generated: Vec::new(),
            into_kept: Vec::new(),
            skipped: 0,
            made_after: Vec::new(),
            capped: 0,
        }
    }

    /// [`pacer`]'s wait for the first generated picture, from the title's present at `since`,
    /// ended after `took`: made, or at the cap. That picture's Present call was made at the
    /// title's present, but it can reach the screen only once made: it is counted as shown
    /// then (at the cap, when the wait gave up), not at its call. Taken at its call instead,
    /// it looks shown right after the title's picture before it, and the title's picture
    /// long after it, however evenly the screen shows them.
    ///
    /// `count`: the picture is counted here. Not where it waits with the others for the card
    /// to have generated it ([`Presenting::gate`]): it is then counted when it is shown.
    fn anchored(&mut self, made: bool, since: Instant, took: Duration, count: bool) {
        if made {
            self.made_after.push(took.as_micros().min(u128::from(u32::MAX)) as u32);
        } else {
            self.capped += 1;
        }
        if count {
            self.shown(Shown::Generated(0), 0, since + took);
        }
    }

    /// One picture shown at `now`, after `skipped` that were late and left out.
    fn shown(&mut self, shown: Shown, skipped: u64, now: Instant) {
        self.skipped += skipped;
        if let Some(before) = self.last.replace(now) {
            // A made time can fall before a late picture counted at its call: no panic, 0.
            let us = now.saturating_duration_since(before).as_micros().min(u128::from(u32::MAX)) as u32;
            match shown {
                Shown::Generated(_) => self.into_generated.push(us),
                Shown::Kept => self.into_kept.push(us),
            }
        }
        if now.duration_since(self.since) >= Self::EVERY {
            if let Some(line) = self.summary(now.duration_since(self.since)) {
                tracing::info!("{line}");
            }
            self.since = now;
            self.into_generated.clear();
            self.into_kept.clear();
            self.skipped = 0;
            self.made_after.clear();
            self.capped = 0;
        }
    }

    /// The line for what was counted over `over`; none when nothing generated was shown.
    fn summary(&mut self, over: Duration) -> Option<String> {
        // (Taken whether or not there is a line: each line's are its own.)
        let ms = |us: u64| us as f64 / 1e3;
        let each = |(sum, most, count): (u64, u64, u64)| (ms(sum) / count.max(1) as f64, ms(most), count);
        let (title, title_most, title_n) = each(TITLE_WAITED.take());
        let (call, call_most, calls) = each(PRESENT_CALLS.take());
        let (order, order_most, _) = each(SHOWING_WAITED.take());
        if self.into_generated.is_empty() {
            return None;
        }
        let locks = format!(
            "; the title's present waited {title:.2} ms for the pictures' lock (most {title_most:.1}, {title_n} \
             presents), our Present calls took {call:.2} ms (most {call_most:.1}, {calls} calls), a picture waited \
             {order:.2} ms for a Present of ours (most {order_most:.1})"
        );
        let (g, k) = (self.into_generated.len(), self.into_kept.len());
        let shown = (g + k) as f64 / over.as_secs_f64().max(1e-3);
        let gen_median = percentile(&mut self.into_generated, 0.5);
        let kept_median = percentile(&mut self.into_kept, 0.5);
        let mut all: Vec<u32> = self.into_generated.iter().chain(&self.into_kept).copied().collect();
        let (median, p95, p99, longest) =
            (percentile(&mut all, 0.5), percentile(&mut all, 0.95), percentile(&mut all, 0.99), percentile(&mut all, 1.0));
        let waits = self.made_after.len() as u32 + self.capped;
        let made = if waits == 0 {
            String::new()
        } else {
            format!(
                "; the first generated picture made {:.1} ms after the title's present (median), {} of {waits} waits for it \
                 ended at the cap",
                percentile(&mut self.made_after, 0.5),
                self.capped
            )
        };
        Some(format!(
            "frame generation shown: {shown:.1} pictures/s ({g} generated, {k} the title's, {} late and left out); \
             between shown pictures median {median:.1} ms, 95th percentile {p95:.1}, 99th {p99:.1}, longest {longest:.1}; \
             median into a generated one {gen_median:.1} ms, into the title's {kept_median:.1} ms{made}{locks}",
            self.skipped
        ))
    }
}

/// The `share` (0..=1) percentile of `v` in ms, in O(n) (`select_nth_unstable`, no sort);
/// reorders `v`. 0 for none.
pub(crate) fn percentile(v: &mut [u32], share: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let at = ((v.len() - 1) as f64 * share.clamp(0.0, 1.0)).round() as usize;
    f64::from(*v.select_nth_unstable(at).1) / 1e3
}

#[cfg(test)]
#[test]
fn shown_meter_tells_uneven_pacing_from_even() {
    let t = Instant::now();
    let ms = |n: u64| Duration::from_millis(n);
    // Even 2x at 40 fps shown: 12.5 ms each way.
    let mut even = ShownMeter::new();
    even.since = t;
    let mut at = t;
    for i in 0..40 {
        at += Duration::from_micros(12_500);
        even.shown(if i % 2 == 0 { Shown::Generated(0) } else { Shown::Kept }, 0, at);
    }
    let line = even.summary(ms(500)).unwrap();
    assert!(line.contains("median into a generated one 12.5 ms, into the title's 12.5 ms"), "{line}");
    // The #1479 pattern: the generated picture 2 ms after the title's, then 23 ms to the next.
    let mut uneven = ShownMeter::new();
    uneven.since = t;
    let mut at = t;
    for _ in 0..20 {
        at += ms(23);
        uneven.shown(Shown::Kept, 0, at);
        at += ms(2);
        uneven.shown(Shown::Generated(0), 0, at);
    }
    let line = uneven.summary(ms(500)).unwrap();
    assert!(line.contains("median into a generated one 2.0 ms, into the title's 23.0 ms"), "{line}");
    // What this machine showed (FSR 2x, title frames 30 ms apart): the generated picture's
    // Present call right at the title's present, 1 ms after the title's picture before it, but
    // made 14 ms later. Counted when made, the steps are 15 and 15 ms, not 1 and 29.
    let mut made = ShownMeter::new();
    made.since = t;
    let mut present = t;
    for _ in 0..20 {
        made.anchored(true, present, ms(14), true);
        made.shown(Shown::Kept, 0, present + ms(29));
        present += ms(30);
    }
    let line = made.summary(ms(600)).unwrap();
    assert!(line.contains("median into a generated one 15.0 ms, into the title's 15.0 ms"), "{line}");
    assert!(line.contains("made 14.0 ms after the title's present (median), 0 of 20 waits"), "{line}");
    // Nothing generated: no line.
    let mut off = ShownMeter::new();
    off.shown(Shown::Kept, 0, t + ms(16));
    off.shown(Shown::Kept, 0, t + ms(33));
    assert!(off.summary(ms(33)).is_none());
    // Percentiles without sorting.
    let mut v = vec![5000, 1000, 3000, 2000, 4000];
    assert_eq!(percentile(&mut v, 0.0), 1.0);
    assert_eq!(percentile(&mut v, 0.5), 3.0);
    assert_eq!(percentile(&mut v, 1.0), 5.0);
}

/// The thread that shows the pictures that wait, each at its time.
///
/// The pictures wait in the order they are shown in, and only the one in
/// front is looked at:
///
/// - a frame's steps start when the card has made its first generated
///   picture ([`Presenting::anchor`]): until then, or until the wait for
///   it is given up, none of the frame's pictures is shown, and when it is
///   the frame's pictures move by the time that took, so that each follows
///   the one before by a whole step. The wait is given up, and the pictures
///   move by no more, after [`anchor_wait_cap`] with one set of pictures
///   (the title's own picture stays ahead of its next present), after a
///   whole frame with two ([`picture_sets`]);
/// - a picture is shown at its time. A generated one whose generation ran
///   on another queue than the pictures' is not sent before the card has
///   generated it: waited for until the frame's own picture is due at the
///   latest (the generated ones before it are then let go, as a late
///   pacer's).
///
/// The waits are for the fence's event where there is one to wait for (and
/// for the next present's, which wakes the thread), else for the time.
fn pacer() {
    crate::host::frame_thread();
    let Some(host) = crate::host::host() else { return };
    // SAFETY: per-thread auto-reset event for fence completion waits.
    let fence_event = unsafe { CreateEventW(None, false, false, None) }.ok();
    let wake_event = pacer_wake_event();
    let mut presenting = held(&PRESENTING);
    loop {
        // What is waited for next: a time at the latest, and a fence's
        // value that ends the wait when the card reaches it.
        let mut until: Option<Instant> = None;
        let mut fence: Option<(ID3D12Fence, u64)> = None;
        if let Some(p) = presenting.as_mut() {
            p.land();
            let cap = if picture_sets() == 2 {
                if pace_each() { fgpace::reuse_wait_cap(p.interval, generated_each().max(1)) } else { p.interval }
            } else {
                // (The pictures that wait behind the first generated one, which
                // waits with them where it is shown only once generated.)
                let first = u32::from(matches!(p.waiting.front(), Some((_, Shown::Generated(0), _))));
                let each = (p.waiting.len() as u32).saturating_sub(first).max(generated_each()).max(1);
                fgpace::anchor_wait_cap(p.interval, each)
            };
            let made = [0, 1].map(|set| fgpace::Made { first: p.sets[set].first_made_at, rest: p.sets[set].made_at });
            let finished = p.finished();
            // (A frame's first picture no sooner than half a step after the
            // own picture of the frame before.)
            let gap = if pace_each() { p.interval / (generated_each().max(1) + 1) / 2 } else { Duration::ZERO };
            let (next, anchored) =
                fgpace::next(&mut p.waiting, &mut p.anchors, Instant::now(), &finished, &made, fgqueue::show_lane(), cap, gap);
            for a in anchored {
                let count = !p.first_waits;
                p.meter.anchored(a.made, a.since, a.took, count);
            }
            match next {
                fgpace::Next::Show { shown, frame, skipped } => {
                    if skipped != 0 {
                        DROPPED.fetch_add(skipped, Relaxed);
                    }
                    let _zone = larp_tracy::zone!("frame generation: show a waiting picture");
                    p.meter.skipped += skipped;
                    if !present_unlocked() {
                        p.show(host, shown, frame.set);
                        continue;
                    }
                    // The list sent under the lock; the Present after it, in
                    // its order (`SHOWING`), without.
                    let sent = p.show_sent(host, shown, frame.set);
                    drop(presenting);
                    if let Some(sent) = sent {
                        sent.present(host);
                    }
                    presenting = held(&PRESENTING);
                    continue;
                }
                fgpace::Next::Wait { until: at, fence: on } => {
                    until = at;
                    fence = on.map(|(lane, value)| (p.fence_of(lane).clone(), value));
                }
            }
        }
        let remaining = until.map(|until| until.saturating_duration_since(Instant::now()));
        if remaining.is_some_and(|r| r.is_zero()) {
            continue;
        }
        if let (Some((fence, value)), Some(fe), Some(we)) = (&fence, fence_event, wake_event)
            && let Some(wait_ms) = pacer_wait_ms(remaining.unwrap_or(Duration::from_millis(250)))
        {
            // SAFETY: live fence and event handles; any stale signal is reset.
            let armed = unsafe {
                let _ = ResetEvent(fe);
                fence.SetEventOnCompletion(*value, fe)
            }
            .is_ok();
            if armed {
                // (The lock is not held while the thread waits.)
                drop(presenting);
                let handles = [fe, we];
                // SAFETY: valid event handles with a finite wait.
                unsafe { WaitForMultipleObjects(&handles, false, wait_ms) };
                presenting = held(&PRESENTING);
                continue;
            }
        }
        presenting = match (remaining, fence.is_some()) {
            // Nothing waits: until the next present.
            (None, false) => WAITING.wait(presenting).unwrap_or_else(|e| e.into_inner()),
            // A time, or a fence without its event (or less than its
            // event's shortest wait away): the fence is looked at again soon.
            (remaining, watched) => {
                let most = if watched { Duration::from_micros(500) } else { Duration::from_millis(250) };
                let wait = remaining.map_or(most, |r| r.min(most));
                WAITING.wait_timeout(presenting, wait).unwrap_or_else(|e| e.into_inner()).0
            }
        };
    }
}

/// The report's line (diagnostics builds): what was counted since the last;
/// none for a stretch it was off all through.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let seconds = held(&LAST).replace(Instant::now()).map_or(0.0, |last| last.elapsed().as_secs_f64());
    if generated_each() == 0 && TITLE_FRAMES.load(Relaxed) == 0 {
        return;
    }
    let take = |v: &AtomicU64| v.swap(0, Relaxed) as f64;
    let per_second = |v: f64| if seconds > 0.0 { v / seconds } else { 0.0 };
    let [dlss, fsr, mvfg, ditto] = Generator::ALL.map(|g| g.index());
    for (name, index) in [("MVFG", mvfg), ("DittoSR", ditto)] {
        tracing::debug!(
            "  frame generation by {name}: per second {:.1} frames generated; per frame of the title {:.2} failed; \
             since the start {} contexts made",
            per_second(take(&GENERATED[index])),
            take(&FAILED[index]) / frames,
            FEATURES[index].load(Relaxed),
        );
    }
    let (presented, title) = (take(&PRESENTED), take(&TITLE_FRAMES));
    tracing::debug!(
        "  frame generation {}: per second {:.1} frames generated by DLSS and {:.1} by FSR, {:.1} presented by \
         it, {:.1} of the title's frames; per frame of the title {:.2} input copies, {:.2} presented as they are \
         for no submitted dispatch, {:.2} for no camera, {:.2} read back at once, {:.2} failed with DLSS and \
         {:.2} with FSR (generation, feature or list), {:.2} resets, {:.2} of its own pictures shown late (the \
         next frame was there), {:.2} generated pictures let go; {} inputs of lists never submitted; since the \
         start {} DLSS features and {} FSR contexts made, {} input copy pairs",
        match (running(), generated_each()) {
            (Some(generator), n) if n != 0 => format!("{} {}x", generator.name(), n + 1),
            _ => "off".to_owned(),
        },
        per_second(take(&GENERATED[dlss])),
        per_second(take(&GENERATED[fsr])),
        per_second(presented),
        per_second(title),
        take(&COPIED) / frames,
        take(&NO_INPUTS) / frames,
        take(&NO_CAMERA) / frames,
        take(&STEPPED_ASIDE) / frames,
        take(&FAILED[dlss]) / frames,
        take(&FAILED[fsr]) / frames,
        take(&RESETS) / frames,
        take(&LATE) / frames,
        take(&DROPPED) / frames,
        UNSUBMITTED.swap(0, Relaxed),
        FEATURES[dlss].load(Relaxed),
        FEATURES[fsr].load(Relaxed),
        COPIES_MADE.load(Relaxed),
    );
}


/// The frames asked to be generated to each of the title's (0 off, up to
/// five), for Streamline's frame generation (`crate::slfg`), which says
/// itself what the card gives.
pub(crate) fn asked_count() -> u32 {
    asked()
}

/// A frame's inputs for Streamline's frame generation: the copies of its
/// depth and motion vectors and what its constants are made of.
pub(crate) struct ForStreamline {
    pub depth: ID3D12Resource,
    pub vectors: ID3D12Resource,
    pub render: [u32; 2],
    pub vectors_size: [u32; 2],
    projection: StreamlineProjection,
    /// The title's camera of the frame and of the frame before it, when the
    /// viewport record is the camera of the dispatch (#3838).
    camera: Option<StreamlineCamera>,
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    reset: bool,
    depth_inverted: bool,
    vectors_jittered: bool,
    /// Held until a later present (the copies the tags name).
    pub keep: Box<dyn std::any::Any + Send>,
}

/// The title's camera of a frame given to Streamline, and of the frame given
/// before it (`None`: none was, or that one had no camera).
#[derive(Clone, Copy)]
struct StreamlineCamera {
    view: View,
    earlier: Option<View>,
}

/// The camera of the last frame given to Streamline: `None` when the present
/// before had no usable frame, `Some(None)` when its frame had no camera.
static SL_EARLIER: Mutex<Option<Option<View>>> = Mutex::new(None);

/// `LARP_SLFG_NO_CAMERA=1`: Streamline's frame generation is given identity
/// clip-to-clip transforms and a camera at the origin, as from #590 to
/// v1.3.0-rc.1, whatever the title's camera is.
fn streamline_without_camera() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_SLFG_NO_CAMERA");
        if on {
            tracing::info!("Streamline: the title's camera is not given to frame generation (LARP_SLFG_NO_CAMERA)");
        }
        on
    })
}

/// The camera to give Streamline for a frame whose view is `now`, after a
/// frame whose camera was `previous` (see [`SL_EARLIER`]); and whether the
/// history must start anew: the first frame, or a change between the title's
/// camera and none.
fn streamline_camera(previous: Option<Option<View>>, now: Option<View>) -> (Option<StreamlineCamera>, bool) {
    let anew = previous.map(|earlier| earlier.is_some()) != Some(now.is_some());
    (now.map(|view| StreamlineCamera { view, earlier: previous.flatten() }), anew)
}

/// The camera part of Streamline's constants: the projection and its
/// inverse, the two clip-to-clip transforms, the camera in the world, and
/// near, far, field of view and aspect.
struct StreamlineCameraConstants {
    to_clip: [[f32; 4]; 4],
    from_clip: [[f32; 4]; 4],
    clip_to_prev_clip: [[f32; 4]; 4],
    prev_clip_to_clip: [[f32; 4]; 4],
    /// Right, up, forward and position.
    axes: [[f32; 3]; 4],
    near: f32,
    far: f32,
    fov: f32,
    aspect: f32,
}

const IDENTITY: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

impl StreamlineCameraConstants {
    /// With the title's camera: its projection and place in the world, and
    /// the transforms between its clip space and the earlier frame's, as
    /// larp's own DLSS frame generation gives NGX (`evaluate`). The title's
    /// vectors include the camera's motion; DLSS-G still reprojects depth
    /// with these, and with identities here every moving camera made what
    /// stands still on screen (a driven car) flicker (#3838). Without a
    /// camera, or without an earlier one: the dispatch's projection and
    /// identities.
    fn of(camera: Option<&StreamlineCamera>, projection: &StreamlineProjection) -> Self {
        let fallback = Self {
            to_clip: projection.to_clip,
            from_clip: projection.from_clip,
            clip_to_prev_clip: IDENTITY,
            prev_clip_to_clip: IDENTITY,
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
            near: projection.near,
            far: projection.far,
            fov: projection.fov,
            aspect: projection.aspect,
        };
        let Some(camera) = camera else { return fallback };
        let view = &camera.view;
        let earlier = camera.earlier.as_ref().unwrap_or(view);
        let with_camera = Self {
            to_clip: single(&view.to_clip),
            from_clip: single(&view.from_clip),
            clip_to_prev_clip: single(&view.clip_to_clip_of(earlier)),
            prev_clip_to_clip: single(&earlier.clip_to_clip_of(view)),
            axes: view.axes(),
            near: view.near,
            far: view.far,
            fov: view.fov,
            aspect: view.aspect,
        };
        let finite = [with_camera.to_clip, with_camera.from_clip, with_camera.clip_to_prev_clip, with_camera.prev_clip_to_clip]
            .iter()
            .flatten()
            .flatten()
            .chain(with_camera.axes.iter().flatten())
            .all(|v| v.is_finite());
        if finite { with_camera } else { fallback }
    }
}

struct StreamlineProjection {
    to_clip: [[f32; 4]; 4],
    from_clip: [[f32; 4]; 4],
    near: f32,
    far: f32,
    fov: f32,
    aspect: f32,
}

impl StreamlineProjection {
    fn new(planes: [f32; 2], fov: f32, render: [u32; 2], depth_inverted: bool) -> Option<Self> {
        const FAR_LIMIT: f32 = 1e30;
        // The title can list the two planes in reverse order. Keep the
        // far-plane constant finite when the projection extends to infinity.
        let near = planes[0].min(planes[1]);
        let far = planes[0].max(planes[1]);
        if planes.iter().any(|plane| plane.is_nan())
            || !(0.0 < near && near < far.min(FAR_LIMIT) && 0.01 < fov && fov < 3.1)
            || render.contains(&0)
        {
            return None;
        }
        // Left-handed perspective in Streamline's row-vector layout.
        // Keep intermediate calculations in f64 for close or large planes.
        let aspect = f64::from(render[0]) / f64::from(render[1]);
        let y = 1.0 / (f64::from(fov) * 0.5).tan();
        let x = y / aspect;
        let (n, f) = (f64::from(near), f64::from(far));
        let (a, b) = match (far >= FAR_LIMIT, depth_inverted) {
            (false, false) => (f / (f - n), -n * f / (f - n)),
            (false, true) => (-n / (f - n), n * f / (f - n)),
            (true, false) => (1.0, -n),
            (true, true) => (0.0, n),
        };
        let to_clip = single(&[[x, 0.0, 0.0, 0.0], [0.0, y, 0.0, 0.0], [0.0, 0.0, a, 1.0], [0.0, 0.0, b, 0.0]]);
        let from_clip = single(&[[1.0 / x, 0.0, 0.0, 0.0], [0.0, 1.0 / y, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, 1.0, -a / b]]);
        if !to_clip.iter().chain(&from_clip).flatten().all(|v| v.is_finite()) {
            return None;
        }
        Some(Self { to_clip, from_clip, near, far: far.min(FAR_LIMIT), fov, aspect: aspect as f32 })
    }
}

#[cfg(test)]
#[test]
fn streamline_projection_maps_depth_and_inverts_clip_space() {
    let near = 0.2;
    for far in [900.0, f32::INFINITY, f32::MAX] {
        for inverted in [false, true] {
            let planes = if inverted { [far, near] } else { [near, far] };
            let projection = StreamlineProjection::new(planes, 1.0, [2560, 1080], inverted).unwrap();
            let m = projection.to_clip;
            let depth = |z: f32| m[2][2] + m[3][2] / z;
            let near_depth = if inverted { 1.0 } else { 0.0 };
            assert!((depth(near) - near_depth).abs() < 1e-6);
            assert!((depth(far) - (1.0 - near_depth)).abs() < 1e-6);
            assert!((m[1][1] / m[0][0] - 2560.0 / 1080.0).abs() < 1e-6);
            assert!(projection.far.is_finite());

            let to_double = |m: [[f32; 4]; 4]| m.map(|row| row.map(f64::from));
            let round_trip = mul(&to_double(m), &to_double(projection.from_clip));
            for (i, row) in round_trip.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    assert!((value - f64::from(i == j)).abs() < 1e-6);
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn streamline_projection_rejects_invalid_inputs() {
    for planes in [[f32::NAN, 20.0], [1.0, f32::NAN], [1.0, 1.0], [0.0, 20.0], [f32::INFINITY; 2]] {
        assert!(StreamlineProjection::new(planes, 1.0, [1280, 720], true).is_none());
    }
    assert!(StreamlineProjection::new([1.0, 20.0], f32::INFINITY, [1280, 720], true).is_none());
    assert!(StreamlineProjection::new([1.0, 20.0], 1.0, [0, 720], true).is_none());
}

/// The inputs of the frame last submitted, taken (each frame's once), for
/// Streamline's frame generation. Consume the frame even with generation off.
pub(crate) fn for_streamline(enabled: bool) -> Option<ForStreamline> {
    let frame = streamline_frame(enabled);
    if frame.is_none() {
        // No frame given: the next one has no earlier camera.
        *held(&SL_EARLIER) = None;
    }
    frame
}

fn streamline_frame(enabled: bool) -> Option<ForStreamline> {
    let inputs = held(&SUBMITTED).take()?;
    if !enabled {
        return None;
    }
    for (size, (width, height, _)) in [inputs.render, inputs.vectors_size].into_iter().zip(inputs.copies.made_for) {
        if size.contains(&0) || u64::from(size[0]) > width || size[1] > height {
            return None;
        }
    }
    if !inputs.jitter.iter().chain(&inputs.vectors_scale).all(|v| v.is_finite()) {
        return None;
    }
    let Some(projection) = StreamlineProjection::new(inputs.planes, inputs.fov, inputs.render, inputs.depth_inverted) else {
        NO_CAMERA.fetch_add(1, Relaxed);
        return None;
    };
    let view = if streamline_without_camera() { None } else { inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) };
    let (camera, anew) = streamline_camera(held(&SL_EARLIER).replace(view), view);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    Some(ForStreamline {
        depth: inputs.copies.depth.clone(),
        vectors: inputs.copies.vectors.clone(),
        render: inputs.render,
        vectors_size: inputs.vectors_size,
        projection,
        camera,
        jitter: inputs.jitter,
        vectors_scale: inputs.vectors_scale,
        reset: inputs.reset || anew,
        depth_inverted: inputs.depth_inverted,
        vectors_jittered: inputs.vectors_jittered,
        keep: Box::new(inputs.copies.clone()),
    })
}

impl ForStreamline {
    /// Whether the frame's constants are of the title's camera (else of the
    /// dispatch's projection alone, with identity clip-to-clip transforms).
    pub(crate) fn has_camera(&self) -> bool {
        self.camera.is_some()
    }

    /// Streamline's common constants of the frame. The title's vectors
    /// include the camera's motion (`camera_motion_included`); the camera
    /// itself is the title's when there is one ([`StreamlineCameraConstants::of`]).
    pub(crate) fn constants(&self, reset_history: bool) -> crate::slfg::abi::Constants {
        use crate::slfg::abi;
        let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
        let camera = StreamlineCameraConstants::of(self.camera.as_ref(), &self.projection);
        let [right, up, forward, at] = camera.axes;
        abi::Constants {
            base: abi::BaseStructure::new(abi::CONSTANTS, 2),
            camera_view_to_clip: camera.to_clip,
            clip_to_camera_view: camera.from_clip,
            clip_to_lens_clip: IDENTITY,
            clip_to_prev_clip: camera.clip_to_prev_clip,
            prev_clip_to_clip: camera.prev_clip_to_clip,
            jitter_offset: self.jitter,
            mvec_scale: [0, 1].map(|i| scale(self.vectors_scale[i]) / self.vectors_size[i] as f32),
            camera_pinhole_offset: [0.0, 0.0],
            camera_pos: at,
            camera_up: up,
            camera_right: right,
            camera_fwd: forward,
            camera_near: camera.near,
            camera_far: camera.far,
            camera_fov: camera.fov,
            camera_aspect_ratio: camera.aspect,
            motion_vectors_invalid_value: 0.0,
            depth_inverted: abi::boolean(self.depth_inverted),
            camera_motion_included: abi::TRUE,
            motion_vectors_3d: abi::FALSE,
            reset: abi::boolean(self.reset || reset_history),
            orthographic_projection: abi::FALSE,
            motion_vectors_dilated: abi::FALSE,
            motion_vectors_jittered: abi::boolean(self.vectors_jittered),
            min_relative_linear_depth_object_separation: 40.0,
        }
    }
}

#[cfg(test)]
mod pacer_wait_tests {
    use super::*;

    #[test]
    fn sub_ms_remainder_does_not_round_up_to_one_ms() {
        assert_eq!(pacer_wait_ms(Duration::ZERO), None);
        assert_eq!(pacer_wait_ms(Duration::from_micros(1)), None);
        assert_eq!(pacer_wait_ms(Duration::from_micros(999)), None);
        assert_eq!(pacer_wait_ms(Duration::from_millis(1)), Some(1));
        assert_eq!(pacer_wait_ms(Duration::from_micros(15_900)), Some(15));
        assert_eq!(pacer_wait_ms(Duration::from_millis(500)), Some(250));
    }
}

#[cfg(test)]
mod streamline_camera_tests {
    use super::{Camera, IDENTITY, StreamlineCameraConstants, StreamlineProjection, View, streamline_camera};

    const NEAR: f32 = 0.2;
    const FAR: f32 = 900.0;
    const FOV_DEGREES: f32 = 60.0;

    /// A camera at `at`, turned by `yaw` radians about its up axis; the
    /// dispatch's depth inverted (its two planes swapped), as the title's.
    fn view(at: [f32; 3], yaw: f32) -> View {
        let (s, c) = yaw.sin_cos();
        let camera = Camera {
            matrix: [[c, 0.0, -s, 0.0], [0.0, 1.0, 0.0, 0.0], [s, 0.0, c, 0.0], [at[0], at[1], at[2], 1.0]],
            near: NEAR,
            far: FAR,
            fov_degrees: FOV_DEGREES,
            aspect: 16.0 / 9.0,
        };
        View::of_dispatch(&camera, [FAR, NEAR], FOV_DEGREES.to_radians(), true).expect("a camera")
    }

    fn projection() -> StreamlineProjection {
        StreamlineProjection::new([FAR, NEAR], FOV_DEGREES.to_radians(), [1280, 720], true).unwrap()
    }

    /// A point of the world in a view's clip space, divided.
    fn seen(view: &View, point: [f64; 3]) -> [f64; 3] {
        let p = [point[0], point[1], point[2], 1.0];
        let through = |m: &[[f64; 4]; 4], v: [f64; 4]| [0, 1, 2, 3].map(|j| (0..4).map(|k| v[k] * m[k][j]).sum::<f64>());
        let clip = through(&view.to_clip, through(&view.from_world, p));
        [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]]
    }

    fn through(m: &[[f32; 4]; 4], v: [f64; 3]) -> [f64; 3] {
        let p = [v[0], v[1], v[2], 1.0];
        let out = [0, 1, 2, 3].map(|j| (0..4).map(|k| p[k] * f64::from(m[k][j])).sum::<f64>());
        [out[0] / out[3], out[1] / out[3], out[2] / out[3]]
    }

    #[test]
    fn a_moving_camera_gives_streamline_the_transform_between_its_two_frames() {
        // #3838: a point at rest in the world, seen by a camera that moved
        // and turned between two frames.
        let (earlier, now) = (view([10.0, 2.0, 5.0], 0.10), view([10.6, 2.0, 4.1], 0.14));
        let (camera, anew) = streamline_camera(Some(Some(earlier)), Some(now));
        assert!(!anew);
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        assert_ne!(constants.clip_to_prev_clip, IDENTITY);
        let point = [12.0, 3.0, -20.0];
        let (was, is) = (seen(&earlier, point), seen(&now, point));
        assert!(is[0].abs() < 1.0 && is[1].abs() < 1.0 && (0.0..1.0).contains(&is[2]), "the point is in view: {is:?}");
        assert!((was[0] - is[0]).abs() > 0.01, "the point moved on screen");
        for (got, want) in through(&constants.clip_to_prev_clip, is).into_iter().zip(was) {
            assert!((got - want).abs() < 1e-3, "clip to earlier clip: {got} for {want}");
        }
        for (got, want) in through(&constants.prev_clip_to_clip, was).into_iter().zip(is) {
            assert!((got - want).abs() < 1e-3, "earlier clip to clip: {got} for {want}");
        }
        // The camera in the world, looking down its negative third axis.
        let [right, up, forward, at] = constants.axes;
        assert_eq!(at, [10.6, 2.0, 4.1]);
        assert_eq!(up, [0.0, 1.0, 0.0]);
        assert!((right[0] - 0.14f32.cos()).abs() < 1e-6 && (forward[2] + 0.14f32.cos()).abs() < 1e-6);
        assert_eq!(constants.to_clip[2][3], -1.0);
        assert_eq!((constants.near, constants.far), (NEAR, FAR));
    }

    #[test]
    fn a_camera_at_rest_gives_streamline_identities() {
        let now = view([1.0, 2.0, 3.0], 0.5);
        let (camera, anew) = streamline_camera(Some(Some(now)), Some(now));
        assert!(!anew);
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        for (row, identity) in constants.clip_to_prev_clip.iter().zip(IDENTITY) {
            for (got, want) in row.iter().zip(identity) {
                assert!((got - want).abs() < 1e-4, "{:?}", constants.clip_to_prev_clip);
            }
        }
    }

    #[test]
    fn streamline_history_starts_anew_when_the_camera_comes_or_goes() {
        let now = view([0.0, 0.0, 0.0], 0.0);
        // The first frame after none: no earlier camera, identities, anew.
        let (camera, anew) = streamline_camera(None, Some(now));
        assert!(anew && camera.is_some_and(|c| c.earlier.is_none()));
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        assert_eq!(constants.clip_to_prev_clip, IDENTITY);
        assert_eq!(constants.prev_clip_to_clip, IDENTITY);
        // The camera comes, and goes.
        let (camera, anew) = streamline_camera(Some(None), Some(now));
        assert!(anew && camera.is_some_and(|c| c.earlier.is_none()));
        let (camera, anew) = streamline_camera(Some(Some(now)), None);
        assert!(anew && camera.is_none());
        // No camera on either frame: as before, nothing anew.
        let (camera, anew) = streamline_camera(Some(None), None);
        assert!(!anew && camera.is_none());
    }

    #[test]
    fn streamline_without_a_camera_gets_the_dispatch_projection_and_identities() {
        let projection = projection();
        let constants = StreamlineCameraConstants::of(None, &projection);
        assert_eq!(constants.clip_to_prev_clip, IDENTITY);
        assert_eq!(constants.prev_clip_to_clip, IDENTITY);
        assert_eq!(constants.to_clip, projection.to_clip);
        assert_eq!(constants.from_clip, projection.from_clip);
        assert_eq!(constants.axes, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]);
    }
}

#[cfg(test)]
mod pacing_tests {
    use super::{Duration, clamp_step};

    #[test]
    fn clamp_step_bounds_low_fps_and_spikes() {
        assert_eq!(clamp_step(Duration::from_millis(1)), Duration::from_millis(4));
        assert_eq!(clamp_step(Duration::from_micros(33_333)), Duration::from_micros(33_333));
        assert_eq!(clamp_step(Duration::from_micros(66_667)), Duration::from_micros(66_667));
        assert_eq!(clamp_step(Duration::from_millis(120)), Duration::from_millis(120));
        assert_eq!(clamp_step(Duration::from_millis(250)), Duration::from_millis(160));
    }
}

#[cfg(test)]
mod card_time_tests {
    use super::{CARD_KEPT, CARD_SHOWN, Generator, ran_in_order};

    /// The card's time is summed by a mark's name: two kinds of work under
    /// one name are one row, and a name changed changes the rows a report
    /// is read by.
    #[test]
    fn each_generator_and_each_list_of_ours_has_a_card_name_of_its_own() {
        let mut names: Vec<&str> = Generator::ALL.iter().map(|g| g.card_name()).collect();
        names.extend([CARD_KEPT, CARD_SHOWN]);
        let wanted = [
            "layer: DLSS frame generation",
            "layer: FSR frame generation",
            "layer: MVFG frame generation",
            "layer: DittoSR frame generation",
            "layer: frame generation's copies of the title's picture",
            "layer: frame generation's pictures into the window",
        ];
        assert_eq!(names, wanted);
    }

    /// The profiler's row takes zones in the order the card ran them.
    #[test]
    fn lists_that_have_run_land_in_the_order_they_ran() {
        // By place: run fifth, never run, run third, still to run, run fourth.
        let sent = [5, 0, 3, 7, 4];
        assert_eq!(ran_in_order(sent.into_iter(), 6), [2, 4, 0]);
        assert_eq!(ran_in_order(sent.into_iter(), 7), [2, 4, 0, 3]);
        assert_eq!(ran_in_order(sent.into_iter(), 2), [0usize; 0]);
    }
}
