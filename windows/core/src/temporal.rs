//! Host-tunable settings and scene-camera plumbing for temporal upscaling (`MetalFX` Temporal).
//!
//! The host (`MacBeth`) pushes a [`Mtld3dTemporalConfig`] and registers a
//! [`Mtld3dCameraProviderFn`] that reports the game's scene camera per frame.
//! Everything here is plain data behind a mutex or atomics: no COM, no Metal.
//!
//! The `MTLD3D_TAA*` environment variables override the stored config for
//! debugging. They are read on every [`temporal_config`] call, so they can be
//! changed without restarting the host.

use std::sync::{
    Mutex, MutexGuard,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use bitflags::bitflags;
use mtld3d_shared::{MetalHandle, mtl::PixelFormat, mtl_handle::MTLTextureKind};

use crate::render_scale::RenderScale;

/// Temporal upscaling settings, laid out as the C host expects.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Mtld3dTemporalConfig {
    pub enabled: u32,
    pub scale_percent: u32,
    pub reactive_enabled: u32,
    pub reactive_radius: u32,
    pub reactive_value: f32,
    pub mip_bias_offset: f32,
    pub cas_sharpness: f32,
    pub mv_sign: f32,
    pub jitter_sign_x: f32,
    pub jitter_sign_y: f32,
}

impl Mtld3dTemporalConfig {
    /// The defaults: temporal upscaling off, reactive mask on.
    pub const DEFAULT: Self = Self {
        enabled: 0,
        scale_percent: 100,
        reactive_enabled: 1,
        reactive_radius: 6,
        reactive_value: 0.8,
        mip_bias_offset: -0.9,
        cas_sharpness: 0.0,
        mv_sign: 1.0,
        jitter_sign_x: 1.0,
        jitter_sign_y: 1.0,
    };
}

/// The scene-only render scale temporal upscaling asks for, or `None` when that mode is off.
///
/// Scene-only means that only the targets sized to the back buffer, or to the
/// scene camera's extent, are rasterized at the scale; the back buffer stays
/// native. It is on when `cfg` is enabled, its scale is a percentage below 100
/// and `MetalFX` is available to upscale. Anything else leaves the device as it
/// was without temporal upscaling.
#[must_use]
pub fn scene_only_scale(
    cfg: &Mtld3dTemporalConfig,
    metalfx_available: bool,
) -> Option<RenderScale> {
    (cfg.enabled != 0 && cfg.scale_percent > 0 && cfg.scale_percent < 100 && metalfx_available)
        .then(|| RenderScale::from_percent(cfg.scale_percent))
}

impl Default for Mtld3dTemporalConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The scene camera a provider reports for one frame, laid out as the C host expects.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Mtld3dSceneCamera {
    /// World to clip, row-major, D3D depth range. Valid when `has_vp != 0`.
    pub view_proj: [f32; 16],
    /// Camera world position. Valid when `has_cam != 0`.
    pub pos: [f64; 3],
    /// Camera basis and frustum, valid when `has_cam != 0`.
    ///
    /// dir (0..3), up (3..6), right (6..9), then left, right, top, bottom, near, far
    /// (9..15).
    pub cam: [f32; 15],
    pub has_vp: u32,
    pub has_cam: u32,
    pub scene_w: u32,
    pub scene_h: u32,
}

/// Reports the scene camera into `out`. Returns non-zero when it filled `out`.
pub type Mtld3dCameraProviderFn = unsafe extern "C" fn(*mut Mtld3dSceneCamera) -> i32;

static CONFIG: Mutex<Mtld3dTemporalConfig> = Mutex::new(Mtld3dTemporalConfig::DEFAULT);

/// The provider's function pointer, or 0 when none is registered.
static CAMERA_PROVIDER: AtomicUsize = AtomicUsize::new(0);
static SCENE_CAS_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Whether the device snapshots the scene colour before the HUD.
static SCENE_COLOR_CAPTURE_ENABLED: AtomicBool = AtomicBool::new(false);
/// Whether the device keeps the frame's world camera for the pre-HUD scene hook.
static SCENE_HOOK_ENABLED: AtomicBool = AtomicBool::new(false);

fn config_guard() -> MutexGuard<'static, Mtld3dTemporalConfig> {
    // A poisoned lock still holds plain-old-data, so keep using it.
    CONFIG
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Store the config, or restore the defaults when `cfg` is `None`.
pub fn set_temporal_config(cfg: Option<Mtld3dTemporalConfig>) {
    *config_guard() = cfg.unwrap_or_default();
}

/// The stored config with the `MTLD3D_TAA*` environment overrides applied.
///
/// Values that do not parse are ignored.
#[must_use]
pub fn temporal_config() -> Mtld3dTemporalConfig {
    let mut cfg = *config_guard();
    if let Some(v) = env_u32("MTLD3D_TAA") {
        cfg.enabled = u32::from(v != 0);
    }
    if let Some(v) = env_u32("MTLD3D_TAA_REACTIVE") {
        cfg.reactive_enabled = u32::from(v != 0);
    }
    if let Some(v) = env_u32("MTLD3D_TAA_REACTIVE_RADIUS") {
        cfg.reactive_radius = v;
    }
    if let Some(v) = env_f32("MTLD3D_TAA_REACTIVE_VALUE") {
        cfg.reactive_value = v;
    }
    if let Some(v) = env_f32("MTLD3D_TAA_MIPBIAS") {
        cfg.mip_bias_offset = v;
    }
    if let Some(v) = env_f32("MTLD3D_TAA_MVSIGN") {
        cfg.mv_sign = v;
    }
    if let Some(v) = env_f32("MTLD3D_TAA_JX") {
        cfg.jitter_sign_x = v;
    }
    if let Some(v) = env_f32("MTLD3D_TAA_JY") {
        cfg.jitter_sign_y = v;
    }
    if let Some(v) = env_f32("MTLD3D_TAA_CAS") {
        cfg.cas_sharpness = v;
    }
    cfg
}

fn env_u32(name: &str) -> Option<u32> {
    std::env::var(name).ok()?.trim().parse().ok()
}

fn env_f32(name: &str) -> Option<f32> {
    std::env::var(name)
        .ok()?
        .trim()
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite())
}

/// Register the scene-camera provider, or clear it with `None`.
pub fn set_camera_provider(cb: Option<Mtld3dCameraProviderFn>) {
    CAMERA_PROVIDER.store(cb.map_or(0, |f| f as usize), Ordering::Release);
}

/// Ask the registered provider for the scene camera.
///
/// `None` when no provider is registered or it reports nothing.
#[must_use]
pub fn query_scene_camera() -> Option<Mtld3dSceneCamera> {
    let raw = CAMERA_PROVIDER.load(Ordering::Acquire);
    if raw == 0 {
        return None;
    }
    // SAFETY: `raw` was stored from a live `Mtld3dCameraProviderFn` in `set_camera_provider`,
    // and a function pointer round-trips through `usize` at the same width.
    let provider: Mtld3dCameraProviderFn =
        unsafe { std::mem::transmute::<usize, Mtld3dCameraProviderFn>(raw) };
    let mut cam = Mtld3dSceneCamera::default();
    // SAFETY: `provider` is the registered callback and `cam` is a valid, writable out-parameter.
    let rc = unsafe { provider(&raw mut cam) };
    (rc != 0).then_some(cam)
}

/// Record whether the scene CAS pass is running this frame.
pub fn set_scene_cas_active(active: bool) {
    SCENE_CAS_ACTIVE.store(active, Ordering::Release);
}

/// Whether the scene CAS pass is running this frame.
#[must_use]
pub fn scene_cas_active() -> bool {
    SCENE_CAS_ACTIVE.load(Ordering::Acquire)
}

/// Record whether the device snapshots the scene colour before the HUD.
///
/// On, the device queues a scene-colour capture at the first draw that could
/// paint over the scene, and the submit path copies the colour attachment out
/// before that pass encodes.
pub fn set_scene_color_capture_enabled(enabled: bool) {
    SCENE_COLOR_CAPTURE_ENABLED.store(enabled, Ordering::Release);
}

/// Whether the device snapshots the scene colour before the HUD.
#[must_use]
pub fn scene_color_capture_enabled() -> bool {
    SCENE_COLOR_CAPTURE_ENABLED.load(Ordering::Acquire)
}

/// Record whether the device keeps the frame's world camera for the scene hook.
///
/// On, the device saves the world camera on the frame's depth-only clear and
/// hands it to the submit thread with the frame that presents.
pub fn set_scene_hook_enabled(enabled: bool) {
    SCENE_HOOK_ENABLED.store(enabled, Ordering::Release);
}

/// Whether the device keeps the frame's world camera for the scene hook.
#[must_use]
pub fn scene_hook_enabled() -> bool {
    SCENE_HOOK_ENABLED.load(Ordering::Acquire)
}

/// The Halton sequence value of `index` in `base`, in `[0, 1)`.
///
/// Index zero maps to zero. The digits of `index` in `base` are reflected about
/// the radix point, so consecutive indices spread evenly across the unit interval.
///
/// # Panics
/// Panics when `base` is below 2 or above `u16::MAX`.
#[must_use]
pub fn halton(index: u64, base: u32) -> f32 {
    assert!(base >= 2, "a Halton base is at least 2");
    let base = u16::try_from(base).expect("a Halton base fits in u16");
    let radix = u64::from(base);
    let scale = f32::from(base);
    let mut i = index;
    let mut f = 1.0_f32;
    let mut r = 0.0_f32;
    while i > 0 {
        f /= scale;
        let digit = u16::try_from(i % radix).expect("a digit is below the base");
        r = f.mul_add(f32::from(digit), r);
        i /= radix;
    }
    r
}

/// The sub-pixel jitter of frame `frame_index`, from a Halton (2, 3) sequence of eight offsets.
///
/// Each component lies in `[-0.5, 0.5)` and the pattern repeats every eight frames.
#[must_use]
pub fn halton_jitter(frame_index: u64) -> (f32, f32) {
    let k = frame_index % 8 + 1;
    (halton(k, 2) - 0.5, halton(k, 3) - 0.5)
}

/// Row-major 4x4 product `a * b`.
#[must_use]
pub fn mul4_f64(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0; 16];
    for row in 0..4 {
        for col in 0..4 {
            out[row * 4 + col] = (0..4).map(|k| a[row * 4 + k] * b[k * 4 + col]).sum();
        }
    }
    out
}

/// Row-major 4x4 inverse by Gauss-Jordan elimination with partial pivoting.
///
/// `None` when a pivot is too small to invert, or a component is not finite.
#[must_use]
pub fn inverse4_f64(m: &[f64; 16]) -> Option<[f64; 16]> {
    // Each row carries the matrix on the left and the identity on the right.
    let mut a = [[0.0_f64; 8]; 4];
    for (row, line) in a.iter_mut().enumerate() {
        for (col, cell) in line.iter_mut().enumerate() {
            *cell = if col < 4 {
                m[row * 4 + col]
            } else if col - 4 == row {
                1.0
            } else {
                0.0
            };
        }
    }
    for c in 0..4 {
        let mut pivot = c;
        for r in c + 1..4 {
            if a[r][c].abs() > a[pivot][c].abs() {
                pivot = r;
            }
        }
        // `!(x >= eps)` also rejects a NaN pivot.
        if a[pivot][c].is_nan() || a[pivot][c].abs() < 1e-30 {
            return None;
        }
        a.swap(pivot, c);
        let inv = 1.0 / a[c][c];
        for v in &mut a[c] {
            *v *= inv;
        }
        let pivot_row = a[c];
        for (r, line) in a.iter_mut().enumerate() {
            if r != c {
                let factor = line[c];
                for (v, p) in line.iter_mut().zip(pivot_row) {
                    *v = factor.mul_add(-p, *v);
                }
            }
        }
    }
    let mut out = [0.0; 16];
    for (row, line) in a.iter().enumerate() {
        out[row * 4..row * 4 + 4].copy_from_slice(&line[4..8]);
    }
    Some(out)
}

/// Whether the screen centre, projected at depth 0.9999, moved past half the screen.
///
/// Used when the game gives no camera: a reprojection whose centre lands that
/// far off the screen means the camera jumped, while ordinary walking does not.
#[must_use]
pub fn matrix_camera_cut(reproj: &[f64; 16]) -> bool {
    let depth = 0.9999;
    let w = reproj[14].mul_add(depth, reproj[15]);
    if w.abs() < 1e-9 {
        return true;
    }
    let x = (reproj[2].mul_add(depth, reproj[3])) / w;
    let y = (reproj[6].mul_add(depth, reproj[7])) / w;
    x.abs() > 0.5 || y.abs() > 0.5
}

/// Largest camera translation, in world units, a frame may make before it counts as a cut.
const CAMERA_CUT_DISTANCE: f64 = 150.0;
/// Smallest cosine between the view directions of two frames before the camera counts as cut.
const CAMERA_CUT_MIN_DOT: f32 = 0.7;

/// The temporal-upscale state a frame's `Clear` and draws leave behind.
const SCENE_REPROJECTION_IDENTITY: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

bitflags! {
    /// Per-frame booleans of [`TemporalFrameState`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct TemporalFlags: u8 {
        /// Temporal upscaling runs this frame: the scene is scaled and the game gives its camera.
        const TAA_ACTIVE = 1 << 0;
        /// A jittered draw ran since the last present.
        const DREW_SCALED_SCENE = 1 << 1;
        /// The scene was upscaled this frame.
        const UPSCALED_THIS_FRAME = 1 << 2;
        /// `prev_vp` holds a matrix from the previous upscaled frame.
        const HAVE_PREV = 1 << 3;
        /// `prev_pos` and `prev_cam` hold the camera from the previous upscaled frame.
        const HAVE_PREV_CAM = 1 << 4;
        /// The reactive stencil override applies to the draws in progress.
        const REACTIVE_MASK = 1 << 5;
    }
}

bitflags! {
    /// What a [`TemporalUpscaleParams`] asks of the upscaler.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct UpscaleFlags: u8 {
        /// Use the temporal path. Clear when the scene is upscaled spatially.
        const USE_TEMPORAL = 1 << 0;
        /// Discard the history: the first frame, a skipped frame, a singular matrix or a cut.
        const RESET = 1 << 1;
        /// Motion comes from the camera pair in `cam_params`, not from `reproj_matrix`.
        const USE_CAM_MOTION = 1 << 2;
        /// Populate and bind a reactive mask from stencil bit 0x80 (skinned meshes).
        const REACTIVE_ENABLED = 1 << 3;
        /// The bound world depth surface has a stencil plane (`Depth32Float_Stencil8`).
        const HAS_STENCIL = 1 << 4;
        /// `world_depth_tex` is a `TextureId` to resolve on the Unix encoder thread.
        const WORLD_DEPTH_IS_TEX_ID = 1 << 5;
        /// `fp_depth_tex` is a `TextureId` to resolve on the Unix encoder thread.
        const FP_DEPTH_IS_TEX_ID = 1 << 6;
    }
}

/// One temporal upscale of the scaled scene, as the encoder records it between two passes.
///
/// The four texture fields are opaque 64-bit [`MetalHandle`]s, zero for an absent slot: the scene
/// colour the scaled passes wrote, the full-resolution colour the upscaler writes, the world depth
/// the scene was drawn against and the first-person depth replacing it. `flags` are
/// [`UpscaleFlags`] bits. `jitter` is this frame's sub-pixel offset and `raw_jitter` the unjittered
/// frame's, which the upscaler undoes before it reprojects. `reproj_matrix` is row-major.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalUpscaleScene {
    pub src_color_tex: u64,
    pub dst_color_tex: u64,
    pub world_depth_tex: u64,
    pub fp_depth_tex: u64,
    pub flags: u32,
    pub reactive_radius: u32,
    pub reactive_value: f32,
    pub jitter: (f32, f32),
    pub raw_jitter: (f32, f32),
    pub mv_sign: f32,
    pub cas_sharpness: f32,
    pub reproj_matrix: [f32; 16],
    /// Current camera (`[0..15]`), previous camera (`[15..30]`) and their position offset.
    pub cam_params: [f32; 33],
}

/// The per-frame parameters the temporal upscaler takes.
///
/// Built by [`TemporalFrameState::build_temporal_upscale_params`]. The matrix
/// and the camera arrays stay `f64`: the narrowing to `f32` happens where the
/// Metal upscaler is fed, which is the bounded-cast site of the Unix crate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalUpscaleParams {
    flags: UpscaleFlags,
    reproj_matrix: [f64; 16],
    /// Current camera (`cam[0..15]`), previous camera (`[15..30]`), and their position offset.
    cam_params: [f64; 33],
    jitter_x: f32,
    jitter_y: f32,
    mv_sign: f32,
}

impl TemporalUpscaleParams {
    /// The parameters of a frame the scene is upscaled spatially: no history, no temporal path.
    #[must_use]
    pub const fn spatial(mv_sign: f32) -> Self {
        Self {
            flags: UpscaleFlags::empty(),
            reproj_matrix: SCENE_REPROJECTION_IDENTITY,
            cam_params: [0.0; 33],
            jitter_x: 0.0,
            jitter_y: 0.0,
            mv_sign,
        }
    }

    #[must_use]
    pub const fn flags(&self) -> UpscaleFlags {
        self.flags
    }

    /// The previous clip space mapped into the current one, row-major.
    #[must_use]
    pub const fn reproj_matrix(&self) -> &[f64; 16] {
        &self.reproj_matrix
    }

    #[must_use]
    pub const fn cam_params(&self) -> &[f64; 33] {
        &self.cam_params
    }

    /// The jitter applied to this frame, in pixels, already multiplied by the configured sign.
    #[must_use]
    pub const fn jitter(&self) -> (f32, f32) {
        (self.jitter_x, self.jitter_y)
    }

    #[must_use]
    pub const fn mv_sign(&self) -> f32 {
        self.mv_sign
    }
}

/// The per-draw temporal settings the encoder applies: viewport jitter and the LOD bias.
///
/// The idle value (no jitter, no bias) is what every draw outside temporal upscaling uses.
#[derive(Clone, Copy, Debug)]
pub struct TemporalDraw {
    jitter: (f32, f32),
    mip_bias: f32,
}

impl TemporalDraw {
    /// No jitter and no bias: a draw outside the scaled scene.
    pub const IDLE: Self = Self {
        jitter: (0.0, 0.0),
        mip_bias: 0.0,
    };

    #[must_use]
    pub const fn new(jitter: (f32, f32), mip_bias: f32) -> Self {
        Self { jitter, mip_bias }
    }

    #[must_use]
    pub const fn jitter(&self) -> (f32, f32) {
        self.jitter
    }

    #[must_use]
    pub const fn mip_bias(&self) -> f32 {
        self.mip_bias
    }
}

/// Compares bit patterns, so the comparison is exact and total.
impl PartialEq for TemporalDraw {
    fn eq(&self, other: &Self) -> bool {
        self.jitter.0.to_bits() == other.jitter.0.to_bits()
            && self.jitter.1.to_bits() == other.jitter.1.to_bits()
            && self.mip_bias.to_bits() == other.mip_bias.to_bits()
    }
}

/// A private depth texture holding the world's depth, copied before a first-person clear.
#[derive(Clone, Copy, Debug)]
pub struct WorldDepthTexture {
    handle: MetalHandle<MTLTextureKind>,
    width: u32,
    height: u32,
    format: PixelFormat,
}

impl WorldDepthTexture {
    #[must_use]
    pub const fn new(
        handle: MetalHandle<MTLTextureKind>,
        size: (u32, u32),
        format: PixelFormat,
    ) -> Self {
        Self {
            handle,
            width: size.0,
            height: size.1,
            format,
        }
    }

    #[must_use]
    pub const fn handle(&self) -> MetalHandle<MTLTextureKind> {
        self.handle
    }

    #[must_use]
    pub const fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[must_use]
    pub const fn format(&self) -> PixelFormat {
        self.format
    }
}

bitflags! {
    /// Inputs of the reactive-mask decisions, one bit per condition.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct ReactiveInputs: u16 {
        /// Temporal upscaling runs this frame.
        const TAA = 1 << 0;
        /// `SetTemporalReactive` is on in the config (`reactive_enabled != 0`).
        const ENABLED = 1 << 1;
        /// Render target 0 is scaled.
        const RT0_SCALED = 1 << 2;
        /// The depth-stencil target is scaled.
        const DS_SCALED = 1 << 3;
        /// The depth-stencil target has a stencil plane.
        const DS_STENCIL = 1 << 4;
        /// The game enabled stencil itself (`D3DRS_STENCILENABLE`).
        const GAME_STENCIL = 1 << 5;
        /// The bound vertex declaration carries bone weights or indices.
        const HAS_BONES = 1 << 6;
        /// The clear includes depth (`D3DCLEAR_ZBUFFER`).
        const CLEAR_DEPTH = 1 << 7;
        /// The clear includes stencil (`D3DCLEAR_STENCIL`).
        const CLEAR_STENCIL = 1 << 8;
    }
}

/// The stencil value a skinned draw writes into the scene: bit 7 of the stencil plane.
pub const REACTIVE_STENCIL_VALUE: u32 = 0x80;

/// Whether a skinned draw into the scaled scene writes the reactive bit.
///
/// Only a draw the game did not stencil itself is marked, so its own stencil
/// test is never overridden.
#[must_use]
pub fn reactive_mask_wanted(inputs: ReactiveInputs) -> bool {
    let needed = ReactiveInputs::TAA
        | ReactiveInputs::ENABLED
        | ReactiveInputs::RT0_SCALED
        | ReactiveInputs::DS_SCALED
        | ReactiveInputs::DS_STENCIL
        | ReactiveInputs::HAS_BONES;
    inputs.contains(needed) && !inputs.contains(ReactiveInputs::GAME_STENCIL)
}

/// Whether a depth clear of the scaled scene also clears its stencil to zero.
///
/// The reactive bit a skinned draw wrote last frame must not survive into this
/// one, so the clear resets it whenever the game leaves stencil alone.
#[must_use]
pub fn reactive_clears_stencil(inputs: ReactiveInputs) -> bool {
    let needed = ReactiveInputs::TAA
        | ReactiveInputs::ENABLED
        | ReactiveInputs::DS_SCALED
        | ReactiveInputs::DS_STENCIL
        | ReactiveInputs::CLEAR_DEPTH;
    inputs.contains(needed)
        && !inputs.intersects(ReactiveInputs::CLEAR_STENCIL | ReactiveInputs::GAME_STENCIL)
}

/// The per-frame temporal state a device carries.
///
/// The frame counter, the jitter for the coming frame and the depth and camera
/// the first-person snapshot keeps are written at present and at clears; the
/// history fields feed the temporal upscaler.
#[derive(Clone, Debug)]
pub struct TemporalFrameState {
    config: Mtld3dTemporalConfig,
    frame_index: u64,
    flags: TemporalFlags,
    jit_x: f32,
    jit_y: f32,
    /// The scaled depth a jittered draw last drew into, its size, and its stencil plane.
    scene_depth: Option<MetalHandle<MTLTextureKind>>,
    /// Non-zero when the scaled scene depth is a texture-backed depth surface (`TextureId`).
    scene_depth_tex_id: Option<u64>,
    scene_depth_size: (u32, u32),
    scene_depth_has_stencil: bool,
    world_depth: Option<WorldDepthTexture>,
    /// The frame the world depth was last copied in, `u64::MAX` before any copy.
    world_depth_frame: u64,
    world_camera: Option<Mtld3dSceneCamera>,
    /// Cached `(frame_index, src_tex_id, dst_tex_id)` for back-buffer sampler substitution.
    upscaled_pair: Option<(u64, u64, u64)>,
    /// The per-draw settings the encoder currently holds.
    sent_draw: TemporalDraw,
    prev_frame: u64,
    prev_vp: [f64; 16],
    prev_pos: [f64; 3],
    prev_cam: [f32; 15],
}

impl Default for TemporalFrameState {
    fn default() -> Self {
        Self {
            config: Mtld3dTemporalConfig::DEFAULT,
            frame_index: 0,
            flags: TemporalFlags::empty(),
            jit_x: 0.0,
            jit_y: 0.0,
            scene_depth: None,
            scene_depth_tex_id: None,
            scene_depth_size: (0, 0),
            scene_depth_has_stencil: false,
            world_depth: None,
            world_depth_frame: u64::MAX,
            world_camera: None,
            upscaled_pair: None,
            sent_draw: TemporalDraw::IDLE,
            prev_frame: 0,
            prev_vp: SCENE_REPROJECTION_IDENTITY,
            prev_pos: [0.0; 3],
            prev_cam: [0.0; 15],
        }
    }
}

impl TemporalFrameState {
    /// Initialise frame 0's temporal state from the live host config.
    #[must_use]
    pub fn for_device(cfg: &Mtld3dTemporalConfig, metalfx_available: bool) -> Self {
        let mut state = Self {
            config: *cfg,
            ..Self::default()
        };
        let taa = scene_only_scale(cfg, metalfx_available).is_some()
            && query_scene_camera().is_some_and(|cam| cam.has_vp != 0);
        state.flags.set(TemporalFlags::TAA_ACTIVE, taa);
        if taa {
            (state.jit_x, state.jit_y) = halton_jitter(0);
        }
        state
    }

    #[must_use]
    pub const fn config(&self) -> &Mtld3dTemporalConfig {
        &self.config
    }

    #[must_use]
    pub const fn frame_index(&self) -> u64 {
        self.frame_index
    }

    #[must_use]
    pub const fn taa_active(&self) -> bool {
        self.flags.contains(TemporalFlags::TAA_ACTIVE)
    }

    /// The jitter the current frame's jittered draws use; zero while temporal upscaling is off.
    #[must_use]
    pub const fn jitter(&self) -> (f32, f32) {
        (self.jit_x, self.jit_y)
    }

    #[must_use]
    pub const fn drew_scaled_scene(&self) -> bool {
        self.flags.contains(TemporalFlags::DREW_SCALED_SCENE)
    }

    #[must_use]
    pub const fn upscaled_this_frame(&self) -> bool {
        self.flags.contains(TemporalFlags::UPSCALED_THIS_FRAME)
    }

    pub fn mark_upscaled_this_frame(&mut self) {
        self.flags.insert(TemporalFlags::UPSCALED_THIS_FRAME);
    }

    /// Record the `(src_tex_id -> dst_tex_id)` substitution for the current frame.
    pub const fn note_upscaled_pair(&mut self, src_tex_id: u64, dst_tex_id: u64) {
        self.upscaled_pair = Some((self.frame_index, src_tex_id, dst_tex_id));
    }

    /// Return the upscaled output texture ID if `src_tex_id` was already upscaled this frame.
    #[must_use]
    pub const fn upscaled_output_for(&self, src_tex_id: u64) -> Option<u64> {
        if let Some((frame, src, dst)) = self.upscaled_pair
            && frame == self.frame_index
            && src == src_tex_id
        {
            return Some(dst);
        }
        None
    }

    /// The raw identifier `(value, is_tex_id)` of the last scaled scene depth drawn this frame.
    #[must_use]
    pub const fn scene_depth_raw(&self) -> Option<(u64, bool)> {
        if let Some(id) = self.scene_depth_tex_id {
            return Some((id, true));
        }
        if let Some(handle) = self.scene_depth {
            return Some((handle.raw(), false));
        }
        None
    }

    /// Take the cached world-depth texture (for retirement on device reset or teardown).
    pub const fn take_world_depth(&mut self) -> Option<WorldDepthTexture> {
        self.world_depth_frame = u64::MAX;
        self.world_camera = None;
        self.world_depth.take()
    }

    #[must_use]
    pub const fn reactive_mask(&self) -> bool {
        self.flags.contains(TemporalFlags::REACTIVE_MASK)
    }

    pub fn set_reactive_mask(&mut self, on: bool) {
        self.flags.set(TemporalFlags::REACTIVE_MASK, on);
    }

    #[must_use]
    pub const fn scene_depth(&self) -> Option<MetalHandle<MTLTextureKind>> {
        self.scene_depth
    }

    #[must_use]
    pub const fn scene_depth_size(&self) -> (u32, u32) {
        self.scene_depth_size
    }

    #[must_use]
    pub const fn scene_depth_has_stencil(&self) -> bool {
        self.scene_depth_has_stencil
    }

    #[must_use]
    pub const fn world_depth(&self) -> Option<WorldDepthTexture> {
        self.world_depth
    }

    #[must_use]
    pub const fn world_camera(&self) -> Option<&Mtld3dSceneCamera> {
        self.world_camera.as_ref()
    }

    #[must_use]
    pub const fn sent_draw(&self) -> TemporalDraw {
        self.sent_draw
    }

    pub const fn set_sent_draw(&mut self, draw: TemporalDraw) {
        self.sent_draw = draw;
    }

    /// Advance to the next frame, after its `Present`.
    ///
    /// Clears the per-frame flags and the scene depth, takes the config for the
    /// frame, asks the camera provider whether the scene is upscaled, and
    /// computes the jitter the next frame's draws use.
    pub fn on_present(&mut self, cfg: &Mtld3dTemporalConfig, metalfx_available: bool) {
        let taa = scene_only_scale(cfg, metalfx_available).is_some()
            && query_scene_camera().is_some_and(|cam| cam.has_vp != 0);
        self.advance(cfg, taa);
    }

    /// [`Self::on_present`] with the camera answer already known.
    fn advance(&mut self, cfg: &Mtld3dTemporalConfig, taa: bool) {
        self.frame_index = self.frame_index.saturating_add(1);
        self.config = *cfg;
        self.flags.remove(
            TemporalFlags::DREW_SCALED_SCENE
                | TemporalFlags::UPSCALED_THIS_FRAME
                | TemporalFlags::REACTIVE_MASK,
        );
        self.scene_depth = None;
        self.scene_depth_tex_id = None;
        self.scene_depth_size = (0, 0);
        self.scene_depth_has_stencil = false;
        self.upscaled_pair = None;
        self.flags.set(TemporalFlags::TAA_ACTIVE, taa);
        (self.jit_x, self.jit_y) = if taa {
            halton_jitter(self.frame_index)
        } else {
            (0.0, 0.0)
        };
    }

    /// Record that a jittered draw ran into `depth`, the depth the next first-person clear checks.
    pub fn note_scaled_draw(
        &mut self,
        depth: MetalHandle<MTLTextureKind>,
        size: (u32, u32),
        has_stencil: bool,
    ) {
        self.flags.insert(TemporalFlags::DREW_SCALED_SCENE);
        self.scene_depth = Some(depth);
        self.scene_depth_tex_id = None;
        self.scene_depth_size = size;
        self.scene_depth_has_stencil = has_stencil;
    }

    /// Record that a jittered draw ran into a texture-backed scaled depth surface (`TextureId`).
    pub fn note_scaled_draw_tex(&mut self, tex_id: u64, size: (u32, u32), has_stencil: bool) {
        self.flags.insert(TemporalFlags::DREW_SCALED_SCENE);
        self.scene_depth = None;
        self.scene_depth_tex_id = Some(tex_id);
        self.scene_depth_size = size;
        self.scene_depth_has_stencil = has_stencil;
    }

    /// Whether a depth clear of texture-backed depth `tex_id` first copies the world's depth.
    #[must_use]
    pub const fn wants_world_depth_tex(
        &self,
        clears_depth: bool,
        clears_target: bool,
        tex_id: u64,
    ) -> bool {
        self.taa_active()
            && self.drew_scaled_scene()
            && clears_depth
            && !clears_target
            && matches!(self.scene_depth_tex_id, Some(id) if id == tex_id)
            && self.world_depth_frame != self.frame_index
    }

    /// Whether a depth clear of `depth` takes a copy of the world's depth first.
    ///
    /// A first-person clear: the scaled scene drew this frame, the clear
    /// clears depth but not colour, it names the scene depth, and no copy
    /// has been taken yet this frame.
    #[must_use]
    pub fn wants_world_depth(
        &self,
        clears_depth: bool,
        clears_target: bool,
        depth: MetalHandle<MTLTextureKind>,
    ) -> bool {
        self.taa_active()
            && self.drew_scaled_scene()
            && clears_depth
            && !clears_target
            && self.scene_depth == Some(depth)
            && self.world_depth_frame != self.frame_index
    }

    /// Record the copy taken this frame and the camera it was taken with.
    pub const fn note_world_snapshot(
        &mut self,
        texture: WorldDepthTexture,
        camera: Option<Mtld3dSceneCamera>,
    ) {
        self.world_depth = Some(texture);
        self.world_depth_frame = self.frame_index;
        self.world_camera = camera;
    }

    /// Whether the current frame's world depth has been copied.
    #[must_use]
    pub const fn world_depth_taken_this_frame(&self) -> bool {
        self.world_depth_frame == self.frame_index
    }

    /// Build the upscaler's parameters for this frame and update the history.
    ///
    /// `cur_cam` is the camera the game reports now. A first-person frame (one
    /// that cleared the world's depth) uses the camera snapshot taken then, so
    /// its matrix and motion match the depth the upscaler reads. Without a
    /// temporal frame the result is the spatial parameters and the history is
    /// dropped. A frame is reset when there is no history, when frames were
    /// skipped, when the matrix does not invert, or when the camera cut: moved
    /// more than `CAMERA_CUT_DISTANCE` or turned past the
    /// `CAMERA_CUT_MIN_DOT` cosine.
    pub fn build_temporal_upscale_params(
        &mut self,
        cfg: &Mtld3dTemporalConfig,
        cur_cam: Option<Mtld3dSceneCamera>,
        is_fp_frame: bool,
    ) -> TemporalUpscaleParams {
        let jitter_x = cfg.jitter_sign_x * self.jit_x;
        let jitter_y = cfg.jitter_sign_y * self.jit_y;
        let cam = if is_fp_frame {
            self.world_camera
        } else {
            cur_cam
        };
        let Some(cam) = cam
            .filter(|cam| cam.has_vp != 0)
            .filter(|_| self.taa_active())
        else {
            self.flags.remove(TemporalFlags::HAVE_PREV);
            return TemporalUpscaleParams::spatial(cfg.mv_sign);
        };
        self.flags.insert(TemporalFlags::UPSCALED_THIS_FRAME);

        let cur = cam.view_proj.map(f64::from);
        let inverse = inverse4_f64(&cur);
        let mut reset = !self.flags.contains(TemporalFlags::HAVE_PREV)
            || self.frame_index != self.prev_frame.saturating_add(1)
            || inverse.is_none();
        let reproj = match inverse {
            Some(inv) if !reset => mul4_f64(&self.prev_vp, &inv),
            _ => SCENE_REPROJECTION_IDENTITY,
        };
        let has_cam = cam.has_cam != 0;
        if !reset && !has_cam && matrix_camera_cut(&reproj) {
            reset = true;
        }
        let had_prev_cam = self.flags.contains(TemporalFlags::HAVE_PREV_CAM);
        if has_cam && had_prev_cam {
            let dx = cam.pos[0] - self.prev_pos[0];
            let dy = cam.pos[1] - self.prev_pos[1];
            let dz = cam.pos[2] - self.prev_pos[2];
            let dot: f32 = (0..3).map(|i| cam.cam[i] * self.prev_cam[i]).sum();
            if dz.mul_add(dz, dy.mul_add(dy, dx * dx)) > CAMERA_CUT_DISTANCE * CAMERA_CUT_DISTANCE
                || dot < CAMERA_CUT_MIN_DOT
            {
                reset = true;
            }
        }

        let mut flags = UpscaleFlags::USE_TEMPORAL;
        flags.set(UpscaleFlags::RESET, reset);
        let use_cam_motion = has_cam && had_prev_cam && !reset;
        flags.set(UpscaleFlags::USE_CAM_MOTION, use_cam_motion);
        let mut cam_params = [0.0_f64; 33];
        if use_cam_motion {
            for (slot, value) in cam_params[..15].iter_mut().zip(cam.cam) {
                *slot = f64::from(value);
            }
            for (slot, value) in cam_params[15..30].iter_mut().zip(self.prev_cam) {
                *slot = f64::from(value);
            }
            for (i, slot) in cam_params[30..33].iter_mut().enumerate() {
                *slot = cam.pos[i] - self.prev_pos[i];
            }
        }

        // A matrix that does not invert leaves no history for the next frame.
        if inverse.is_some() {
            self.prev_vp = cur;
            self.prev_frame = self.frame_index;
            self.flags.insert(TemporalFlags::HAVE_PREV);
        } else {
            self.flags.remove(TemporalFlags::HAVE_PREV);
        }
        if has_cam {
            self.prev_pos = cam.pos;
            self.prev_cam = cam.cam;
            self.flags.insert(TemporalFlags::HAVE_PREV_CAM);
        } else {
            self.flags.remove(TemporalFlags::HAVE_PREV_CAM);
        }

        TemporalUpscaleParams {
            flags,
            reproj_matrix: reproj,
            cam_params,
            jitter_x,
            jitter_y,
            mv_sign: cfg.mv_sign,
        }
    }
}

#[cfg(test)]
mod tests;
