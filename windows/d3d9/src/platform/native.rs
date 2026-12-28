//! The native side of the platform: `d3d9` linked with the unix side into one host library.
//!
//! The first `Direct3DCreate9`, `Direct3DCreate9Ex` or `Direct3DCreate8` (which
//! makes its `IDirect3D9` through `Direct3DCreate9`) does what `DllMain` does
//! under Wine, once. The host owns the process's signals, so no crash handler
//! is installed here. Where the native build does less, the items below answer
//! as the shared code's neutral case.
//!
//! This file is reached through a `path` attribute, so its children need one too.

use core::{alloc::GlobalAlloc, ffi::c_void};
use std::{path::Path, sync::Once};

use mtld3d_core::{
    address_space::FreeSpace,
    page_box::PageSource,
    shared_texture::{RECORD_LEN, RecordReadError, ShareCreateError},
};
use mtld3d_lock_memory::{LockHeap, Reserve};
use mtld3d_shared::{InPtr, ffi_boundary::ValueIn, identity};
use mtld3d_types::{D3D_OK, D3DERR_INVALIDCALL, STATUS_NOT_SUPPORTED};

use crate::{
    LOG_TARGET, create9, create9_ex,
    device::{DIRECT3D_DEVICE9_VTBL, Direct3DDevice9, device_api_lock},
    surface::SurfaceDcSource,
};

#[path = "native/cursor.rs"]
pub mod cursor;
#[path = "native/fullscreen.rs"]
pub mod fullscreen;
#[path = "native/view.rs"]
mod view;

/// A native process is 64-bit and has no address space to run out of.
pub const ADDRESS_SPACE_WALKS: bool = false;

/// No texture is created shared: the native build has no D3DKMT to name it by.
pub const CREATES_SHARED_RESOURCES: bool = false;

/// The shared resource a texture would be named by, of which the native build creates none.
///
/// [`create_shared_resource`] never builds one, so no value of the type exists.
pub struct SharedResource {
    global: u32,
}

impl SharedResource {
    /// The D3DKMT global handle naming the resource.
    pub const fn global_handle(&self) -> u32 {
        self.global
    }
}

pub use fullscreen::{
    current_display_mode, enumerate_display_modes, is_maximized, primary_monitor,
    warn_if_dpi_scaled,
};
pub use view::{ask_missed_resize, client_size, is_device_window};

/// `Direct3DCreate9`: an `IDirect3D9`, after the process's one-time setup.
#[must_use]
#[unsafe(export_name = "Direct3DCreate9")]
pub extern "system" fn direct3d_create9(sdk_version: u32) -> *mut c_void {
    init_once();
    create9(sdk_version)
}

/// `Direct3DCreate9Ex`: an `IDirect3D9Ex`, after the process's one-time setup.
#[unsafe(export_name = "Direct3DCreate9Ex")]
pub extern "system" fn direct3d_create9_ex(sdk_version: u32, out: *mut *mut c_void) -> i32 {
    init_once();
    create9_ex(sdk_version, out)
}

/// `Direct3DCreate8`: an `IDirect3D8` over a new `IDirect3D9` of this library.
///
/// The D3D8 frontend is the `d3d8` crate, linked into this library; its
/// objects wrap this library's D3D9 objects as `d3d8.dll`'s wrap `d3d9.dll`'s,
/// and reach the `Reset` answer and the API lock through the same private
/// interface ([`crate::private_interface`]).
#[must_use]
#[unsafe(export_name = "Direct3DCreate8")]
pub extern "system" fn direct3d_create8(sdk_version: u32) -> *mut c_void {
    d3d8::create8(sdk_version, || {
        direct3d_create9(mtld3d_types::D3DSDK_VERSION)
    })
}

/// `mtld3d_set_lock_memory_source`: serve the memory `Lock` returns from the host's `reserve`.
///
/// `D3D_OK` once. `D3DERR_INVALIDCALL`, leaving Lock memory where it was,
/// for a null `reserve`, for a second call, and for a call after the first
/// `Direct3DCreate9`, `Direct3DCreate9Ex` or `Direct3DCreate8`, since page
/// boxes may exist by then. NATIVE.md gives the host the contract below.
///
/// # Safety
///
/// For the rest of the process, `reserve(user, len, align)` returns null or
/// the start of `len` bytes aligned to `align`, readable and writable,
/// that nothing else uses. It runs on a thread inside a d3d9 call with the
/// Lock heap's range lock held, so it must not call into the library or
/// wait for a thread that may be inside it.
#[unsafe(export_name = "mtld3d_set_lock_memory_source")]
pub unsafe extern "system" fn set_lock_memory_source(
    reserve: Option<Reserve>,
    user: *mut c_void,
) -> i32 {
    let Some(reserve) = reserve else {
        return D3DERR_INVALIDCALL;
    };
    // SAFETY: the caller's contract is the one the heap relies on.
    if unsafe { mtld3d_lock_memory::set_source(reserve, user) } {
        D3D_OK
    } else {
        D3DERR_INVALIDCALL
    }
}

/// `mtld3d_set_max_fps`: the frame limit of `device` in Hz from the next `Present`, `0` for none.
///
/// It takes the place of `present.maxFps`, which every device starts with,
/// and travels as a `Reset`'s pacing does ([`DeviceInner::pace_with`]).
/// `D3D_OK`, or `D3DERR_INVALIDCALL` for null, for an object that is no
/// device of this library and for a released `IDirect3DDevice9`. NATIVE.md
/// gives the host the contract.
///
/// # Safety
///
/// `device` is null or points at a live COM object, and the call keeps the
/// device's threading rule: one thread, or `D3DCREATE_MULTITHREADED`.
///
/// [`DeviceInner::pace_with`]: crate::device::DeviceInner::pace_with
#[unsafe(export_name = "mtld3d_set_max_fps")]
pub unsafe extern "system" fn set_max_fps(device: *mut c_void, hz: u32) -> i32 {
    // SAFETY: the caller's contract is `device9_of`'s.
    let device9 = unsafe { d3d8::device9_of(device) }.unwrap_or(device);
    // SAFETY: the caller's contract is `is_own_device`'s; a D3D8 device's
    // D3D9 device is live too.
    if !unsafe { is_own_device(device9) } {
        mtld3d_shared::log_once_warn!(
            target: LOG_TARGET,
            "reject mtld3d_set_max_fps({device:p}, {hz}) → INVALIDCALL (no device of this library)"
        );
        return D3DERR_INVALIDCALL;
    }
    let _api = device_api_lock(device9);
    // SAFETY: `is_own_device` found this library's device vtable at the pointer.
    let Some(obj) = (unsafe { InPtr::<Direct3DDevice9>::opt(device9) }) else {
        return D3DERR_INVALIDCALL;
    };
    if obj.is_released() {
        return D3DERR_INVALIDCALL;
    }
    obj.inner().pace_with(hz);
    D3D_OK
}

/// Whether `device` is an `IDirect3DDevice9` of this library, told by its vtable.
///
/// # Safety
///
/// `device` is null or points at a live COM object, whose first word is its vtable.
unsafe fn is_own_device(device: *mut c_void) -> bool {
    if device.is_null() {
        return false;
    }
    // SAFETY: the caller's contract; a COM object is aligned for its first word.
    let vtbl = unsafe { device.cast::<*const c_void>().read() };
    core::ptr::addr_eq(vtbl, &raw const DIRECT3D_DEVICE9_VTBL)
}

/// Where Lock memory comes from: the host's source once named, else the global allocator.
pub fn lock_pages() -> PageSource {
    packed_heap().map_or(PageSource::Global, PageSource::Heap)
}

/// The heap of buffer copies that need no page of their own: Lock memory's, once it has a source.
///
/// Without one there is no heap apart from the global allocator, whose other
/// blocks are this library's objects.
pub fn packed_heap() -> Option<&'static (dyn GlobalAlloc + Sync)> {
    /// The one address `PageBox::is_from` knows the heap by; the state is in the C++ instance.
    static HEAP: LockHeap = LockHeap;
    mtld3d_lock_memory::has_source().then_some(&HEAP as &(dyn GlobalAlloc + Sync))
}

/// `mtld3d_set_present_hook`: register or clear an optional host C present hook.
///
/// The host's answer to a present is its own: `cb` gets every present of the
/// process, with `userdata` handed back unchanged, from the presenter thread.
/// The unix side's present hook documents the phases and the return codes.
#[unsafe(export_name = "mtld3d_set_present_hook")]
pub extern "system" fn set_present_hook(
    cb: Option<mtld3d_unix::PresentHookFn>,
    userdata: *mut c_void,
) {
    mtld3d_unix::set_present_hook(cb, userdata);
}

/// Register a host deadline wait before drawable acquisition, or clear it with null.
#[unsafe(export_name = "mtld3d_set_present_wait_hook")]
pub extern "system" fn set_present_wait_hook(cb: Option<extern "C" fn()>) {
    mtld3d_unix::set_present_wait_hook(cb);
}

/// `mtld3d_set_scene_hook`: register or clear an optional host C pre-HUD scene hook.
///
/// Both halves follow the hook: the core side decides whether the device keeps
/// the frame's world camera for it, and the unix side calls it from the submit
/// thread before the HUD's first pass is encoded.
#[unsafe(export_name = "mtld3d_set_scene_hook")]
pub extern "system" fn set_scene_hook(cb: Option<mtld3d_unix::SceneHookFn>, userdata: *mut c_void) {
    mtld3d_core::temporal::set_scene_hook_enabled(cb.is_some());
    mtld3d_unix::set_scene_hook(cb, userdata);
}

/// `mtld3d_set_depth_capture_enabled`: turn the hook's scene depth capture on or off.
///
/// On (non-zero) costs the submit path the capture it describes; off is the
/// default, where a frame's submit reads one atomic and does nothing else.
#[unsafe(export_name = "mtld3d_set_depth_capture_enabled")]
pub extern "system" fn set_depth_capture_enabled(enabled: i32) {
    mtld3d_unix::set_depth_capture_enabled(enabled != 0);
}

/// `mtld3d_set_scene_color_capture_enabled`: turn the pre-HUD scene colour capture on or off.
///
/// Both halves follow the switch: the core side decides when the device queues
/// the capture, and the unix side decides whether the submit path copies it.
/// On (non-zero) costs the submit path the copy it describes; off is the
/// default, where a frame's submit reads one atomic and does nothing else.
#[unsafe(export_name = "mtld3d_set_scene_color_capture_enabled")]
pub extern "system" fn set_scene_color_capture_enabled(enabled: i32) {
    set_scene_color_requirements(enabled, enabled);
}

/// Request a pre-HUD boundary independently of retaining the scene colour.
///
/// A colour copy also needs the boundary. A host that applies scene effects
/// in place can request the boundary alone and skip the resolve and blit.
#[unsafe(export_name = "mtld3d_set_scene_color_requirements")]
pub extern "system" fn set_scene_color_requirements(boundary: i32, snapshot: i32) {
    mtld3d_core::temporal::set_scene_color_capture_enabled(boundary != 0 || snapshot != 0);
    mtld3d_unix::set_scene_color_capture_enabled(snapshot != 0);
}

/// Store the temporal upscaling config, or restore the defaults when `cfg` is null.
///
/// # Safety
///
/// `cfg` is null or points at a live `Mtld3dTemporalConfig` for the duration of the call.
#[unsafe(export_name = "mtld3d_set_temporal_config")]
pub unsafe extern "system" fn set_temporal_config(
    cfg: *const mtld3d_core::temporal::Mtld3dTemporalConfig,
) {
    // SAFETY: the caller's contract: null or a live config for the call frame.
    let cfg =
        unsafe { ValueIn::<mtld3d_core::temporal::Mtld3dTemporalConfig>::read_opt(cfg.cast()) };
    mtld3d_core::temporal::set_temporal_config(cfg);
}

/// Register or clear the host's scene-camera provider.
#[unsafe(export_name = "mtld3d_set_camera_provider")]
pub extern "system" fn set_camera_provider(
    cb: Option<mtld3d_core::temporal::Mtld3dCameraProviderFn>,
) {
    mtld3d_core::temporal::set_camera_provider(cb);
}

/// The scene CAS pass is running this frame (`1`) or not (`0`).
#[unsafe(export_name = "mtld3d_get_scene_cas_active")]
pub extern "system" fn get_scene_cas_active() -> i32 {
    i32::from(mtld3d_core::temporal::scene_cas_active())
}

/// The scene depth texture (a borrowed `MTLTexture`) of the present the phase-0 hook is handling.
///
/// A borrowed `MTLTexture`, null outside that hook call and when the present
/// carries no captured depth. The hook must not release it.
#[unsafe(export_name = "mtld3d_get_present_depth")]
pub extern "system" fn get_present_depth() -> *mut c_void {
    mtld3d_unix::current_present_depth()
}

/// `mtld3d_get_present_scene_color`: the present's pre-HUD scene colour texture.
///
/// A borrowed `MTLTexture`, null outside the phase-0 hook call and when the
/// present carries no captured scene colour. The hook must not release it.
#[unsafe(export_name = "mtld3d_get_present_scene_color")]
pub extern "system" fn get_present_scene_color() -> *mut c_void {
    mtld3d_unix::current_present_scene_color()
}

/// `mtld3d_get_present_temporal_info`: the present's live `MetalFX` temporal scaler metadata.
///
/// Writes `*out` and returns non-zero when the present ran a temporal scaler,
/// zero (leaving `*out` untouched) when it ran none or `out` is null. The
/// scaler it names is borrowed for the hook call: the host must not release it.
///
/// # Safety
///
/// `out` is null or writable for one `mtld3d_unix::PresentTemporalInfo`.
#[unsafe(export_name = "mtld3d_get_present_temporal_info")]
pub unsafe extern "system" fn get_present_temporal_info(
    out: *mut mtld3d_unix::PresentTemporalInfo,
) -> i32 {
    // SAFETY: the caller's contract is the callee's.
    i32::from(unsafe { mtld3d_unix::current_present_temporal_info(out) })
}

/// Run the unix side's handler for `code`, linked into the same library.
///
/// # Safety
///
/// `args` points at a live params struct of the thunk `code` names; the
/// handler casts it back to that type.
pub unsafe fn dispatch_unix_call(code: u32, args: *mut c_void) -> i32 {
    let handler =
        mtld3d_unix::DISPATCH_TABLE[usize::try_from(code).expect("a u32 thunk code fits usize")];
    // SAFETY: the caller's contract is the handler's.
    unsafe { handler(args) }
}

/// Nothing to pin: the host links the library and never unloads it under a device.
pub const fn note_create_device() {}

/// A native executable has no PE version resource.
pub const fn main_image_version_blob() -> Option<Vec<u16>> {
    None
}

/// A native executable has no PE header to read a link stamp from.
pub const fn main_image_stamp() -> Option<(u32, u32)> {
    None
}

/// Host paths are already the unix side's, so a UTF-8 path is passed on as it is.
pub fn unix_path(path: &Path) -> Option<String> {
    path.to_str().map(str::to_owned)
}

/// The capture chord is not read in the native build, which the setup logs.
pub const fn capture_hotkey_pressed() -> bool {
    false
}

/// No display driver names the adapter: the LUID is zero.
pub const fn adapter_luid() -> (u32, i32) {
    (0, 0)
}

/// The native build has no D3DKMT device to query a shared resource with.
///
/// # Errors
///
/// [`RecordReadError::NoDevice`] with `STATUS_NOT_SUPPORTED`, always.
pub const fn shared_resource_runtime_data(
    _global: u32,
) -> Result<[u8; RECORD_LEN], RecordReadError> {
    Err(RecordReadError::NoDevice {
        status: STATUS_NOT_SUPPORTED,
    })
}

/// The native build has no D3DKMT device to create a shared resource on.
///
/// # Errors
///
/// [`ShareCreateError::NoDevice`] with `STATUS_NOT_SUPPORTED`, always.
pub const fn create_shared_resource(
    _record: &[u8; RECORD_LEN],
) -> Result<SharedResource, ShareCreateError> {
    Err(ShareCreateError::NoDevice {
        status: STATUS_NOT_SUPPORTED,
    })
}

/// An arm64 thread has no x87 control word to set.
pub const fn apply_device_control_word(_behavior_flags: u32) {}

/// Exclusive fullscreen is not offered: `CreateDevice` and `Reset` refuse `Windowed = FALSE`.
pub const fn exclusive_fullscreen() -> bool {
    false
}

/// No log thread starts: the unix side's logger writes every line itself.
pub const fn acquire_logger() {}

/// No log thread to stop.
pub const fn release_logger() {}

/// A native build has no loader lock.
pub const fn caller_holds_loader_lock() -> bool {
    false
}

/// No regions: the native build does not walk its address space.
pub const fn free_space() -> FreeSpace {
    FreeSpace::new()
}

/// The address-space map a native build logs.
pub fn address_space_map() -> String {
    String::from("not walked in the native build")
}

/// The device context `GetDC` hands out; the native build never holds one.
#[derive(Clone, Copy)]
pub struct SurfaceDc {
    dc: *mut c_void,
}

impl SurfaceDc {
    /// No DC held, the only value the native build makes.
    pub const NULL: Self = Self {
        dc: core::ptr::null_mut(),
    };

    /// The `HDC` `GetDC` hands the application.
    pub const fn handle(&self) -> *mut c_void {
        self.dc
    }
}

/// `GetDC` has no GDI to wrap the pixels in, so it is refused, which is logged once.
pub fn surface_dcs() -> bool {
    mtld3d_shared::log_once_warn!(
        target: LOG_TARGET,
        "IDirect3DSurface9::GetDC: the native build has no GDI device context → INVALIDCALL"
    );
    false
}

/// No DC; [`surface_dcs`] refuses `GetDC` before it gets here, so this only logs at debug.
///
/// # Safety
///
/// None beyond the Win32 implementation's contract: `source` is only logged.
pub unsafe fn create_surface_dc(source: &SurfaceDcSource) -> Option<SurfaceDc> {
    log::debug!(
        target: LOG_TARGET,
        "IDirect3DSurface9::GetDC ({}x{}, format {}, pitch {}, pixels at {:p}): no device \
         context in the native build",
        source.width,
        source.height,
        source.format,
        source.pitch,
        source.memory,
    );
    None
}

/// Nothing to destroy: no DC is ever created.
pub const fn destroy_surface_dc(_held: SurfaceDc) {}

/// Close the Lock memory source, install the logger and name this build, once per process.
///
/// Both sides share one `log` crate in this build, so the logger the unix
/// side's `InitLogger` installs serves `d3d9` too. The source closes first,
/// on every call, so no page box exists before the source is final.
fn init_once() {
    /// The one-time setup has run.
    ///
    /// The resource is process-wide: one logger and one set of trace gates.
    static INIT: Once = Once::new();
    let host_lock_memory = mtld3d_lock_memory::seal();
    INIT.call_once(|| {
        crate::log_location::init_logger();
        mtld3d_core::perf::init_tracking_enabled();
        mtld3d_core::state_trace::init_enabled();
        let id = identity::image_id();
        let id = id.as_deref().unwrap_or("no-image-id");
        log::info!(
            target: LOG_TARGET,
            "d3d9 {} {id} linked into the host as {}",
            identity::BUILD,
            identity::ARCH,
        );
        log::info!(
            target: LOG_TARGET,
            "capture: the hotkey chord is not read in the native build",
        );
        log::info!(
            target: LOG_TARGET,
            "Lock memory: {}",
            if host_lock_memory {
                "from the host's source"
            } else {
                "from the global allocator"
            },
        );
    });
}
