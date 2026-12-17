//! One D3D device's unix-side record: the queue it renders on and its presentation state.
//!
//! `CreateCommandQueue` builds the record, hands the PE side a
//! [`DeviceRecordHandle`] for it, and every later thunk that acts on that
//! device names it with that handle. `DestroyCommandQueue` gives the handle
//! back, which retires the presenter thread and drops the record, releasing
//! the queue with it. Nothing indexes a device by address: what the caller
//! holds is the record.
//!
//! The record is shared: the API thread creates and destroys it, the submit
//! thread pushes frames onto it, its own presenter thread consumes them, and
//! Metal's completion and presented handlers touch what they captured. An
//! `Arc` counts those references, and the presenter's own `Arc` is what
//! keeps the record alive between the handle's release and the thread's
//! last instruction.

use std::{
    io,
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use mtld3d_shared::{
    mtl::PresentDebugFlags,
    mtl_handle::{MTLCommandQueueKind, MTLTextureKind, MetalHandle},
    record_handle::DeviceRecordHandle,
};

use super::{
    command::PendingCmdBufs,
    depth_transfer::PlanePool,
    gpu_time::GpuTime,
    handle::ReleaseRetain,
    presenter::{PresentState, Presented},
    shared_texture::SharedTextures,
    temporal::TemporalUpscalerCache,
    transient::UploadRing,
    upscale::UpscaleCache,
};

/// Snapshot slots the scene depth capture rotates through.
///
/// One per frame the presenter can hold ahead of the frame being encoded, so
/// frame N+1's copy never overwrites the depth frame N's present is sampling.
pub const DEPTH_SNAPSHOT_SLOTS: usize = 3;

/// The smallest width and height a scene depth can have.
const SCENE_DEPTH_MIN_WIDTH: u32 = 320;
const SCENE_DEPTH_MIN_HEIGHT: u32 = 200;

/// Whether a depth texture of `width` x `height` can be the scene's depth.
///
/// It must be at least 320x200, and, when the frame presents from a
/// `last_present_size` backbuffer, at least half its size on each axis with
/// an aspect ratio within 0.75..=1.35 of the backbuffer's. That keeps square
/// shadow maps (1024x1024, 2048x2048) on a 16:9 or 16:10 display from
/// being taken for the scene.
#[must_use]
pub fn is_scene_depth_candidate(width: u32, height: u32, last_present_size: (u32, u32)) -> bool {
    if width < SCENE_DEPTH_MIN_WIDTH || height < SCENE_DEPTH_MIN_HEIGHT {
        return false;
    }
    let (present_width, present_height) = last_present_size;
    if present_width == 0 || present_height == 0 {
        return true;
    }
    if width < present_width / 2 || height < present_height / 2 {
        return false;
    }
    let texture_aspect = f64::from(width) / f64::from(height);
    let present_aspect = f64::from(present_width) / f64::from(present_height);
    let ratio = texture_aspect / present_aspect;
    (0.75..=1.35).contains(&ratio)
}

/// The scene depth capture's state, one per device.
///
/// Only the submit path touches it, under the device's lock, and only while
/// [`super::presenter::depth_capture_enabled`] is on.
pub struct DepthCapture {
    /// The snapshot textures, private and sampleable, allocated when a copy needs them.
    pub slots: [MetalHandle<MTLTextureKind>; DEPTH_SNAPSHOT_SLOTS],
    /// Snapshot textures for the first-person depth run drawn after the world pass.
    pub fp_slots: [MetalHandle<MTLTextureKind>; DEPTH_SNAPSHOT_SLOTS],
    /// The slot this frame's copy goes to; advances once per presented frame.
    pub slot_index: usize,
    /// Width and height of the last frame's present texture, `(0, 0)` before one.
    pub last_present_size: (u32, u32),
    /// Draw commands of the best snapshot taken so far this frame.
    pub best_score: u64,
    /// Whether `slots[slot_index]` holds this frame's snapshot.
    pub has_snapshot: bool,
    /// Locks the world pass at the depth-only clear before a first-person or overlay pass.
    ///
    /// When the colour attachment stays the same, this prevents an
    /// off-screen FP run with more draws than a close-up world view from
    /// hijacking `world_depth`.
    pub world_locked: bool,
    /// Draw commands of the best first-person snapshot taken after the world snapshot.
    pub fp_score: u64,
    /// Whether `fp_slots[slot_index]` holds this frame's first-person depth snapshot.
    pub has_fp_snapshot: bool,
    /// Raw handle of the eligible depth texture accumulating draws since the last clear.
    pub active_depth_handle: u64,
    /// Raw handle of the colour texture bound to the active depth run.
    pub active_color_handle: u64,
    /// Draw commands accumulated on `active_depth_handle` since the last clear.
    pub active_draws: u64,
}

impl Default for DepthCapture {
    fn default() -> Self {
        Self {
            slots: [MetalHandle::NULL; DEPTH_SNAPSHOT_SLOTS],
            fp_slots: [MetalHandle::NULL; DEPTH_SNAPSHOT_SLOTS],
            slot_index: 0,
            last_present_size: (0, 0),
            best_score: 0,
            has_snapshot: false,
            world_locked: false,
            fp_score: 0,
            has_fp_snapshot: false,
            active_depth_handle: 0,
            active_color_handle: 0,
            active_draws: 0,
        }
    }
}

impl DepthCapture {
    /// Clear the per-frame accumulators, which name only the passes of one frame.
    ///
    /// Called at the start of every captured frame, so no raw depth handle
    /// outlives the frame that encoded it.
    pub const fn reset_frame(&mut self) {
        self.best_score = 0;
        self.has_snapshot = false;
        self.world_locked = false;
        self.fp_score = 0;
        self.has_fp_snapshot = false;
        self.active_depth_handle = 0;
        self.active_color_handle = 0;
        self.active_draws = 0;
    }
}

impl Drop for DepthCapture {
    fn drop(&mut self) {
        for slot in self.slots {
            // SAFETY: each slot holds the retain its snapshot took; the packets
            // and command buffers that read it hold their own.
            unsafe { slot.release_retain() };
        }
        for slot in self.fp_slots {
            // SAFETY: each first-person slot holds the retain its snapshot took;
            // command buffers that read it keep their own.
            unsafe { slot.release_retain() };
        }
    }
}

/// The frame's pre-HUD scene colour, one per device.
///
/// The colour sibling of [`DepthCapture`]: a pass flagged `capture_scene_color`
/// has its colour attachment blitted into the current slot, and the packet of
/// the frame that presents carries that snapshot to the present hook. Only the
/// submit path touches it, under the device's lock, and only while
/// [`super::presenter::scene_color_capture_enabled`] is on.
pub struct SceneColorCapture {
    /// The snapshot textures, private and sampleable, allocated when a copy needs them.
    pub slots: [MetalHandle<MTLTextureKind>; DEPTH_SNAPSHOT_SLOTS],
    /// The slot this frame's copy goes to; advances once per presented frame.
    pub slot_index: usize,
    /// Whether `slots[slot_index]` holds this frame's snapshot.
    pub has_snapshot: bool,
}

impl Default for SceneColorCapture {
    fn default() -> Self {
        Self {
            slots: [MetalHandle::NULL; DEPTH_SNAPSHOT_SLOTS],
            slot_index: 0,
            has_snapshot: false,
        }
    }
}

impl SceneColorCapture {
    /// Clear the per-frame state, keeping the slot this frame copied into.
    ///
    /// Called once the present packet took the snapshot, so no flag outlives
    /// the frame that set it.
    pub const fn reset_frame(&mut self) {
        self.has_snapshot = false;
    }
}

impl Drop for SceneColorCapture {
    fn drop(&mut self) {
        for slot in self.slots {
            // SAFETY: each slot holds the retain its snapshot took; the packets
            // and command buffers that read it hold their own.
            unsafe { slot.release_retain() };
        }
    }
}

/// Everything one device owns on the unix side.
pub struct DeviceRecord {
    /// One retain on the device's `MTLCommandQueue`, held for the record's life.
    ///
    /// Taken by `create_command_queue` before the presenter thread exists,
    /// so the thread's own retain at start lands on a live object, and
    /// released by [`Drop`] once every reference to the record is gone,
    /// which is after the thread was joined.
    queue: MetalHandle<MTLCommandQueueKind>,
    present: PresentState,
    presented: Presented,
    upscale: UpscaleCache,
    temporal: TemporalUpscalerCache,
    pending: PendingCmdBufs,
    /// The chunks inline indices and oversized inline vertices ride to the GPU.
    ///
    /// Only a submission touches it, and submissions of one device never run
    /// concurrently, so the lock is never contended.
    upload_ring: Mutex<UploadRing>,
    /// The private planes depth transfers stage through, locked like the ring.
    depth_planes: Mutex<PlanePool>,
    /// GPU time of this device's finished command buffers, until a submission reports it.
    gpu_time: GpuTime,
    /// The storage of the textures the device opened through a `pSharedHandle`, by id.
    ///
    /// Dropped after the record's `Drop` released the queue's retain, as the
    /// other fields are: a texture does not depend on the queue, and a
    /// command buffer that names one holds a retain of its own.
    shared_textures: SharedTextures,
    /// The scene depth capture for the present hook, locked like the ring.
    depth_capture: Mutex<DepthCapture>,
    /// The pre-HUD scene colour capture for the present hook, locked like the depth one.
    scene_color_capture: Mutex<SceneColorCapture>,
}

impl Drop for DeviceRecord {
    fn drop(&mut self) {
        // SAFETY: the handle holds the retain `create_command_queue` took and
        // no other copy of it is used; the presenter thread, which is the
        // only other user of the queue, has ended, since it held an `Arc` of
        // this record while it ran.
        unsafe { self.queue.release_retain() };
    }
}

impl DeviceRecord {
    /// Build the record for a queue whose retain it takes over.
    ///
    /// # Errors
    ///
    /// The error the presentation state answered ([`PresentState::new`]).
    /// The record takes the queue's retain only when it is built, so the
    /// caller still owns it on an error.
    pub fn new(
        queue: MetalHandle<MTLCommandQueueKind>,
        gate: Option<PathBuf>,
        present_debug: PresentDebugFlags,
    ) -> io::Result<Arc<Self>> {
        let present = PresentState::new(gate, present_debug)?;
        Ok(Arc::new(Self {
            queue,
            present,
            presented: Presented::new(),
            upscale: UpscaleCache::new(),
            temporal: TemporalUpscalerCache::new(),
            pending: PendingCmdBufs::new(),
            upload_ring: Mutex::new(UploadRing::default()),
            depth_planes: Mutex::new(PlanePool::default()),
            gpu_time: GpuTime::new(),
            shared_textures: SharedTextures::new(),
            depth_capture: Mutex::new(DepthCapture::default()),
            scene_color_capture: Mutex::new(SceneColorCapture::default()),
        }))
    }

    /// The device's command queue. Every submit, readback and present uses it.
    pub const fn queue(&self) -> MetalHandle<MTLCommandQueueKind> {
        self.queue
    }

    /// The device's presentation state: its packets, slots and presenter thread.
    pub const fn present(&self) -> &PresentState {
        &self.present
    }

    /// The device's presented-cadence probe.
    pub const fn presented(&self) -> &Presented {
        &self.presented
    }

    /// The device's `MetalFX` scalers and scratch targets.
    pub const fn upscale(&self) -> &UpscaleCache {
        &self.upscale
    }

    /// The device's mid-frame `MetalFX` temporal upscaler and compute intermediates.
    pub const fn temporal(&self) -> &TemporalUpscalerCache {
        &self.temporal
    }

    /// The device's in-flight command buffers, by counter and sequence.
    pub const fn pending(&self) -> &PendingCmdBufs {
        &self.pending
    }

    /// The GPU time the device's completion handlers add and its submissions drain.
    pub const fn gpu_time(&self) -> &GpuTime {
        &self.gpu_time
    }

    /// The storage the device's `OpenSharedTexture` calls filed for its encoder.
    pub const fn shared_textures(&self) -> &SharedTextures {
        &self.shared_textures
    }

    /// The device's upload ring, for the length of one submission.
    pub fn upload_ring(&self) -> MutexGuard<'_, UploadRing> {
        self.upload_ring
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The device's depth-transfer planes, for the length of one submission.
    pub fn depth_planes(&self) -> MutexGuard<'_, PlanePool> {
        self.depth_planes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The device's scene depth capture, for the length of one submission.
    pub fn depth_capture(&self) -> MutexGuard<'_, DepthCapture> {
        self.depth_capture
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The device's pre-HUD scene colour capture, for the length of one submission.
    pub fn scene_color_capture(&self) -> MutexGuard<'_, SceneColorCapture> {
        self.scene_color_capture
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Hand the record to the PE side as an opaque handle.
    ///
    /// Consumes one `Arc` reference into the handle, which the matching
    /// [`Self::consume`] takes back. The address is the record's, so a
    /// handle that comes back names the record it was made from.
    pub fn into_handle(self: Arc<Self>) -> DeviceRecordHandle {
        let raw = Arc::into_raw(self) as u64;
        // SAFETY: `raw` is the address `Arc::into_raw` just produced, and
        // the reference it counts is now owned by the handle.
        unsafe { DeviceRecordHandle::new(raw) }
    }

    /// Clone ownership of the record a handle names.
    ///
    /// `None` for the null handle, which is a device whose creation failed
    /// or one already destroyed; every caller warns once and returns.
    ///
    /// # Safety
    ///
    /// Caller asserts `handle` is null or came from [`Self::into_handle`]
    /// and has not been through [`Self::consume`].
    pub unsafe fn borrow(handle: DeviceRecordHandle) -> Option<Arc<Self>> {
        if handle.is_null() {
            return None;
        }
        let ptr = handle.raw() as *const Self;
        // SAFETY: per the contract above, `ptr` is a live `Arc` allocation
        // this module produced; the increment pairs with the `Arc` the
        // reconstruction below drops at the end of this function, leaving
        // the handle's own reference untouched.
        unsafe { Arc::increment_strong_count(ptr) };
        // SAFETY: the count was just incremented for exactly this `Arc`.
        Some(unsafe { Arc::from_raw(ptr) })
    }

    /// Take the record back from the handle, ending the PE side's reference.
    ///
    /// `None` for the null handle. The record drops once the returned `Arc`
    /// and every other reference to it are gone.
    ///
    /// # Safety
    ///
    /// As [`Self::borrow`], and the caller asserts no later thunk will pass
    /// this handle: `DestroyCommandQueue` is the one caller.
    pub unsafe fn consume(handle: DeviceRecordHandle) -> Option<Arc<Self>> {
        if handle.is_null() {
            return None;
        }
        // SAFETY: per the contract above, the handle owns one reference
        // produced by `into_handle`, which this reconstruction takes over.
        Some(unsafe { Arc::from_raw(handle.raw() as *const Self) })
    }
}

#[cfg(test)]
mod tests;
