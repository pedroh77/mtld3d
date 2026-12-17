//! Temporal upscaling on the device side: jitter, reactive mask, and the upscale trigger.
//!
//! `mtld3d_core::temporal` holds the frame state and the decisions. This file reads the bound
//! targets, which only the API thread knows, and records the ops that carry the decisions to the
//! encoder. With temporal upscaling off every entry point here returns at its first test, and
//! nothing is recorded.

use mtld3d_core::{
    depth_plane::DepthTexture,
    encoder_data::{
        CaptureSceneColorOp, DepthTransfer, DestroyTextureOp, RtBinding, SetTemporalDrawOp,
        StretchKind, TemporalUpscaleSceneOp, TextureInfo,
    },
    ids::TextureId,
    render_scale::RenderScale,
    temporal::{
        ReactiveInputs, TemporalDraw, UpscaleFlags, WorldDepthTexture, query_scene_camera,
        reactive_clears_stencil, reactive_mask_wanted, set_scene_cas_active,
    },
};
use mtld3d_shared::{
    CreateDepthTextureParams, MetalHandle,
    mtl::{PixelFormat, TextureCreateFlags, TextureUsage},
    mtl_handle::MTLTextureKind,
};
use mtld3d_types::{
    D3DCLEAR_STENCIL, D3DCLEAR_TARGET, D3DCLEAR_ZBUFFER, D3DRS_STENCILENABLE, D3DRS_ZENABLE,
    D3DUSAGE_RENDERTARGET,
};

use super::{
    DeviceInner, LOG_TARGET, ResolveDepthSurfaceOp, SceneColorTrackerFlags, SnapshotDirty,
};
use crate::{texture::Direct3DTexture9, unix_call::unix_call};

/// Device-owned full-resolution output texture written by `TemporalUpscaleScene`.
///
/// Back-buffer composite draws sample it in place of the scaled scene texture.
#[derive(Clone, Copy, Debug)]
pub struct TemporalUpscaleOutput {
    texture_id: TextureId,
    width: u32,
    height: u32,
    d3d_format: u32,
    pixel_format: PixelFormat,
}

/// How the bound scaled depth surface is addressed on the Unix encoder thread.
#[derive(Clone, Copy)]
enum DepthIdentity {
    /// Standalone depth surface with a direct 64-bit `MTLTexture` handle.
    Handle(MetalHandle<MTLTextureKind>),
    /// Texture-backed depth surface (e.g. `INTZ` / `DF24`) resolved via `TextureId`.
    Texture(TextureId),
}

/// A bound depth surface that the scaled scene draws into.
struct ScaledDepth {
    identity: DepthIdentity,
    /// The physical extent of that texture.
    size: (u32, u32),
    has_stencil: bool,
}

impl DeviceInner {
    /// Bring the encoder's temporal settings and the reactive mask up to date for this draw.
    ///
    /// The settings are the viewport jitter and the LOD bias of the draw. They are sent only when
    /// they differ from what the encoder holds, so a run of draws with the same targets costs one
    /// comparison each. The reactive mask is a stencil override the render-state snapshot carries,
    /// so a change of it marks the render states dirty.
    pub fn sync_temporal_draw(&mut self) {
        let (desired, reactive) = if self.temporal.taa_active() {
            self.temporal_draw_for_bound_targets()
        } else {
            (TemporalDraw::IDLE, false)
        };
        if reactive != self.temporal.reactive_mask() {
            self.temporal.set_reactive_mask(reactive);
            self.mark_snapshot_dirty(SnapshotDirty::RS);
        }
        if desired != self.temporal.sent_draw() {
            self.temporal.set_sent_draw(desired);
            let (jitter_x, jitter_y) = desired.jitter();
            self.push_control(SetTemporalDrawOp {
                jitter_x,
                jitter_y,
                mip_bias: desired.mip_bias(),
            });
        }
        // When drawing into the unscaled back buffer while a scaled scene texture is already
        // bound from an earlier call, make sure `snapshot_stage_bindings` runs so the mid-frame
        // upscale trigger fires and substitutes the full-resolution output texture. Only re-dirty
        // when RT0/DS just changed or before this frame's upscale has fired, so steady-state HUD
        // draws do not rebuild all 16 stage bindings on every draw call.
        if self.temporal_scene_scale.is_some()
            && (self.snapshot_dirty.contains(SnapshotDirty::RT_DS)
                || !self.temporal.upscaled_this_frame())
            && self.render_target0_scale().is_identity()
            && self.has_bound_scaled_pixel_texture()
        {
            self.mark_snapshot_dirty(SnapshotDirty::STAGES);
        }
        self.track_scene_color_capture();
    }

    /// Queue the frame's pre-HUD scene-colour capture, and keep its world camera.
    ///
    /// The capture is queued once the draw about to be recorded is the
    /// overlay's first, and the camera is kept for the scene hook.
    ///
    /// Applies before every draw the device records. The pass a queued capture
    /// lands on copies its colour attachment before its first command, so the
    /// copy holds the scene and not the overlay. With both switches off this
    /// costs the colour capture's atomic load and the hook's, and nothing else.
    pub fn track_scene_color_capture(&mut self) {
        let hook = mtld3d_core::temporal::scene_hook_enabled();
        if !mtld3d_core::temporal::scene_color_capture_enabled() {
            if hook {
                self.track_scene_hook_camera();
            }
            return;
        }
        if self
            .scene_color_tracker
            .flags
            .contains(SceneColorTrackerFlags::CAPTURED_THIS_FRAME)
        {
            return;
        }
        if self.track_overlay_start() && hook {
            self.track_scene_hook_camera();
        }
    }

    /// Keep the frame's world camera for the scene hook, at most once per frame.
    ///
    /// The earliest sighting in the frame wins: the depth-only clear that opens
    /// the first-person pass, or the frame's capture point, or its `Present` for
    /// a frame that never starts an overlay. `query_scene_camera` runs on the
    /// API thread, so the submit thread never reads guest memory, and a frame
    /// that already saved one pays a single test.
    pub fn track_scene_hook_camera(&mut self) {
        if self.scene_hook_camera.is_some() {
            return;
        }
        self.scene_hook_camera = saved_scene_camera();
    }

    /// Push this frame's capture op when the draw about to be recorded is the overlay's first.
    ///
    /// `true` when it was.
    fn track_overlay_start(&mut self) -> bool {
        let rt0_is_bb = self
            .last_color_rt_binding
            .as_ref()
            .is_none_or(|(binding, _)| matches!(binding, RtBinding::Backbuffer { .. }));
        let z_enabled = !self.bound_rt.depth_stencil().is_null()
            && self.render_state(D3DRS_ZENABLE as usize) != 0;
        if z_enabled {
            self.scene_color_tracker
                .flags
                .insert(SceneColorTrackerFlags::HAD_DEPTH_DRAW);
            if rt0_is_bb {
                self.scene_color_tracker
                    .flags
                    .insert(SceneColorTrackerFlags::BACKBUFFER_HAS_DIRECT_3D);
            }
        }
        if !rt0_is_bb
            || !self
                .scene_color_tracker
                .flags
                .contains(SceneColorTrackerFlags::HAD_DEPTH_DRAW)
        {
            return false;
        }
        if self.samples_scene_sized_rt() {
            self.scene_color_tracker
                .flags
                .insert(SceneColorTrackerFlags::BACKBUFFER_HAS_SCENE_FROM_RT);
            return false;
        }
        let tracker = self.scene_color_tracker.flags;
        let overlay_starts = (tracker
            .contains(SceneColorTrackerFlags::BACKBUFFER_HAS_SCENE_FROM_RT)
            || (tracker.contains(SceneColorTrackerFlags::BACKBUFFER_HAS_DIRECT_3D) && !z_enabled))
            && !self.backbuffer_handle().is_null();
        if !overlay_starts {
            return false;
        }
        self.push_control(CaptureSceneColorOp);
        self.scene_color_tracker
            .flags
            .insert(SceneColorTrackerFlags::CAPTURED_THIS_FRAME);
        mtld3d_shared::log_once_info!(target: LOG_TARGET,
            "scene_color: captured backbuffer {}x{} before first HUD draw",
            self.backbuffer_width,
            self.backbuffer_height
        );
        true
    }

    /// Whether any bound stage samples a render target at least half the back buffer's size.
    ///
    /// That is what a compositing draw reads after the scaled scene was rendered
    /// elsewhere, and what separates it from a depth-tested 3D draw into the back
    /// buffer.
    fn samples_scene_sized_rt(&self) -> bool {
        let mut mask = self.stage_bindings().bound_mask();
        while mask != 0 {
            let stage = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let tex_ptr = self.stage_bindings().texture(stage);
            if tex_ptr.is_null() {
                continue;
            }
            // SAFETY: non-null stage slot is held alive by stage-bindings refcount.
            let tex = unsafe { &*tex_ptr };
            if tex.d3d_usage() & D3DUSAGE_RENDERTARGET == 0 || tex.is_depth_format() {
                continue;
            }
            if tex.inner().mip_width(0) >= self.backbuffer_width / 2
                && tex.inner().mip_height(0) >= self.backbuffer_height / 2
            {
                return true;
            }
        }
        false
    }

    /// Whether any currently bound pixel-shader stage holds a temporal-scaled texture.
    fn has_bound_scaled_pixel_texture(&self) -> bool {
        let mut mask = self.stage_bindings().bound_mask();
        while mask != 0 {
            let stage = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let tex_ptr = self.stage_bindings().texture(stage);
            if !tex_ptr.is_null() {
                // SAFETY: non-null stage slot is held alive by stage-bindings refcount.
                let tex = unsafe { &*tex_ptr };
                if !tex.inner().render_scale().is_identity() {
                    return true;
                }
            }
        }
        false
    }

    /// Mid-frame scene upscale trigger for `snapshot_stage_bindings`.
    ///
    /// When the device is in scene-only temporal mode, render target 0 is the unscaled back
    /// buffer, and a draw samples a scaled scene texture, this upscales that texture once per
    /// frame (between render passes) into a device-owned full-resolution output texture and
    /// returns that output's [`TextureId`] for the stage binding.
    pub fn maybe_upscale_scaled_texture(&mut self, tex: &Direct3DTexture9) -> Option<TextureId> {
        if self.temporal_scene_scale.is_none() || !self.render_target0_scale().is_identity() {
            return None;
        }
        let inner = tex.inner();
        if inner.render_scale().is_identity()
            || tex.is_cube()
            || tex.is_volume()
            || tex.is_depth_format()
        {
            return None;
        }
        let src_id = tex.texture_id();
        if let Some(cached_dst) = self.temporal.upscaled_output_for(src_id.raw()) {
            return Some(TextureId::from_raw(cached_dst));
        }
        if self.temporal.upscaled_this_frame() {
            return None;
        }

        let logical_w = inner.mip_width(0);
        let logical_h = inner.mip_height(0);
        if logical_w == 0 || logical_h == 0 {
            return None;
        }
        let src_info = inner.texture_info();
        let dst_id = self.ensure_temporal_output_texture(logical_w, logical_h, &src_info);

        let cfg = *self.temporal.config();
        let is_fp_frame =
            self.temporal.world_depth_taken_this_frame() && self.temporal.world_depth().is_some();
        let (world_depth_raw, world_depth_is_tex_id, fp_depth_raw, fp_depth_is_tex_id) =
            if is_fp_frame {
                let wd = self.temporal.world_depth().map_or(0, |t| t.handle().raw());
                let (fp, fp_is_tex) = self.temporal.scene_depth_raw().unwrap_or((0, false));
                (wd, false, fp, fp_is_tex)
            } else {
                let (sd, sd_is_tex) = self.temporal.scene_depth_raw().unwrap_or((0, false));
                (sd, sd_is_tex, 0, false)
            };

        let cur_cam = if is_fp_frame {
            None
        } else {
            query_scene_camera()
        };
        let params = self
            .temporal
            .build_temporal_upscale_params(&cfg, cur_cam, is_fp_frame);
        self.temporal.mark_upscaled_this_frame();

        let mut flags = params.flags();
        if cfg.reactive_enabled != 0 {
            flags.insert(UpscaleFlags::REACTIVE_ENABLED);
        }
        if self.temporal.scene_depth_has_stencil() {
            flags.insert(UpscaleFlags::HAS_STENCIL);
        }
        if world_depth_is_tex_id {
            flags.insert(UpscaleFlags::WORLD_DEPTH_IS_TEX_ID);
        }
        if fp_depth_is_tex_id {
            flags.insert(UpscaleFlags::FP_DEPTH_IS_TEX_ID);
        }

        // allow: accepted per-site exception 4 (docs/CONVENTIONS.md §Warning
        // suppressions). f64 -> f32 has no `TryFrom`, and the structural
        // alternative (IEEE-754 bit manipulation) yields identical bits for no
        // precision gain; the MSL kernel takes these arrays as f32.
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        let reproj_matrix = params.reproj_matrix().map(|v| v as f32);
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        let cam_params = params.cam_params().map(|v| v as f32);
        let (jitter_x, jitter_y) = params.jitter();
        let (raw_jit_x, raw_jit_y) = self.temporal.jitter();
        let cas_sharpness = if cfg.cas_sharpness > 0.0 && cfg.cas_sharpness.is_finite() {
            cfg.cas_sharpness
        } else {
            0.0
        };

        self.push_control(Box::new(TemporalUpscaleSceneOp {
            src_color_tex: src_id.raw(),
            dst_color_tex: dst_id.raw(),
            world_depth_tex: world_depth_raw,
            fp_depth_tex: fp_depth_raw,
            flags: u32::from(flags.bits()),
            reactive_radius: cfg.reactive_radius,
            reactive_value: cfg.reactive_value,
            jitter_x,
            jitter_y,
            raw_jit_x,
            raw_jit_y,
            mv_sign: params.mv_sign(),
            cas_sharpness,
            reproj_matrix,
            cam_params,
        }));

        set_scene_cas_active(cas_sharpness > 0.0);
        self.temporal.note_upscaled_pair(src_id.raw(), dst_id.raw());
        Some(dst_id)
    }

    /// Lazily allocate (or reuse) the internal full-resolution upscale output texture.
    fn ensure_temporal_output_texture(
        &mut self,
        width: u32,
        height: u32,
        src_info: &TextureInfo,
    ) -> TextureId {
        if let Some(existing) = self.temporal_output
            && existing.width == width
            && existing.height == height
            && existing.d3d_format == src_info.d3d_format
            && existing.pixel_format == src_info.pixel_format
        {
            return existing.texture_id;
        }
        if let Some(old) = self.temporal_output.take() {
            self.push_control(DestroyTextureOp {
                tex_id: old.texture_id,
            });
        }
        let texture_id = TextureId::new_unique();
        let info = TextureInfo {
            texture_id,
            d3d_format: src_info.d3d_format,
            width,
            height,
            depth: 1,
            levels: 1,
            pixel_format: src_info.pixel_format,
            create_flags: TextureCreateFlags::empty(),
            swizzle: src_info.swizzle,
            usage_flags: TextureUsage::RENDER_TARGET | TextureUsage::SHADER_WRITE,
        };
        let frame = &mut self.current_frame;
        let recorder = frame
            .recorder
            .get_or_insert_with(mtld3d_core::encoder_packet::FrameRecorder::new);
        recorder.capture_texture_warmup(&mut frame.scratch, &info);
        self.temporal_output = Some(TemporalUpscaleOutput {
            texture_id,
            width,
            height,
            d3d_format: src_info.d3d_format,
            pixel_format: src_info.pixel_format,
        });
        texture_id
    }

    /// Retire device-owned temporal textures (world depth snapshot and full-res upscale output).
    pub fn release_temporal_resources(&mut self) {
        if let Some(old) = self.temporal_output.take() {
            self.push_control(DestroyTextureOp {
                tex_id: old.texture_id,
            });
        }
        if let Some(world_depth) = self.temporal.take_world_depth() {
            self.retire_depth_target(world_depth.handle());
        }
        set_scene_cas_active(false);
    }

    /// The settings the bound targets call for, and whether the reactive mask applies to the draw.
    ///
    /// A draw into a scaled render target 0 takes the scale's LOD bias. It also takes the jitter
    /// when the depth it draws into is scaled too, and that depth becomes the scene depth the
    /// first-person clear checks.
    fn temporal_draw_for_bound_targets(&mut self) -> (TemporalDraw, bool) {
        let cfg = *self.temporal.config();
        let scale = self.render_target0_scale();
        let rt0_scaled = !scale.is_identity();
        let scaled_depth = self.scaled_bound_depth();
        let mut inputs = self.reactive_inputs(scaled_depth.is_some());
        inputs.set(ReactiveInputs::RT0_SCALED, rt0_scaled);
        let reactive = reactive_mask_wanted(inputs);
        if !rt0_scaled {
            return (TemporalDraw::IDLE, reactive);
        }
        let jitter = match scaled_depth {
            Some(depth) => {
                match depth.identity {
                    DepthIdentity::Handle(handle) => {
                        self.temporal
                            .note_scaled_draw(handle, depth.size, depth.has_stencil);
                    }
                    DepthIdentity::Texture(tex_id) => {
                        self.temporal.note_scaled_draw_tex(
                            tex_id.raw(),
                            depth.size,
                            depth.has_stencil,
                        );
                    }
                }
                self.temporal.jitter()
            }
            None => (0.0, 0.0),
        };
        (
            TemporalDraw::new(jitter, scale.lod_bias() + cfg.mip_bias_offset),
            reactive,
        )
    }

    /// Whether a clear with `flags` also zeroes the scaled scene's stencil.
    ///
    /// No reactive bit survives such a clear.
    #[must_use]
    pub fn reactive_clears_stencil(&self, flags: u32) -> bool {
        let mut inputs = self.reactive_inputs(self.scaled_bound_depth().is_some());
        inputs.set(ReactiveInputs::CLEAR_DEPTH, flags & D3DCLEAR_ZBUFFER != 0);
        inputs.set(ReactiveInputs::CLEAR_STENCIL, flags & D3DCLEAR_STENCIL != 0);
        reactive_clears_stencil(inputs)
    }

    /// Copy the scaled scene's depth into the world-depth texture, and keep the world camera.
    ///
    /// The copy runs before a first-person depth clear, and the camera it keeps
    /// is the one the pre-HUD scene hook describes the frame with.
    ///
    /// Recorded ahead of the clear's op, so the copy reads what the scene drew.
    /// It runs at most once per frame and takes the scene camera at the same
    /// moment.
    pub fn snapshot_world_depth_for_clear(&mut self, flags: u32) {
        // The depth-only clear opens the first-person pass, so the world camera
        // taken here is the one the scene hook describes the frame with.
        if flags & D3DCLEAR_ZBUFFER != 0
            && flags & D3DCLEAR_TARGET == 0
            && mtld3d_core::temporal::scene_hook_enabled()
        {
            self.track_scene_hook_camera();
        }
        if !self.temporal.taa_active() || flags & D3DCLEAR_ZBUFFER == 0 {
            return;
        }
        let Some(scaled) = self.scaled_bound_depth() else {
            return;
        };
        let clears_target = flags & D3DCLEAR_TARGET != 0;
        let wants = match scaled.identity {
            DepthIdentity::Handle(handle) => {
                self.temporal.wants_world_depth(true, clears_target, handle)
            }
            DepthIdentity::Texture(tex_id) => {
                self.temporal
                    .wants_world_depth_tex(true, clears_target, tex_id.raw())
            }
        };
        if !wants {
            return;
        }
        let Some((scene, _, samples)) = self.explicit_depth_surface() else {
            return;
        };
        // Support both standalone depth surfaces and level-0 depth textures (e.g. INTZ).
        if matches!(scene.texture, DepthTexture::Level(_, level) if level != 0) {
            return;
        }
        let size = scene.texture_size;
        let format = scene.format;
        let Some(destination) = self.world_depth_texture(size, format) else {
            return;
        };
        let transfer = DepthTransfer {
            source: scene.texture.end(),
            source_level: scene.texture.metal_level(),
            source_size: size,
            source_logical_size: scene.logical_size,
            source_format: format,
            source_samples: samples,
            destination: StretchKind::DepthStencil(destination),
            destination_level: 0,
            destination_size: size,
            destination_logical_size: scene.logical_size,
            destination_format: format,
        };
        self.push_control(ResolveDepthSurfaceOp { transfer });
        self.temporal.note_world_snapshot(
            WorldDepthTexture::new(destination, size, format),
            query_scene_camera(),
        );
    }

    /// The world-depth texture for a scene of this extent and format, reused when it matches.
    ///
    /// A texture of another size or format is retired and replaced. `None` when it
    /// cannot be created, in which case the first-person clear is not captured.
    fn world_depth_texture(
        &mut self,
        size: (u32, u32),
        format: PixelFormat,
    ) -> Option<MetalHandle<MTLTextureKind>> {
        let previous = self.temporal.world_depth();
        if let Some(texture) = previous
            && texture.size() == size
            && texture.format() == format
        {
            return Some(texture.handle());
        }
        let mut params = CreateDepthTextureParams {
            device_handle: self.device_handle,
            width: size.0,
            height: size.1,
            pixel_format: format,
            sample_count: 1,
            texture_handle: MetalHandle::NULL,
        };
        let status = unix_call(&mut params);
        if status != 0 || params.texture_handle.is_null() {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "world depth: CreateDepthTexture({}x{}) failed (status={status:#x}) → the \
                 first-person pass keeps no world depth",
                size.0,
                size.1
            );
            return None;
        }
        if let Some(texture) = previous {
            self.retire_depth_target(texture.handle());
        }
        Some(params.texture_handle)
    }

    /// The bound depth surface, when the draws write a scaled one.
    ///
    /// Its physical texture and extent are the identity and size the scene's draws land in.
    fn scaled_bound_depth(&self) -> Option<ScaledDepth> {
        let depth = self.bound_rt.depth_stencil();
        if depth.is_null() {
            return None;
        }
        // SAFETY: a bound depth surface is kept live by its binding.
        let surface = unsafe { &*depth };
        let (logical, scale) = surface.reported_extent();
        if scale.is_identity() {
            return None;
        }
        let handle = surface.metal_depth_handle();
        let (identity, size) = if handle.is_null() {
            let info = surface.depth_texture_info()?;
            (
                DepthIdentity::Texture(info.texture_id),
                (info.width, info.height),
            )
        } else {
            (DepthIdentity::Handle(handle), scale.size(logical))
        };
        Some(ScaledDepth {
            identity,
            size,
            has_stencil: self.depth_stencil_has_stencil(),
        })
    }

    /// The scale of render target 0, or the back buffer's when no render target is bound to it.
    fn render_target0_scale(&self) -> RenderScale {
        let rt0 = self.bound_rt.render_target(0);
        if rt0.is_null() {
            return self.render_scale;
        }
        // SAFETY: a bound render target is kept live by its binding.
        unsafe { &*rt0 }.reported_extent().1
    }

    /// The reactive-mask inputs the bound state gives, before the draw or clear's own bits.
    fn reactive_inputs(&self, depth_scaled: bool) -> ReactiveInputs {
        let mut inputs = ReactiveInputs::empty();
        inputs.set(ReactiveInputs::TAA, self.temporal.taa_active());
        inputs.set(
            ReactiveInputs::ENABLED,
            self.temporal.config().reactive_enabled != 0,
        );
        inputs.set(ReactiveInputs::DS_SCALED, depth_scaled);
        inputs.set(ReactiveInputs::DS_STENCIL, self.depth_stencil_has_stencil());
        inputs.set(
            ReactiveInputs::GAME_STENCIL,
            self.render_state(D3DRS_STENCILENABLE as usize) != 0,
        );
        inputs.set(ReactiveInputs::HAS_BONES, self.current_decl_has_bones());
        inputs
    }

    /// Whether the bound vertex declaration describes skinned vertices.
    fn current_decl_has_bones(&self) -> bool {
        let decl = self.vertex_decl();
        if decl.is_null() {
            return false;
        }
        // SAFETY: the bound-slot refcount keeps a bound declaration live.
        unsafe { &*decl }.inner().has_bones()
    }
}

/// The world camera to keep for one frame, in the shape the scene hook reports it.
///
/// `None` when no provider is registered or it reports no frame. The frustum and
/// basis are the provider's camera fields: `cam` holds direction, up and right
/// ahead of left, right, top, bottom, near and far, and `has_camera` carries the
/// provider's `has_cam` so a frame without a camera entity says so.
fn saved_scene_camera() -> Option<mtld3d_core::encoder_data::SceneCameraPayload> {
    let cam = query_scene_camera()?;
    Some(mtld3d_core::encoder_data::SceneCameraPayload {
        has_camera: cam.has_cam,
        cam_frustum: [
            cam.cam[9],
            cam.cam[10],
            cam.cam[11],
            cam.cam[12],
            cam.cam[13],
            cam.cam[14],
        ],
        cam_basis: [
            cam.cam[0], cam.cam[1], cam.cam[2], cam.cam[3], cam.cam[4], cam.cam[5], cam.cam[6],
            cam.cam[7], cam.cam[8],
        ],
    })
}
