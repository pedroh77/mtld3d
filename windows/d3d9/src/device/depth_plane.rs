//! When a pass draws into the depth plane instead of the depth surface the application bound.
//!
//! `mtld3d_core::depth_plane` says what the plane is and builds its transfers.
//! The device decides here when a span opens (a draw that reads or writes
//! depth or stencil, as `draw_reads_or_writes` says, or a depth or stencil
//! clear, about to open a pass through an unscaled render target 0 over a
//! scaled depth surface) and when it closes (render target 0 or the depth
//! binding changes, a `StretchRect` or a RESZ resolve reads or writes a depth
//! surface, the frame is submitted, `Reset`, release), allocates and retires
//! the plane, and records the transfers and the depth bindings into the frame.
//! The saved bindings keep naming the surface the application bound, so a
//! fresh frame starts on it and opens a span of its own when its first pass
//! needs one.
//!
//! What the bound targets pair as is classified once and kept on the plane's
//! state. Every writer of what the classification reads forgets it:
//! `bound_rt_mut` (render targets, the depth binding and both teardowns; the
//! explicit-unbind flag is written only beside one of its calls), the setters
//! of the implicit depth surface's handle and format and of the back buffer's
//! size and sample count, `Reset` and release (which take the plane) and a
//! dropped frame (which abandons the span). The back buffer's scale, which
//! the implicit surfaces share, changes only where its size is set
//! (`set_backbuffer_dims`), so that setter covers it. A surface's own extent,
//! scale, format and sample count are fixed while it is bound.

use mtld3d_core::{
    depth_plane::{DepthSurface, DepthTexture, Pairing, PassTargets, PlaneGrid, pairing},
    depth_stencil_state::draw_reads_or_writes,
    format::{is_null_render_target, map_d3d_depth_format},
};
use mtld3d_shared::{CreateDepthTextureParams, MetalHandle, mtl_handle::MTLTextureKind};

use super::{
    BindDepthOpFlags, DepthBinding, DeviceFlags, DeviceInner, LOG_TARGET, ResolveDepthSurfaceOp,
    SnapshotDirty,
};
use crate::unix_call::unix_call;

impl DeviceInner {
    /// Open a span ahead of a draw whose targets or render states changed, if the draw needs one.
    ///
    /// A device whose back buffer was never scaled has no scaled surface, so
    /// no pass is mixed; once one was, a surface may keep a scale the back
    /// buffer no longer has (`DeviceFlags::SCALED_SURFACES`), so the gate is
    /// that flag rather than the current scale. A draw over targets on one
    /// grid stops at the kept classification, so either pays the tests here
    /// and no call.
    #[inline]
    pub fn open_depth_span_for_draw(&mut self) {
        if !self.flags.contains(DeviceFlags::SCALED_SURFACES) || self.depth_plane.rules_out_span() {
            return;
        }
        self.open_depth_span_for_mixed_draw();
    }

    /// Open a span ahead of a depth or stencil clear, if its pass is mixed.
    ///
    /// Open a span for a clear that overwrites whole planes, skipping the inbound transfer.
    ///
    /// `clear_full_planes` is `Some((clears_z, clears_s))` for a whole-target clear:
    /// no explicit rects, scissor off, and a viewport covering the plane's logical
    /// extent while overwriting every active plane
    /// (`clears_z && (!has_stencil || clears_s)`). The inbound depth transfer into
    /// the plane is then skipped, since the clear immediately overwrites the whole
    /// plane.
    pub fn open_depth_span_for_clear(&mut self, clear_full_planes: Option<(bool, bool)>) {
        if !self.flags.contains(DeviceFlags::SCALED_SURFACES)
            || self.depth_plane.rules_out_span()
            || self.classified_mixed_targets().is_none()
        {
            return;
        }
        self.open_span_over_mixed_targets_inner(clear_full_planes);
    }

    /// Detach a mismatched depth surface ahead of a colour-only clear on mixed targets.
    ///
    /// Metal intersects a render pass's dimensions across all attachments, so leaving a
    /// smaller scaled depth surface attached to an unscaled colour target would clip the
    /// colour clear to the depth surface's extent.
    pub fn detach_depth_for_color_clear(&mut self) {
        if !self.flags.contains(DeviceFlags::SCALED_SURFACES)
            || self.depth_plane.rules_out_span()
            || self.depth_plane.is_detached()
            || self.classified_mixed_targets().is_none()
        {
            return;
        }
        self.detach_depth_over_mixed_targets();
    }

    /// The draw half of [`Self::open_depth_span_for_draw`] over targets that may be mixed.
    ///
    /// Over mixed targets a draw that neither reads nor writes depth or
    /// stencil detaches the mismatched depth surface on the encoder (avoiding
    /// a depth transfer while preventing Metal from clipping the pass to a
    /// smaller depth attachment); a later draw that reads or writes depth or
    /// stencil opens the plane span. Kept out of line, so the draw path
    /// carries only the tests of its caller; a device with no scaled surface
    /// and targets on one grid never reach it.
    #[inline(never)]
    fn open_depth_span_for_mixed_draw(&mut self) {
        let Some(has_stencil) = self.classified_mixed_targets() else {
            return;
        };
        if self.temporal.reactive_mask() || draw_reads_or_writes(self.render_states(), has_stencil)
        {
            self.open_span_over_mixed_targets();
        } else {
            self.detach_depth_over_mixed_targets();
        }
    }

    /// Detach the mismatched depth surface on the encoder for non-depth passes over mixed targets.
    fn detach_depth_over_mixed_targets(&mut self) {
        if self.depth_plane.is_detached() {
            return;
        }
        let Some(surface) = self.mixed_depth_surface() else {
            self.depth_plane.note_targets(None);
            return;
        };
        if !self.depth_plane.detach(surface) {
            return;
        }
        if self.frame_dump.active {
            self.frame_dump_event("depth plane: depth detached for non-depth pass");
        }
        self.push_depth_binding_op(DepthBinding::None, BindDepthOpFlags::empty(), 1);
    }

    /// Whether the bound targets are mixed, and then whether the depth surface has a stencil plane.
    ///
    /// Classifies them when nothing is kept since they last changed.
    fn classified_mixed_targets(&mut self) -> Option<bool> {
        if !self.depth_plane.targets_known() {
            let mixed = self.mixed_depth_surface();
            self.depth_plane.note_targets(mixed.as_ref());
        }
        self.depth_plane.mixed_has_stencil()
    }

    /// Open a span over the targets classified as mixed: transfer in, then bind the plane.
    ///
    /// A plane that cannot be allocated leaves the pass on the surface, as
    /// without one, warned once, and the targets count as on one grid until
    /// one of them changes. So do targets kept as mixed that no longer pair
    /// as a pass the plane serves when read here, which means a writer of
    /// what the classification reads did not forget it.
    fn open_span_over_mixed_targets(&mut self) {
        self.open_span_over_mixed_targets_inner(None);
    }

    fn open_span_over_mixed_targets_inner(&mut self, clear_full_planes: Option<(bool, bool)>) {
        let Some(surface) = self.mixed_depth_surface() else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "depth plane: targets kept as mixed no longer pair as a pass the plane serves \
                 when a span opens → the pass draws into the depth surface"
            );
            self.close_depth_span();
            self.depth_plane.note_targets(None);
            return;
        };
        let Some(plane) = self
            .depth_plane
            .plane_for(&surface)
            .or_else(|| self.allocate_depth_plane(&surface))
        else {
            self.close_depth_span();
            self.depth_plane.note_targets(None);
            return;
        };
        let plane_grid = surface.plane_grid;
        let has_stencil = surface.has_stencil();
        let skip_inbound = clear_full_planes.is_some_and(|(clears_z, clears_s)| {
            let vp = self.viewport();
            vp.x == 0
                && vp.y == 0
                && vp.width >= plane_grid.logical_size.0
                && vp.height >= plane_grid.logical_size.1
                && clears_z
                && (!has_stencil || clears_s)
        });
        let Some(transfer) = self.depth_plane.open(surface) else {
            let (width, height) = plane_grid.logical_size;
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "depth plane: no span opened over a {width}x{height} depth surface whose plane is \
                 allocated (a span is open, or the plane's key differs) → the pass draws into \
                 the depth surface"
            );
            return;
        };
        if self.frame_dump.active {
            self.frame_dump_event(if skip_inbound {
                "depth plane: span opened (inbound skipped for full clear)"
            } else {
                "depth plane: span opened"
            });
        }
        if !skip_inbound {
            self.push_control(ResolveDepthSurfaceOp { transfer });
        }
        // The temporary plane carries its contents back before Present.
        let mut flags = BindDepthOpFlags::empty();
        flags.set(BindDepthOpFlags::HAS_STENCIL, has_stencil);
        self.push_depth_binding_op(
            DepthBinding::Eager(plane, plane_grid.texture_size(), plane_grid.scale),
            flags,
            1,
        );
    }

    /// Close the open span (or reattach a detached depth surface): carry the plane back and rebind.
    ///
    /// Called before anything replaces render target 0 or the depth binding,
    /// before a `StretchRect` that copies a depth surface or a RESZ resolve,
    /// and before every submission. The next draw re-reads its targets, so it
    /// opens a span again when its pass needs one.
    pub fn close_depth_span(&mut self) {
        let surface = if let Some((transfer, surface)) = self.depth_plane.close() {
            if self.frame_dump.active {
                self.frame_dump_event("depth plane: span closed");
            }
            self.push_control(ResolveDepthSurfaceOp { transfer });
            surface
        } else if let Some(surface) = self.depth_plane.take_detached() {
            if self.frame_dump.active {
                self.frame_dump_event("depth plane: depth reattached");
            }
            surface
        } else {
            return;
        };
        // Restore all flags of the bound surface on both paths.
        let mut flags = BindDepthOpFlags::empty();
        flags.set(BindDepthOpFlags::HAS_STENCIL, surface.has_stencil());
        flags.set(BindDepthOpFlags::SAMPLEABLE, surface.is_sampleable());
        flags.set(
            BindDepthOpFlags::DISCARD,
            self.depth_stencil_created_with_discard(),
        );
        self.push_depth_binding_op(surface.binding(), flags, 1);
        self.mark_snapshot_dirty(SnapshotDirty::RT_DS);
    }

    /// Close the open span and retire the plane, for `Reset` and the device's release.
    pub fn release_depth_plane(&mut self) {
        self.close_depth_span();
        for plane in self.depth_plane.take_planes() {
            self.retire_depth_target(plane);
        }
    }

    /// Forget the open span of a frame that is dropped whole, which carries nothing back.
    pub const fn abandon_depth_span(&mut self) {
        self.depth_plane.abandon_span();
    }

    /// The depth surface a pass pairs with render target 0 on another grid, and the plane it takes.
    ///
    /// `None` for every pairing on one grid. The transfer addresses one 2D
    /// slice and cannot write a multisampled surface, so a face of a cube
    /// depth texture and a multisampled surface keep the pass on one grid, as
    /// does a render target 0 over a depth surface whose plane would be
    /// multisampled; each is warned once. An unscaled render target 0 over a
    /// scaled surface takes the unscaled plane of the surface's reported size.
    /// A scaled render target 0 over a surface at another scale (unscaled, or
    /// scaled for another back-buffer size) takes a twin at render target 0's
    /// own grid. Only a device with `DeviceFlags::SCALED_SURFACES` set reaches this.
    fn mixed_depth_surface(&self) -> Option<DepthSurface> {
        let rt0 = self.bound_rt.render_target(0);
        let (rt0_logical, rt0_scale, rt0_is_null, rt0_samples) = if rt0.is_null() {
            (
                (self.backbuffer_width, self.backbuffer_height),
                self.render_scale,
                false,
                self.backbuffer_sample_count,
            )
        } else {
            // SAFETY: a bound render target is kept live by its binding.
            let rt0 = unsafe { &*rt0 };
            let (logical, scale) = rt0.reported_extent();
            (
                logical,
                scale,
                is_null_render_target(rt0.reported_format()),
                rt0.multi_sample().sample_count,
            )
        };
        let depth = self.bound_rt.depth_stencil();
        let (surface, cube_face, depth_samples) = if depth.is_null() {
            if self.flags.contains(DeviceFlags::DEPTH_EXPLICITLY_UNBOUND)
                || self.depth_stencil_handle.is_null()
            {
                return None;
            }
            let logical_size = (self.backbuffer_width, self.backbuffer_height);
            let scale = self.render_scale;
            (
                DepthSurface {
                    texture: DepthTexture::Surface(self.depth_stencil_handle),
                    texture_size: scale.size(logical_size),
                    logical_size,
                    format: map_d3d_depth_format(self.depth_stencil_format)?,
                    scale,
                    plane_grid: PlaneGrid::unscaled(logical_size),
                },
                false,
                self.backbuffer_sample_count,
            )
        } else {
            self.explicit_depth_surface()?
        };
        let targets = PassTargets {
            rt0_scale,
            rt0_is_null,
            rt0_samples,
            depth_scale: surface.scale,
            depth_samples,
        };
        match pairing(&targets) {
            Pairing::Shared => None,
            Pairing::Mixed if cube_face => {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "a pass through an unscaled render target over a face of a scaled cube depth \
                     texture draws into the texture's scaled grid: its depth lands off the \
                     reported pixels"
                );
                None
            }
            Pairing::Mixed => match surface.texture {
                DepthTexture::Surface(handle) if handle.is_null() => None,
                DepthTexture::Surface(_) | DepthTexture::Level(..) => Some(surface),
            },
            Pairing::MixedMultisampled => {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "a pass through an unscaled render target over a scaled multisampled depth \
                     surface draws into the surface's scaled grid: its depth lands off the \
                     reported pixels"
                );
                None
            }
            Pairing::Unserved if cube_face || depth_samples > 1 => {
                mtld3d_shared::log_once_warn!(
                    target: LOG_TARGET,
                    "a pass through a scaled render target over a {} depth surface at another \
                     scale draws into the surface on the target's grid: its depth lands off the \
                     reported pixels",
                    if cube_face { "face of a cube" } else { "multisampled" }
                );
                None
            }
            Pairing::Unserved => {
                // A twin: the plane takes render target 0's grid and the surface's format, so the
                // pass's depth and colour share one raster. Only a surface that is not a cube
                // face or multisampled gets one.
                let surface = DepthSurface {
                    plane_grid: PlaneGrid {
                        logical_size: rt0_logical,
                        scale: rt0_scale,
                    },
                    ..surface
                };
                match surface.texture {
                    DepthTexture::Surface(handle) if handle.is_null() => None,
                    DepthTexture::Surface(_) | DepthTexture::Level(..) => Some(surface),
                }
            }
        }
    }

    /// The bound depth surface as a depth plane's source.
    ///
    /// With whether it is a cube face, and its sample count.
    ///
    /// `None` when no depth surface is bound or its format has no depth plane.
    pub fn explicit_depth_surface(&self) -> Option<(DepthSurface, bool, u8)> {
        let depth = self.bound_rt.depth_stencil();
        if depth.is_null() {
            return None;
        }
        // SAFETY: a bound depth surface is kept live by its binding.
        let depth = unsafe { &*depth };
        let (logical_size, scale) = depth.reported_extent();
        // A level of a depth texture is named by the texture's info, and
        // its Metal extent is the Metal level's, as its binding takes it.
        let (texture, texture_size) = depth.depth_texture_info().map_or_else(
            || {
                (
                    DepthTexture::Surface(depth.metal_depth_handle()),
                    scale.size(logical_size),
                )
            },
            |info| {
                let level = info.rasterized_level(depth.mip_level());
                let size = ((info.width >> level).max(1), (info.height >> level).max(1));
                (DepthTexture::Level(info, depth.mip_level()), size)
            },
        );
        Some((
            DepthSurface {
                texture,
                texture_size,
                logical_size,
                format: map_d3d_depth_format(depth.depth_attachment_format())?,
                scale,
                plane_grid: PlaneGrid::unscaled(logical_size),
            },
            depth.cube_face().is_some(),
            depth.multi_sample().sample_count,
        ))
    }

    /// Allocate a plane for `surface`, retiring the one of another size or format it replaces.
    ///
    /// A refusal is remembered, so the next draws and clears over the same
    /// size and format do not ask again.
    fn allocate_depth_plane(
        &mut self,
        surface: &DepthSurface,
    ) -> Option<MetalHandle<MTLTextureKind>> {
        if self.depth_plane.refused_for(surface) {
            return None;
        }
        let (width, height) = surface.plane_grid.texture_size();
        let mut params = CreateDepthTextureParams {
            device_handle: self.device_handle,
            width,
            height,
            pixel_format: surface.format,
            sample_count: 1,
            texture_handle: MetalHandle::NULL,
        };
        let status = unix_call(&mut params);
        if status != 0 || params.texture_handle.is_null() {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "depth plane: CreateDepthTexture({width}x{height}) failed (status={status:#x}) → \
                 the pass draws into the depth surface"
            );
            self.depth_plane.note_refused(surface);
            return None;
        }
        if let Some(replaced) = self
            .depth_plane
            .replace_plane(params.texture_handle, surface)
        {
            self.retire_depth_target(replaced);
        }
        Some(params.texture_handle)
    }
}
