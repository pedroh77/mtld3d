//! The unscaled depth plane a pass draws into when only its depth surface is scaled.
//!
//! Under `render.scale` a render target 0 that is not back-buffer sized
//! rasterizes unscaled, while a depth surface created at the back-buffer size
//! scales with the back buffer. Metal rasterizes a pass on one grid, so a pass
//! pairing the two would test and write depth texel (x, y) of the scaled
//! surface for colour pixel (x, y), a texel that stands for another reported
//! pixel. Such a pass binds a depth texture of the surface's reported size and
//! format instead, the plane, which shares the colour target's grid. A
//! nearest-texel transfer carries the surface into the plane at the first draw
//! of the pairing that reads or writes depth or stencil, or at a depth or
//! stencil clear, and back when render target 0 or the depth binding changes,
//! before anything else reads the surface, and before the frame is submitted;
//! the passes in between share the one span. A draw that can neither fail a
//! test nor change a value (`depth_stencil_state::draw_reads_or_writes`), the
//! depth test on with a compare that always passes and depth writes off, as a
//! glow or interface pass draws, needs no plane and opens none. Nearest up
//! then nearest down is the identity at any scale up to one, so depth the
//! passes do not touch survives the round trip unchanged.
//!
//! The surface is a standalone or implicit depth surface, whose Metal handle
//! the API thread holds, or a level of a sampleable depth texture, which the
//! transfers name by the texture's info and level for the encoder to resolve.
//! A draw that samples that texture while its plane is bound reads the
//! plane's depth: the encoder carries the plane back into the level before
//! such a draw whenever depth was written since it last did.
//!
//! A scaled render target 0 over a depth surface at another scale, unscaled
//! or scaled otherwise (`Pairing::Unserved`), takes a twin instead: a plane at
//! render target 0's own grid, so the pass's colour and depth share one raster.
//! The twin is served from the same two-slot cache as the mixed shape's plane,
//! keyed by its [`PlaneGrid`] and format, and the same transfers carry the
//! surface into it and back. A nearest-texel transfer between two grids is
//! lossy when the grids differ in scale, so a twin keeps the depth of the
//! pass's own texels and resamples the rest of the surface; that trade is the
//! price of drawing the pass on its target's grid. A multisampled or cube-face
//! surface has no twin, and the device warns once when a pass pairs one with a
//! scaled target.

use mtld3d_shared::{MetalHandle, mtl::PixelFormat, mtl_handle::MTLTextureKind};

use crate::{
    encoder_data::{DepthBinding, DepthTransfer, StretchKind, TextureInfo},
    render_scale::RenderScale,
};

/// How render target 0 and the depth surface share a raster grid.
#[derive(Debug, PartialEq, Eq)]
pub enum Pairing {
    /// Both are rasterized at one scale, or the pass binds no depth surface beside render target 0.
    Shared,
    /// Render target 0 unscaled over a scaled, single-sampled depth surface: the plane serves it.
    Mixed,
    /// The mixed shape over a multisampled depth surface, which the transfer cannot write.
    MixedMultisampled,
    /// Render target 0 scaled at another scale than the depth surface.
    ///
    /// A scaled target over an unscaled surface, or the two at two different
    /// scales, which a target and a surface kept across a change of the back
    /// buffer's scale (`render.panelFit` follows its size) can be. The device
    /// serves it with a twin at the target's grid, unless the surface is
    /// multisampled or a cube face, which no twin takes.
    Unserved,
}

/// The attachments a pass would open with, as far as their grids go.
pub struct PassTargets {
    /// What render target 0 is rasterized at.
    pub rt0_scale: RenderScale,
    /// Whether render target 0 is a `NULL` surface, shaped after the depth surface.
    pub rt0_is_null: bool,
    /// Render target 0's sample count.
    pub rt0_samples: u8,
    /// What the depth surface is rasterized at.
    pub depth_scale: RenderScale,
    /// The depth surface's sample count.
    pub depth_samples: u8,
}

/// Classify the pass a draw or clear opens from what its attachments are rasterized at.
///
/// A `NULL` render target 0 is shaped after the depth surface, scale
/// included, so it never pairs with one of another grid. A pass whose
/// render target 0 and depth surface disagree on samples leaves the depth
/// surface out, so it pairs with nothing either. Otherwise the two share a
/// grid only at equal scales, which compare as reduced ratios per axis.
#[must_use]
pub fn pairing(targets: &PassTargets) -> Pairing {
    if targets.rt0_is_null
        || targets.rt0_samples != targets.depth_samples
        || targets.rt0_scale == targets.depth_scale
    {
        Pairing::Shared
    } else if !targets.rt0_scale.is_identity() {
        Pairing::Unserved
    } else if targets.depth_samples > 1 {
        Pairing::MixedMultisampled
    } else {
        Pairing::Mixed
    }
}

/// The texture behind a depth surface, as the API thread can name it.
pub enum DepthTexture {
    /// A standalone or implicit depth surface's Metal texture, held on the API thread.
    Surface(MetalHandle<MTLTextureKind>),
    /// A level of a sampleable depth texture (INTZ, DF16, DF24): its info and the reported level.
    ///
    /// The API thread holds no Metal handle for it; the encoder resolves the
    /// texture from its info, as it does for the depth binding.
    Level(TextureInfo, u32),
}

impl DepthTexture {
    /// The transfer end that names this texture.
    #[must_use]
    pub fn end(&self) -> StretchKind {
        match self {
            Self::Surface(handle) => StretchKind::DepthStencil(*handle),
            Self::Level(info, _) => StretchKind::Texture(info.clone()),
        }
    }

    /// The Metal level a transfer reads or writes: 0 for a surface, the level's for a texture.
    #[must_use]
    pub const fn metal_level(&self) -> u32 {
        match self {
            Self::Surface(_) => 0,
            Self::Level(info, level) => info.rasterized_level(*level),
        }
    }
}

/// The grid a plane shares with the colour target: the extent D3D9 reports, and the scale.
///
/// A plane serving an unscaled render target 0 over a scaled surface is
/// unscaled at the surface's reported size. A twin serving a scaled render
/// target 0 is at that target's grid, so the pass's colour and depth share one
/// raster.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneGrid {
    /// The extent D3D9 reports for the plane.
    pub logical_size: (u32, u32),
    /// What the plane is rasterized at.
    pub scale: RenderScale,
}

impl PlaneGrid {
    /// An unscaled grid of `logical_size`: the plane of a surface scaled apart from RT0.
    #[must_use]
    pub const fn unscaled(logical_size: (u32, u32)) -> Self {
        Self {
            logical_size,
            scale: RenderScale::IDENTITY,
        }
    }

    /// The Metal extent the plane's texture is created at.
    #[must_use]
    pub fn texture_size(self) -> (u32, u32) {
        self.scale.size(self.logical_size)
    }
}

/// The scaled depth surface a span carries into the plane and back.
pub struct DepthSurface {
    /// The surface's Metal texture, or the depth texture whose level it is.
    pub texture: DepthTexture,
    /// The extent of the Metal texture level, the reported one under `scale`.
    pub texture_size: (u32, u32),
    /// The extent D3D9 reports for the surface, which the plane takes.
    pub logical_size: (u32, u32),
    /// The texture's format, which the plane takes.
    pub format: PixelFormat,
    /// What the surface is rasterized at, for binding it again when the span closes.
    pub scale: RenderScale,
    /// The grid the plane serving this surface is at.
    ///
    /// The surface's own for a plane of the mixed shape, render target 0's for a twin.
    pub plane_grid: PlaneGrid,
}

impl DepthSurface {
    /// Whether the surface has a stencil plane.
    #[must_use]
    pub fn has_stencil(&self) -> bool {
        self.format == PixelFormat::Depth32FloatStencil8
    }

    /// Whether a sampler can read the surface: a level of a depth texture.
    #[must_use]
    pub const fn is_sampleable(&self) -> bool {
        matches!(self.texture, DepthTexture::Level(..))
    }

    /// The depth binding that puts the surface back in place of the plane when a span closes.
    ///
    /// What `SetDepthStencilSurface` binds for the same surface: its handle
    /// with the texture's extent, or the texture's info with the reported
    /// level, each at the surface's scale.
    #[must_use]
    pub const fn binding(self) -> DepthBinding {
        match self.texture {
            DepthTexture::Surface(handle) => {
                DepthBinding::Eager(handle, self.texture_size, self.scale)
            }
            DepthTexture::Level(info, level) => DepthBinding::Lazy(info, level, self.scale),
        }
    }
}

/// The planes a device owns and the span that has one standing in for a depth surface.
///
/// The device allocates planes, binds one while the span is open and retires
/// them; this keeps which surface the open span carries and builds the
/// transfers in and out. A plane is keyed by its grid and format, so the
/// planes held serve any surface of that key: a mixed pass's plane and the
/// twins of a scaled render target over another scale coexist, two at a
/// time. It also keeps what the device classified the bound targets as, so a
/// draw whose render states changed asks no surface again: the device forgets
/// the answer wherever render target 0, the depth binding or an implicit
/// surface changes.
pub struct DepthPlane {
    /// The planes held: slot 0 is the newest, slot 1 the one replaced first.
    planes: [Option<Plane>; PLANE_SLOTS],
    /// Whether a plane stands in for the bound depth surface, or it was detached.
    state: SpanState,
    /// The key of a plane that was refused, not asked for again.
    refused: Option<PlaneKey>,
    targets: Targets,
}

/// How the bound depth surface is currently represented on the encoder.
enum SpanState {
    /// Neither a plane nor a detach is active; the bound depth surface is attached.
    None,
    /// A mixed pass that reads and writes no depth or stencil detached the mismatched surface.
    ///
    /// It is detached (`DepthBinding::None`) so Metal does not clip the pass to
    /// a smaller depth attachment. Holds the surface to rebind when the pairing
    /// ends.
    Detached(DepthSurface),
    /// A plane stands in for the surface; closing carries the plane back and rebinds the surface.
    Open(DepthSurface),
}

/// How many planes a device keeps: a mixed pass's and one twin's.
///
/// So a scaled pass and a full-size pass alternating over one depth surface do
/// not allocate per switch.
const PLANE_SLOTS: usize = 2;

impl DepthPlane {
    /// No plane allocated, no span open, and the targets not classified.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            planes: [None, None],
            state: SpanState::None,
            refused: None,
            targets: Targets::Unknown,
        }
    }

    /// Whether the bound targets are classified since they last changed.
    #[must_use]
    pub const fn targets_known(&self) -> bool {
        !matches!(self.targets, Targets::Unknown)
    }

    /// Keep the classification of the bound targets: the mixed depth surface, or none.
    ///
    /// Only whether the surface has a stencil plane is kept of it; the device
    /// reads the surface again when it opens a span.
    pub fn note_targets(&mut self, mixed: Option<&DepthSurface>) {
        self.targets = mixed.map_or(Targets::Unserved, |surface| Targets::Mixed {
            has_stencil: surface.has_stencil(),
        });
    }

    /// Forget the classification: a target, the depth binding or an implicit surface changed.
    pub const fn forget_targets(&mut self) {
        self.targets = Targets::Unknown;
    }

    /// For targets classified as mixed, whether the depth surface has a stencil plane.
    #[must_use]
    pub const fn mixed_has_stencil(&self) -> Option<bool> {
        match self.targets {
            Targets::Mixed { has_stencil } => Some(has_stencil),
            Targets::Unknown | Targets::Unserved => None,
        }
    }

    /// Whether no draw or clear can open a span now, from what is kept alone.
    ///
    /// True while a span is open and while the targets are classified as
    /// pairing on one grid, or with no plane serving them: the one test a draw
    /// over such targets pays. False while depth is detached, so a later draw
    /// that enables depth or stencil opens the span.
    #[must_use]
    pub const fn rules_out_span(&self) -> bool {
        self.span_open() || matches!(self.targets, Targets::Unserved)
    }

    /// Whether a plane for `surface` was refused, so allocating one again is not worth a try.
    #[must_use]
    pub fn refused_for(&self, surface: &DepthSurface) -> bool {
        self.refused == Some(PlaneKey::of(surface))
    }

    /// Remember that a plane for `surface` was refused, until a plane is installed or taken.
    pub const fn note_refused(&mut self, surface: &DepthSurface) {
        self.refused = Some(PlaneKey::of(surface));
    }

    /// Whether a span is open, so a plane stands in for a depth surface.
    #[must_use]
    pub const fn span_open(&self) -> bool {
        matches!(self.state, SpanState::Open(_))
    }

    /// Whether the mismatched depth surface is detached for non-depth work.
    #[must_use]
    pub const fn is_detached(&self) -> bool {
        matches!(self.state, SpanState::Detached(_))
    }

    /// Record that `surface` was detached from the encoder for non-depth work.
    ///
    /// Returns `true` on the `None → Detached` transition, `false` when already
    /// detached or while a span is open.
    pub const fn detach(&mut self, surface: DepthSurface) -> bool {
        if !matches!(self.state, SpanState::None) {
            return false;
        }
        self.state = SpanState::Detached(surface);
        true
    }

    /// Clear a detached state and return the depth surface to rebind on the encoder.
    pub fn take_detached(&mut self) -> Option<DepthSurface> {
        if matches!(self.state, SpanState::Detached(_)) {
            let SpanState::Detached(surface) = core::mem::replace(&mut self.state, SpanState::None)
            else {
                unreachable!()
            };
            Some(surface)
        } else {
            None
        }
    }

    /// The plane, when one of `surface`'s grid and format is allocated.
    #[must_use]
    pub fn plane_for(&self, surface: &DepthSurface) -> Option<MetalHandle<MTLTextureKind>> {
        let key = PlaneKey::of(surface);
        self.planes
            .iter()
            .flatten()
            .find(|plane| plane.key == key)
            .map(|plane| plane.handle)
    }

    /// Install a newly allocated plane for `surface` and hand back the one it evicts.
    ///
    /// With both slots held the older one is evicted; the caller retires it.
    /// A refusal remembered for an earlier key is forgotten.
    ///
    /// # Panics
    /// Panics while a span is open: the plane in use cannot be replaced.
    pub fn replace_plane(
        &mut self,
        handle: MetalHandle<MTLTextureKind>,
        surface: &DepthSurface,
    ) -> Option<MetalHandle<MTLTextureKind>> {
        assert!(!self.span_open(), "the plane of an open span is replaced");
        self.refused = None;
        let plane = Plane {
            handle,
            key: PlaneKey::of(surface),
        };
        // The newest plane takes slot 0 and the one in slot 1 is evicted to make room, if any.
        let evicted = self.planes[PLANE_SLOTS - 1].take();
        self.planes[PLANE_SLOTS - 1] = self.planes[0].take();
        self.planes[0] = Some(plane);
        evicted.map(|evicted| evicted.handle)
    }

    /// Open a span over `surface` and return the transfer that carries it into its plane.
    ///
    /// `None` when no plane of the surface's grid and format is allocated or a
    /// span is already open; nothing changes then. Transitions cleanly out of a
    /// detached state without carrying anything back first, since detached
    /// draws never wrote depth or stencil.
    pub fn open(&mut self, surface: DepthSurface) -> Option<DepthTransfer<StretchKind>> {
        if self.span_open() {
            return None;
        }
        let plane = self.plane_for(&surface)?;
        let transfer = DepthTransfer {
            source: surface.texture.end(),
            source_level: surface.texture.metal_level(),
            source_size: surface.texture_size,
            source_logical_size: surface.logical_size,
            source_format: surface.format,
            source_samples: 1,
            destination: StretchKind::DepthStencil(plane),
            destination_level: 0,
            destination_size: surface.plane_grid.texture_size(),
            destination_logical_size: surface.plane_grid.logical_size,
            destination_format: surface.format,
        };
        self.state = SpanState::Open(surface);
        Some(transfer)
    }

    /// Close the open span: the transfer that carries the plane back, and the surface to rebind.
    ///
    /// # Panics
    /// Panics if the open span has no plane, which [`Self::open`] and
    /// [`Self::replace_plane`] rule out.
    pub fn close(&mut self) -> Option<(DepthTransfer<StretchKind>, DepthSurface)> {
        if !self.span_open() {
            return None;
        }
        let SpanState::Open(surface) = core::mem::replace(&mut self.state, SpanState::None) else {
            unreachable!()
        };
        let plane = self
            .plane_for(&surface)
            .expect("an open span has its plane");
        let transfer = DepthTransfer {
            source: StretchKind::DepthStencil(plane),
            source_level: 0,
            source_size: surface.plane_grid.texture_size(),
            source_logical_size: surface.plane_grid.logical_size,
            source_format: surface.format,
            source_samples: 1,
            destination: surface.texture.end(),
            destination_level: surface.texture.metal_level(),
            destination_size: surface.texture_size,
            destination_logical_size: surface.logical_size,
            destination_format: surface.format,
        };
        Some((transfer, surface))
    }

    /// Forget an open span or detached state without carrying the plane back.
    ///
    /// For a frame that is dropped whole.
    ///
    /// The frame's bindings are reasserted after it, so the targets'
    /// classification goes with the span.
    pub const fn abandon_span(&mut self) {
        self.state = SpanState::None;
        self.targets = Targets::Unknown;
    }

    /// Take every plane for retirement, and forget a remembered refusal and the targets.
    ///
    /// `Reset` and the device's release call this; both replace what the
    /// targets were classified from.
    ///
    /// # Panics
    /// Panics while a span is open: close it first.
    pub fn take_planes(&mut self) -> Vec<MetalHandle<MTLTextureKind>> {
        assert!(!self.span_open(), "the plane of an open span is taken");
        self.state = SpanState::None;
        self.refused = None;
        self.targets = Targets::Unknown;
        self.planes
            .iter_mut()
            .filter_map(Option::take)
            .map(|plane| plane.handle)
            .collect()
    }
}

impl Default for DepthPlane {
    fn default() -> Self {
        Self::new()
    }
}

/// What the device classified the bound render target 0 and depth surface as.
enum Targets {
    /// Not classified since a target, the depth binding or an implicit surface changed.
    Unknown,
    /// No plane serves the pair: both on one grid, or a pairing no plane can serve.
    Unserved,
    /// A pairing a plane serves.
    ///
    /// An unscaled render target 0 over a scaled surface, or a scaled render
    /// target 0 over a surface at another scale (a twin).
    Mixed {
        /// Whether that surface has a stencil plane.
        has_stencil: bool,
    },
}

/// A plane held by the device: its Metal texture and the key it serves.
struct Plane {
    handle: MetalHandle<MTLTextureKind>,
    key: PlaneKey,
}

/// What a plane serves: a grid and a depth format.
#[derive(Clone, Copy, PartialEq, Eq)]
struct PlaneKey {
    grid: PlaneGrid,
    format: PixelFormat,
}

impl PlaneKey {
    const fn of(surface: &DepthSurface) -> Self {
        Self {
            grid: surface.plane_grid,
            format: surface.format,
        }
    }
}

#[cfg(test)]
mod tests;
