//! Mid-frame `MetalFX` temporal upscaling and scene-only `FidelityFX` CAS.
//!
//! Runs between render passes on the frame's `MTLCommandBuffer` after the
//! scaled 3D scene has finished rendering and before the back buffer draws
//! full-resolution HUD/UI on top.

use std::sync::{Mutex, OnceLock};

use mtld3d_core::temporal::UpscaleFlags;
use mtld3d_shared::{MetalHandle, mtl_handle::MTLTextureKind};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLanguageVersion, MTLLibrary,
    MTLOrigin, MTLPixelFormat, MTLResource, MTLSize, MTLStorageMode, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage,
};
use objc2_metal_fx::{
    MTLFXSpatialScaler, MTLFXSpatialScalerBase, MTLFXSpatialScalerColorProcessingMode,
    MTLFXSpatialScalerDescriptor, MTLFXTemporalScaler, MTLFXTemporalScalerBase,
    MTLFXTemporalScalerDescriptor,
};

use super::{
    bounded_cast::u32_to_f32, handle::IntoRetained, presenter::PresentTemporal,
    submission::TemporalUpscaleStep,
};
use crate::LOG_TARGET;

/// MSL compute kernels for temporal motion vectors, reactive-mask dilation, and scene-only CAS.
const TEMPORAL_MSL: &str = r"
#include <metal_stdlib>
using namespace metal;

struct MotionMatUniforms {
    float4 row0;
    float4 row1;
    float4 row2;
    float4 row3;
    float2 jit;
    float rval;
    uint has_fp;
    uint mask_on;
    int rad;
    uint _pad0;
    uint _pad1;
};

struct MotionCamUniforms {
    float c[15];
    float p[15];
    float d[3];
    float jit_x;
    float jit_y;
    float rval;
    uint has_fp;
    uint mask_on;
    int rad;
    uint _pad0;
};

constant float2 kReactiveDirs[8] = {
    float2( 1.0f,  0.0f),
    float2( 0.70710678f,  0.70710678f),
    float2( 0.0f,  1.0f),
    float2(-0.70710678f,  0.70710678f),
    float2(-1.0f,  0.0f),
    float2(-0.70710678f, -0.70710678f),
    float2( 0.0f, -1.0f),
    float2( 0.70710678f, -0.70710678f),
};

static inline half compute_reactive_mask(
    texture2d<uint, access::read> stn,
    uint2 q,
    uint mask_on,
    float rval,
    int rad
) {
    if (mask_on == 0) {
        return half(0.0h);
    }
    int2 qi = int2(q);
    int2 lim = int2(int(stn.get_width()) - 1, int(stn.get_height()) - 1);
    uint2 qc = uint2(clamp(qi, int2(0), lim));
    bool hit = (stn.read(qc).r & 0x80u) != 0;
    if (!hit && rad > 0) {
        float frad = float(rad);
        for (int i = 0; i < 8 && !hit; i++) {
            int2 off = int2(round(kReactiveDirs[i] * frad));
            int2 s = clamp(qi + off, int2(0), lim);
            hit = (stn.read(uint2(s)).r & 0x80u) != 0;
        }
    }
    return hit ? half(rval) : half(0.0h);
}

kernel void motion_mat(
    depth2d<float, access::read> dep [[texture(0)]],
    texture2d<half, access::write> mv [[texture(1)]],
    depth2d<float, access::read> fp [[texture(2)]],
    texture2d<half, access::write> react [[texture(3)]],
    texture2d<uint, access::read> stn [[texture(4)]],
    constant MotionMatUniforms &u [[buffer(0)]],
    uint2 p [[thread_position_in_grid]]
) {
    uint w = mv.get_width();
    uint h = mv.get_height();
    if (p.x >= w || p.y >= h) return;

    float2 uv = (float2(p) + 0.5f) / float2(w, h) - u.jit;
    uint2 q = uint2(float2(p) * float2(dep.get_width(), dep.get_height()) / float2(w, h));
    q = min(q, uint2(dep.get_width() - 1, dep.get_height() - 1));

    if (u.has_fp != 0) {
        uint2 fq = min(q, uint2(fp.get_width() - 1, fp.get_height() - 1));
        if (fp.read(fq) < 1.0f) {
            mv.write(half4(0.0h), p);
            if (u.mask_on != 0) react.write(half4(0.0h), p);
            return;
        }
    }

    if (u.mask_on != 0) {
        half m = compute_reactive_mask(stn, q, u.mask_on, u.rval, u.rad);
        react.write(half4(m, 0.0h, 0.0h, 0.0h), p);
    }

    float z = dep.read(q);
    float4 v = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, z, 1.0f);
    float4 c = float4(dot(u.row0, v), dot(u.row1, v), dot(u.row2, v), dot(u.row3, v));
    float2 prev = c.w > 1e-6f
        ? float2(c.x / c.w * 0.5f + 0.5f, 0.5f - c.y / c.w * 0.5f)
        : uv;
    mv.write(half4(half2(prev - uv), 0.0h, 0.0h), p);
}

kernel void motion_cam(
    depth2d<float, access::read> dep [[texture(0)]],
    texture2d<half, access::write> mv [[texture(1)]],
    depth2d<float, access::read> fp [[texture(2)]],
    texture2d<half, access::write> react [[texture(3)]],
    texture2d<uint, access::read> stn [[texture(4)]],
    constant MotionCamUniforms &k [[buffer(0)]],
    uint2 p [[thread_position_in_grid]]
) {
    uint w = mv.get_width();
    uint h = mv.get_height();
    if (p.x >= w || p.y >= h) return;

    float2 uv = (float2(p) + 0.5f) / float2(w, h) - float2(k.jit_x, k.jit_y);
    uint2 q = uint2(float2(p) * float2(dep.get_width(), dep.get_height()) / float2(w, h));
    q = min(q, uint2(dep.get_width() - 1, dep.get_height() - 1));

    if (k.has_fp != 0) {
        uint2 fq = min(q, uint2(fp.get_width() - 1, fp.get_height() - 1));
        if (fp.read(fq) < 1.0f) {
            mv.write(half4(0.0h), p);
            if (k.mask_on != 0) react.write(half4(0.0h), p);
            return;
        }
    }

    if (k.mask_on != 0) {
        half m = compute_reactive_mask(stn, q, k.mask_on, k.rval, k.rad);
        react.write(half4(m, 0.0h, 0.0h, 0.0h), p);
    }

    float z = dep.read(q);
    float3 D = float3(k.c[0], k.c[1], k.c[2]);
    float3 U = float3(k.c[3], k.c[4], k.c[5]);
    float3 R = float3(k.c[6], k.c[7], k.c[8]);
    float l = k.c[9], r = k.c[10], t = k.c[11], b = k.c[12], n = k.c[13], f = k.c[14];
    float ff = f / (f - n);
    float den = 1.0f - z / ff;
    float dv = den > (n / f) * 0.5f ? (n / den) : f;

    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float tx = l + (ndc.x + 1.0f) * 0.5f * (r - l);
    float ty = b + (ndc.y + 1.0f) * 0.5f * (t - b);
    float3 v = dv * D + dv * tx * R + dv * ty * U + float3(k.d[0], k.d[1], k.d[2]);

    float3 D2 = float3(k.p[0], k.p[1], k.p[2]);
    float3 U2 = float3(k.p[3], k.p[4], k.p[5]);
    float3 R2 = float3(k.p[6], k.p[7], k.p[8]);
    float l2 = k.p[9], r2 = k.p[10], t2 = k.p[11], b2 = k.p[12];
    float d2 = dot(v, D2);
    if (d2 < 1e-4f) {
        mv.write(half4(0.0h), p);
        return;
    }
    float2 n2 = float2(
        2.0f * (dot(v, R2) / d2 - l2) / (r2 - l2) - 1.0f,
        2.0f * (dot(v, U2) / d2 - b2) / (t2 - b2) - 1.0f
    );
    float2 prev = float2(n2.x * 0.5f + 0.5f, 0.5f - n2.y * 0.5f);
    mv.write(half4(half2(prev - uv), 0.0h, 0.0h), p);
}

static inline uint2 cas_clamp(int2 p, int2 sz) {
    return uint2(clamp(p.x, 0, sz.x - 1), clamp(p.y, 0, sz.y - 1));
}

kernel void scene_cas(
    texture2d<half, access::read> src [[texture(0)]],
    texture2d<half, access::write> dst [[texture(1)]],
    constant float &sharpParam [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int2 sz = int2(int(dst.get_width()), int(dst.get_height()));
    if (int(gid.x) >= sz.x || int(gid.y) >= sz.y) return;

    int2 src_sz = int2(int(src.get_width()), int(src.get_height()));
    int2 p = int2(gid);
    half4 center = src.read(cas_clamp(p, src_sz));
    half3 a = src.read(cas_clamp(p + int2(-1, -1), src_sz)).rgb;
    half3 b = src.read(cas_clamp(p + int2( 0, -1), src_sz)).rgb;
    half3 c = src.read(cas_clamp(p + int2( 1, -1), src_sz)).rgb;
    half3 d = src.read(cas_clamp(p + int2(-1,  0), src_sz)).rgb;
    half3 e = center.rgb;
    half3 f = src.read(cas_clamp(p + int2( 1,  0), src_sz)).rgb;
    half3 g = src.read(cas_clamp(p + int2(-1,  1), src_sz)).rgb;
    half3 h = src.read(cas_clamp(p + int2( 0,  1), src_sz)).rgb;
    half3 i = src.read(cas_clamp(p + int2( 1,  1), src_sz)).rgb;

    half3 mnRGB = min(min(min(d, e), min(f, b)), h);
    half3 mnRGB2 = min(mnRGB, min(min(a, c), min(g, i)));
    mnRGB += mnRGB2;

    half3 mxRGB = max(max(max(d, e), max(f, b)), h);
    half3 mxRGB2 = max(mxRGB, max(max(a, c), max(g, i)));
    mxRGB += mxRGB2;

    half3 rcpMRGB = 1.0h / max(mxRGB, half3(1e-4h));
    half3 ampRGB = sqrt(saturate(min(mnRGB, 2.0h - mxRGB) * rcpMRGB));
    half sharpness = saturate(half(sharpParam));
    half peak = -1.0h / mix(8.0h, 5.0h, sharpness);
    half3 wRGB = ampRGB * peak;
    half3 rcpW = 1.0h / (1.0h + 4.0h * wRGB);
    half3 outRGB = clamp(((b + d + f + h) * wRGB + e) * rcpW, mnRGB2, mxRGB2);
    dst.write(half4(saturate(outRGB), center.a), gid);
}
";

#[repr(C)]
#[derive(Clone, Copy)]
struct MotionMatUniforms {
    row0: [f32; 4],
    row1: [f32; 4],
    row2: [f32; 4],
    row3: [f32; 4],
    jit: [f32; 2],
    rval: f32,
    has_fp: u32,
    mask_on: u32,
    rad: i32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MotionCamUniforms {
    c: [f32; 15],
    p: [f32; 15],
    d: [f32; 3],
    jit_x: f32,
    jit_y: f32,
    rval: f32,
    has_fp: u32,
    mask_on: u32,
    rad: i32,
    _pad0: u32,
}

struct TemporalPipelines {
    motion_mat: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    motion_cam: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    scene_cas: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

// SAFETY: Metal compute pipeline states are immutable and safe to share across threads.
unsafe impl Send for TemporalPipelines {}
// SAFETY: Metal compute pipeline states are immutable and safe to share across threads.
unsafe impl Sync for TemporalPipelines {}

static PIPELINES: OnceLock<Option<TemporalPipelines>> = OnceLock::new();
static TEMPORAL_SUPPORTED: OnceLock<bool> = OnceLock::new();

fn pipelines(device: &ProtocolObject<dyn MTLDevice>) -> Option<&'static TemporalPipelines> {
    PIPELINES.get_or_init(|| compile_pipelines(device)).as_ref()
}

fn compile_pipelines(device: &ProtocolObject<dyn MTLDevice>) -> Option<TemporalPipelines> {
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version2_4);
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(TEMPORAL_MSL), Some(&options))
        .map_err(|e| log::error!(target: LOG_TARGET, "temporal MSL library compile failed: {e}"))
        .ok()?;
    library.setLabel(Some(&NSString::from_str("mtld3d-temporal")));
    let make_pso = |name: &str| -> Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        let func = library.newFunctionWithName(&NSString::from_str(name))?;
        device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| log::error!(target: LOG_TARGET, "temporal PSO {name} failed: {e}"))
            .ok()
    };
    Some(TemporalPipelines {
        motion_mat: make_pso("motion_mat")?,
        motion_cam: make_pso("motion_cam")?,
        scene_cas: make_pso("scene_cas")?,
    })
}

fn temporal_supported(device: &ProtocolObject<dyn MTLDevice>) -> bool {
    *TEMPORAL_SUPPORTED.get_or_init(|| {
        // SAFETY: `supportsDevice` queries static GPU capability for MetalFX temporal scaling.
        unsafe { MTLFXTemporalScalerDescriptor::supportsDevice(device) }
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct TemporalScalerKey {
    iw: usize,
    ih: usize,
    ow: usize,
    oh: usize,
    color_fmt: usize,
    depth_fmt: usize,
    output_fmt: usize,
    reactive: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SpatialScalerKey {
    iw: usize,
    ih: usize,
    ow: usize,
    oh: usize,
    color_fmt: usize,
    output_fmt: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct TextureKey {
    w: usize,
    h: usize,
    fmt: usize,
    usage: usize,
}

/// A retain owned by the per-device cache and used only while its mutex is held.
struct Cached<T: objc2::Message>(*mut T);

impl<T: objc2::Message> Cached<T> {
    fn new(resource: Retained<T>) -> Self {
        Self(Retained::into_raw(resource))
    }

    fn retained(&self) -> Retained<T> {
        // SAFETY: the cache owns a non-null retain for the duration of this borrow.
        unsafe { Retained::retain(self.0) }.expect("cached Metal object is live")
    }
}

impl<T: objc2::Message> Drop for Cached<T> {
    fn drop(&mut self) {
        // SAFETY: release exactly the retain transferred in new, once, under exclusive access.
        drop(unsafe { Retained::from_raw(self.0) });
    }
}

// SAFETY: Metal textures support cross-thread retains and queue use.
unsafe impl Send for Cached<ProtocolObject<dyn MTLTexture>> {}
// SAFETY: the cache serializes temporal scaler configuration and encoding on the device queue.
unsafe impl Send for Cached<ProtocolObject<dyn MTLFXTemporalScaler>> {}
// SAFETY: the same queue and cache lock serialize the spatial fallback.
unsafe impl Send for Cached<ProtocolObject<dyn MTLFXSpatialScaler>> {}

struct CachedTemporalState {
    temporal_scaler: Option<(
        TemporalScalerKey,
        Cached<ProtocolObject<dyn MTLFXTemporalScaler>>,
    )>,
    spatial_scaler: Option<(
        SpatialScalerKey,
        Cached<ProtocolObject<dyn MTLFXSpatialScaler>>,
    )>,
    motion_tex: Option<(TextureKey, Cached<ProtocolObject<dyn MTLTexture>>)>,
    reactive_tex: Option<(TextureKey, Cached<ProtocolObject<dyn MTLTexture>>)>,
    cas_tex: Option<(TextureKey, Cached<ProtocolObject<dyn MTLTexture>>)>,
    stencil_view: Option<(u64, Cached<ProtocolObject<dyn MTLTexture>>)>,
    dummy_stencil: Option<Cached<ProtocolObject<dyn MTLTexture>>>,
    dummy_reactive: Option<Cached<ProtocolObject<dyn MTLTexture>>>,
    /// The temporal scaler the last encoded frame ran, taken by the submit that presents it.
    last_present: Option<PresentTemporal>,
}

impl CachedTemporalState {
    const fn new() -> Self {
        Self {
            temporal_scaler: None,
            spatial_scaler: None,
            motion_tex: None,
            reactive_tex: None,
            cas_tex: None,
            stencil_view: None,
            dummy_stencil: None,
            dummy_reactive: None,
            last_present: None,
        }
    }

    fn clear(&mut self) {
        self.temporal_scaler = None;
        self.spatial_scaler = None;
        self.motion_tex = None;
        self.reactive_tex = None;
        self.cas_tex = None;
        self.stencil_view = None;
        self.dummy_stencil = None;
        self.dummy_reactive = None;
        self.last_present = None;
    }
}

/// Per-device cache of `MetalFX` temporal/spatial scalers and private intermediates.
pub struct TemporalUpscalerCache {
    state: Mutex<CachedTemporalState>,
}

impl Default for TemporalUpscalerCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TemporalUpscalerCache {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(CachedTemporalState::new()),
        }
    }

    /// Release all cached scalers and intermediate textures on device teardown.
    pub fn retire(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.clear();
        }
    }

    /// The temporal-scaler record the last encoded frame left for its present, if any.
    ///
    /// Taken rather than read: the record belongs to the one present it describes,
    /// so a frame that runs the temporal scaler hands it over once and a frame that
    /// does not leaves the slot empty.
    #[must_use]
    pub fn take_last_present(&self) -> Option<PresentTemporal> {
        match self.state.lock() {
            Ok(mut guard) => guard.last_present.take(),
            Err(poisoned) => poisoned.into_inner().last_present.take(),
        }
    }

    /// Encode one mid-frame scene upscale (Temporal or Spatial fallback) plus optional CAS.
    pub fn encode(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
        step: &TemporalUpscaleStep,
    ) -> bool {
        if step.src_color_tex == 0 || step.dst_color_tex == 0 {
            return true;
        }
        // SAFETY: `TemporalUpscaleStep` carries live 64-bit texture handles retained by the
        // frame's resource owner for the duration of submission.
        let src_handle = unsafe { MetalHandle::<MTLTextureKind>::new(step.src_color_tex) };
        // SAFETY: as above for destination colour texture.
        let dst_handle = unsafe { MetalHandle::<MTLTextureKind>::new(step.dst_color_tex) };
        let (Some(src_color), Some(dst_color)) =
            (src_handle.into_retained(), dst_handle.into_retained())
        else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "temporal: missing src ({:#x}) or dst ({:#x}) texture; skipping upscale",
                step.src_color_tex,
                step.dst_color_tex
            );
            return true;
        };

        let iw = src_color.width();
        let ih = src_color.height();
        let ow = dst_color.width();
        let oh = dst_color.height();
        if iw == 0 || ih == 0 || ow == 0 || oh == 0 {
            return true;
        }

        let world_depth = if step.world_depth_tex != 0 {
            // SAFETY: non-zero world depth handle retained by the frame owner.
            let h = unsafe { MetalHandle::<MTLTextureKind>::new(step.world_depth_tex) };
            h.into_retained()
        } else {
            None
        };
        let fp_depth = if step.fp_depth_tex != 0 {
            // SAFETY: non-zero first-person depth handle retained by the frame owner.
            let h = unsafe { MetalHandle::<MTLTextureKind>::new(step.fp_depth_tex) };
            h.into_retained()
        } else {
            None
        };

        let flags = UpscaleFlags::from_bits_truncate(u8::try_from(step.flags & 0xff).unwrap_or(0));
        let cas_active = step.cas_sharpness > 0.0 && step.cas_sharpness.is_finite();
        let color_fmt = src_color.pixelFormat();
        let output_fmt = dst_color.pixelFormat();

        let Ok(mut state) = self.state.lock() else {
            mtld3d_shared::log_once_warn!(
                target: LOG_TARGET,
                "temporal: cache lock poisoned; skipping upscale"
            );
            return true;
        };

        let cas_target = if cas_active {
            let cas_usage = MTLTextureUsage::ShaderRead
                | MTLTextureUsage::ShaderWrite
                | MTLTextureUsage::RenderTarget;
            ensure_private_texture(
                device,
                &mut state.cas_tex,
                ow,
                oh,
                output_fmt,
                cas_usage,
                "mtld3d-temporal-cas-intermediate",
            )
        } else {
            None
        };
        let run_cas = cas_active && cas_target.is_some();
        let scaler_output: &ProtocolObject<dyn MTLTexture> =
            cas_target.as_deref().unwrap_or_else(|| dst_color.as_ref());

        let want_temporal = flags.contains(UpscaleFlags::USE_TEMPORAL)
            && world_depth.is_some()
            && iw <= ow
            && ih <= oh
            && temporal_supported(device);

        let mut upscaled = false;
        if want_temporal
            && let Some(dep) = world_depth.as_deref()
            && let Some(psos) = pipelines(device)
        {
            let stencil_view = if flags.contains(UpscaleFlags::REACTIVE_ENABLED)
                && flags.contains(UpscaleFlags::HAS_STENCIL)
                && dep.pixelFormat() == MTLPixelFormat::Depth32Float_Stencil8
            {
                if let Some((cached_handle, view)) = state.stencil_view.as_ref()
                    && *cached_handle == step.world_depth_tex
                {
                    Some(view.retained())
                } else {
                    let created = dep.newTextureViewWithPixelFormat(MTLPixelFormat::X32_Stencil8);
                    state.stencil_view = created
                        .as_ref()
                        .map(|v| (step.world_depth_tex, Cached::new(v.clone())));
                    created
                }
            } else {
                None
            };
            let reactive_active = stencil_view.is_some();

            let key = TemporalScalerKey {
                iw,
                ih,
                ow,
                oh,
                color_fmt: color_fmt.0,
                depth_fmt: dep.pixelFormat().0,
                output_fmt: scaler_output.pixelFormat().0,
                reactive: reactive_active,
            };

            if let Some((scaler, recreated)) =
                ensure_temporal_scaler(device, &mut state.temporal_scaler, key)
            {
                // SAFETY: querying required texture usage on a live MTLFXTemporalScaler.
                let motion_usage = unsafe { scaler.motionTextureUsage() }
                    | MTLTextureUsage::ShaderRead
                    | MTLTextureUsage::ShaderWrite;
                let motion_tex = ensure_private_texture(
                    device,
                    &mut state.motion_tex,
                    iw,
                    ih,
                    MTLPixelFormat::RG16Float,
                    motion_usage,
                    "mtld3d-temporal-motion",
                );
                let reactive_tex = if reactive_active {
                    ensure_private_texture(
                        device,
                        &mut state.reactive_tex,
                        iw,
                        ih,
                        MTLPixelFormat::R8Unorm,
                        MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite,
                        "mtld3d-temporal-reactive",
                    )
                } else {
                    None
                };

                let dummy_reactive = ensure_dummy_texture(
                    device,
                    &mut state.dummy_reactive,
                    MTLPixelFormat::R8Unorm,
                );
                let dummy_stencil =
                    ensure_dummy_texture(device, &mut state.dummy_stencil, MTLPixelFormat::R8Uint);

                if let (Some(motion_tex), Some(dummy_reactive), Some(dummy_stencil)) =
                    (motion_tex, dummy_reactive, dummy_stencil)
                {
                    let react_write: &ProtocolObject<dyn MTLTexture> = reactive_tex
                        .as_deref()
                        .unwrap_or_else(|| dummy_reactive.as_ref());
                    let stn_read: &ProtocolObject<dyn MTLTexture> = stencil_view
                        .as_deref()
                        .unwrap_or_else(|| dummy_stencil.as_ref());
                    let fp_read: &ProtocolObject<dyn MTLTexture> =
                        fp_depth.as_deref().unwrap_or(dep);

                    if encode_motion_compute(
                        cmd_buf,
                        psos,
                        &MotionTextures {
                            dep,
                            mv: &motion_tex,
                            fp: fp_read,
                            react: react_write,
                            stn: stn_read,
                        },
                        step,
                        MotionInputs {
                            flags,
                            has_fp: fp_depth.is_some(),
                            reactive_active,
                        },
                    ) {
                        let reset = flags.contains(UpscaleFlags::RESET) || recreated;
                        let (input_width, input_height) = (
                            u32_to_f32(u32::try_from(iw).unwrap_or(u32::MAX)),
                            u32_to_f32(u32::try_from(ih).unwrap_or(u32::MAX)),
                        );

                        // SAFETY: This frame holds the matching texture until Metal has encoded its use.
                        unsafe {
                            scaler.setColorTexture(Some(src_color.as_ref()));
                        }
                        // SAFETY: This frame holds the matching texture until Metal has encoded its use.
                        unsafe {
                            scaler.setDepthTexture(Some(dep));
                        }
                        // SAFETY: This frame holds the matching texture until Metal has encoded its use.
                        unsafe {
                            scaler.setMotionTexture(Some(motion_tex.as_ref()));
                        }
                        // SAFETY: This frame holds the matching texture until Metal has encoded its use.
                        unsafe {
                            scaler.setOutputTexture(Some(scaler_output));
                        }
                        // SAFETY: This frame holds the matching texture until Metal has encoded its use.
                        unsafe {
                            scaler.setReactiveMaskTexture(reactive_tex.as_deref());
                        }
                        // SAFETY: The extent comes from a nonempty texture on this device.
                        unsafe {
                            scaler.setInputContentWidth(iw);
                        }
                        // SAFETY: The extent comes from a nonempty texture on this device.
                        unsafe {
                            scaler.setInputContentHeight(ih);
                        }
                        // SAFETY: The scaler is exclusively configured for this frame before encoding.
                        unsafe {
                            scaler.setJitterOffsetX(step.jitter_x);
                        }
                        // SAFETY: The scaler is exclusively configured for this frame before encoding.
                        unsafe {
                            scaler.setJitterOffsetY(step.jitter_y);
                        }
                        // SAFETY: The scaler is exclusively configured for this frame before encoding.
                        unsafe {
                            scaler.setMotionVectorScaleX(step.mv_sign * input_width);
                        }
                        // SAFETY: The scaler is exclusively configured for this frame before encoding.
                        unsafe {
                            scaler.setMotionVectorScaleY(step.mv_sign * input_height);
                        }
                        // SAFETY: The scaler is exclusively configured for this frame before encoding.
                        unsafe {
                            scaler.setDepthReversed(false);
                        }
                        // SAFETY: The scaler is exclusively configured for this frame before encoding.
                        unsafe {
                            scaler.setReset(reset);
                        }
                        // SAFETY: All inputs match the descriptor and the command buffer has no open encoder.
                        unsafe {
                            scaler.encodeToCommandBuffer(cmd_buf);
                        }
                        // Clear references so cached scaler does not retain frame textures.
                        // SAFETY: Clear the cached binding after encoding while the scaler is still locked.
                        unsafe {
                            scaler.setColorTexture(None);
                        }
                        // SAFETY: Clear the cached binding after encoding while the scaler is still locked.
                        unsafe {
                            scaler.setDepthTexture(None);
                        }
                        // SAFETY: Clear the cached binding after encoding while the scaler is still locked.
                        unsafe {
                            scaler.setMotionTexture(None);
                        }
                        // SAFETY: Clear the cached binding after encoding while the scaler is still locked.
                        unsafe {
                            scaler.setOutputTexture(None);
                        }
                        // SAFETY: Clear the cached binding after encoding while the scaler is still locked.
                        unsafe {
                            scaler.setReactiveMaskTexture(None);
                        }
                        upscaled = true;
                        state.last_present = Some(PresentTemporal::from_retained(
                            scaler.clone(),
                            u32::try_from(iw).unwrap_or(0),
                            u32::try_from(ih).unwrap_or(0),
                            u32::try_from(ow).unwrap_or(0),
                            u32::try_from(oh).unwrap_or(0),
                            step.jitter_x,
                            step.jitter_y,
                        ));
                    }
                }
            }
        }

        if !upscaled {
            upscaled = encode_spatial_fallback(
                device,
                cmd_buf,
                &mut state.spatial_scaler,
                &src_color,
                scaler_output,
            );
            // Whatever this frame ran, it ran no temporal scaler: a present
            // behind it must not hand its host a stale one.
            state.last_present = None;
        }

        if !upscaled {
            // Last resort when dimensions already match or MetalFX refused: direct blit copy.
            if iw == ow && ih == oh && color_fmt == scaler_output.pixelFormat() {
                blit_copy_texture(cmd_buf, &src_color, scaler_output);
            }
        }

        if run_cas && let (Some(cas_in), Some(psos)) = (cas_target.as_deref(), pipelines(device)) {
            encode_cas_compute(
                cmd_buf,
                &psos.scene_cas,
                cas_in,
                &dst_color,
                step.cas_sharpness,
            );
        }

        true
    }
}

fn ensure_private_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    slot: &mut Option<(TextureKey, Cached<ProtocolObject<dyn MTLTexture>>)>,
    w: usize,
    h: usize,
    fmt: MTLPixelFormat,
    usage: MTLTextureUsage,
    label: &str,
) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
    let key = TextureKey {
        w,
        h,
        fmt: fmt.0,
        usage: usage.0,
    };
    if let Some((k, tex)) = slot.as_ref()
        && *k == key
    {
        return Some(tex.retained());
    }
    // SAFETY: positive texture dimensions for a 2D private texture descriptor.
    let desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            fmt, w, h, false,
        )
    };
    desc.setStorageMode(MTLStorageMode::Private);
    desc.setUsage(usage);
    let tex = device.newTextureWithDescriptor(&desc)?;
    tex.setLabel(Some(&NSString::from_str(label)));
    *slot = Some((key, Cached::new(tex.clone())));
    Some(tex)
}

fn ensure_dummy_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    slot: &mut Option<Cached<ProtocolObject<dyn MTLTexture>>>,
    fmt: MTLPixelFormat,
) -> Option<Retained<ProtocolObject<dyn MTLTexture>>> {
    if let Some(tex) = slot.as_ref() {
        return Some(tex.retained());
    }
    // SAFETY: 1x1 private texture for unbound optional compute texture slots.
    let desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            fmt, 1, 1, false,
        )
    };
    desc.setStorageMode(MTLStorageMode::Private);
    desc.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite);
    let tex = device.newTextureWithDescriptor(&desc)?;
    tex.setLabel(Some(&NSString::from_str("mtld3d-temporal-dummy")));
    *slot = Some(Cached::new(tex.clone()));
    Some(tex)
}

fn ensure_temporal_scaler(
    device: &ProtocolObject<dyn MTLDevice>,
    slot: &mut Option<(
        TemporalScalerKey,
        Cached<ProtocolObject<dyn MTLFXTemporalScaler>>,
    )>,
    key: TemporalScalerKey,
) -> Option<(Retained<ProtocolObject<dyn MTLFXTemporalScaler>>, bool)> {
    if let Some((k, scaler)) = slot.as_ref()
        && *k == key
    {
        return Some((scaler.retained(), false));
    }
    // SAFETY: creating and configuring an MTLFXTemporalScalerDescriptor on a supported device.

    let desc = unsafe { MTLFXTemporalScalerDescriptor::new() };
    // SAFETY: This pixel format matches the corresponding Metal texture binding.
    unsafe {
        desc.setColorTextureFormat(MTLPixelFormat(key.color_fmt));
    }
    // SAFETY: This pixel format matches the corresponding Metal texture binding.
    unsafe {
        desc.setDepthTextureFormat(MTLPixelFormat(key.depth_fmt));
    }
    // SAFETY: This pixel format matches the corresponding Metal texture binding.
    unsafe {
        desc.setMotionTextureFormat(MTLPixelFormat::RG16Float);
    }
    // SAFETY: This pixel format matches the corresponding Metal texture binding.
    unsafe {
        desc.setOutputTextureFormat(MTLPixelFormat(key.output_fmt));
    }
    // SAFETY: The extent comes from a nonempty texture on this device.
    unsafe {
        desc.setInputWidth(key.iw);
    }
    // SAFETY: The extent comes from a nonempty texture on this device.
    unsafe {
        desc.setInputHeight(key.ih);
    }
    // SAFETY: The extent comes from a nonempty texture on this device.
    unsafe {
        desc.setOutputWidth(key.ow);
    }
    // SAFETY: The extent comes from a nonempty texture on this device.
    unsafe {
        desc.setOutputHeight(key.oh);
    }
    // SAFETY: This setting is supported by the selected scaler descriptor.
    unsafe {
        desc.setAutoExposureEnabled(false);
    }
    // SAFETY: This setting is supported by the selected scaler descriptor.
    unsafe {
        desc.setReactiveMaskTextureEnabled(key.reactive);
    }
    if key.reactive {
        // SAFETY: This pixel format matches the corresponding Metal texture binding.
        unsafe {
            desc.setReactiveMaskTextureFormat(MTLPixelFormat::R8Unorm);
        }
    }
    // SAFETY: the device supports the complete temporal descriptor.
    let scaler = unsafe { desc.newTemporalScalerWithDevice(device) }?;
    log::info!(
        target: LOG_TARGET,
        "temporal: created MTLFXTemporalScaler {}x{} -> {}x{} (reactive={})",
        key.iw,
        key.ih,
        key.ow,
        key.oh,
        key.reactive
    );
    *slot = Some((key, Cached::new(scaler.clone())));
    Some((scaler, true))
}

fn encode_spatial_fallback(
    device: &ProtocolObject<dyn MTLDevice>,
    cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    slot: &mut Option<(
        SpatialScalerKey,
        Cached<ProtocolObject<dyn MTLFXSpatialScaler>>,
    )>,
    src: &ProtocolObject<dyn MTLTexture>,
    dst: &ProtocolObject<dyn MTLTexture>,
) -> bool {
    let (iw, ih) = (src.width(), src.height());
    let (ow, oh) = (dst.width(), dst.height());
    if iw > ow || ih > oh {
        return false;
    }
    // SAFETY: static device capability query for MetalFX spatial scaling.
    if !unsafe { MTLFXSpatialScalerDescriptor::supportsDevice(device) } {
        return false;
    }
    let key = SpatialScalerKey {
        iw,
        ih,
        ow,
        oh,
        color_fmt: src.pixelFormat().0,
        output_fmt: dst.pixelFormat().0,
    };
    let scaler = if let Some((k, s)) = slot.as_ref()
        && *k == key
    {
        s.retained()
    } else {
        // SAFETY: configuring MTLFXSpatialScalerDescriptor with validated sizes and formats.

        let desc = unsafe { MTLFXSpatialScalerDescriptor::new() };
        // SAFETY: The extent comes from a nonempty texture on this device.
        unsafe {
            desc.setInputWidth(iw);
        }
        // SAFETY: The extent comes from a nonempty texture on this device.
        unsafe {
            desc.setInputHeight(ih);
        }
        // SAFETY: The extent comes from a nonempty texture on this device.
        unsafe {
            desc.setOutputWidth(ow);
        }
        // SAFETY: The extent comes from a nonempty texture on this device.
        unsafe {
            desc.setOutputHeight(oh);
        }
        // SAFETY: This pixel format matches the corresponding Metal texture binding.
        unsafe {
            desc.setColorTextureFormat(MTLPixelFormat(key.color_fmt));
        }
        // SAFETY: This pixel format matches the corresponding Metal texture binding.
        unsafe {
            desc.setOutputTextureFormat(MTLPixelFormat(key.output_fmt));
        }
        // SAFETY: This setting is supported by the selected scaler descriptor.
        unsafe {
            desc.setColorProcessingMode(MTLFXSpatialScalerColorProcessingMode::Perceptual);
        }
        // SAFETY: both formats and dimensions were taken from this device's textures.
        let Some(created) = (unsafe { desc.newSpatialScalerWithDevice(device) }) else {
            return false;
        };
        *slot = Some((key, Cached::new(created.clone())));
        created
    };
    // SAFETY: This frame holds the matching texture until Metal has encoded its use.
    unsafe {
        scaler.setColorTexture(Some(src));
    }
    // SAFETY: This frame holds the matching texture until Metal has encoded its use.
    unsafe {
        scaler.setOutputTexture(Some(dst));
    }
    // SAFETY: All inputs match the descriptor and the command buffer has no open encoder.
    unsafe {
        scaler.encodeToCommandBuffer(cmd_buf);
    }
    // SAFETY: Clear the cached binding after encoding while the scaler is still locked.
    unsafe {
        scaler.setColorTexture(None);
    }
    // SAFETY: Clear the cached binding after encoding while the scaler is still locked.
    unsafe {
        scaler.setOutputTexture(None);
    }
    true
}

/// The textures the motion-vector kernel reads and writes, in binding order.
struct MotionTextures<'a> {
    /// The scene depth, as the reprojection's depth source (binding 0).
    dep: &'a ProtocolObject<dyn MTLTexture>,
    /// The motion-vector target, also the source of the kernel's extent (binding 1).
    mv: &'a ProtocolObject<dyn MTLTexture>,
    /// The first-person depth that replaces `dep` where it holds (binding 2).
    fp: &'a ProtocolObject<dyn MTLTexture>,
    /// The reactive mask the kernel writes (binding 3).
    react: &'a ProtocolObject<dyn MTLTexture>,
    /// The stencil view the reactive mask reads (binding 4).
    stn: &'a ProtocolObject<dyn MTLTexture>,
}

/// What the motion-vector kernel does with its textures this frame.
#[derive(Clone, Copy)]
struct MotionInputs {
    /// The frame's upscale flags; the displacement jitter is divided out of them.
    flags: UpscaleFlags,
    /// Whether `MotionTextures::fp` is a real first-person depth, not a stand-in.
    has_fp: bool,
    /// Whether the kernel reads the stencil plane into the reactive mask.
    reactive_active: bool,
}

fn encode_motion_compute(
    cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    psos: &TemporalPipelines,
    textures: &MotionTextures<'_>,
    step: &TemporalUpscaleStep,
    inputs: MotionInputs,
) -> bool {
    let MotionTextures {
        dep,
        mv,
        fp,
        react,
        stn,
    } = *textures;
    let MotionInputs {
        flags,
        has_fp,
        reactive_active,
    } = inputs;
    let Some(compute) = cmd_buf.computeCommandEncoder() else {
        log::error!(target: LOG_TARGET, "temporal: computeCommandEncoder() returned nil");
        return false;
    };
    compute.setLabel(Some(&NSString::from_str("mtld3d-temporal-motion")));

    let iw = mv.width();
    let ih = mv.height();
    let (jit_u, jit_v) = (
        step.raw_jit_x / u32_to_f32(u32::try_from(iw).unwrap_or(u32::MAX)),
        step.raw_jit_y / u32_to_f32(u32::try_from(ih).unwrap_or(u32::MAX)),
    );
    let rad = i32::try_from(step.reactive_radius).unwrap_or(6);

    for (index, texture) in [dep, mv, fp, react, stn].into_iter().enumerate() {
        // SAFETY: live textures in the kernel's binding order, including dummy optional inputs.
        unsafe {
            compute.setTexture_atIndex(Some(texture), index);
        }
    }

    if flags.contains(UpscaleFlags::USE_CAM_MOTION) {
        compute.setComputePipelineState(&psos.motion_cam);
        let mut c = [0.0_f32; 15];
        let mut p = [0.0_f32; 15];
        let mut d = [0.0_f32; 3];
        c.copy_from_slice(&step.cam_params[0..15]);
        p.copy_from_slice(&step.cam_params[15..30]);
        d.copy_from_slice(&step.cam_params[30..33]);
        let uniforms = MotionCamUniforms {
            c,
            p,
            d,
            jit_x: jit_u,
            jit_y: jit_v,
            rval: step.reactive_value,
            has_fp: u32::from(has_fp),
            mask_on: u32::from(reactive_active),
            rad,
            _pad0: 0,
        };
        // SAFETY: `setBytes` copies `uniforms` into the command buffer immediately.
        unsafe {
            compute.setBytes_length_atIndex(
                core::ptr::NonNull::from(&uniforms).cast(),
                core::mem::size_of_val(&uniforms),
                0,
            );
        }
    } else {
        compute.setComputePipelineState(&psos.motion_mat);
        let m = &step.reproj_matrix;
        let uniforms = MotionMatUniforms {
            row0: [m[0], m[1], m[2], m[3]],
            row1: [m[4], m[5], m[6], m[7]],
            row2: [m[8], m[9], m[10], m[11]],
            row3: [m[12], m[13], m[14], m[15]],
            jit: [jit_u, jit_v],
            rval: step.reactive_value,
            has_fp: u32::from(has_fp),
            mask_on: u32::from(reactive_active),
            rad,
            _pad0: 0,
            _pad1: 0,
        };
        // SAFETY: `setBytes` copies `uniforms` into the command buffer immediately.
        unsafe {
            compute.setBytes_length_atIndex(
                core::ptr::NonNull::from(&uniforms).cast(),
                core::mem::size_of_val(&uniforms),
                0,
            );
        }
    }

    let grid = MTLSize {
        width: iw.div_ceil(16),
        height: ih.div_ceil(16),
        depth: 1,
    };
    let tg = MTLSize {
        width: 16,
        height: 16,
        depth: 1,
    };
    compute.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
    compute.endEncoding();
    true
}

fn encode_cas_compute(
    cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    pso: &ProtocolObject<dyn MTLComputePipelineState>,
    src: &ProtocolObject<dyn MTLTexture>,
    dst: &ProtocolObject<dyn MTLTexture>,
    sharpness: f32,
) {
    let Some(compute) = cmd_buf.computeCommandEncoder() else {
        log::error!(target: LOG_TARGET, "temporal CAS: computeCommandEncoder() returned nil");
        return;
    };
    compute.setLabel(Some(&NSString::from_str("mtld3d-temporal-scene-cas")));
    compute.setComputePipelineState(pso);
    // SAFETY: `src` has ShaderRead and `dst` has ShaderWrite with matching dimensions.
    unsafe {
        compute.setTexture_atIndex(Some(src), 0);
    }
    // SAFETY: the matching output texture supports shader writes at index 1.
    unsafe {
        compute.setTexture_atIndex(Some(dst), 1);
    }
    // SAFETY: setBytes copies exactly one live float into buffer 0 before returning.
    unsafe {
        compute.setBytes_length_atIndex(
            core::ptr::NonNull::from(&sharpness).cast(),
            core::mem::size_of_val(&sharpness),
            0,
        );
    }
    let grid = MTLSize {
        width: dst.width().div_ceil(16),
        height: dst.height().div_ceil(16),
        depth: 1,
    };
    let tg = MTLSize {
        width: 16,
        height: 16,
        depth: 1,
    };
    compute.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
    compute.endEncoding();
}

fn blit_copy_texture(
    cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    src: &ProtocolObject<dyn MTLTexture>,
    dst: &ProtocolObject<dyn MTLTexture>,
) {
    let Some(blit) = cmd_buf.blitCommandEncoder() else {
        return;
    };
    blit.setLabel(Some(&NSString::from_str("mtld3d-temporal-fallback-blit")));
    let origin = MTLOrigin { x: 0, y: 0, z: 0 };
    let size = MTLSize {
        width: src.width().min(dst.width()),
        height: src.height().min(dst.height()),
        depth: 1,
    };
    // SAFETY: `size` is clamped to both textures' level-0 dimensions and formats match.
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            src, 0, 0, origin, size, dst, 0, 0, origin,
        );
    }
    blit.endEncoding();
}
