use std::sync::Arc;

use mtld3d_shared::command_header::COMMAND_HEADER_BYTES;

use super::*;
use crate::{
    encoder_data::{BeginVisibilityOp, SetViewportOp},
    visibility::VisibilityQueryCore,
};

fn first_payload<T: CommandRecord>(scratch: &mut ScratchArena) -> &T {
    let (address, length) = scratch.command_ranges().next().unwrap();
    assert!(length >= COMMAND_HEADER_BYTES as u64 + size_of::<T>() as u64);
    // SAFETY: the test retains the recorder's scratch arena and this exact initialized
    // command region. Its fixed header precedes a payload with the asserted size.
    let payload = unsafe {
        core::slice::from_raw_parts(
            (address + COMMAND_HEADER_BYTES as u64) as *const u8,
            size_of::<T>(),
        )
    };
    crate::encoder_records::borrow(payload).unwrap()
}

#[test]
fn typed_viewport_is_constructed_in_final_command_storage() {
    let mut scratch = ScratchArena::new();
    let mut recorder = FrameRecorder::new();
    recorder
        .record_typed(
            &mut scratch,
            SetViewportOp {
                x: 7,
                y: 9,
                width: 640,
                height: 480,
                min_z: 0.25,
                max_z: 0.75,
            },
        )
        .unwrap();
    let record = first_payload::<SetViewportRecord>(&mut scratch);
    assert_eq!(
        (record.x, record.y, record.width, record.height),
        (7, 9, 640, 480)
    );
    assert_eq!((record.min_z, record.max_z), (0.25, 0.75));
    assert_eq!(recorder.len(), 1);
    assert!(recorder.rejected_ops.is_empty());
}

#[test]
fn typed_query_retains_original_owner_and_captured_generation() {
    let mut scratch = ScratchArena::new();
    let mut recorder = FrameRecorder::new();
    let query = VisibilityQueryCore::new();
    let weak = Arc::downgrade(&query);
    recorder
        .record_typed(
            &mut scratch,
            BeginVisibilityOp {
                generation: 37,
                c: query,
            },
        )
        .unwrap();
    assert_eq!(first_payload::<QueryRecord>(&mut scratch).generation, 37);
    assert_eq!(recorder.queries.len(), 1);
    assert!(weak.upgrade().is_some());
    assert!(recorder.rejected_ops.is_empty());
    // SAFETY: this fixture was never published and no native reader can adopt the lease.
    unsafe { recorder.queries[0].cancel_unadopted() };
    drop(recorder);
    assert!(weak.upgrade().is_none());
}

#[test]
fn a_depth_transfer_names_a_texture_end_by_its_texture_and_level() {
    use mtld3d_shared::{
        MetalHandle,
        mtl::{PixelFormat, Swizzle, TextureCreateFlags, TextureUsage},
    };

    use crate::{
        encoder_data::{ResolveDepthSurfaceOp, TextureInfo},
        ids::TextureId,
    };

    let id = TextureId::new_unique();
    let info = TextureInfo {
        texture_id: id,
        d3d_format: mtld3d_types::D3DFMT_INTZ,
        width: 480,
        height: 360,
        depth: 1,
        levels: 2,
        pixel_format: PixelFormat::Depth32FloatStencil8,
        create_flags: TextureCreateFlags::empty(),
        swizzle: [Swizzle::Zero; 4],
        usage_flags: TextureUsage::DEPTH_STENCIL,
    };
    // SAFETY: an opaque test value nothing dereferences.
    let plane = unsafe { MetalHandle::new(0x20) };
    let mut scratch = ScratchArena::new();
    let mut recorder = FrameRecorder::new();
    recorder
        .record_typed(
            &mut scratch,
            ResolveDepthSurfaceOp {
                transfer: DepthTransfer {
                    source: StretchKind::DepthStencil(plane),
                    source_level: 0,
                    source_size: (320, 240),
                    source_logical_size: (640, 480),
                    source_format: PixelFormat::Depth32FloatStencil8,
                    source_samples: 1,
                    destination: StretchKind::Texture(info),
                    destination_level: 1,
                    destination_size: (240, 180),
                    destination_logical_size: (480, 360),
                    destination_format: PixelFormat::Depth32FloatStencil8,
                },
            },
        )
        .unwrap();
    let record = first_payload::<DepthTransferRecord>(&mut scratch);
    assert_eq!(record.source.texture_id(), None, "the plane is a handle");
    assert_eq!((record.source.kind, record.source.handle), (2, 0x20));
    assert_eq!(record.destination.texture_id(), Some(id));
    assert_eq!(record.destination.kind, 0);
    assert_eq!(record.destination.handle, 0);
    assert_eq!(
        (
            record.destination.texture.width,
            record.destination.texture.levels
        ),
        (480, 2)
    );
    assert_eq!((record.source_level, record.destination_level), (0, 1));
    assert_eq!((record.source_width, record.source_height), (320, 240));
    assert_eq!(
        (record.source_logical_width, record.source_logical_height),
        (640, 480)
    );
    assert_eq!(
        (record.destination_width, record.destination_height),
        (240, 180)
    );
    assert_eq!(
        (
            record.destination_logical_width,
            record.destination_logical_height
        ),
        (480, 360)
    );
    assert_eq!(record.reserved, 0);
    assert!(recorder.rejected_ops.is_empty());
}

#[test]
fn a_temporal_upscale_record_is_264_bytes_with_no_padding_hole() {
    use crate::encoder_records::{TemporalUpscaleRecord, borrow, write};

    // Four 64-bit texture handles, two `u32`s, then fifty-six `f32`s: 4 * 8 +
    // 2 * 4 + 56 * 4 = 264 bytes with nothing to pad, which is what lets the
    // record cross the wire as one memcpy.
    assert_eq!(size_of::<TemporalUpscaleRecord>(), 264);
    assert_eq!(align_of::<TemporalUpscaleRecord>(), 8);
    assert_eq!(core::mem::offset_of!(TemporalUpscaleRecord, flags), 32);
    assert_eq!(
        core::mem::offset_of!(TemporalUpscaleRecord, reproj_matrix),
        4 * 8 + 2 * 4 + 7 * 4
    );
    // The four handles, the two integers and the seven settings, then sixteen
    // matrix floats.
    assert_eq!(
        core::mem::offset_of!(TemporalUpscaleRecord, cam_params),
        (4 * 8 + 2 * 4 + 7 * 4) + 16 * 4
    );

    let mut cam_params = [0.0_f32; 33];
    for (index, value) in cam_params.iter_mut().enumerate() {
        *value = f32::from(u16::try_from(index).unwrap()) * 0.5;
    }
    let mut reproj_matrix = [0.0_f32; 16];
    for (index, value) in reproj_matrix.iter_mut().enumerate() {
        *value = 100.0 + f32::from(u16::try_from(index).unwrap());
    }
    let written = TemporalUpscaleRecord {
        src_color_tex: 1,
        dst_color_tex: 2,
        world_depth_tex: 3,
        fp_depth_tex: 4,
        flags: 5,
        reactive_radius: 6,
        reactive_value: 0.75,
        jitter_x: -0.25,
        jitter_y: 0.125,
        raw_jit_x: 1.5,
        raw_jit_y: -1.5,
        mv_sign: -1.0,
        cas_sharpness: 0.3,
        reproj_matrix,
        cam_params,
    };

    let mut bytes = [0_u8; 264];
    write(&mut bytes, written).unwrap();
    let read = borrow::<TemporalUpscaleRecord>(&bytes).unwrap();
    assert_eq!(
        (
            read.src_color_tex,
            read.dst_color_tex,
            read.world_depth_tex,
            read.fp_depth_tex
        ),
        (1, 2, 3, 4)
    );
    assert_eq!((read.flags, read.reactive_radius), (5, 6));
    assert_eq!((read.reactive_value, read.jitter_x), (0.75, -0.25));
    assert_eq!((read.jitter_y, read.raw_jit_x), (0.125, 1.5));
    assert_eq!((read.raw_jit_y, read.mv_sign), (-1.5, -1.0));
    assert_eq!(read.cas_sharpness, 0.3);
    assert_eq!(read.reproj_matrix, reproj_matrix);
    assert_eq!(read.cam_params, cam_params);
    // The trailing camera matrix ends exactly at the last byte: no implicit
    // padding a reader could mistake for a field.
    assert_eq!(&bytes[132..136], cam_params[0].to_le_bytes().as_slice());
    assert_eq!(&bytes[260..264], cam_params[32].to_le_bytes().as_slice());
}

#[test]
fn a_temporal_upscale_op_captures_every_field_into_one_command() {
    let mut cam_params = [0.0_f32; 33];
    cam_params[16] = 7.0;
    cam_params[32] = -3.0;
    let mut reproj_matrix = [0.0_f32; 16];
    for (index, value) in reproj_matrix.iter_mut().enumerate() {
        *value = u16::try_from(index).unwrap().into();
    }
    let mut scratch = ScratchArena::new();
    let mut recorder = FrameRecorder::new();
    recorder
        .record_typed(
            &mut scratch,
            Box::new(crate::encoder_data::TemporalUpscaleSceneOp {
                src_color_tex: 0x11,
                dst_color_tex: 0x22,
                world_depth_tex: 0x33,
                fp_depth_tex: 0x44,
                flags: 0b101,
                reactive_radius: 6,
                reactive_value: 0.8,
                jitter_x: 0.5,
                jitter_y: -0.5,
                raw_jit_x: 0.25,
                raw_jit_y: -0.25,
                mv_sign: 1.0,
                cas_sharpness: 0.0,
                reproj_matrix,
                cam_params,
            }),
        )
        .unwrap();
    let record = first_payload::<TemporalUpscaleRecord>(&mut scratch);
    assert_eq!(
        (
            record.src_color_tex,
            record.dst_color_tex,
            record.world_depth_tex,
            record.fp_depth_tex
        ),
        (0x11, 0x22, 0x33, 0x44)
    );
    assert_eq!(record.flags, 0b101);
    assert_eq!((record.reactive_radius, record.reactive_value), (6, 0.8));
    assert_eq!((record.jitter_x, record.jitter_y), (0.5, -0.5));
    assert_eq!((record.raw_jit_x, record.raw_jit_y), (0.25, -0.25));
    assert_eq!((record.mv_sign, record.cas_sharpness), (1.0, 0.0));
    assert_eq!(record.reproj_matrix[15], 15.0);
    assert_eq!((record.cam_params[16], record.cam_params[32]), (7.0, -3.0));
    assert_eq!(recorder.len(), 1);
    assert!(recorder.rejected_ops.is_empty());
}

#[test]
fn a_depth_bind_carries_the_discard_flag_the_decoder_accepts() {
    use mtld3d_shared::MetalHandle;

    use crate::{
        encoder_data::{BindDepthOp, BindDepthOpFlags},
        render_scale::RenderScale,
    };

    // SAFETY: an opaque test value nothing dereferences.
    let surface = unsafe { MetalHandle::new(0x30) };
    let flags = BindDepthOpFlags::HAS_STENCIL | BindDepthOpFlags::DISCARD;
    let mut scratch = ScratchArena::new();
    let mut recorder = FrameRecorder::new();
    recorder
        .record_typed(
            &mut scratch,
            BindDepthOp {
                binding: DepthBinding::Eager(surface, (320, 240), RenderScale::IDENTITY),
                sample_count: 1,
                flags,
            },
        )
        .unwrap();
    let record = first_payload::<BindDepthEagerRecord>(&mut scratch);
    assert_eq!(record.handle, 0x30);
    assert_eq!(record.flags, u32::from(flags.bits()));
    let decoded = u8::try_from(record.flags)
        .ok()
        .and_then(BindDepthOpFlags::from_bits)
        .expect("every bit the PE side sets is one the decoder knows");
    assert!(decoded.contains(BindDepthOpFlags::DISCARD));
    assert!(recorder.rejected_ops.is_empty());
}

#[test]
fn latched_failure_retains_typed_owner_without_publishing_command() {
    let mut scratch = ScratchArena::new();
    let mut recorder = FrameRecorder::new();
    recorder.error = Some(WireError::AllocationFailed);
    let query = VisibilityQueryCore::new();
    let weak = Arc::downgrade(&query);
    assert!(
        recorder
            .record_typed(
                &mut scratch,
                BeginVisibilityOp {
                    generation: 9,
                    c: query
                }
            )
            .is_err()
    );
    assert!(scratch.command_ranges().next().is_none());
    assert!(recorder.queries.is_empty());
    assert_eq!(recorder.rejected_ops.len(), 1);
    assert!(weak.upgrade().is_some());
    drop(recorder);
    assert!(weak.upgrade().is_none());
}
