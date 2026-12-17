use super::*;

const IDENTITY: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

const EPS: f32 = 1e-6;

fn cfg(enabled: u32, scale_percent: u32) -> Mtld3dTemporalConfig {
    Mtld3dTemporalConfig {
        enabled,
        scale_percent,
        ..Mtld3dTemporalConfig::DEFAULT
    }
}

fn scene_camera(view_proj: [f32; 16], pos: [f64; 3], dir: [f32; 3]) -> Mtld3dSceneCamera {
    let mut cam = [0.0_f32; 15];
    cam[..3].copy_from_slice(&dir);
    Mtld3dSceneCamera {
        view_proj,
        pos,
        cam,
        has_vp: 1,
        has_cam: 1,
        scene_w: 640,
        scene_h: 360,
    }
}

/// A frame state with temporal upscaling on, as after a present that found a camera.
fn live_state() -> TemporalFrameState {
    let mut state = TemporalFrameState::default();
    state.flags.insert(TemporalFlags::TAA_ACTIVE);
    state.frame_index = 10;
    state
}

/// The matrix with `translation` in its last column, row-major.
fn translation(tx: f32) -> [f32; 16] {
    let mut m = IDENTITY;
    m[3] = tx;
    m
}

fn handle(raw: u64) -> MetalHandle<MTLTextureKind> {
    // SAFETY: these tests only compare handles for equality; they are never dereferenced.
    unsafe { MetalHandle::<MTLTextureKind>::new(raw) }
}

fn assert_mat_close(got: &[f64; 16], want: &[f64; 16]) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < 1e-9, "element {i}: got {g}, want {w}");
    }
}

#[test]
fn scene_only_scale_needs_enabled_a_sub_native_scale_and_metalfx() {
    let off = RenderScale::IDENTITY;
    assert_eq!(scene_only_scale(&cfg(0, 67), true), None, "disabled");
    assert_eq!(scene_only_scale(&cfg(1, 100), true), None, "native scale");
    assert_eq!(scene_only_scale(&cfg(1, 0), true), None, "no scale");
    assert_eq!(scene_only_scale(&cfg(1, 67), false), None, "no MetalFX");
    let scale = scene_only_scale(&cfg(1, 67), true).expect("scene-only mode");
    assert!(!scale.is_identity());
    assert_eq!(scale, RenderScale::from_percent(67));
    assert_ne!(scale, off);
}

#[test]
fn halton_reflects_digits_about_the_radix_point() {
    assert!((halton(0, 2)).abs() < EPS, "index 0 is 0");
    assert!((halton(1, 2) - 0.5).abs() < EPS);
    assert!((halton(2, 2) - 0.25).abs() < EPS);
    assert!((halton(3, 2) - 0.75).abs() < EPS);
    assert!((halton(4, 2) - 0.125).abs() < EPS);
    assert!((halton(1, 3) - 1.0 / 3.0).abs() < EPS);
    assert!((halton(2, 3) - 2.0 / 3.0).abs() < EPS);
    assert!(
        (halton(8, 3) - 8.0 / 9.0).abs() < EPS,
        "two digits in base 3"
    );
}

#[test]
fn halton_stays_in_the_unit_interval() {
    for index in 0..512 {
        for base in [2, 3, 5] {
            let v = halton(index, base);
            assert!((0.0..1.0).contains(&v), "halton({index}, {base}) = {v}");
        }
    }
}

#[test]
#[should_panic(expected = "a Halton base is at least 2")]
fn halton_rejects_base_one() {
    let _ = halton(1, 1);
}

#[test]
fn halton_jitter_is_the_halton_2_3_offset_of_the_frame_in_the_cycle() {
    let (x, y) = halton_jitter(0);
    assert!((x - 0.0).abs() < EPS, "k = 1 in base 2 is one half");
    assert!(
        (y - (1.0 / 3.0 - 0.5)).abs() < EPS,
        "k = 1 in base 3 is a third"
    );
    let (x, y) = halton_jitter(7);
    assert!(
        (x - (0.0625 - 0.5)).abs() < EPS,
        "k = 8 in base 2 reverses to 0.0001"
    );
    assert!((y - (8.0 / 9.0 - 0.5)).abs() < EPS, "k = 8 in base 3");
}

#[test]
fn halton_jitter_repeats_every_eight_frames_and_covers_eight_offsets() {
    for frame in 0..24 {
        assert_eq!(halton_jitter(frame), halton_jitter(frame + 8));
    }
    let mut seen: Vec<(u32, u32)> = (0..8)
        .map(|frame| {
            let (x, y) = halton_jitter(frame);
            assert!((-0.5..0.5).contains(&x) && (-0.5..0.5).contains(&y));
            (x.to_bits(), y.to_bits())
        })
        .collect();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), 8, "eight distinct offsets per cycle");
}

#[test]
fn mul4_of_identity_is_the_other_operand() {
    let a: [f64; 16] =
        core::array::from_fn(|i| f64::from(u8::try_from(i).expect("index")).mul_add(0.5, -3.0));
    let id: [f64; 16] = core::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
    assert_mat_close(&mul4_f64(&a, &id), &a);
    assert_mat_close(&mul4_f64(&id, &a), &a);
}

#[test]
fn mul4_is_row_major() {
    // A translation by (2, 3, 4) composed with one by (10, 20, 30) adds the offsets.
    let t1 = [
        1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 3.0, 0.0, 0.0, 1.0, 4.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let t2 = [
        1.0, 0.0, 0.0, 10.0, 0.0, 1.0, 0.0, 20.0, 0.0, 0.0, 1.0, 30.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let p = mul4_f64(&t1, &t2);
    assert_mat_close(
        &p,
        &[
            1.0, 0.0, 0.0, 12.0, 0.0, 1.0, 0.0, 23.0, 0.0, 0.0, 1.0, 34.0, 0.0, 0.0, 0.0, 1.0,
        ],
    );
}

#[test]
fn inverse4_of_identity_is_identity() {
    let id: [f64; 16] = core::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
    assert_mat_close(&inverse4_f64(&id).expect("identity inverts"), &id);
}

#[test]
fn inverse4_times_matrix_is_identity_for_a_general_matrix() {
    let m: [f64; 16] = [
        2.0, -1.0, 0.5, 3.0, //
        0.0, 4.0, -2.0, 1.0, //
        1.5, 0.0, 3.0, -0.5, //
        0.25, 2.0, 0.0, 5.0,
    ];
    let inv = inverse4_f64(&m).expect("a general matrix inverts");
    let id: [f64; 16] = core::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
    assert_mat_close(&mul4_f64(&m, &inv), &id);
    assert_mat_close(&mul4_f64(&inv, &m), &id);
}

#[test]
fn inverse4_of_a_projection_like_matrix_round_trips() {
    // A perspective projection: the last row carries -1 in the w column.
    let (n, f) = (0.1_f64, 1000.0_f64);
    let proj = [
        1.5,
        0.0,
        0.0,
        0.0, //
        0.0,
        2.0,
        0.0,
        0.0, //
        0.0,
        0.0,
        f / (f - n),
        -n * f / (f - n), //
        0.0,
        0.0,
        1.0,
        0.0,
    ];
    let inv = inverse4_f64(&proj).expect("projection inverts");
    let id: [f64; 16] = core::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
    assert_mat_close(&mul4_f64(&proj, &inv), &id);
}

#[test]
fn inverse4_rejects_singular_and_non_finite_matrices() {
    let zero_row = [
        1.0, 2.0, 3.0, 4.0, //
        0.0, 0.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    assert!(inverse4_f64(&zero_row).is_none(), "a zero row is singular");
    let mut nan = [0.0_f64; 16];
    nan[0] = f64::NAN;
    assert!(inverse4_f64(&nan).is_none(), "a NaN pivot is rejected");
    assert!(
        inverse4_f64(&[0.0; 16]).is_none(),
        "the zero matrix is singular"
    );
}

#[test]
fn matrix_camera_cut_fires_when_the_screen_centre_leaves_the_screen() {
    let id: [f64; 16] = core::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
    assert!(!matrix_camera_cut(&id), "no motion");
    let mut small = id;
    small[3] = 0.2;
    assert!(
        !matrix_camera_cut(&small),
        "ordinary walking stays on screen"
    );
    let mut far = id;
    far[3] = 1000.0;
    assert!(
        matrix_camera_cut(&far),
        "a jump moves the centre off screen"
    );
    let degenerate = [0.0_f64; 16];
    assert!(matrix_camera_cut(&degenerate), "no w term is a cut");
}

#[test]
fn reactive_mask_needs_every_condition_and_no_game_stencil() {
    let all = ReactiveInputs::TAA
        | ReactiveInputs::ENABLED
        | ReactiveInputs::RT0_SCALED
        | ReactiveInputs::DS_SCALED
        | ReactiveInputs::DS_STENCIL
        | ReactiveInputs::HAS_BONES;
    assert!(reactive_mask_wanted(all));
    assert!(!reactive_mask_wanted(all | ReactiveInputs::GAME_STENCIL));
    for bit in [
        ReactiveInputs::TAA,
        ReactiveInputs::ENABLED,
        ReactiveInputs::RT0_SCALED,
        ReactiveInputs::DS_SCALED,
        ReactiveInputs::DS_STENCIL,
        ReactiveInputs::HAS_BONES,
    ] {
        assert!(
            !reactive_mask_wanted(all - bit),
            "missing {bit:?} disables it"
        );
    }
    assert!(
        reactive_mask_wanted(all | ReactiveInputs::CLEAR_DEPTH),
        "clear bits do not gate a draw"
    );
}

#[test]
fn reactive_clear_resets_stencil_when_the_game_leaves_it_alone() {
    let clear = ReactiveInputs::TAA
        | ReactiveInputs::ENABLED
        | ReactiveInputs::DS_SCALED
        | ReactiveInputs::DS_STENCIL
        | ReactiveInputs::CLEAR_DEPTH;
    assert!(reactive_clears_stencil(clear));
    assert!(
        !reactive_clears_stencil(clear | ReactiveInputs::CLEAR_STENCIL),
        "the game clears it"
    );
    assert!(
        !reactive_clears_stencil(clear | ReactiveInputs::GAME_STENCIL),
        "the game uses it"
    );
    assert!(!reactive_clears_stencil(
        clear - ReactiveInputs::CLEAR_DEPTH
    ));
    assert!(!reactive_clears_stencil(clear - ReactiveInputs::DS_STENCIL));
    assert!(!reactive_clears_stencil(clear - ReactiveInputs::ENABLED));
}

#[test]
fn temporal_draw_compares_bit_patterns() {
    assert_eq!(TemporalDraw::IDLE, TemporalDraw::new((0.0, 0.0), 0.0));
    assert_eq!(
        TemporalDraw::new((0.25, -0.25), -0.9),
        TemporalDraw::new((0.25, -0.25), -0.9)
    );
    assert_ne!(TemporalDraw::new((0.25, 0.0), 0.0), TemporalDraw::IDLE);
    assert_ne!(TemporalDraw::new((0.0, 0.0), -0.9), TemporalDraw::IDLE);
    let neg_zero = TemporalDraw::new((-0.0, 0.0), 0.0);
    assert!(
        neg_zero != TemporalDraw::IDLE,
        "bit patterns differ for -0.0"
    );
}

#[test]
fn advance_moves_the_frame_counter_and_clears_the_per_frame_state() {
    let mut state = live_state();
    state.note_scaled_draw(handle(7), (640, 360), true);
    state.set_reactive_mask(true);
    state.flags.insert(TemporalFlags::UPSCALED_THIS_FRAME);
    state.advance(&cfg(1, 67), true);
    assert_eq!(state.frame_index(), 11);
    assert!(state.taa_active());
    assert!(!state.drew_scaled_scene());
    assert!(!state.reactive_mask());
    assert!(state.scene_depth().is_none());
    assert_eq!(state.scene_depth_size(), (0, 0));
    assert!(!state.scene_depth_has_stencil());
    assert!(!state.flags.contains(TemporalFlags::UPSCALED_THIS_FRAME));
    assert_eq!(state.jitter(), halton_jitter(11));
}

#[test]
fn advance_without_temporal_upscaling_has_no_jitter() {
    let mut state = live_state();
    state.advance(&cfg(0, 67), false);
    assert_eq!(state.frame_index(), 11);
    assert!(!state.taa_active());
    assert_eq!(state.jitter(), (0.0, 0.0));
}

#[test]
fn advance_keeps_the_world_snapshot_until_the_next_clear_checks_its_frame() {
    let mut state = live_state();
    let texture = WorldDepthTexture::new(handle(9), (640, 360), PixelFormat::Depth32Float);
    state.note_world_snapshot(texture, None);
    assert!(state.world_depth_taken_this_frame());
    state.advance(&cfg(1, 67), true);
    assert!(
        !state.world_depth_taken_this_frame(),
        "a new frame has not copied yet"
    );
    assert!(
        state.world_depth().is_some(),
        "the texture is kept for reuse"
    );
}

#[test]
fn world_depth_wants_a_first_person_clear_of_the_scaled_scene() {
    let scene = handle(3);
    let mut state = live_state();
    assert!(
        !state.wants_world_depth(true, false, scene),
        "the scene did not draw"
    );
    state.note_scaled_draw(scene, (640, 360), false);
    assert!(state.wants_world_depth(true, false, scene));
    assert!(
        !state.wants_world_depth(false, false, scene),
        "depth not cleared"
    );
    assert!(
        !state.wants_world_depth(true, true, scene),
        "colour cleared too"
    );
    assert!(
        !state.wants_world_depth(true, false, handle(4)),
        "another depth surface"
    );
    state.note_world_snapshot(
        WorldDepthTexture::new(handle(9), (640, 360), PixelFormat::Depth32Float),
        None,
    );
    assert!(
        !state.wants_world_depth(true, false, scene),
        "already copied this frame"
    );
}

#[test]
fn world_depth_is_not_wanted_when_temporal_upscaling_is_off() {
    let scene = handle(3);
    let mut state = TemporalFrameState::default();
    state.note_scaled_draw(scene, (640, 360), false);
    assert!(!state.wants_world_depth(true, false, scene));
}

#[test]
fn upscale_params_are_spatial_when_temporal_is_off() {
    let mut state = TemporalFrameState::default();
    state.flags.insert(TemporalFlags::HAVE_PREV);
    let params = state.build_temporal_upscale_params(
        &cfg(1, 67),
        Some(scene_camera(IDENTITY, [0.0; 3], [0.0, 0.0, 1.0])),
        false,
    );
    assert!(
        params.flags().is_empty(),
        "no temporal, no reset flag either"
    );
    assert_mat_close(params.reproj_matrix(), &SCENE_REPROJECTION_IDENTITY);
    assert_eq!(params.jitter(), (0.0, 0.0));
    assert!(
        !state.flags.contains(TemporalFlags::HAVE_PREV),
        "the history is dropped"
    );
}

#[test]
fn upscale_params_are_spatial_without_a_camera_matrix() {
    let mut state = live_state();
    let mut cam = scene_camera(IDENTITY, [0.0; 3], [0.0, 0.0, 1.0]);
    cam.has_vp = 0;
    let params = state.build_temporal_upscale_params(&cfg(1, 67), Some(cam), false);
    assert!(params.flags().is_empty());
    assert!(!state.flags.contains(TemporalFlags::HAVE_PREV));
}

#[test]
fn the_first_upscaled_frame_resets_and_later_static_frames_reproject_to_identity() {
    let mut state = live_state();
    let c = cfg(1, 67);
    let cam = scene_camera(IDENTITY, [0.0; 3], [0.0, 0.0, 1.0]);
    let first = state.build_temporal_upscale_params(&c, Some(cam), false);
    assert!(
        first.flags().contains(UpscaleFlags::RESET),
        "no history yet"
    );
    assert!(first.flags().contains(UpscaleFlags::USE_TEMPORAL));
    assert!(!first.flags().contains(UpscaleFlags::USE_CAM_MOTION));

    state.frame_index += 1;
    let second = state.build_temporal_upscale_params(&c, Some(cam), false);
    assert!(!second.flags().contains(UpscaleFlags::RESET));
    assert_mat_close(second.reproj_matrix(), &SCENE_REPROJECTION_IDENTITY);
    assert!(
        second.flags().contains(UpscaleFlags::USE_CAM_MOTION),
        "history camera exists"
    );
    assert!(state.flags.contains(TemporalFlags::UPSCALED_THIS_FRAME));
}

#[test]
fn a_skipped_frame_resets_the_history() {
    let mut state = live_state();
    let c = cfg(1, 67);
    let cam = scene_camera(IDENTITY, [0.0; 3], [0.0, 0.0, 1.0]);
    state.build_temporal_upscale_params(&c, Some(cam), false);
    state.frame_index += 2;
    let params = state.build_temporal_upscale_params(&c, Some(cam), false);
    assert!(params.flags().contains(UpscaleFlags::RESET));
}

#[test]
fn a_singular_camera_matrix_resets_and_drops_the_history() {
    let mut state = live_state();
    let c = cfg(1, 67);
    let cam = scene_camera(IDENTITY, [0.0; 3], [0.0, 0.0, 1.0]);
    state.build_temporal_upscale_params(&c, Some(cam), false);
    state.frame_index += 1;
    let singular = scene_camera([0.0; 16], [0.0; 3], [0.0, 0.0, 1.0]);
    let params = state.build_temporal_upscale_params(&c, Some(singular), false);
    assert!(params.flags().contains(UpscaleFlags::RESET));
    assert_mat_close(params.reproj_matrix(), &SCENE_REPROJECTION_IDENTITY);
    assert!(
        !state.flags.contains(TemporalFlags::HAVE_PREV),
        "no history from a singular matrix"
    );
    state.frame_index += 1;
    let next = state.build_temporal_upscale_params(
        &c,
        Some(scene_camera(IDENTITY, [0.0; 3], [0.0, 0.0, 1.0])),
        false,
    );
    assert!(
        next.flags().contains(UpscaleFlags::RESET),
        "the next frame starts over"
    );
}

#[test]
fn a_camera_that_moves_across_the_scene_gives_a_reprojection_without_reset() {
    let mut state = live_state();
    let c = cfg(1, 67);
    let first = scene_camera(IDENTITY, [0.0; 3], [0.0, 0.0, 1.0]);
    state.build_temporal_upscale_params(&c, Some(first), false);
    state.frame_index += 1;
    // A small translation: the previous clip space lands a little off the current one.
    let mut moved_vp = IDENTITY;
    moved_vp[3] = 0.1;
    let moved = scene_camera(moved_vp, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let params = state.build_temporal_upscale_params(&c, Some(moved), false);
    assert!(
        !params.flags().contains(UpscaleFlags::RESET),
        "walking is not a cut"
    );
    assert!(params.flags().contains(UpscaleFlags::USE_CAM_MOTION));
    let cam = params.cam_params();
    assert!(
        (cam[30] - 1.0).abs() < 1e-12,
        "offset from the previous position"
    );
    assert!(cam[31].abs() < 1e-12 && cam[32].abs() < 1e-12);
    assert!(
        (cam[0] - 0.0).abs() < 1e-12 && (cam[2] - 1.0).abs() < 1e-12,
        "current direction"
    );
    assert!((cam[15 + 2] - 1.0).abs() < 1e-12, "previous direction");
}

#[test]
fn a_camera_jump_of_more_than_150_units_resets() {
    let mut state = live_state();
    let c = cfg(1, 67);
    state.build_temporal_upscale_params(
        &c,
        Some(scene_camera(IDENTITY, [0.0; 3], [0.0, 0.0, 1.0])),
        false,
    );
    state.frame_index += 1;
    let jump = scene_camera(IDENTITY, [150.5, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let params = state.build_temporal_upscale_params(&c, Some(jump), false);
    assert!(
        params.flags().contains(UpscaleFlags::RESET),
        "150.5 units is past the limit"
    );
    assert!(!params.flags().contains(UpscaleFlags::USE_CAM_MOTION));
}

#[test]
fn a_camera_that_moves_exactly_150_units_does_not_reset() {
    let mut state = live_state();
    let c = cfg(1, 67);
    state.build_temporal_upscale_params(
        &c,
        Some(scene_camera(IDENTITY, [0.0; 3], [0.0, 0.0, 1.0])),
        false,
    );
    state.frame_index += 1;
    let edge = scene_camera(IDENTITY, [150.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let params = state.build_temporal_upscale_params(&c, Some(edge), false);
    assert!(!params.flags().contains(UpscaleFlags::RESET));
}

#[test]
fn a_camera_turn_past_the_cosine_limit_resets() {
    let mut state = live_state();
    let c = cfg(1, 67);
    state.build_temporal_upscale_params(
        &c,
        Some(scene_camera(IDENTITY, [0.0; 3], [0.0, 0.0, 1.0])),
        false,
    );
    state.frame_index += 1;
    // cos(46 degrees) < 0.7: a turn past the limit.
    let turned = scene_camera(IDENTITY, [0.0; 3], [0.0, 0.7193, 0.6947]);
    let params = state.build_temporal_upscale_params(&c, Some(turned), false);
    assert!(
        params.flags().contains(UpscaleFlags::RESET),
        "a 46 degree turn is a cut"
    );
}

#[test]
fn without_a_camera_position_a_matrix_jump_resets() {
    let mut state = live_state();
    let c = cfg(1, 67);
    let mut cam = scene_camera(IDENTITY, [0.0; 3], [0.0, 0.0, 1.0]);
    cam.has_cam = 0;
    state.build_temporal_upscale_params(&c, Some(cam), false);
    state.frame_index += 1;
    let mut jump = scene_camera(translation(1000.0), [0.0; 3], [0.0, 0.0, 1.0]);
    jump.has_cam = 0;
    let params = state.build_temporal_upscale_params(&c, Some(jump), false);
    assert!(params.flags().contains(UpscaleFlags::RESET));
    assert!(
        !state.flags.contains(TemporalFlags::HAVE_PREV_CAM),
        "no camera, no camera history"
    );
}

#[test]
fn a_first_person_frame_uses_the_camera_of_its_world_snapshot() {
    let mut state = live_state();
    let c = cfg(1, 67);
    let world = scene_camera(IDENTITY, [5.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    state.note_world_snapshot(
        WorldDepthTexture::new(handle(9), (640, 360), PixelFormat::Depth32Float),
        Some(world),
    );
    // The camera the game reports now is elsewhere; the fp frame ignores it.
    let now = scene_camera(translation(9.0), [900.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let params = state.build_temporal_upscale_params(&c, Some(now), true);
    assert_mat_close(params.reproj_matrix(), &SCENE_REPROJECTION_IDENTITY);
    assert!(
        params.flags().contains(UpscaleFlags::RESET),
        "no history before this frame"
    );
    assert_eq!(
        state.prev_pos,
        [5.0, 0.0, 0.0],
        "the snapshot's position is the history"
    );
}

#[test]
fn the_jitter_handed_to_the_upscaler_carries_the_configured_sign() {
    let mut state = live_state();
    state.advance(&cfg(1, 67), true);
    let (jx, jy) = state.jitter();
    let mut c = cfg(1, 67);
    c.jitter_sign_x = -1.0;
    c.jitter_sign_y = 2.0;
    c.mv_sign = -1.0;
    let params = state.build_temporal_upscale_params(
        &c,
        Some(scene_camera(IDENTITY, [0.0; 3], [0.0, 0.0, 1.0])),
        false,
    );
    assert_eq!(params.jitter(), (-jx, 2.0 * jy));
    assert!((params.mv_sign() + 1.0).abs() < EPS);
}
