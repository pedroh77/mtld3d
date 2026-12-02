//! The scene depth capture's own rules, which need no device.

use super::is_scene_depth_candidate;

/// A scene depth is large and shaped like the backbuffer, which rules out shadow maps.
#[test]
fn scene_depth_must_be_large_and_match_the_backbuffer_aspect() {
    // Before the first present there is no backbuffer to compare with.
    assert!(is_scene_depth_candidate(640, 480, (0, 0)));
    assert!(!is_scene_depth_candidate(319, 480, (0, 0)));
    assert!(!is_scene_depth_candidate(640, 199, (0, 0)));

    let display = (1920, 1080);
    // The scene depth at the backbuffer's size, or a 720p one.
    assert!(is_scene_depth_candidate(1920, 1080, display));
    assert!(is_scene_depth_candidate(1280, 720, display));
    // Square shadow maps on a 16:9 display are filtered out.
    assert!(!is_scene_depth_candidate(1024, 1024, display));
    assert!(!is_scene_depth_candidate(2048, 2048, display));
    // Below half the backbuffer on either axis.
    assert!(!is_scene_depth_candidate(900, 540, display));
}
