"""CLI verification and end-to-end self-test for AutoFancam Studio Phase 1 Core."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from core.color_grade import (
    ColorGradeParams,
    apply_grade,
    pick_white_balance,
)
from core.env_check import (
    find_ffmpeg,
    get_environment_report,
    print_environment_report,
    probe_export_capabilities,
)
from core.exporter import (
    QUICK_EXPORT_PRESETS,
    AutoMatchStrategy,
    CQTier,
    ExportCodec,
    ExportConfig,
    ExportPreset,
    GPUFrameRenderer,
    RateControlMode,
    VideoExporter,
    compute_auto_match_bitrate_mbps,
    estimate_export_size,
    is_audio_copy_compatible,
    resolve_audio_args,
)
from core.reid import AppearanceReIDExtractor
from core.sampler import (
    IdentityBank,
    PersonDetection,
    YOLOPersonDetector,
    extract_keyframes,
    save_contact_sheet,
)
from core.tracker import (
    DualLockTracker,
    FaceEmbeddingExtractor,
    TrackerConfig,
    resolve_detect_stride,
)
from core.transform import (
    ANCHOR_BBOX_CENTER,
    ANCHOR_SMART_CORE,
    ASPECT_PRESETS,
    STABILIZATION_FOLLOWING,
    STABILIZATION_LOCKED,
    TrajectoryStabilizationConfig,
    TransformParams,
    apply_stabilization_to_track,
    compute_clamped_affine,
    solve_stabilized_trajectory,
    transform_frame,
)
from core.video_io import ColorMetadata, FFmpegProxyReader, VideoMetadata, VideoReader
from core.watermark import WatermarkConfig, WatermarkRenderer
from ui.preset_io import StudioPreset


# ---------------------------------------------------------------------------
# Synthetic Test Helpers (used only by --self-test)
# ---------------------------------------------------------------------------


def _draw_synthetic_dancer(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    h: int,
    w: int,
    torso_bgr: tuple[int, int, int],
    legs_bgr: tuple[int, int, int],
    head_bgr: tuple[int, int, int],
) -> tuple[float, float, float, float]:
    """Draw a distinctive 3-part dancer silhouette and return its (x1, y1, x2, y2) bbox."""
    x1 = cx - w * 0.5
    y1 = cy - h * 0.5
    x2 = cx + w * 0.5
    y2 = cy + h * 0.5

    ix1, iy1, ix2, iy2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    # Head
    head_r = max(8, int(round(w * 0.24)))
    cv2.circle(canvas, (int(round(cx)), iy1 + head_r + 4), head_r, head_bgr, -1)
    # Torso
    ty1 = iy1 + int(round(h * 0.20))
    ty2 = iy1 + int(round(h * 0.58))
    cv2.rectangle(canvas, (ix1 + 6, ty1), (ix2 - 6, ty2), torso_bgr, -1)
    # Belt/stripe accent
    by1 = iy1 + int(round(h * 0.52))
    cv2.rectangle(canvas, (ix1 + 6, by1), (ix2 - 6, ty2), (240, 220, 80), -1)
    # Legs
    ly1 = ty2
    ly2 = iy2
    mid_x = int(round(cx))
    cv2.rectangle(canvas, (ix1 + 10, ly1), (mid_x - 4, ly2), legs_bgr, -1)
    cv2.rectangle(canvas, (mid_x + 4, ly1), (ix2 - 10, ly2), legs_bgr, -1)
    return (x1, y1, x2, y2)


def _scene_positions(t: float) -> tuple[tuple[float, float], tuple[float, float] | None, bool]:
    """Return (target_xy, distractor_xy, is_occluded) at timestamp t in [0, 4.0]."""
    # Target dancer A moves smoothly from x=520 to x=1400 with subtle vertical sway
    ax = 520.0 + (1400.0 - 520.0) * (t / 4.0)
    ay = 560.0 + 18.0 * math.sin(2.0 * math.pi * t * 1.2)

    # Distractor dancer B crosses right in front of A between t=1.4s and t=2.5s
    if 1.1 <= t <= 2.8:
        bx = ax + (t - 1.95) * -520.0
        by = ay + 6.0
        occluded = abs(bx - ax) < 70.0  # t ~ [1.81, 2.09]
        return (ax, ay), (bx, by), occluded
    return (ax, ay), None, False


def _generate_synthetic_video(out_path: Path, ffmpeg_path: str) -> Path:
    """Create a 1920x1080 30fps 4.0s Rec.709 test video with real 440Hz AAC stereo audio."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h, fps, duration = 1920, 1080, 30, 4.0
    total_frames = int(fps * duration)

    cmd = [
        ffmpeg_path,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:duration={duration}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "16",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ac",
        "2",
        "-shortest",
        str(out_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    # Precompute textured gradient background so rotated corners are visibly colorful
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[:, :, 0] = (50 + (xx * 130 // w)).astype(np.uint8)
    bg[:, :, 1] = (45 + (yy * 110 // h)).astype(np.uint8)
    bg[:, :, 2] = (70 + ((w - xx) * 110 // w)).astype(np.uint8)
    # Stage floor band + subtle grid
    bg[740:, :] = (55, 50, 75)
    for gx in range(0, w, 160):
        cv2.line(bg, (gx, 0), (gx, h), (95, 95, 115), 2)

    for idx in range(total_frames):
        t = idx / float(fps)
        frame = bg.copy()
        (ax, ay), distractor, occluded = _scene_positions(t)

        # Draw target dancer A (crimson torso, navy legs) unless fully occluded behind B
        if not occluded:
            _draw_synthetic_dancer(
                frame,
                ax,
                ay,
                h=420,
                w=130,
                torso_bgr=(45, 35, 220),
                legs_bgr=(150, 60, 40),
                head_bgr=(175, 200, 235),
            )

        # Draw crossing distractor dancer B (bright cyan torso, pale gray legs)
        if distractor is not None:
            bx, by = distractor
            _draw_synthetic_dancer(
                frame,
                bx,
                by,
                h=430,
                w=140,
                torso_bgr=(230, 210, 40),
                legs_bgr=(210, 210, 210),
                head_bgr=(160, 185, 215),
            )

        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to generate synthetic test video: {err.decode('utf-8', 'replace')}")
    return out_path


class _SyntheticSceneDetector:
    """Deterministic detector matching the synthetic 2-dancer scene (used in --self-test)."""

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf: float | None = None,
        scale_to: tuple[int, int] | None = None,
    ) -> list[PersonDetection]:
        # Identify target vs distractor blobs via color thresholding in frame_bgr
        h_in, w_in = frame_bgr.shape[:2]
        sx = (scale_to[0] / float(w_in)) if scale_to else 1.0
        sy = (scale_to[1] / float(h_in)) if scale_to else 1.0

        dets: list[PersonDetection] = []
        # Target torso: high R, low B/G; Distractor torso: high B/G, low R
        b = frame_bgr[:, :, 0].astype(np.int16)
        g = frame_bgr[:, :, 1].astype(np.int16)
        r = frame_bgr[:, :, 2].astype(np.int16)

        masks = [
            (r > 195) & (b < 80) & (g < 80),       # Target A
            (b > 190) & (g > 175) & (r < 85),      # Distractor B
        ]
        raw_boxes: list[tuple[float, float, float, float]] = []
        for mask in masks:
            ys, xs = np.where(mask)
            if len(xs) < 100:
                continue
            tx1, tx2 = float(xs.min()), float(xs.max())
            ty1, ty2 = float(ys.min()), float(ys.max())
            tw = tx2 - tx1
            th = ty2 - ty1
            # Expand torso box to full-body height
            bx1 = max(0.0, tx1 - tw * 0.1) * sx
            bx2 = min(float(w_in), tx2 + tw * 0.1) * sx
            by1 = max(0.0, ty1 - th * 0.55) * sy
            by2 = min(float(h_in), ty2 + th * 1.15) * sy
            raw_boxes.append((bx1, by1, bx2, by2))

        raw_boxes.sort(key=lambda box: box[0])
        for idx, box in enumerate(raw_boxes):
            area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            dets.append(PersonDetection(det_id=idx, bbox=box, confidence=0.95, area=area))
        return dets


def _create_test_png_logo(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (240, 240), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((16, 16, 224, 224), fill=(255, 70, 130, 220), outline=(255, 255, 255, 255), width=8)
    draw.polygon([(95, 75), (95, 165), (170, 120)], fill=(255, 255, 255, 245))
    img.save(str(path))
    return path


# ---------------------------------------------------------------------------
# Self-Test Suite
# ---------------------------------------------------------------------------


def run_phase1_stabilization_tests() -> None:
    """Verify Phase 1 Stationary Lock, Smart Core Anchor, Y-Damping, and v1 parity."""
    print("\n[Phase 1] Running Stationary Lock, Smart Core, Y-Damping & v1 parity tests...")
    src_w, src_h, fps = 1920, 1080, 30.0
    tp = TransformParams.from_aspect("9:16", zoom=1.0, rotation_deg=0.0, headroom_y=0.08)

    # 1) Legacy v1 StudioPreset backward compatibility & round-trip
    legacy_v1_dict = {
        "aspect_ratio": "9:16",
        "output_width": 1080,
        "output_height": 1920,
        "zoom": 1.25,
        "rotation_deg": -2.5,
        "headroom_x": 0.02,
        "headroom_y": 0.10,
        "one_euro_min_cutoff": 0.55,
        "deadzone_ratio": 0.02,
        "color": {"exposure": 0.15},
        "watermark": {"enabled": False},
        "export_preset": ExportPreset.HEVC_NEAR_LOSSLESS.value,
    }
    p_v1 = StudioPreset.from_dict(legacy_v1_dict)
    assert p_v1.stationary_lock_enabled is False
    assert p_v1.vertical_lock_enabled is False
    assert abs(p_v1.stationary_deadzone_width - 0.10) < 1e-6
    assert p_v1.anchor_mode == ANCHOR_SMART_CORE
    assert abs(p_v1.zoom - 1.25) < 1e-6 and abs(p_v1.headroom_y - 0.10) < 1e-6

    p_v2 = StudioPreset(
        stationary_lock_enabled=True,
        stationary_deadzone_width=0.14,
        anchor_mode=ANCHOR_BBOX_CENTER,
        vertical_lock_enabled=True,
    )
    p_v2_rt = StudioPreset.from_dict(p_v2.to_dict())
    assert p_v2_rt.stationary_lock_enabled is True
    assert abs(p_v2_rt.stationary_deadzone_width - 0.14) < 1e-6
    assert p_v2_rt.anchor_mode == ANCHOR_BBOX_CENTER
    assert p_v2_rt.vertical_lock_enabled is True

    # 2) Disabled switches => exact bit-for-bit v1 parity (0.0 error)
    n_seq = 180
    pts_seq = [i / fps for i in range(n_seq)]
    raw_seq: list[tuple[float, float]] = []
    smooth_seq: list[tuple[float, float]] = []
    bboxes_seq: list[tuple[float, float, float, float] | None] = []
    for i in range(n_seq):
        t = pts_seq[i]
        if i < 60:
            x = 800.0 + 16.0 * math.sin(2.0 * math.pi * 1.5 * t)
        elif i < 105:
            frac = (i - 60) / 45.0
            x = 800.0 + 450.0 * frac
        else:
            x = 1250.0 + 15.0 * math.sin(2.0 * math.pi * 1.8 * t)
        y = 540.0 + 10.0 * math.sin(2.0 * math.pi * 1.0 * t)
        raw_seq.append((x, y))
        smooth_seq.append((x + 1.5, y - 0.5))
        bboxes_seq.append((x - 60.0, y - 200.0, x + 60.0, y + 200.0))

    off_res = solve_stabilized_trajectory(
        raw_centers=raw_seq,
        smoothed_centers=smooth_seq,
        bboxes=bboxes_seq,
        pts=pts_seq,
        src_w=src_w,
        src_h=src_h,
        params=tp,
        config=TrajectoryStabilizationConfig(stationary_lock=False, vertical_lock=False),
        fps=fps,
    )
    max_off_diff = max(
        max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(off_res.centers, smooth_seq)
    )
    assert max_off_diff == 0.0, f"Expected exact v1 parity when OFF, got diff={max_off_diff}"

    # 3) Stationary Lock ON: tripod lock during sway, FOLLOWING during travel, smooth S-curve
    on_cfg = TrajectoryStabilizationConfig(
        stationary_lock=True,
        deadzone_width_ratio=0.10,
        anchor_mode=ANCHOR_SMART_CORE,
        vertical_lock=False,
    )
    on_res = solve_stabilized_trajectory(
        raw_centers=raw_seq,
        smoothed_centers=smooth_seq,
        bboxes=bboxes_seq,
        pts=pts_seq,
        src_w=src_w,
        src_h=src_h,
        params=tp,
        config=on_cfg,
        fps=fps,
    )
    assert len(on_res.states) == n_seq
    assert all(s == STABILIZATION_LOCKED for s in on_res.states[15:45]), (
        f"Expected initial stationary segment LOCKED, got {set(on_res.states[15:45])}"
    )
    assert all(s == STABILIZATION_FOLLOWING for s in on_res.states[72:95]), (
        f"Expected travel segment FOLLOWING, got {set(on_res.states[72:95])}"
    )
    assert all(s == STABILIZATION_LOCKED for s in on_res.states[125:165]), (
        f"Expected final stationary segment LOCKED, got {set(on_res.states[125:165])}"
    )
    lock1_xs = np.array([on_res.centers[i][0] for i in range(15, 45)])
    lock2_xs = np.array([on_res.centers[i][0] for i in range(125, 165)])
    assert float(lock1_xs.std()) < 1e-6 and abs(float(lock1_xs.mean()) - 800.0) < 12.0, (
        f"First locked segment not steady: mean={lock1_xs.mean():.2f}, std={lock1_xs.std():.4f}"
    )
    assert float(lock2_xs.std()) < 1e-6 and abs(float(lock2_xs.mean()) - 1250.0) < 12.0, (
        f"Second locked segment not steady: mean={lock2_xs.mean():.2f}, std={lock2_xs.std():.4f}"
    )
    # Check smooth S-curve (no sudden single-frame jump > 35px)
    xs_all = np.array([c[0] for c in on_res.centers])
    max_step = float(np.max(np.abs(np.diff(xs_all))))
    assert max_step < 35.0, f"Discontinuous jump detected in S-curve transition: max_step={max_step:.2f}px"
    # Vertical lock OFF => Y stays strictly equal to v1 smoothed_center Y
    max_y_diff = max(abs(on_res.centers[i][1] - smooth_seq[i][1]) for i in range(n_seq))
    assert max_y_diff == 0.0, f"Y axis altered while vertical_lock=False: diff={max_y_diff}"

    # 4) 10% safety boundary immediate unlock when subject sprints toward crop edge
    n_edge = 120
    pts_edge = [i / fps for i in range(n_edge)]
    raw_edge: list[tuple[float, float]] = []
    bb_edge: list[tuple[float, float, float, float] | None] = []
    for i in range(n_edge):
        if i < 55:
            x = 960.0 + 8.0 * math.sin(i * 0.3)
        elif i < 70:
            x = 960.0 + (i - 55) * 26.0  # Rapid dash +390px right
        else:
            x = 1350.0 + 6.0 * math.sin(i * 0.3)
        raw_edge.append((x, 540.0))
        bb_edge.append((x - 55.0, 340.0, x + 55.0, 740.0))

    edge_res = solve_stabilized_trajectory(
        raw_centers=raw_edge,
        smoothed_centers=raw_edge,
        bboxes=bb_edge,
        pts=pts_edge,
        src_w=src_w,
        src_h=src_h,
        params=tp,
        config=TrajectoryStabilizationConfig(stationary_lock=True, deadzone_width_ratio=0.14),
        fps=fps,
    )
    assert all(s == STABILIZATION_LOCKED for s in edge_res.states[10:40])
    assert any(s == STABILIZATION_FOLLOWING for s in edge_res.states[55:75]), (
        "Expected immediate unlock into FOLLOWING during sprint toward edge"
    )
    # Verify subject anchor never enters outer 10% crop margin on any frame
    safe_limit = 0.40 * edge_res.crop_width + 1.0
    for i in range(n_edge):
        _, info = compute_clamped_affine(src_w, src_h, edge_res.centers[i], tp)
        dist = abs(edge_res.anchor_centers[i][0] - info["clamped_cx"])
        assert dist <= safe_limit, (
            f"Safety boundary breached at frame {i}: dist={dist:.1f}px > {safe_limit:.1f}px"
        )

    # 5) Smart Core (Anti-Arm-Sway) vs Standard BBox Center
    n_arm = 90
    pts_arm = [i / fps for i in range(n_arm)]
    raw_arm: list[tuple[float, float]] = []
    bb_arm: list[tuple[float, float, float, float] | None] = []
    for i in range(n_arm):
        if 35 <= i <= 50:
            # Right arm extends +120px right -> bbox center shifts +60px
            bb = (900.0, 300.0, 1140.0, 740.0)
        else:
            bb = (900.0, 300.0, 1020.0, 740.0)
        cx = 0.5 * (bb[0] + bb[2])
        raw_arm.append((cx, 520.0))
        bb_arm.append(bb)

    sc_res = solve_stabilized_trajectory(
        raw_centers=raw_arm,
        smoothed_centers=raw_arm,
        bboxes=bb_arm,
        pts=pts_arm,
        src_w=src_w,
        src_h=src_h,
        params=tp,
        config=TrajectoryStabilizationConfig(stationary_lock=True, anchor_mode=ANCHOR_SMART_CORE),
        fps=fps,
    )
    bc_res = solve_stabilized_trajectory(
        raw_centers=raw_arm,
        smoothed_centers=raw_arm,
        bboxes=bb_arm,
        pts=pts_arm,
        src_w=src_w,
        src_h=src_h,
        params=tp,
        config=TrajectoryStabilizationConfig(stationary_lock=True, anchor_mode=ANCHOR_BBOX_CENTER),
        fps=fps,
    )
    sc_max_dev = max(abs(c[0] - 960.0) for c in sc_res.anchor_centers)
    bc_max_dev = max(abs(c[0] - 960.0) for c in bc_res.anchor_centers)
    assert bc_max_dev >= 59.0 and sc_max_dev < 5.0, (
        f"Smart Core failed anti-arm-sway check: smart_core={sc_max_dev:.2f}px, bbox_center={bc_max_dev:.2f}px"
    )

    # 6) Vertical Lock / Heavy Y-Damping + reused headroom_y + zero black corners
    n_y = 120
    pts_y = [i / fps for i in range(n_y)]
    raw_y: list[tuple[float, float]] = []
    bb_y: list[tuple[float, float, float, float] | None] = []
    by1_list: list[float] = []
    for i in range(n_y):
        t = pts_y[i]
        by1 = 230.0 + 35.0 * math.sin(2.0 * math.pi * 2.5 * t)
        by1_list.append(by1)
        bb = (900.0, by1, 1020.0, by1 + 420.0)
        raw_y.append((960.0, by1 + 210.0))
        bb_y.append(bb)

    vlock_res = solve_stabilized_trajectory(
        raw_centers=raw_y,
        smoothed_centers=raw_y,
        bboxes=bb_y,
        pts=pts_y,
        src_w=src_w,
        src_h=src_h,
        params=tp,
        config=TrajectoryStabilizationConfig(stationary_lock=True, vertical_lock=True),
        fps=fps,
    )
    raw_y_std = float(np.std(by1_list))
    damped_y_std = float(np.std([c[1] for c in vlock_res.centers]))
    assert damped_y_std < raw_y_std * 0.20, (
        f"Vertical Lock damping insufficient: raw_std={raw_y_std:.2f}px, damped_std={damped_y_std:.2f}px"
    )
    # Check head-top lands within 15%-25% from top of output crop when headroom_y=0.08
    head_ratios = []
    for i in range(n_y):
        _, info = compute_clamped_affine(src_w, src_h, vlock_res.centers[i], tp)
        crop_top = info["clamped_cy"] - 0.5 * vlock_res.crop_height
        head_ratios.append((by1_list[i] - crop_top) / vlock_res.crop_height)
    mean_head_ratio = float(np.mean(head_ratios))
    assert 0.15 <= mean_head_ratio <= 0.25, (
        f"Expected mean head top ratio in [0.15, 0.25], got {mean_head_ratio:.3f}"
    )

    # Zero black corners check on stabilized trajectory
    white = np.full((src_h, src_w, 3), 255, dtype=np.uint8)
    for idx in (0, 30, 60, 90, 119):
        warped = transform_frame(white, vlock_res.centers[idx], tp, border_mode=cv2.BORDER_CONSTANT)
        assert int(warped.min()) >= 200, f"Black corner detected at stabilized frame {idx}"

    # 7) High-Zoom overhead arm-raise, single-frame y1 spike & real jump regression tests
    hz_src_w, hz_src_h = 3840, 2160
    hz_out_w, hz_out_h = 1440, 2560
    hz_n = 180  # 6s @ 30fps
    hz_pts = [i / fps for i in range(hz_n)]
    hz_cfg = TrajectoryStabilizationConfig(stationary_lock=True, vertical_lock=True)

    # 7a) Overhead arm-raise sweeping 1.00x -> 1.22x -> 1.00x (steady feet y2) at 1.7x & 2.0x zoom
    for test_z in (1.70, 2.00):
        hz_tp = TransformParams(output_width=hz_out_w, output_height=hz_out_h, zoom=test_z)
        arm_bb: list[tuple[float, float, float, float] | None] = []
        arm_raw: list[tuple[float, float]] = []
        arm_faces: list[tuple[float, float, float, float] | None] = []
        for i in range(hz_n):
            y2 = 1750.0 + 3.0 * math.sin(0.2 * i)
            base_h = 980.0
            # Smooth overhead raise through 1.08x..1.22x..1.08x during frames 75..105
            if 75 <= i <= 105:
                phase = math.sin(math.pi * (i - 75) / 30.0)
                raise_px = 215.0 * phase
            else:
                raise_px = 0.0
            y1 = (y2 - base_h) - raise_px
            arm_bb.append((1720.0, y1, 2080.0, y2))
            arm_raw.append((1900.0, 0.5 * (y1 + y2)))
            # Simulate intermittent face dropout during peak arm occlusion
            if 84 <= i <= 96:
                arm_faces.append(None)
            else:
                arm_faces.append((1850.0, 825.0, 1950.0, 935.0))
        arm_res = solve_stabilized_trajectory(
            raw_centers=arm_raw,
            smoothed_centers=arm_raw,
            bboxes=arm_bb,
            pts=hz_pts,
            src_w=hz_src_w,
            src_h=hz_src_h,
            params=hz_tp,
            config=hz_cfg,
            fps=fps,
            face_bboxes=arm_faces,
        )
        arm_ys = np.array([c[1] for c in arm_res.centers], dtype=np.float64)
        out_scale = float(hz_out_h) / max(1.0, arm_res.crop_height)
        arm_ay_out = np.abs(np.diff(arm_ys, n=2)) * (fps * fps) * out_scale
        arm_span = float(arm_ys.max() - arm_ys.min())
        assert arm_span < 15.0, (
            f"Overhead arm raise pulled Y too far at zoom={test_z}x: span={arm_span:.2f} src_px"
        )
        assert float(arm_ay_out.max()) < 5000.0, (
            f"Overhead arm raise caused vertical jerk at zoom={test_z}x: peak |Ay|={float(arm_ay_out.max()):.0f} px/s^2"
        )

    # 7b) Single/two-frame y1 detection spike at 2.0x zoom must not cause vertical teleport
    hz_tp2 = TransformParams(output_width=hz_out_w, output_height=hz_out_h, zoom=2.00)
    spike_bb: list[tuple[float, float, float, float] | None] = []
    spike_raw: list[tuple[float, float]] = []
    for i in range(hz_n):
        y2 = 1750.0
        y1 = 560.0 if i in (89, 90) else 770.0  # -210px 2-frame glitch
        spike_bb.append((1720.0, y1, 2080.0, y2))
        spike_raw.append((1900.0, 0.5 * (y1 + y2)))
    spike_res = solve_stabilized_trajectory(
        raw_centers=spike_raw,
        smoothed_centers=spike_raw,
        bboxes=spike_bb,
        pts=hz_pts,
        src_w=hz_src_w,
        src_h=hz_src_h,
        params=hz_tp2,
        config=hz_cfg,
        fps=fps,
    )
    spike_ys = np.array([c[1] for c in spike_res.centers], dtype=np.float64)
    out_scale2 = float(hz_out_h) / max(1.0, spike_res.crop_height)
    spike_step = float(np.max(np.abs(np.diff(spike_ys))))
    spike_ay_out = float(np.max(np.abs(np.diff(spike_ys, n=2))) * (fps * fps) * out_scale2)
    assert spike_step < 2.5 and spike_ay_out < 5000.0, (
        f"2-frame y1 spike caused vertical snap: max_step={spike_step:.2f} src_px, |Ay|={spike_ay_out:.0f} px/s^2"
    )

    # 7c) Real dancer jump (both y1 and y2 rise together by 220px for 0.5s) keeps head inside crop smoothly
    hz_tp17 = TransformParams(output_width=hz_out_w, output_height=hz_out_h, zoom=1.70)
    jump_bb: list[tuple[float, float, float, float] | None] = []
    jump_raw: list[tuple[float, float]] = []
    jump_y1s: list[float] = []
    for i in range(hz_n):
        if 75 <= i <= 95:
            jump_px = 220.0 * math.sin(math.pi * (i - 75) / 20.0)
        else:
            jump_px = 0.0
        y1 = 770.0 - jump_px
        y2 = 1750.0 - jump_px
        jump_y1s.append(y1)
        jump_bb.append((1720.0, y1, 2080.0, y2))
        jump_raw.append((1900.0, 0.5 * (y1 + y2)))
    jump_res = solve_stabilized_trajectory(
        raw_centers=jump_raw,
        smoothed_centers=jump_raw,
        bboxes=jump_bb,
        pts=hz_pts,
        src_w=hz_src_w,
        src_h=hz_src_h,
        params=hz_tp17,
        config=hz_cfg,
        fps=fps,
    )
    jump_ys = np.array([c[1] for c in jump_res.centers], dtype=np.float64)
    out_scale17 = float(hz_out_h) / max(1.0, jump_res.crop_height)
    jump_ay_out = float(np.max(np.abs(np.diff(jump_ys, n=2))) * (fps * fps) * out_scale17)
    jump_margins = [
        (jump_y1s[i] - (jump_ys[i] - 0.5 * jump_res.crop_height)) / jump_res.crop_height
        for i in range(75, 96)
    ]
    assert min(jump_margins) > -0.01 and float(jump_ys.min()) < float(np.median(jump_ys)) - 50.0, (
        f"Real jump head protection failed: min_margin={min(jump_margins):.3f}, pull={float(np.median(jump_ys) - jump_ys.min()):.1f}px"
    )
    assert jump_ay_out < 6500.0, (
        f"Real jump vertical accel too harsh: |Ay|={jump_ay_out:.0f} px/s^2"
    )

    print(
        f"    OK [Phase 1]: v1_off_diff={max_off_diff:.1f}, lock_std={lock1_xs.std():.4f}, "
        f"smart_core_err={sc_max_dev:.2f}px (vs {bc_max_dev:.1f}px), "
        f"y_std={raw_y_std:.1f}->{damped_y_std:.2f}px, head_top={mean_head_ratio * 100:.1f}%, "
        f"hz_arm_ay={float(arm_ay_out.max()):.0f}, hz_spike_ay={spike_ay_out:.0f}, hz_jump_min_m={min(jump_margins)*100:.1f}%."
    )


def run_phase2_export_tests() -> None:
    """Verify Phase 2 codecs, NVENC CQ -b:v 0, AV1 safe fallback, bitrate modes, color, audio & v1 presets."""
    print("\n[Phase 2] Running Advanced Codec, Bitrate/CQ, Color Metadata, Audio & Preset tests...")
    ffmpeg_path = find_ffmpeg()
    assert ffmpeg_path is not None, "FFmpeg must be available for Phase 2 tests"
    exporter = VideoExporter(ffmpeg_path=ffmpeg_path)

    rtx30_caps = {
        "h264_nvenc": True,
        "libx264": True,
        "hevc_nvenc": True,
        "hevc_nvenc_10bit": True,
        "libx265": True,
        "libx265_10bit": True,
        "prores_ks": True,
        "dnxhd": True,
        "av1_nvenc": False,  # RTX 30 series lacks hardware AV1 encode
        "libsvtav1": True,
    }
    rtx40_caps = dict(rtx30_caps, av1_nvenc=True)
    cpu_caps = {k: (not k.endswith("_nvenc") and k != "hevc_nvenc_10bit") for k in rtx30_caps}

    meta_4k60_aac = VideoMetadata(
        path="src_4k60.mp4",
        width=3840,
        height=2160,
        coded_width=3840,
        coded_height=2160,
        rotation=0,
        fps=60.0,
        duration=120.0,
        frame_count_estimate=7200,
        time_base=1.0 / 60000.0,
        color=ColorMetadata(
            primaries="bt709", trc="bt709", colorspace="bt709", color_range="tv"
        ),
        has_audio=True,
        audio_codec="aac",
        audio_sample_rate=48000,
        audio_channels=2,
        video_bitrate_bps=100_000_000,
        audio_bitrate_bps=256_000,
    )

    def _has_seq(cmd: list[str], seq: list[str]) -> bool:
        n = len(seq)
        return any(cmd[i : i + n] == seq for i in range(len(cmd) - n + 1))

    # 1) All 10 codecs command construction (NVENC & CPU fallback)
    # H.264 8-bit CQ
    cmd, enc, aud, outp = exporter.build_ffmpeg_command(
        "in.mp4", "out.mp4", meta_4k60_aac, 1080, 1920,
        ExportConfig(codec=ExportCodec.H264_8BIT, rate_control=RateControlMode.CONSTANT_QUALITY, cq_value=18),
        capabilities=rtx30_caps,
    )
    assert enc == "h264_nvenc" and outp.suffix == ".mp4" and aud == "copy"
    assert _has_seq(cmd, ["-rc", "vbr", "-cq", "18", "-b:v", "0"]), f"Missing NVENC CQ -b:v 0: {cmd}"

    cmd_cpu, enc_cpu, _, _ = exporter.build_ffmpeg_command(
        "in.mp4", "out.mp4", meta_4k60_aac, 1080, 1920,
        ExportConfig(codec=ExportCodec.H264_8BIT, rate_control=RateControlMode.CONSTANT_QUALITY, cq_value=18),
        capabilities=cpu_caps,
    )
    assert enc_cpu == "libx264" and _has_seq(cmd_cpu, ["-crf", "18"])

    # H.265 8-bit CQ
    cmd, enc, _, _ = exporter.build_ffmpeg_command(
        "in.mp4", "out.mp4", meta_4k60_aac, 1080, 1920,
        ExportConfig(codec=ExportCodec.HEVC_8BIT, rate_control=RateControlMode.CONSTANT_QUALITY, cq_value=15),
        capabilities=rtx30_caps,
    )
    assert enc == "hevc_nvenc" and _has_seq(cmd, ["-rc", "vbr", "-cq", "15", "-b:v", "0"])
    assert _has_seq(cmd, ["-tag:v", "hvc1"]) and _has_seq(cmd, ["-pix_fmt", "yuv420p"])

    # H.265 10-bit main10 (NVENC p010le vs CPU yuv420p10le)
    cmd_10g, enc_10g, _, _ = exporter.build_ffmpeg_command(
        "in.mp4", "out.mp4", meta_4k60_aac, 2160, 3840,
        ExportConfig(codec=ExportCodec.HEVC_10BIT, rate_control=RateControlMode.CONSTANT_QUALITY, cq_value=16),
        capabilities=rtx30_caps,
    )
    assert enc_10g == "hevc_nvenc"
    assert _has_seq(cmd_10g, ["-rc", "vbr", "-cq", "16", "-b:v", "0"])
    assert _has_seq(cmd_10g, ["-profile:v", "main10"]) and _has_seq(cmd_10g, ["-pix_fmt", "p010le"])
    vf_str = cmd_10g[cmd_10g.index("-vf") + 1]
    assert "format=p010le" in vf_str

    cmd_10c, enc_10c, _, _ = exporter.build_ffmpeg_command(
        "in.mp4", "out.mp4", meta_4k60_aac, 2160, 3840,
        ExportConfig(codec=ExportCodec.HEVC_10BIT, rate_control=RateControlMode.CONSTANT_QUALITY, cq_value=16),
        capabilities=cpu_caps,
    )
    assert enc_10c == "libx265" and _has_seq(cmd_10c, ["-crf", "16"])
    assert _has_seq(cmd_10c, ["-profile:v", "main10"]) and _has_seq(cmd_10c, ["-pix_fmt", "yuv420p10le"])
    assert "format=yuv420p10le" in cmd_10c[cmd_10c.index("-vf") + 1]

    # ProRes 422 Proxy / LT / Standard (MOV, no bitrate flags)
    for pr_codec, pr_prof in (
        (ExportCodec.PRORES_422_PROXY, "0"),
        (ExportCodec.PRORES_422_LT, "1"),
        (ExportCodec.PRORES_422_STANDARD, "2"),
    ):
        cmd_p, enc_p, _, out_p = exporter.build_ffmpeg_command(
            "in.mp4", "out.mp4", meta_4k60_aac, 1080, 1920,
            ExportConfig(codec=pr_codec, rate_control=RateControlMode.CUSTOM_VBR, target_bitrate_mbps=99.0),
            capabilities=rtx30_caps,
        )
        assert enc_p == "prores_ks" and out_p.suffix == ".mov"
        assert _has_seq(cmd_p, ["-profile:v", pr_prof]) and _has_seq(cmd_p, ["-pix_fmt", "yuv422p10le"])
        assert "-b:v" not in cmd_p and "-cq" not in cmd_p and "-crf" not in cmd_p

    # DNxHR SQ / HQ / HQX 10-bit (MOV, no bitrate flags)
    for dnx_codec, dnx_prof, dnx_pix in (
        (ExportCodec.DNXHR_SQ, "dnxhr_sq", "yuv422p"),
        (ExportCodec.DNXHR_HQ, "dnxhr_hq", "yuv422p"),
        (ExportCodec.DNXHR_HQX, "dnxhr_hqx", "yuv422p10le"),
    ):
        cmd_d, enc_d, _, out_d = exporter.build_ffmpeg_command(
            "in.mp4", "out.mp4", meta_4k60_aac, 1080, 1920,
            ExportConfig(codec=dnx_codec, rate_control=RateControlMode.CUSTOM_VBR, target_bitrate_mbps=120.0),
            capabilities=rtx30_caps,
        )
        assert enc_d == "dnxhd" and out_d.suffix == ".mov"
        assert _has_seq(cmd_d, ["-profile:v", dnx_prof]) and _has_seq(cmd_d, ["-pix_fmt", dnx_pix])
        assert "-b:v" not in cmd_d and "-cq" not in cmd_d and "-crf" not in cmd_d

    # AV1 safe fallback on RTX 30 (MUST NOT call av1_nvenc) vs RTX 40 (allows av1_nvenc)
    cmd_av1_30, enc_av1_30, _, _ = exporter.build_ffmpeg_command(
        "in.mp4", "out.mp4", meta_4k60_aac, 1080, 1920,
        ExportConfig(codec=ExportCodec.AV1, rate_control=RateControlMode.CONSTANT_QUALITY, cq_value=22),
        capabilities=rtx30_caps,
    )
    assert enc_av1_30 == "libsvtav1" and "av1_nvenc" not in cmd_av1_30
    assert _has_seq(cmd_av1_30, ["-crf", "22"])

    cmd_av1_40, enc_av1_40, _, _ = exporter.build_ffmpeg_command(
        "in.mp4", "out.mp4", meta_4k60_aac, 1080, 1920,
        ExportConfig(codec=ExportCodec.AV1, rate_control=RateControlMode.CONSTANT_QUALITY, cq_value=22),
        capabilities=rtx40_caps,
    )
    assert enc_av1_40 == "av1_nvenc" and _has_seq(cmd_av1_40, ["-rc", "vbr", "-cq", "22", "-b:v", "0"])

    # 2) Mode A Auto-Match Source (100% & Smart Crop-Scaled + floors) & Mode B Custom VBR
    mbps_100, _ = compute_auto_match_bitrate_mbps(
        meta_4k60_aac, 1080, 1920, 60.0, AutoMatchStrategy.MATCH_SOURCE
    )
    assert abs(mbps_100 - 100.0) < 1e-6

    # 4K60 100M -> 1080x1920 60fps (25% area = 25M > 20M floor)
    mbps_crop, _ = compute_auto_match_bitrate_mbps(
        meta_4k60_aac, 1080, 1920, 60.0, AutoMatchStrategy.SMART_CROP_SCALED
    )
    assert abs(mbps_crop - 25.0) < 1e-6

    # 4K60 40M -> 2160x3840 60fps (floor = 50M); -> 1080x1920 60fps (10M -> floor = 20M)
    meta_low = VideoMetadata(**{**meta_4k60_aac.__dict__, "video_bitrate_bps": 40_000_000})
    mbps_4k_floor, _ = compute_auto_match_bitrate_mbps(
        meta_low, 2160, 3840, 60.0, AutoMatchStrategy.SMART_CROP_SCALED
    )
    mbps_1080_floor, _ = compute_auto_match_bitrate_mbps(
        meta_low, 1080, 1920, 60.0, AutoMatchStrategy.SMART_CROP_SCALED
    )
    assert mbps_4k_floor >= 50.0 and mbps_1080_floor >= 20.0, (
        f"Floors violated: 4K60={mbps_4k_floor}, 1080p60={mbps_1080_floor}"
    )

    cmd_vbr_g, _, _, _ = exporter.build_ffmpeg_command(
        "in.mp4", "out.mp4", meta_4k60_aac, 2160, 3840,
        ExportConfig(codec=ExportCodec.HEVC_10BIT, rate_control=RateControlMode.CUSTOM_VBR, target_bitrate_mbps=100.0),
        capabilities=rtx30_caps,
    )
    assert _has_seq(cmd_vbr_g, ["-rc", "vbr", "-b:v", "100M", "-maxrate", "150M", "-bufsize", "200M"])

    cmd_vbr_c, _, _, _ = exporter.build_ffmpeg_command(
        "in.mp4", "out.mp4", meta_4k60_aac, 2160, 3840,
        ExportConfig(codec=ExportCodec.HEVC_10BIT, rate_control=RateControlMode.CUSTOM_VBR, target_bitrate_mbps=100.0),
        capabilities=cpu_caps,
    )
    assert _has_seq(cmd_vbr_c, ["-b:v", "100M", "-maxrate", "150M", "-bufsize", "200M"])

    # 3) Color Metadata Preservation (BT.2020 HLG)
    meta_hdr = VideoMetadata(
        **{
            **meta_4k60_aac.__dict__,
            "color": ColorMetadata(
                primaries="bt2020", trc="arib-std-b67", colorspace="bt2020nc", color_range="tv"
            ),
        }
    )
    cmd_hdr, _, _, _ = exporter.build_ffmpeg_command(
        "in.mp4", "out.mp4", meta_hdr, 2160, 3840,
        ExportConfig(codec=ExportCodec.HEVC_10BIT, preserve_color_metadata=True),
        capabilities=rtx30_caps,
    )
    assert _has_seq(cmd_hdr, ["-color_primaries", "bt2020"])
    assert _has_seq(cmd_hdr, ["-color_trc", "arib-std-b67"])
    assert _has_seq(cmd_hdr, ["-colorspace", "bt2020nc"])
    assert _has_seq(cmd_hdr, ["-color_range", "tv"])

    # 4) Audio Passthrough vs Container Fallback
    assert is_audio_copy_compatible("aac", ".mp4") is True
    assert is_audio_copy_compatible("pcm_s16le", ".mov") is True
    assert is_audio_copy_compatible("pcm_s16le", ".mp4") is False
    assert is_audio_copy_compatible("opus", ".mp4") is False
    assert is_audio_copy_compatible("vorbis", ".mov") is False

    m_copy, a_copy = resolve_audio_args(True, "aac", ".mp4", copy_audio=True)
    assert m_copy == "copy" and _has_seq(a_copy, ["-c:a", "copy"])
    m_fb, a_fb = resolve_audio_args(True, "pcm_s16le", ".mp4", copy_audio=True)
    assert m_fb == "aac_320k" and _has_seq(a_fb, ["-c:a", "aac", "-b:a", "320k"])

    # 5) Realtime Estimator & Quick Export Presets
    assert QUICK_EXPORT_PRESETS["social_media"].target_resolution == (1080, 1920)
    assert QUICK_EXPORT_PRESETS["social_media"].target_bitrate_mbps == 25.0
    assert QUICK_EXPORT_PRESETS["youtube_4k60_master"].codec == ExportCodec.HEVC_10BIT
    assert QUICK_EXPORT_PRESETS["editing_mezzanine"].codec == ExportCodec.PRORES_422_LT

    est_vbr = estimate_export_size(
        ExportConfig(codec=ExportCodec.H264_8BIT, rate_control=RateControlMode.CUSTOM_VBR, target_bitrate_mbps=25.0),
        1080, 1920, 60.0, 120.0, meta_4k60_aac,
    )
    assert abs(est_vbr.video_mbps - 25.0) < 1e-6 and est_vbr.estimated_bytes > 350_000_000
    est_prores = estimate_export_size(
        ExportConfig(codec=ExportCodec.PRORES_422_LT), 1080, 1920, 60.0, 120.0, meta_4k60_aac
    )
    assert est_prores.video_mbps > 150.0 and "GB" in est_prores.format_size()

    # 6) v1 Legacy Preset Backward Compatibility & Phase 2 Round-Trip
    for v1_key, expected_codec in (
        (ExportPreset.HEVC_NEAR_LOSSLESS.value, ExportCodec.HEVC_8BIT),
        (ExportPreset.H264_HIGH_QUALITY.value, ExportCodec.H264_8BIT),
        (ExportPreset.PRORES_422.value, ExportCodec.PRORES_422_STANDARD),
    ):
        p_old = StudioPreset.from_dict({"aspect_ratio": "9:16", "export_preset": v1_key})
        ecfg = p_old.to_export_config()
        assert ecfg.effective_codec() == expected_codec
        assert ecfg.rate_control == RateControlMode.CONSTANT_QUALITY
        assert ecfg.effective_cq() == 15
        assert ecfg.preserve_color_metadata is True and ecfg.copy_audio is True

    p_new = StudioPreset(
        export_preset=ExportPreset.HEVC_NEAR_LOSSLESS.value,
        export_codec=ExportCodec.HEVC_10BIT.value,
        rate_control_mode=RateControlMode.CUSTOM_VBR.value,
        auto_match_strategy=AutoMatchStrategy.MATCH_SOURCE.value,
        target_bitrate_mbps=120.0,
        cq_tier=CQTier.CUSTOM.value,
        cq_value=16,
        preserve_color_metadata=True,
        copy_audio=True,
    )
    p_new_rt = StudioPreset.from_dict(p_new.to_dict())
    assert p_new_rt.export_codec == ExportCodec.HEVC_10BIT.value
    assert p_new_rt.rate_control_mode == RateControlMode.CUSTOM_VBR.value
    assert abs(p_new_rt.target_bitrate_mbps - 120.0) < 1e-6
    assert p_new_rt.cq_value == 16

    # 7) Live FFmpeg Hardware Probe & Mini-Encode Smoke Test
    live_caps = probe_export_capabilities(ffmpeg_path=ffmpeg_path, probe_hw=True)
    work_dir = Path("test_outputs") / "phase2_test"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Create tiny 0.5s MOV with PCM audio + Rec.709 color tags to test ffprobe & audio fallback
    pcm_src = work_dir / "tiny_pcm_src.mov"
    subprocess.run(
        [
            ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=0.5",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.5",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-c:a", "pcm_s16le", "-shortest", str(pcm_src),
        ],
        check=True,
    )
    pcm_meta = VideoReader.probe(pcm_src)
    assert pcm_meta.video_bitrate_bps is not None and pcm_meta.video_bitrate_bps > 0, (
        "ffprobe failed to detect source video_bitrate_bps"
    )
    assert pcm_meta.color.primaries == "bt709" and pcm_meta.color.colorspace == "bt709"
    assert pcm_meta.audio_codec == "pcm_s16le"

    # Pipe 15 frames through real FFmpeg for HEVC 10-bit (with PCM->AAC 320k fallback), ProRes LT (PCM copy), DNxHR HQX, and AV1
    dummy_frame = np.full((512, 288, 3), (80, 120, 180), dtype=np.uint8)
    raw_bytes = dummy_frame.tobytes() * 15
    live_cases = [
        ("hevc10_mp4", ExportConfig(codec=ExportCodec.HEVC_10BIT, rate_control=RateControlMode.CONSTANT_QUALITY, cq_value=16), "aac"),
        ("hevc10_vbr_mp4", ExportConfig(codec=ExportCodec.HEVC_10BIT, rate_control=RateControlMode.CUSTOM_VBR, target_bitrate_mbps=30.0), "aac"),
        ("prores_lt_mov", ExportConfig(codec=ExportCodec.PRORES_422_LT), "pcm_s16le"),
        ("dnxhr_hqx_mov", ExportConfig(codec=ExportCodec.DNXHR_HQX), "pcm_s16le"),
        ("av1_mp4", ExportConfig(codec=ExportCodec.AV1, rate_control=RateControlMode.CONSTANT_QUALITY, cq_value=30, svtav1_preset=10), "aac"),
        ("av1_vbr_mp4", ExportConfig(codec=ExportCodec.AV1, rate_control=RateControlMode.CUSTOM_VBR, target_bitrate_mbps=15.0, svtav1_preset=10), "aac"),
    ]
    for name, cfg_case, expected_audio in live_cases:
        cmd_live, enc_live, aud_mode, out_live = exporter.build_ffmpeg_command(
            pcm_src, work_dir / f"{name}{cfg_case.container_extension()}",
            pcm_meta, 288, 512, cfg_case,
        )
        proc = subprocess.run(cmd_live, input=raw_bytes, capture_output=True, check=False)
        assert proc.returncode == 0, (
            f"Live FFmpeg encode failed for {name} ({enc_live}): {proc.stderr.decode('utf-8', 'replace')}"
        )
        p_out = VideoReader.probe(out_live)
        assert p_out.has_audio and p_out.audio_codec == expected_audio, (
            f"{name}: expected audio={expected_audio} (mode={aud_mode}), got {p_out.audio_codec}"
        )
        assert p_out.color.primaries == "bt709", f"{name} lost bt709 primaries: {p_out.color}"

    # 8) libsvtav1 100 Mbps cap, ColorMetadata rgb->bt709 guard, path sanitization & pipe stderr surfacing
    meta_rgb_pc = VideoMetadata(
        **{
            **meta_4k60_aac.__dict__,
            "video_bitrate_bps": 333_000_000,
            "color": ColorMetadata(primaries="bt709", trc="bt709", colorspace="rgb", color_range="pc"),
        }
    )
    cmd_av1_300, enc_av1_300, _, out_sanitized = exporter.build_ffmpeg_command(
        "in.mp4", work_dir / 'bad:name*?.mov',
        meta_rgb_pc, 2160, 3840,
        ExportConfig(codec=ExportCodec.AV1, rate_control=RateControlMode.AUTO_MATCH_SOURCE),
        capabilities=rtx30_caps,
    )
    assert enc_av1_300 == "libsvtav1"
    assert _has_seq(cmd_av1_300, ["-b:v", "100M"]), f"libsvtav1 >100M must clamp to 100M: {cmd_av1_300}"
    assert "colorspace=bt709" in cmd_av1_300[cmd_av1_300.index("-vf") + 1]
    assert _has_seq(cmd_av1_300, ["-colorspace", "bt709"]) and _has_seq(cmd_av1_300, ["-color_range", "pc"])
    assert out_sanitized.name == "bad_name__.mp4"

    # Simulated early FFmpeg exit must raise RuntimeError with full command + stderr tail (never raw Errno 22)
    from core.tracker import TrackResult
    from core.transform import TransformParams
    bad_out = work_dir / "should_fail_stderr.mp4"
    # Force an invalid encoder/flag by wrapping build_ffmpeg_command on a temporary instance
    class _FailCmdExporter(VideoExporter):
        def build_ffmpeg_command(self, *a, **kw):
            c, e, am, op = super().build_ffmpeg_command(*a, **kw)
            # Inject an invalid svtav1-params option so FFmpeg immediately errors & exits
            return c[:-1] + ["-invalid_ffmpeg_flag_test", "1", c[-1]], e, am, op

    fail_exp = _FailCmdExporter(ffmpeg_path=ffmpeg_path)
    try:
        fail_exp.export(
            pcm_src,
            bad_out,
            TrackResult(video_meta=pcm_meta, frames=[], warnings=[], config=None),
            TransformParams(output_width=288, output_height=512),
            export_config=ExportConfig(codec=ExportCodec.H264_8BIT, verbose=False),
        )
        raise AssertionError("Expected RuntimeError when FFmpeg fails early")
    except RuntimeError as exc:
        msg = str(exc)
        assert "Command:" in msg and "Stderr (last 20 lines):" in msg and "rc=" in msg, (
            f"Missing command/stderr diagnostics in error: {msg}"
        )
    finally:
        if bad_out.exists():
            bad_out.unlink()

    print(
        f"    OK [Phase 2]: 10 codecs verified, live caps(hevc10_nvenc={live_caps['hevc_nvenc_10bit']}, "
        f"av1_nvenc={live_caps['av1_nvenc']}, libsvtav1={live_caps['libsvtav1']}), "
        f"PCM->MP4 AAC 320k fallback & PCM->MOV copy verified, v1 presets 100% compatible."
    )


def run_i18n_tests() -> None:
    """Verify 4-language dictionary parity, tooltips, and language-invariant internal keys."""
    print("\n[i18n] Verifying 4-language dictionaries, tooltips, and UI key invariance...", flush=True)
    from ui.i18n import (
        DEFAULT_LANGUAGE,
        LANG_EN,
        LANG_JA,
        LANG_KO,
        LANG_ZH_TW,
        STRINGS,
        SUPPORTED_LANGUAGES,
        TOOLTIPS,
        get_language,
        set_language,
        tip,
        tr,
    )

    expected_langs = {LANG_ZH_TW, LANG_EN, LANG_JA, LANG_KO}
    assert {code for code, _ in SUPPORTED_LANGUAGES} == expected_langs
    assert set(STRINGS.keys()) == expected_langs
    assert set(TOOLTIPS.keys()) == expected_langs

    # 1) Dictionary key parity across all 4 languages (zero missing/extra/empty keys)
    base_str_keys = set(STRINGS[LANG_EN].keys())
    base_tip_keys = set(TOOLTIPS[LANG_EN].keys())
    assert len(base_str_keys) >= 100, f"Unexpectedly few string keys: {len(base_str_keys)}"
    assert len(base_tip_keys) >= 40, f"Unexpectedly few tooltip keys: {len(base_tip_keys)}"

    for lang in expected_langs:
        s_keys = set(STRINGS[lang].keys())
        t_keys = set(TOOLTIPS[lang].keys())
        assert s_keys == base_str_keys, (
            f"STRINGS key mismatch for {lang}: missing={base_str_keys - s_keys}, extra={s_keys - base_str_keys}"
        )
        assert t_keys == base_tip_keys, (
            f"TOOLTIPS key mismatch for {lang}: missing={base_tip_keys - t_keys}, extra={t_keys - base_tip_keys}"
        )
        for k, v in STRINGS[lang].items():
            assert isinstance(v, str) and v.strip(), f"Empty STRINGS[{lang}][{k}]"
        for k, v in TOOLTIPS[lang].items():
            assert isinstance(v, str) and v.strip(), f"Empty TOOLTIPS[{lang}][{k}]"

    # 2) Fallback & rich-text formatting check
    prev_lang = get_language()
    try:
        set_language(LANG_ZH_TW, persist=False)
        assert tr("__nonexistent_key__") == "__nonexistent_key__"
        assert tip("export.codec_hevc_10bit").startswith("<qt>")
        assert tip("framing.stationary_lock").startswith("<qt>")

        # 3) PySide6 UI language switching must NEVER alter internal keys / preset values
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        win = MainWindow()
        try:
            win.set_language_code(DEFAULT_LANGUAGE, persist=False)
            baseline_preset = win.get_current_preset().to_dict()
            baseline_export = win.inspector.get_export_config()
            baseline_stab = win.inspector.get_stabilization_config()

            seen_open_texts: set[str] = set()
            seen_tab_texts: set[str] = set()
            for lang in (LANG_ZH_TW, LANG_EN, LANG_JA, LANG_KO):
                win.set_language_code(lang, persist=False)
                app.processEvents()

                # Verify UI text actually updated
                seen_open_texts.add(win.btn_open.text())
                seen_tab_texts.add(win.inspector.tabs.tabText(0))

                # Verify internal keys & StudioPreset output are 100% language-invariant
                assert win.get_current_preset().to_dict() == baseline_preset, (
                    f"StudioPreset mutated after switching language to {lang}"
                )
                exp = win.inspector.get_export_config()
                assert exp.effective_codec() == baseline_export.effective_codec()
                assert exp.rate_control == baseline_export.rate_control
                assert exp.auto_match_strategy == baseline_export.auto_match_strategy
                assert exp.effective_cq() == baseline_export.effective_cq()
                assert exp.copy_audio == baseline_export.copy_audio
                assert exp.preserve_color_metadata == baseline_export.preserve_color_metadata

                stab = win.inspector.get_stabilization_config()
                assert stab.stationary_lock == baseline_stab.stationary_lock
                assert stab.vertical_lock == baseline_stab.vertical_lock
                assert stab.anchor_mode == baseline_stab.anchor_mode
                assert abs(stab.deadzone_width_ratio - baseline_stab.deadzone_width_ratio) < 1e-9

                # Verify hover tooltips attached to both labels & controls
                assert win._lang_actions[lang].isChecked() is True
                for widget in (
                    win.btn_open_output,
                    win.btn_version_badge,
                    win.inspector.sl_zoom.lbl,
                    win.inspector.sl_zoom.slider,
                    win.inspector.chk_stationary_lock,
                    win.inspector.sl_lock_deadzone.lbl,
                    win.inspector.sl_lock_deadzone.slider,
                    win.inspector.lbl_anchor_mode,
                    win.inspector.combo_anchor_mode,
                    win.inspector.chk_vertical_lock,
                    win.inspector.combo_codec,
                    win.inspector.combo_rate_control,
                    win.inspector.lbl_cq_value,
                    win.inspector.spin_cq_custom,
                    win.inspector.chk_copy_audio,
                    win.timeline.btn_relock,
                ):
                    assert widget.toolTip().strip(), f"Missing tooltip on {widget} in {lang}"

            assert len(seen_open_texts) == 4, f"Expected 4 distinct Open Video labels, got {seen_open_texts}"
            assert len(seen_tab_texts) == 4, f"Expected 4 distinct Framing tab labels, got {seen_tab_texts}"
        finally:
            if win._probe_worker is not None:
                win._probe_worker.wait(5000)
            win.close()
            app.processEvents()
    finally:
        set_language(prev_lang, persist=False)

    print(
        f"    OK [i18n]: 4 languages verified ({len(base_str_keys)} strings, "
        f"{len(base_tip_keys)} tooltips), live switching keeps all internal keys & presets identical."
    )


def run_phase_ab_tests() -> None:
    """Verify Phase A (Framing defaults, Headroom/Vertical Offset, About credit) and Phase B (Tile refresh, Preview zoom/pan, WB median)."""
    print("\n[Phase A+B] Verifying framing defaults, headroom offset, About credit, tile refresh & WB median...", flush=True)
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication
    from core.color_grade import sample_patch_rgb
    from core.sampler import resample_single_keyframe
    from core.transform import default_handheld_stabilization_config
    from ui.i18n import LANG_EN, LANG_JA, LANG_KO, LANG_ZH_TW, STRINGS
    from ui.main_window import MainWindow
    from ui.target_picker_dialog import TargetPickerDialog

    # 1) About dialog creator credit in all 4 languages
    for lang in (LANG_ZH_TW, LANG_EN, LANG_JA, LANG_KO):
        about_txt = STRINGS[lang]["dialog.about_body"]
        assert "@maplensakura" in about_txt, f"Missing @maplensakura in {lang} about_body"
        assert "https://x.com/maplensakura" in about_txt, f"Missing X link in {lang} about_body"

    # 2) Universal handheld framing defaults & intuitive Vertical Offset sign mapping
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QSpinBox
    from ui.theme import apply_dark_theme

    app = QApplication.instance() or QApplication([])
    apply_dark_theme(app)

    # 3b) Pixel-level check: SpinBox up/down arrows render bright silver-white on dark surface
    sb_test = QSpinBox()
    sb_test.resize(90, 28)
    sb_test.setValue(19)
    sb_test.show()
    app.processEvents()
    sb_img = sb_test.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    sb_arr = np.frombuffer(
        sb_img.constBits(), dtype=np.uint8
    ).reshape((sb_img.height(), sb_img.width(), 4))
    arrow_strip = sb_arr[:, sb_img.width() - 18 :, :3]
    assert int(arrow_strip.max()) >= 160, (
        f"SpinBox arrows not visible on dark theme (max RGB={int(arrow_strip.max())})"
    )
    sb_test.close()

    win = MainWindow()
    try:
        assert abs(win.inspector.sl_smooth_cutoff.value() - 0.30) < 1e-6
        assert abs(win.inspector.sl_deadzone.value() - 2.5) < 1e-6
        stab = win.inspector.get_stabilization_config()
        assert stab.stationary_lock is True
        assert stab.vertical_lock is True
        assert abs(stab.deadzone_width_ratio - 0.08) < 1e-6
        assert stab.anchor_mode == ANCHOR_SMART_CORE
        assert abs(win.inspector.get_headroom_y()) < 1e-6

        # Intuitive sign: UI +10% raises subject head -> headroom_y = -0.10
        win.inspector.sl_headroom_y.set_value(10.0, emit=False)
        assert abs(win.inspector.get_headroom_y() - (-0.10)) < 1e-6
        win.inspector.set_headroom_y(0.12, emit=False)
        assert abs(win.inspector.sl_headroom_y.value() - (-12.0)) < 1e-6
        win.inspector.reset_framing()
        assert abs(win.inspector.sl_smooth_cutoff.value() - 0.30) < 1e-6
        assert win.inspector.get_stabilization_config().stationary_lock is True
        assert win.inspector.get_stabilization_config().vertical_lock is True

        # Legacy v1 preset still loads old OFF flags & headroom_y
        p_v1 = StudioPreset.from_dict({"aspect_ratio": "9:16", "headroom_y": 0.10})
        assert p_v1.stationary_lock_enabled is False and p_v1.vertical_lock_enabled is False
        assert abs(p_v1.headroom_y - 0.10) < 1e-6

        # 3) Preview Zoom/Pan coordinate mapping & synchronized 1080px high-res upgrade
        src_fake = np.full((2160, 3840, 3), (120, 140, 160), dtype=np.uint8)
        tp_4k = TransformParams(output_width=1216, output_height=2160, zoom=1.0)
        win.preview.resize(640, 720)
        win.preview.display.resize(640, 680)
        app.processEvents()

        # Normal 720p proxy render
        win.preview.render_frame(
            source_bgr=src_fake,
            src_full_w=3840,
            src_full_h=2160,
            center_full_xy=(1920.0, 1080.0),
            transform_params=tp_4k,
            grade_params=ColorGradeParams(),
            watermark_cfg=WatermarkConfig(enabled=False),
            proxy_max_dim_override=720,
        )
        assert win.preview._last_ungraded_bgr is not None
        assert win.preview._last_ungraded_bgr.shape[:2] == (720, 405)
        assert win.preview.needs_high_res_preview() is False

        # Zoom to 4.0x around a cursor point and verify anchor invariance & 1080px trigger
        anchor = QPointF(320.0, 340.0)
        norm_before = win.preview.display._widget_to_preview_norm(anchor.x(), anchor.y())
        assert norm_before is not None
        win.preview.display.set_view_zoom(4.0, anchor_widget_pos=anchor)
        assert win.preview.needs_high_res_preview() is True
        norm_after = win.preview.display._widget_to_preview_norm(anchor.x(), anchor.y())
        assert norm_after is not None
        assert max(abs(norm_before[0] - norm_after[0]), abs(norm_before[1] - norm_after[1])) < 1e-3

        win.preview.render_frame(
            source_bgr=src_fake,
            src_full_w=3840,
            src_full_h=2160,
            center_full_xy=(1920.0, 1080.0),
            transform_params=tp_4k,
            grade_params=ColorGradeParams(),
            watermark_cfg=WatermarkConfig(enabled=False),
            proxy_max_dim_override=1080,
        )
        # BOTH ungraded sampling buffer AND displayed pixmap must be 1080px tall (608x1080)
        assert win.preview._last_ungraded_bgr.shape[:2] == (1080, 608)
        assert win.preview.display._pixmap is not None
        assert win.preview.display._pixmap.height() == 1080
        assert win.preview.display._pixmap.width() == 608

        # One-click reset returns to 100%
        win.preview.reset_view()
        assert abs(win.preview.display.view_zoom - 1.0) < 1e-6
        assert win.preview.needs_high_res_preview() is False
        assert win.preview.btn_zoom_reset.text() == "100%"
    finally:
        if win._probe_worker is not None:
            win._probe_worker.wait(5000)
        win.close()
        app.processEvents()

    # 4) Vertical Lock headroom @ Zoom 1.8x: +8% UI offset (headroom_y=-0.08) reduces head distance < 5%
    src_w, src_h, fps = 1920, 1080, 30.0
    n_y = 90
    pts_y = [i / fps for i in range(n_y)]
    raw_y = [(960.0, 500.0) for _ in range(n_y)]
    bb_y = [(900.0, 260.0, 1020.0, 740.0) for _ in range(n_y)]

    tp_z0 = TransformParams.from_aspect("9:16", zoom=1.8, headroom_y=0.0)
    res_z0 = solve_stabilized_trajectory(
        raw_y, raw_y, bb_y, pts_y, src_w, src_h, tp_z0,
        default_handheld_stabilization_config(), fps=fps,
    )
    _, info_z0 = compute_clamped_affine(src_w, src_h, res_z0.centers[45], tp_z0)
    head_ratio_0 = (260.0 - (info_z0["clamped_cy"] - 0.5 * res_z0.crop_height)) / res_z0.crop_height
    assert 0.08 <= head_ratio_0 <= 0.12, f"Expected ~10% headroom at 0%, got {head_ratio_0:.3f}"

    tp_zup = TransformParams.from_aspect("9:16", zoom=1.8, headroom_y=-0.08)
    res_zup = solve_stabilized_trajectory(
        raw_y, raw_y, bb_y, pts_y, src_w, src_h, tp_zup,
        default_handheld_stabilization_config(), fps=fps,
    )
    _, info_zup = compute_clamped_affine(src_w, src_h, res_zup.centers[45], tp_zup)
    head_ratio_up = (260.0 - (info_zup["clamped_cy"] - 0.5 * res_zup.crop_height)) / res_zup.crop_height
    assert head_ratio_up < 0.05 and head_ratio_up < head_ratio_0 - 0.05, (
        f"Expected headroom < 5% when raised +8%, got {head_ratio_up:.3f} (was {head_ratio_0:.3f})"
    )

    # Boundary clamp diagnostics
    _, info_1x = compute_clamped_affine(1920, 1080, (960.0, 540.0), TransformParams.from_aspect("9:16", zoom=1.0))
    assert info_1x["vertical_slack"] < 1.0
    _, info_bot = compute_clamped_affine(1920, 1080, (960.0, 950.0), TransformParams.from_aspect("9:16", zoom=1.8, headroom_y=-0.30))
    assert info_bot["hit_bottom_clamp"] == 1.0

    # 5) WB median eyedropper robustness against dark eyelash outlier pixels
    sclera = np.full((15, 15, 3), (200, 210, 220), dtype=np.uint8)  # BGR -> RGB (220, 210, 200)
    sclera[6, 6] = (10, 10, 10)  # Outlier dark eyelash pixel inside 3x3
    sclera[6, 8] = (10, 10, 10)
    wb_med = pick_white_balance(sclera, 7, 7, patch_size=3, method="median")
    wb_mean = pick_white_balance(sclera, 7, 7, patch_size=3, method="mean")
    assert wb_med.sampled_rgb == (220.0, 210.0, 200.0), f"Median failed to reject outliers: {wb_med.sampled_rgb}"
    assert wb_mean.sampled_rgb[0] < 180.0, f"Expected mean to be skewed by outliers: {wb_mean.sampled_rgb}"
    assert sample_patch_rgb(sclera, 7, 7, patch_size=5, method="median") == (220.0, 210.0, 200.0)

    # 6) Pick Target single-tile refresh (bounded) + sparse selection IdentityBank safety
    ffmpeg_path = find_ffmpeg()
    assert ffmpeg_path is not None
    work_dir = Path("test_outputs") / "phase_ab_test"
    work_dir.mkdir(parents=True, exist_ok=True)
    synth_video = _generate_synthetic_video(work_dir / "synth_ab.mp4", ffmpeg_path)
    synth_det = _SyntheticSceneDetector()
    meta, keyframes = extract_keyframes(
        synth_video, num_samples=12, detector=synth_det, proxy_max_dim=1280  # type: ignore[arg-type]
    )
    assert len(keyframes) == 12
    kf_mid = keyframes[5]
    kf_plus = resample_single_keyframe(
        synth_video, kf_mid.sample_index, kf_mid.timestamp + 1.5, detector=synth_det, proxy_max_dim=1280  # type: ignore[arg-type]
    )
    kf_lo = resample_single_keyframe(
        synth_video, 0, -5.0, detector=synth_det, proxy_max_dim=1280  # type: ignore[arg-type]
    )
    kf_hi = resample_single_keyframe(
        synth_video, 11, meta.duration + 10.0, detector=synth_det, proxy_max_dim=1280  # type: ignore[arg-type]
    )
    assert kf_plus is not None and kf_plus.timestamp > kf_mid.timestamp + 1.0
    assert kf_lo is not None and 0.0 <= kf_lo.timestamp <= 0.5
    assert kf_hi is not None and kf_hi.timestamp <= meta.duration + 0.1

    # Sparse IdentityBank check (1 of 12 and 3 of 12 selections, leaving others blank)
    reid = AppearanceReIDExtractor(device="auto")
    bank1 = IdentityBank()
    bank1.add_keyframe_selection(kf_plus, kf_plus.detections[0].det_id, reid_extractor=reid)
    assert bank1.num_samples == 1
    dummy_f = reid.extract(kf_plus.frame_bgr, [kf_plus.detections[0].bbox])[0]
    assert bank1.match_body(dummy_f) > 0.99
    assert bank1.match_face(np.ones(512, dtype=np.float32)) == 0.0
    assert bank1.match_negative_face(np.ones(512, dtype=np.float32)) == 0.0
    assert bank1.match_negative_body(dummy_f) >= 0.0

    # Offscreen TargetPickerDialog smoke check: refresh button, cycle targets, clean close
    dlg = TargetPickerDialog(
        video_path=str(synth_video),
        video_meta=meta,
        keyframes=keyframes,
        detector=synth_det,  # type: ignore[arg-type]
        one_euro_min_cutoff=0.30,
        deadzone_ratio=0.025,
    )
    try:
        assert len(dlg._tiles) == 12
        tile0 = dlg._tiles[0]
        assert tile0.btn_refresh.isVisible() or tile0.btn_refresh.text() == "↻"
        t_next, next_step = dlg._compute_next_resample_target(tile0)
        assert 0.0 <= t_next <= meta.duration and abs(t_next - tile0.keyframe.timestamp) >= 0.20
        assert next_step >= 1
        assert abs(dlg._one_euro_min_cutoff - 0.30) < 1e-6
    finally:
        dlg.close()
        app.processEvents()

    print(
        f"    OK [Phase A+B]: handheld defaults verified, headroom 0%->{head_ratio_0*100:.1f}% vs +8%->{head_ratio_up*100:.1f}%, "
        f"1080px preview sync & WB 3x3 median verified, single-tile refresh & sparse IdentityBank safe."
    )


def _build_asymmetric_color_chart() -> np.ndarray:
    """Create a 256x256 BGR uint8 test chart with 6 primaries, skin tone, neutrals, and RGB gradients."""
    chart = np.zeros((256, 256, 3), dtype=np.uint8)
    # Top 4x4 grid of flat color patches (each 64x32 -> top 128 rows)
    rgb_patches = [
        (220, 40, 35),    # Red
        (235, 220, 45),   # Yellow
        (45, 200, 60),    # Green
        (40, 210, 215),   # Cyan
        (40, 80, 230),    # Blue
        (210, 50, 195),   # Magenta
        (214, 158, 126),  # Skin Tone (~20 deg)
        (195, 130, 98),   # Deeper Skin Tone
        (128, 128, 128),  # Pure Neutral Gray
        (250, 250, 250),  # Pure Near-White
        (25, 25, 25),     # Dark Neutral
        (70, 70, 70),     # Mid-Dark Gray
        (240, 120, 20),   # Asymmetric Orange
        (20, 180, 90),    # Asymmetric Emerald
        (90, 30, 210),    # Asymmetric Violet
        (180, 230, 120),  # Asymmetric Chartreuse
    ]
    for idx, (rr, gg, bb) in enumerate(rgb_patches):
        r0 = (idx // 4) * 32
        c0 = (idx % 4) * 64
        chart[r0 : r0 + 32, c0 : c0 + 64] = (bb, gg, rr)

    # Bottom 128 rows: asymmetric R/G/B continuous ramps to catch any axis swap immediately
    xs = np.linspace(0, 255, 256, dtype=np.float32)
    ys = np.linspace(0, 255, 128, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    r_ramp = np.clip(gx, 0, 255).astype(np.uint8)
    g_ramp = np.clip(gy * 2.0, 0, 255).astype(np.uint8)
    b_ramp = np.clip(255.0 - 0.65 * gx - 0.7 * gy, 0, 255).astype(np.uint8)
    chart[128:, :, 0] = b_ramp
    chart[128:, :, 1] = g_ramp
    chart[128:, :, 2] = r_ramp
    return np.ascontiguousarray(chart)


def _write_synthetic_cube(
    path: Path,
    size: int = 17,
    domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0),
    domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Path:
    """Write an asymmetric synthetic .cube LUT with optional custom domain bounds."""
    lin = np.linspace(0.0, 1.0, size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(lin, lin, lin, indexing="ij")
    # Strongly asymmetric channel transform so R/G/B swaps are unmistakable
    out_r = np.clip(np.power(rr, 0.85) * 0.90 + 0.08 * gg, 0.0, 1.0)
    out_g = np.clip(np.power(gg, 1.12) * 0.88 + 0.06 * bb, 0.0, 1.0)
    out_b = np.clip(np.power(bb, 0.95) * 0.86 + 0.10 * rr, 0.0, 1.0)
    table = np.stack([out_r, out_g, out_b], axis=-1).reshape(-1, 3)
    lines = [
        f'TITLE "Synth_{size}"',
        f"LUT_3D_SIZE {size}",
        f"DOMAIN_MIN {domain_min[0]:.6f} {domain_min[1]:.6f} {domain_min[2]:.6f}",
        f"DOMAIN_MAX {domain_max[0]:.6f} {domain_max[1]:.6f} {domain_max[2]:.6f}",
    ]
    lines.extend(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in table.tolist())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_phase_cd_tests() -> None:
    """Verify Phase C (3-way LUT parity, 7 Color Slices, .cube, UI) and Phase D (Smart Auto Export)."""
    print("\n[Phase C+D] Verifying 3-way 33^3 LUT color parity, Color Slices, .cube, Smart Auto Export & UI...", flush=True)
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from core.color_grade import (
        COLOR_SLICE_ORDER,
        ColorSliceAdjustment,
        apply_grade_tensor,
        bake_lut3d,
        clear_lut_caches,
        default_color_slices,
        load_cube_lut,
        write_cube_lut,
    )
    from core.exporter import format_ffmpeg_lut3d_filter, recommend_export_profile
    from core.paths import safe_cuda_available
    from core.transform import RESOLUTION_PRESETS
    from ui.main_window import MainWindow

    ffmpeg_path = find_ffmpeg()
    assert ffmpeg_path is not None, "FFmpeg is required for Phase C+D lut3d parity test"

    work_dir = Path("test_outputs") / "phase_cd_test"
    work_dir.mkdir(parents=True, exist_ok=True)
    clear_lut_caches()

    # 1) .cube parser coverage (17^3, 33^3, 65^3 + custom DOMAIN_MIN/MAX + invalid file)
    lut17_path = _write_synthetic_cube(
        work_dir / "synth_17.cube",
        size=17,
        domain_min=(0.05, 0.02, 0.0),
        domain_max=(0.95, 0.98, 1.0),
    )
    lut33_path = _write_synthetic_cube(work_dir / "synth_33.cube", size=33)
    lut65_path = _write_synthetic_cube(work_dir / "synth_65.cube", size=65)
    c17 = load_cube_lut(lut17_path)
    c33 = load_cube_lut(lut33_path)
    c65 = load_cube_lut(lut65_path)
    assert c17.size == 17 and c17.table.shape == (17, 17, 17, 3)
    assert c17.domain_min == (0.05, 0.02, 0.0) and c17.domain_max == (0.95, 0.98, 1.0)
    assert c33.size == 33 and c33.table.shape == (33, 33, 33, 3)
    assert c65.size == 65 and c65.table.shape == (65, 65, 65, 3)

    bad_cube = work_dir / "bad.cube"
    bad_cube.write_text("LUT_3D_SIZE 4\n0.0 0.0 0.0\n", encoding="utf-8")
    try:
        load_cube_lut(bad_cube)
        raise AssertionError("Expected ValueError for truncated .cube LUT")
    except ValueError:
        pass

    # 2) Identity bypass check (including lut_intensity == 0.0)
    chart = _build_asymmetric_color_chart()
    bypass_params = ColorGradeParams(lut_path=str(lut17_path), lut_intensity=0.0)
    assert bypass_params.is_identity() is True
    assert apply_grade(chart, bypass_params, use_gpu=False) is chart

    # 3) Skin Tone neutral-background protection check
    skin_slices = default_color_slices()
    skin_slices["skin"] = ColorSliceAdjustment(hue=20.0, saturation=50.0, luminance=-30.0)
    skin_params = ColorGradeParams(slices=skin_slices)
    skin_out = apply_grade(chart, skin_params, use_gpu=False)
    skin_diff = float(np.abs(skin_out[32:64, 128:192].astype(np.float32) - chart[32:64, 128:192].astype(np.float32)).mean())
    gray_diff = int(np.abs(skin_out[64:96, 0:64].astype(np.int16) - chart[64:96, 0:64].astype(np.int16)).max())
    white_diff = int(np.abs(skin_out[64:96, 64:128].astype(np.int16) - chart[64:96, 64:128].astype(np.int16)).max())
    assert skin_diff >= 10.0, f"Expected skin slice to affect skin patch, got mean diff={skin_diff:.2f}"
    assert gray_diff == 0 and white_diff == 0, f"Skin slice leaked into neutral gray/white: gray={gray_diff}, white={white_diff}"

    # 4) 3-WAY COLOR PARITY TEST: NumPy Preview vs PyTorch (CUDA if avail) vs FFmpeg lut3d
    full_slices = {
        "red": ColorSliceAdjustment(hue=12.0, saturation=20.0, luminance=-10.0),
        "yellow": ColorSliceAdjustment(hue=-10.0, saturation=-15.0, luminance=8.0),
        "green": ColorSliceAdjustment(hue=15.0, saturation=25.0, luminance=-12.0),
        "cyan": ColorSliceAdjustment(hue=-14.0, saturation=18.0, luminance=-8.0),
        "blue": ColorSliceAdjustment(hue=10.0, saturation=30.0, luminance=-15.0),
        "magenta": ColorSliceAdjustment(hue=-12.0, saturation=20.0, luminance=10.0),
        "skin": ColorSliceAdjustment(hue=-5.0, saturation=-12.0, luminance=6.0),
    }
    full_c_grade = ColorGradeParams(
        temperature=18.0,
        tint=-8.0,
        exposure=0.20,
        contrast=15.0,
        highlights=-20.0,
        shadows=15.0,
        whites=20.0,
        blacks=-15.0,
        saturation=10.0,
        vibrance=12.0,
        slices=full_slices,
        lut_path=str(lut17_path),
        lut_intensity=0.75,
    )

    np_out = apply_grade(chart, full_c_grade, use_gpu=False)

    import torch
    dev = "cuda" if safe_cuda_available()[0] else "cpu"
    with torch.inference_mode():
        t_in = torch.from_numpy(chart).to(device=dev, dtype=torch.float32) * (1.0 / 255.0)
        t_out = apply_grade_tensor(t_in, full_c_grade)
        torch_out = torch.round(t_out * 255.0).clamp(0.0, 255.0).to(torch.uint8).cpu().numpy()

    baked_cube = write_cube_lut(
        bake_lut3d(full_c_grade, size=33),
        work_dir / "baked_33.cube",
        round_bias_8bit=True,
    )
    ff_proc = subprocess.run(
        [
            ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "256x256", "-i", "pipe:0",
            "-vf", format_ffmpeg_lut3d_filter(baked_cube),
            "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ],
        input=chart.tobytes(),
        capture_output=True,
        check=True,
    )
    ff_out = np.frombuffer(ff_proc.stdout, dtype=np.uint8).reshape(256, 256, 3)

    def _assert_parity(name_a: str, a: np.ndarray, name_b: str, b: np.ndarray) -> tuple[int, float]:
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
        max_d = int(diff.max())
        mean_d = float(diff.mean())
        assert max_d <= 1 and mean_d < 0.3, (
            f"Parity failed [{name_a} vs {name_b}]: max_abs_diff={max_d}, mean_abs_diff={mean_d:.4f}"
        )
        return max_d, mean_d

    np_pt_max, np_pt_mean = _assert_parity("NumPy", np_out, f"PyTorch({dev})", torch_out)
    np_ff_max, np_ff_mean = _assert_parity("NumPy", np_out, "FFmpeg_lut3d", ff_out)
    pt_ff_max, pt_ff_mean = _assert_parity(f"PyTorch({dev})", torch_out, "FFmpeg_lut3d", ff_out)

    # 5) Watermark isolation (grade MUST run before watermark compositing)
    logo_path = work_dir / "opaque_logo.png"
    logo_bgra = np.zeros((48, 48, 4), dtype=np.uint8)
    logo_bgra[:, :] = (230, 210, 40, 255)  # Opaque cyan-ish logo
    cv2.imwrite(str(logo_path), logo_bgra)
    wm_cfg = WatermarkConfig(
        enabled=True, mode="image", image_path=str(logo_path), image_scale=0.18, opacity=1.0, position="bottom-right"
    )
    wm_r = WatermarkRenderer()
    cpu_wm_only = wm_r.apply(np.zeros_like(chart), wm_cfg)
    cpu_wm_graded = wm_r.apply(apply_grade(chart, full_c_grade, use_gpu=False), wm_cfg)
    roi_info = wm_r.get_overlay_roi(chart.shape[1], chart.shape[0], wm_cfg)
    assert roi_info is not None
    x0, y0, x1, y1 = roi_info[1]
    wm_cpu_diff = int(np.abs(cpu_wm_graded[y0:y1, x0:x1].astype(np.int16) - cpu_wm_only[y0:y1, x0:x1].astype(np.int16)).max())
    assert wm_cpu_diff <= 1, f"CPU grading contaminated watermark ROI: max_diff={wm_cpu_diff}"

    if safe_cuda_available()[0]:
        gpu_r = GPUFrameRenderer(
            transform_params=TransformParams(output_width=256, output_height=256, zoom=1.0),
            grade_params=full_c_grade,
            watermark_cfg=wm_cfg,
            apply_grade_on_gpu=True,
        )
        gpu_wm_graded, _ = gpu_r.render_bgr(chart, (128.0, 128.0))
        wm_gpu_diff = int(np.abs(gpu_wm_graded[y0:y1, x0:x1].astype(np.int16) - cpu_wm_only[y0:y1, x0:x1].astype(np.int16)).max())
        assert wm_gpu_diff <= 1, f"GPU grading contaminated watermark ROI: max_diff={wm_gpu_diff}"

    # Verify FFmpeg CLI filter ordering (lut3d placed BEFORE scale=out_color_matrix=...)
    exporter = VideoExporter(ffmpeg_path=ffmpeg_path)
    meta_dummy = VideoMetadata(
        path="in.mp4", width=1920, height=1080, coded_width=1920, coded_height=1080,
        rotation=0, fps=30.0, duration=5.0, frame_count_estimate=150, time_base=1.0 / 30.0,
        has_audio=False, pix_fmt="yuv420p", video_codec="h264", video_bitrate_bps=12_000_000,
    )
    cmd_lut, _, _, _ = exporter.build_ffmpeg_command(
        "in.mp4", work_dir / "cmd_test.mp4", meta_dummy, 256, 256,
        ExportConfig(codec=ExportCodec.HEVC_8BIT, preserve_color_metadata=True),
        lut3d_cube_path=baked_cube,
    )
    vf_idx = cmd_lut.index("-vf") + 1
    vf_str = cmd_lut[vf_idx]
    assert vf_str.startswith("lut3d=file='") and "scale=out_color_matrix=" in vf_str
    assert vf_str.index("lut3d=") < vf_str.index("scale=out_color_matrix=")

    # 6) Preset backward compatibility & Phase C roundtrip
    legacy_v1_color = ColorGradeParams.from_dict(
        {"temperature": 5.0, "tint": -2.0, "exposure": 0.1, "contrast": 4.0, "highlights": -3.0, "shadows": 2.0, "saturation": 1.0, "vibrance": 3.0}
    )
    assert legacy_v1_color.whites == 0.0 and legacy_v1_color.blacks == 0.0
    assert not legacy_v1_color.has_active_slices() and legacy_v1_color.lut_path is None
    assert abs(legacy_v1_color.lut_intensity - 1.0) < 1e-6

    preset_c = StudioPreset(color=full_c_grade)
    preset_c_rt = StudioPreset.from_dict(preset_c.to_dict())
    assert preset_c_rt.color.to_dict() == full_c_grade.to_dict()

    # 7) Phase D: 720x1280 preset, is_10bit_source(), and Smart Auto Export 4 scenarios
    assert ("720x1280 (HD)", 720, 1280) in RESOLUTION_PRESETS["9:16"]

    def _mk_meta(w: int, h: int, fps: float, pix_fmt: str, bps: int, codec: str = "hevc") -> VideoMetadata:
        return VideoMetadata(
            path="s.mp4", width=w, height=h, coded_width=w, coded_height=h,
            rotation=0, fps=fps, duration=30.0, frame_count_estimate=int(30 * fps),
            time_base=1.0 / fps, pix_fmt=pix_fmt, video_codec=codec, video_bitrate_bps=bps,
        )

    assert _mk_meta(1920, 1080, 30.0, "yuv420p10le", 20_000_000).is_10bit_source() is True
    assert _mk_meta(1920, 1080, 30.0, "p010le", 20_000_000).is_10bit_source() is True
    assert _mk_meta(1920, 1080, 30.0, "yuv420p", 20_000_000).is_10bit_source() is False
    assert _mk_meta(1920, 1080, 30.0, "yuv410p", 20_000_000).is_10bit_source() is False

    nvenc_caps = {"hevc_nvenc": True, "hevc_nvenc_10bit": True, "h264_nvenc": True, "av1_nvenc": False}
    rec_4k60_10 = recommend_export_profile(_mk_meta(3840, 2160, 59.94, "yuv420p10le", 100_000_000), "9:16", nvenc_caps)
    assert (rec_4k60_10.output_width, rec_4k60_10.output_height) == (1440, 2560)
    assert rec_4k60_10.codec == ExportCodec.HEVC_10BIT and rec_4k60_10.encoder_backend == "hevc_nvenc"

    rec_1080_low = recommend_export_profile(_mk_meta(1920, 1080, 30.0, "yuv420p", 4_500_000, "h264"), "9:16", nvenc_caps)
    assert (rec_1080_low.output_width, rec_1080_low.output_height) == (1080, 1920)
    assert rec_1080_low.codec == ExportCodec.H264_8BIT
    assert rec_1080_low.rate_control == RateControlMode.AUTO_MATCH_SOURCE
    assert rec_1080_low.target_bitrate_mbps <= 4.5 * 1.25 + 1e-3

    rec_720 = recommend_export_profile(_mk_meta(1280, 720, 30.0, "yuv420p", 3_000_000, "h264"), "9:16", nvenc_caps)
    assert (rec_720.output_width, rec_720.output_height) == (720, 1280)
    assert rec_720.codec == ExportCodec.H264_8BIT
    assert rec_720.rate_control == RateControlMode.AUTO_MATCH_SOURCE
    assert rec_720.target_bitrate_mbps <= 3.0 * 1.25 + 1e-3

    rec_4k_vert = recommend_export_profile(_mk_meta(2160, 3840, 60.0, "yuv420p10le", 120_000_000), "9:16", nvenc_caps)
    assert (rec_4k_vert.output_width, rec_4k_vert.output_height) == (2160, 3840)
    assert rec_4k_vert.codec == ExportCodec.HEVC_10BIT

    # 8) Offscreen UI Smoke Test (Color sub-tabs, Histogram, Slices, LUT, Smart Auto Export card)
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QSpinBox
    from ui.theme import apply_dark_theme

    app = QApplication.instance() or QApplication([])
    apply_dark_theme(app)

    # 3b) Pixel-level check: SpinBox up/down arrows render bright silver-white on dark surface
    sb_test = QSpinBox()
    sb_test.resize(90, 28)
    sb_test.setValue(19)
    sb_test.show()
    app.processEvents()
    sb_img = sb_test.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    sb_arr = np.frombuffer(
        sb_img.constBits(), dtype=np.uint8
    ).reshape((sb_img.height(), sb_img.width(), 4))
    arrow_strip = sb_arr[:, sb_img.width() - 18 :, :3]
    assert int(arrow_strip.max()) >= 160, (
        f"SpinBox arrows not visible on dark theme (max RGB={int(arrow_strip.max())})"
    )
    sb_test.close()

    win = MainWindow()
    try:
        # Startup default for 9:16 is now 2K QHD (1440x2560)
        assert win.get_output_resolution() == (1440, 2560)
        assert win.inspector.histogram.height() == 68
        assert win.inspector.color_sub_stack.count() == 3
        assert len(win.inspector._slice_buttons) == len(COLOR_SLICE_ORDER) == 7
        assert win.inspector.chk_auto_apply_rec.isChecked() is True

        # Slice selection & modified dot marker
        win.inspector._select_color_slice("skin")
        win.inspector.sl_slice_sat.set_value(25.0, emit=True)
        assert "●" in win.inspector._slice_buttons["skin"].text()
        assert win.inspector.get_color_params().slices["skin"].saturation == 25.0

        # Bidirectional WB patch & Before/After sync + histogram update
        win.inspector.combo_wb_patch.setCurrentIndex(1)  # 5x5
        assert win.preview.wb_patch_size == 5 and win.preview.display._wb_patch_size == 5
        win.preview.render_frame(
            chart, 256, 256, (128.0, 128.0),
            TransformParams(output_width=256, output_height=256, zoom=1.0),
            full_c_grade, WatermarkConfig(enabled=False),
        )
        win.set_scope_visible(True, persist=False)
        win.inspector.update_histogram(win.preview.last_graded_bgr)
        assert win.inspector.histogram._y is not None

        # Smart Auto Export auto-apply + manual override protection + re-apply
        meta_4k = _mk_meta(3840, 2160, 59.94, "yuv420p10le", 100_000_000)
        win.video_meta = meta_4k
        win._encoder_caps = nvenc_caps
        win.inspector.set_export_context(meta_4k, 1440, 2560)
        win._refresh_smart_recommendation(apply_now=True)
        assert win.get_output_resolution() == (1440, 2560)
        assert win.inspector.get_export_codec() == ExportCodec.HEVC_10BIT
        assert win.inspector._export_user_customized is False

        # Manual change switches to customized and encoder probe refresh MUST NOT overwrite
        win.inspector.combo_codec.setCurrentIndex(win.inspector.combo_codec.findData(ExportCodec.H264_8BIT.value))
        assert win.inspector._export_user_customized is True
        if win._probe_worker is not None:
            win._probe_worker.wait(5000)
        win._on_encoder_probe_done(nvenc_caps)
        assert win.inspector.get_export_codec() == ExportCodec.H264_8BIT

        # Re-apply restores recommended profile
        win._on_reapply_recommendation()
        assert win.inspector.get_export_codec() == ExportCodec.HEVC_10BIT
        assert win.get_output_resolution() == (1440, 2560)
        assert win.inspector._export_user_customized is False
    finally:
        if win._probe_worker is not None:
            win._probe_worker.wait(5000)
        win.close()
        app.processEvents()

    print(
        f"    OK [Phase C+D]: 3-way parity NumPy↔PyTorch({dev}) max={np_pt_max}/mean={np_pt_mean:.3f}, "
        f"NumPy↔FFmpeg max={np_ff_max}/mean={np_ff_mean:.3f}, PyTorch↔FFmpeg max={pt_ff_max}/mean={pt_ff_mean:.3f}; "
        f"watermark isolated; 4 Smart Auto Export profiles & offscreen UI passed."
    )


def run_phase_e_tests() -> None:
    """Verify Phase E: 2:3, 3:2, and Custom mod-2 aspect ratios, Smart Export, Preset, real FFmpeg export & UI."""
    print("\n[Phase E] Verifying 2:3, 3:2, Custom mod-2 ratios, Smart Auto Export, FFmpeg exports & UI...", flush=True)
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from core.exporter import recommend_export_profile
    from core.transform import (
        ASPECT_PRESETS,
        RESOLUTION_PRESETS,
        compute_native_resolution_for_ratio,
        format_aspect_ratio_label,
        snap_even_dimension,
    )
    from ui.main_window import MainWindow

    # 1) Standard presets & mod-2 helpers
    assert "2:3" in ASPECT_PRESETS and "3:2" in ASPECT_PRESETS
    assert ("720x1080 (HD)", 720, 1080) in RESOLUTION_PRESETS["2:3"]
    assert ("1080x1620 (Full HD)", 1080, 1620) in RESOLUTION_PRESETS["2:3"]
    assert ("1440x2160 (Native 4K Crop)", 1440, 2160) in RESOLUTION_PRESETS["2:3"]
    assert ("1080x720 (HD)", 1080, 720) in RESOLUTION_PRESETS["3:2"]
    assert ("1620x1080 (Full HD)", 1620, 1080) in RESOLUTION_PRESETS["3:2"]
    assert ("3240x2160 (Native 4K Crop)", 3240, 2160) in RESOLUTION_PRESETS["3:2"]

    assert snap_even_dimension(1081) == 1082
    assert snap_even_dimension(319) == 320
    assert snap_even_dimension(4321) == 4320
    assert snap_even_dimension(1000) == 1000
    assert format_aspect_ratio_label(1080, 1620) == "2:3"
    assert format_aspect_ratio_label(1620, 1080) == "3:2"
    assert format_aspect_ratio_label(1080, 1350) == "4:5"
    assert "≈" in format_aspect_ratio_label(1002, 1502)

    nw, nh = compute_native_resolution_for_ratio(3840, 2160, 5.0, 7.0)
    assert nw % 2 == 0 and nh % 2 == 0 and nh == 2160 and abs((nw / nh) - (5.0 / 7.0)) < 0.01

    # 2) Zero black corners across 2:3, 3:2, and Custom with rotation
    white = np.full((1080, 1920, 3), 255, dtype=np.uint8)
    for out_w, out_h in ((1080, 1620), (1620, 1080), (1000, 1502), (1920, 822)):
        for rot in (-15.0, 0.0, 15.0):
            tp = TransformParams(output_width=out_w, output_height=out_h, zoom=1.0, rotation_deg=rot)
            for ctr in ((0.0, 0.0), (1919.0, 1079.0), (960.0, 540.0)):
                warped = transform_frame(white, ctr, tp, border_mode=cv2.BORDER_CONSTANT)
                assert int(warped.min()) >= 200, (
                    f"Black corner detected for {out_w}x{out_h} rot={rot} ctr={ctr}: min={int(warped.min())}"
                )

    # 3) Smart Auto Export recommendations for 2:3, 3:2, and Custom
    def _mk_meta(w: int, h: int, fps: float = 30.0, pix_fmt: str = "yuv420p", bps: int = 50_000_000) -> VideoMetadata:
        return VideoMetadata(
            path="s.mp4", width=w, height=h, coded_width=w, coded_height=h,
            rotation=0, fps=fps, duration=10.0, frame_count_estimate=int(10 * fps),
            time_base=1.0 / fps, pix_fmt=pix_fmt, video_codec="hevc", video_bitrate_bps=bps,
        )

    caps = {"hevc_nvenc": True, "hevc_nvenc_10bit": True, "h264_nvenc": True, "av1_nvenc": False}
    r_23_4k = recommend_export_profile(_mk_meta(3840, 2160, 60.0, "yuv420p10le", 100_000_000), "2:3", caps)
    assert (r_23_4k.output_width, r_23_4k.output_height) == (1440, 2160)
    assert r_23_4k.codec == ExportCodec.HEVC_10BIT
    r_23_1080 = recommend_export_profile(_mk_meta(1920, 1080, 30.0), "2:3", caps)
    assert (r_23_1080.output_width, r_23_1080.output_height) == (720, 1080)
    r_23_4kv = recommend_export_profile(_mk_meta(2160, 3840, 30.0), "2:3", caps)
    assert (r_23_4kv.output_width, r_23_4kv.output_height) == (2160, 3240)

    r_32_4k = recommend_export_profile(_mk_meta(3840, 2160, 30.0), "3:2", caps)
    assert (r_32_4k.output_width, r_32_4k.output_height) == (3240, 2160)
    r_32_1080 = recommend_export_profile(_mk_meta(1920, 1080, 30.0), "3:2", caps)
    assert (r_32_1080.output_width, r_32_1080.output_height) == (1620, 1080)
    r_32_720 = recommend_export_profile(_mk_meta(1280, 720, 30.0), "3:2", caps)
    assert (r_32_720.output_width, r_32_720.output_height) == (1080, 720)

    r_custom = recommend_export_profile(
        _mk_meta(3840, 2160, 30.0, "yuv420p10le", 60_000_000),
        "Custom",
        caps,
        custom_size=(1001, 1501),
    )
    assert (r_custom.output_width, r_custom.output_height) == (1002, 1502)
    assert r_custom.res_reason_key == "res_custom"
    assert r_custom.codec == ExportCodec.HEVC_10BIT

    # 4) StudioPreset JSON roundtrip + mod-2 sanitization
    for ar, w, h, ew, eh in (
        ("2:3", 1080, 1620, 1080, 1620),
        ("3:2", 1620, 1080, 1620, 1080),
        ("Custom", 1001, 1503, 1002, 1504),
    ):
        p = StudioPreset(aspect_ratio=ar, output_width=w, output_height=h)
        p_rt = StudioPreset.from_dict(p.to_dict())
        assert p_rt.aspect_ratio == ar
        assert (p_rt.output_width, p_rt.output_height) == (ew, eh)

    # 5) Real FFmpeg pipe export smoke test for 2:3 (720x1080) & Custom (960x1200)
    ffmpeg_path = find_ffmpeg()
    assert ffmpeg_path is not None
    work_dir = Path("test_outputs") / "phase_e_test"
    work_dir.mkdir(parents=True, exist_ok=True)
    tiny_src = work_dir / "tiny_16x9.mp4"
    subprocess.run(
        [
            ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=0.4",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
            "-pix_fmt", "yuv420p", str(tiny_src),
        ],
        check=True,
    )
    src_meta = VideoReader.probe(tiny_src)
    from core.tracker import TrackFrame, TrackResult, TrackerConfig
    dummy_track = TrackResult(
        video_meta=src_meta,
        config=TrackerConfig(),
        frames=[
            TrackFrame(
                frame_index=i,
                pts=i / 30.0,
                raw_center=(320.0, 180.0),
                smoothed_center=(320.0, 180.0),
                bbox=(220.0, 60.0, 420.0, 320.0),
                state="locked_body",
                confidence=0.95,
                face_similarity=0.0,
                body_similarity=0.9,
            )
            for i in range(12)
        ],
        warnings=[],
    )
    exporter = VideoExporter(ffmpeg_path=ffmpeg_path)
    for label, ow, oh in (("2x3", 720, 1080), ("custom", 960, 1200)):
        out_res = exporter.export(
            source_video=tiny_src,
            output_path=work_dir / f"export_{label}.mp4",
            track_result=dummy_track,
            transform_params=TransformParams(output_width=ow, output_height=oh, zoom=1.0, rotation_deg=5.0),
            export_config=ExportConfig(codec=ExportCodec.H264_8BIT, verbose=False),
        )
        pmeta = VideoReader.probe(out_res.output_path)
        assert (pmeta.width, pmeta.height) == (ow, oh), f"{label} wrong size: {pmeta.width}x{pmeta.height}"
        with VideoReader(out_res.output_path) as vr:
            fr0 = next(vr.iter_frames())
            corners = [fr0.bgr[0, 0], fr0.bgr[0, -1], fr0.bgr[-1, 0], fr0.bgr[-1, -1]]
            assert all(int(c.max()) > 5 for c in corners), f"{label} has black corner: {corners}"

    # 6) Offscreen UI smoke test: 2:3, 3:2, Custom controls, mod-2 snap, Fit to Source, Swap W/H, Match Source
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QSpinBox
    from ui.theme import apply_dark_theme

    app = QApplication.instance() or QApplication([])
    apply_dark_theme(app)

    # 3b) Pixel-level check: SpinBox up/down arrows render bright silver-white on dark surface
    sb_test = QSpinBox()
    sb_test.resize(90, 28)
    sb_test.setValue(19)
    sb_test.show()
    app.processEvents()
    sb_img = sb_test.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    sb_arr = np.frombuffer(
        sb_img.constBits(), dtype=np.uint8
    ).reshape((sb_img.height(), sb_img.width(), 4))
    arrow_strip = sb_arr[:, sb_img.width() - 18 :, :3]
    assert int(arrow_strip.max()) >= 160, (
        f"SpinBox arrows not visible on dark theme (max RGB={int(arrow_strip.max())})"
    )
    sb_test.close()

    win = MainWindow()
    try:
        assert win.combo_aspect.findData("2:3") >= 0
        assert win.combo_aspect.findData("3:2") >= 0
        assert win.combo_aspect.findData("Custom") >= 0
        assert win.inspector.gb_custom_res.isHidden() is True

        # Switch to 2:3 & 3:2
        win.combo_aspect.setCurrentIndex(win.combo_aspect.findData("2:3"))
        assert win.get_output_resolution() == (1080, 1620)
        assert win.inspector.gb_custom_res.isHidden() is True

        win.combo_aspect.setCurrentIndex(win.combo_aspect.findData("3:2"))
        assert win.get_output_resolution() == (1620, 1080)

        # Switch to Custom & verify odd -> even mod-2 snap + live sync
        win.video_meta = _mk_meta(3840, 2160, 30.0)
        win.combo_aspect.setCurrentIndex(win.combo_aspect.findData("Custom"))
        assert win.inspector.gb_custom_res.isHidden() is False
        win.inspector.spin_custom_w.setValue(1001)
        win.inspector.spin_custom_h.setValue(1503)
        assert win.get_output_resolution() == (1002, 1504)
        assert win.spin_custom_w.value() == 1002 and win.spin_custom_h.value() == 1504

        # Fit to Source with 5:7 ratio
        win.inspector.spin_ratio_w.setValue(5.0)
        win.inspector.spin_ratio_h.setValue(7.0)
        win.inspector.btn_apply_ratio.click()
        fw, fh = win.get_output_resolution()
        assert fw % 2 == 0 and fh == 2160 and abs((fw / fh) - (5.0 / 7.0)) < 0.01

        # Swap W/H
        win.inspector.btn_swap_wh.click()
        assert win.get_output_resolution() == (fh, fw)

        # Match Source
        win.inspector.btn_match_source.click()
        assert win.get_output_resolution() == (3840, 2160)
    finally:
        if win._probe_worker is not None:
            win._probe_worker.wait(5000)
        win.close()
        app.processEvents()

    print(
        "    OK [Phase E]: 2:3, 3:2, Custom mod-2 snap, Fit-to-Source, Swap W/H, "
        "Smart Export, Preset roundtrip & real FFmpeg exports (720x1080, 960x1200) passed."
    )


def run_v31_tests() -> None:
    """Verify v3.1 master clock/frame-drop, preview stream, audio fallback, proxy alignment, and Undo/Redo."""
    import collections
    import os
    import tempfile

    from core.color_grade import ColorSliceAdjustment, write_cube_lut
    from core.preview_player import (
        PlaybackClock,
        PreviewAudioPlayer,
        PreviewVideoStream,
        clear_decode_mode_cache,
        get_cached_decode_mode,
    )
    from core.video_io import VideoFrameData
    from ui.undo_manager import StudioUndoManager

    print("\n[v3.1] Running real-time clock, preview stream, audio fallback, alignment & Undo/Redo tests...")

    # 1) PlaybackClock monotonic audio priority + wall-clock fallback
    fake_t = [100.0]
    clk = PlaybackClock(start_pts=2.0, wall_clock_fn=lambda: fake_t[0])
    clk.start(2.0)
    assert abs(clk.current_pts() - 2.0) < 1e-6
    assert not clk.is_audio_master
    fake_t[0] = 100.25
    assert abs(clk.current_pts() - 2.25) < 1e-6
    # Audio takes over as master clock
    clk.update_audio_elapsed(0.30)
    assert clk.is_audio_master
    assert abs(clk.current_pts() - 2.30) < 1e-6
    # Audio jitter backwards never regresses clock
    clk.update_audio_elapsed(0.295)
    assert clk.current_pts() >= 2.30 - 1e-6
    # Audio stops -> smoothly re-anchors wall clock
    fake_t[0] = 101.0
    clk.update_audio_elapsed(None)
    assert not clk.is_audio_master
    assert abs(clk.current_pts() - 2.30) < 1e-6
    fake_t[0] = 101.20
    assert abs(clk.current_pts() - 2.50) < 1e-6

    # 2) Frame-dropping decision logic for slow 60fps consumer (45ms ticks -> 1.0x speed)
    fps = 60.0
    q: collections.deque[VideoFrameData] = collections.deque(
        VideoFrameData(index=i, pts=i / fps, dts=None, bgr=None) for i in range(180)
    )
    # Before first frame is due
    sel, drop = PlaybackClock.select_frame_from_queue(q, fps, now_pts=-0.05)
    assert sel is None and drop == 0
    total_dropped = 0
    last_pts = -1.0
    for step in range(1, 21):
        now_pts = step * 0.045  # 45ms render tick on 60fps stream
        sel, drop = PlaybackClock.select_frame_from_queue(q, fps, now_pts=now_pts)
        assert sel is not None, f"Expected frame at {now_pts:.3f}s"
        total_dropped += drop
        last_pts = sel.pts
        assert abs(sel.pts - now_pts) <= (1.0 / fps + 1e-3), (
            f"Selected frame PTS {sel.pts:.4f}s drifted from clock {now_pts:.4f}s"
        )
    assert total_dropped >= 25, f"Expected stale frames dropped under slow consumer, got {total_dropped}"
    assert abs(last_pts - 0.90) <= 0.025, f"Clock did not maintain 1.0x speed: last_pts={last_pts:.3f}"

    # 3) StudioUndoManager unit tests (60-step cap, dedup, redo branch clear, trajectory diff)
    um = StudioUndoManager(max_steps=60)
    base = StudioPreset().to_dict()
    um.reset(base)
    assert not um.can_undo() and not um.can_redo()
    assert um.push(base, "noop") is False  # identical snapshot deduplicated
    for i in range(1, 75):
        s = dict(base)
        s["zoom"] = 1.0 + i * 0.01
        assert um.push(s, f"z{i}") is True
    assert um.undo_count() == 60, f"Expected 60 undo steps max, got {um.undo_count()}"
    cur = um.current_state()
    assert cur is not None and abs(cur["zoom"] - 1.74) < 1e-6
    u1 = um.undo()
    assert u1 is not None and abs(u1["zoom"] - 1.73) < 1e-6
    assert um.can_redo() and um.redo_count() == 1
    # Branching clears redo
    s_branch = dict(u1)
    s_branch["rotation_deg"] = 2.0
    assert um.push(s_branch, "branch") is True
    assert not um.can_redo()
    # Trajectory recompute discrimination
    s_color_only = dict(s_branch)
    s_color_only["color"] = dict(s_branch["color"], exposure=0.5)
    assert StudioUndoManager.needs_trajectory_recompute(s_branch, s_color_only) is False
    assert StudioUndoManager.needs_trajectory_recompute(s_branch, base) is True

    # 4) PreviewVideoStream + PreviewAudioPlayer (headless safe fallback)
    ffmpeg_path = find_ffmpeg()
    assert ffmpeg_path is not None, "FFmpeg required for v3.1 stream tests"
    clear_decode_mode_cache()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        vid = _generate_synthetic_video(tmp_dir / "v31_src.mp4", ffmpeg_path)
        meta = VideoReader.probe(vid)
        assert meta.has_audio is True

        stream = PreviewVideoStream(
            path=str(vid),
            meta=meta,
            start_time=1.0,
            proxy_max_dim=960,
            buffer_size=12,
        )
        assert stream.start() is True
        # Wait briefly for producer to decode initial frames
        deadline = time.perf_counter() + 4.0
        while stream.buffered_count() < 2 and time.perf_counter() < deadline:
            time.sleep(0.02)
        assert stream.buffered_count() >= 1, "PreviewVideoStream produced no frames"
        fdata, _ = stream.pop_for_time(1.10)
        assert fdata is not None and fdata.bgr is not None
        assert max(fdata.bgr.shape[0], fdata.bgr.shape[1]) == 960, (
            f"Expected 960px proxy, got {fdata.bgr.shape[:2]}"
        )
        assert fdata.pts >= 0.99
        pw, ph = stream.proxy_size
        assert get_cached_decode_mode(str(vid), pw, ph) is not None
        stream.close()
        assert stream.buffered_count() == 0

        # Headless Qt UI integration: Audio fallback, proxy alignment, Undo/Redo
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])

        audio_player = PreviewAudioPlayer()
        assert audio_player.start(str(vid), 0.5, has_audio=True) is False  # offscreen safe degradation
        assert audio_player.start(str(vid), 0.0, has_audio=False) is False
        audio_player.set_muted(True)
        audio_player.set_volume(0.35)
        audio_player.pump()
        assert audio_player.elapsed_sec() is None
        audio_player.stop()

        win = MainWindow()
        try:
            win.load_video(str(vid), auto_open_picker=False)
            assert win.preview.btn_mute.isEnabled() is True
            win.preview.btn_mute.setChecked(True)
            assert win._audio_player.is_muted is True
            win.preview.sl_volume.setValue(42)
            assert abs(win._audio_player.volume - 0.42) < 1e-3

            # Sub-pixel alignment across 960 / 1280 / 1920 proxy sources
            with VideoReader(vid) as vr:
                f_hi = vr.read_frame_at_time(0.5, proxy_max_dim=1920)
            assert f_hi is not None and f_hi.bgr is not None
            f_1280 = cv2.resize(f_hi.bgr, (1280, 720), interpolation=cv2.INTER_AREA)
            f_960 = cv2.resize(f_hi.bgr, (960, 540), interpolation=cv2.INTER_AREA)
            tp_align = TransformParams.from_aspect("9:16", zoom=1.25, rotation_deg=3.5, headroom_y=0.05)
            wm_off = WatermarkConfig(enabled=False)
            cg_off = ColorGradeParams()
            renders = []
            for src_img, playing in ((f_960, True), (f_1280, False), (f_hi.bgr, False)):
                win.preview.render_frame(
                    source_bgr=src_img,
                    src_full_w=meta.width,
                    src_full_h=meta.height,
                    center_full_xy=(meta.width * 0.52, meta.height * 0.48),
                    transform_params=tp_align,
                    grade_params=cg_off,
                    watermark_cfg=wm_off,
                    proxy_max_dim_override=720,
                    is_playing=playing,
                )
                assert win.preview.last_graded_bgr is not None
                renders.append(win.preview.last_graded_bgr.copy())
            diff_960_1280 = float(np.mean(np.abs(renders[0].astype(np.float32) - renders[1].astype(np.float32))))
            diff_1280_1920 = float(np.mean(np.abs(renders[1].astype(np.float32) - renders[2].astype(np.float32))))
            assert diff_960_1280 < 3.5 and diff_1280_1920 < 3.0, (
                f"Proxy alignment drift too high: 960vs1280={diff_960_1280:.2f}, 1280vs1920={diff_1280_1920:.2f}"
            )

            # Undo / Redo: slider drag coalescing -> multiple value changes commit exactly 1 step
            win._undo_mgr.reset(win.get_current_preset().to_dict())
            win._refresh_undo_buttons()
            assert not win.btn_undo.isEnabled() and not win.btn_redo.isEnabled()

            sl_exp = win.inspector.sl_exposure
            sl_exp.slider.sliderPressed.emit()
            for v in (10, 20, 35, 50):  # 0.50 .. 2.50 EV? step=0.05 -> 2.50 max
                sl_exp.slider.setValue(v)
            sl_exp.slider.sliderReleased.emit()
            app.processEvents()
            assert win._undo_mgr.undo_count() == 1, (
                f"Expected 1 coalesced step for slider drag, got {win._undo_mgr.undo_count()}"
            )
            assert abs(win.inspector.sl_exposure.value() - 2.5) < 1e-3

            # Aspect Ratio / Custom resolution + Color Slice + .cube LUT + WB Pick
            idx_23 = win.combo_aspect.findData("2:3")
            win.combo_aspect.setCurrentIndex(idx_23)
            win.inspector._color_slices["skin"] = ColorSliceAdjustment(hue=4.0, saturation=-10.0, luminance=5.0)
            win.inspector.edit_committed.emit("slice_test")

            cube_path = tmp_dir / "test_v31.cube"
            write_cube_lut(
                np.stack(
                    np.meshgrid(
                        np.linspace(0, 1, 17, dtype=np.float32),
                        np.linspace(0, 1, 17, dtype=np.float32),
                        np.linspace(0, 1, 17, dtype=np.float32),
                        indexing="ij",
                    )[::-1],
                    axis=-1,
                ),
                cube_path,
            )
            win.inspector._lut_path = str(cube_path)
            win.inspector._lut_size = 17
            win.inspector.edit_committed.emit("load_lut")
            win.inspector.set_white_balance(12.0, -4.0)
            win.inspector.sl_zoom.set_value(1.4, emit=False)
            win.inspector.sl_zoom.editing_finished.emit()
            app.processEvents()

            saved_zoom = win.inspector.sl_zoom.value()
            saved_temp = win.inspector.sl_temp.value()
            saved_lut = win.inspector.get_color_params().lut_path
            assert abs(saved_zoom - 1.4) < 1e-3 and abs(saved_temp - 12.0) < 1e-3 and saved_lut == str(cube_path)
            assert win.btn_undo.isEnabled()

            # Accidental Reset Color -> Undo MUST recover exposure, slices, LUT, and WB completely!
            win.inspector.reset_color()
            assert abs(win.inspector.sl_exposure.value()) < 1e-6
            assert win.inspector.get_color_params().lut_path is None
            assert win.undo() is True
            assert abs(win.inspector.sl_exposure.value() - 2.5) < 1e-3
            assert abs(win.inspector.sl_temp.value() - 12.0) < 1e-3
            assert win.inspector.get_color_params().lut_path == str(cube_path)
            assert abs(win.inspector.get_color_params().slices["skin"].hue - 4.0) < 1e-3
            assert win.btn_redo.isEnabled()

            # Accidental Reset Framing -> Undo recovers zoom!
            win.inspector.reset_framing()
            assert abs(win.inspector.sl_zoom.value() - 1.0) < 1e-3
            assert win.undo() is True
            assert abs(win.inspector.sl_zoom.value() - 1.4) < 1e-3

            # Redo re-applies Reset Framing
            assert win.redo() is True
            assert abs(win.inspector.sl_zoom.value() - 1.0) < 1e-3
            assert win.undo() is True
            assert abs(win.inspector.sl_zoom.value() - 1.4) < 1e-3

            # Apply Preset -> Undo restores previous state
            preset_new = StudioPreset(aspect_ratio="16:9", output_width=1920, output_height=1080, zoom=1.8)
            win.apply_preset(preset_new, record_undo=True)
            assert win.combo_aspect.currentData() == "16:9"
            assert win.undo() is True
            assert win.combo_aspect.currentData() == "2:3"
            assert abs(win.inspector.sl_zoom.value() - 1.4) < 1e-3

            # Playback start/stop smoke in offscreen mode (async non-blocking start, no hang, clean close)
            win._start_playback()
            t_v31_pb = time.perf_counter()
            while (time.perf_counter() - t_v31_pb) < 4.0 and not win._is_playing:
                app.processEvents()
                time.sleep(0.01)
            assert win._is_playing is True
            win._on_play_tick()
            win._stop_playback()
            assert win._is_playing is False and win._play_stream is None
        finally:
            if win._probe_worker is not None:
                win._probe_worker.wait(5000)
            win.close()
            app.processEvents()

    print(
        f"    OK [v3.1]: clock/frame-drop (dropped={total_dropped}, last_pts={last_pts:.2f}s), "
        f"960px stream cache, audio offscreen fallback, proxy align "
        f"(960/1280={diff_960_1280:.2f}, 1280/1920={diff_1280_1920:.2f}), "
        f"60-step Undo/Redo + Reset recovery passed."
    )


def run_v32a_tests() -> None:
    """Verify Phase 3.2-A: 720p preview proxy, GPU 33^3 LUT cache, watermark fonts/snap, and Auto Zoom."""
    print(
        "\n[v3.2-A] Verifying preview proxy, GPU LUT cache, watermark fonts/snap, Auto Zoom & UI...",
        flush=True,
    )
    import os
    import shutil
    import tempfile
    import threading

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from core.color_grade import clear_lut_caches
    from core.paths import get_fonts_dir, safe_cuda_available, subprocess_no_window_kwargs
    from core.tracker import TrackFrame, TrackResult
    from core.preview_player import (
        PreviewVideoStream,
        cleanup_preview_proxy,
        generate_preview_proxy,
    )
    from core.transform import (
        TrajectoryStabilizationConfig,
        TransformParams,
        apply_stabilization_to_track,
        compute_clamped_affine,
        solve_auto_zoom_curve,
        solve_stabilized_trajectory,
    )
    from core.watermark import (
        WatermarkConfig,
        WatermarkRenderer,
        _find_font,
        import_custom_font,
        list_system_fonts,
    )
    from ui.main_window import MainWindow
    from ui.preset_io import StudioPreset
    from ui.preview_canvas import snap_watermark_position

    ffmpeg_path = find_ffmpeg()
    assert ffmpeg_path is not None, "FFmpeg is required for v3.2-A tests"

    with tempfile.TemporaryDirectory(prefix="autofancam_v32a_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # ------------------------------------------------------------------
        # 1) 720p Preview Proxy build / progress / cancel / stream / cleanup
        # ------------------------------------------------------------------
        src_mp4 = tmp_dir / "src_1080p.mp4"
        cmd_gen = [
            ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1920x1080:rate=30:duration=1.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.5",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_mp4),
        ]
        subprocess.run(cmd_gen, check=True, **subprocess_no_window_kwargs())
        src_meta = VideoReader.probe(src_mp4)

        pcts: list[int] = []
        proxy_out = generate_preview_proxy(
            source_path=src_mp4,
            meta=src_meta,
            proxy_max_dim=1280,
            prefer_nvenc=True,
            progress_callback=lambda p: pcts.append(p),
            ffmpeg_path=ffmpeg_path,
        )
        assert proxy_out.is_file() and proxy_out.stat().st_size > 1000
        assert pcts and pcts[-1] == 100, f"Expected progress callback to hit 100, got {pcts}"
        pmeta = VideoReader.probe(proxy_out)
        assert (pmeta.width, pmeta.height) == (1280, 720), f"Expected 1280x720 proxy, got {pmeta.width}x{pmeta.height}"
        assert not pmeta.has_audio, "Preview proxy must be video-only (-an)"

        # Verify PreviewVideoStream decodes from proxy file cleanly
        stream = PreviewVideoStream(
            path=str(proxy_out),
            meta=src_meta,
            start_time=0.0,
            proxy_max_dim=960,
            source_rotation_override=0,
            ffmpeg_path=ffmpeg_path,
        )
        assert stream.start() is True
        try:
            got_frame = None
            t0 = time.perf_counter()
            while (time.perf_counter() - t0) < 3.0:
                if stream.buffered_count() > 0:
                    got_frame, _ = stream.pop_for_time(10.0)
                    if got_frame is not None:
                        break
                time.sleep(0.02)
            assert got_frame is not None and got_frame.bgr is not None, "Proxy stream yielded no frame"
        finally:
            stream.close()

        # Verify cancellation terminates cleanly and leaves no output behind
        cancel_target = tmp_dir / "cancelled_proxy.mp4"
        evt = threading.Event()
        evt.set()
        cancelled_ok = False
        try:
            generate_preview_proxy(
                source_path=src_mp4,
                meta=src_meta,
                output_path=cancel_target,
                cancel_event=evt,
                ffmpeg_path=ffmpeg_path,
            )
        except InterruptedError:
            cancelled_ok = True
        assert cancelled_ok, "Expected InterruptedError when cancel_event is set"
        assert not cancel_target.exists() and not cancel_target.with_suffix(".tmp.mp4").exists()

        cleanup_preview_proxy(proxy_out)
        assert not proxy_out.exists(), "cleanup_preview_proxy failed to remove file"

        # ------------------------------------------------------------------
        # 2) Cached GPU 33^3 LUT matches CPU NumPy exactly
        # ------------------------------------------------------------------
        clear_lut_caches()
        chart = _build_asymmetric_color_chart()
        grade_p = ColorGradeParams(
            temperature=18.0,
            tint=-7.0,
            exposure=0.35,
            contrast=20.0,
            vibrance=25.0,
            saturation=12.0,
        )
        cpu_out = apply_grade(chart, grade_p, use_gpu=False)
        gpu_out = apply_grade(chart, grade_p, use_gpu=True)
        # Second call exercises cached GPU LUT tensor hit
        gpu_out_2 = apply_grade(chart, grade_p, use_gpu=True)
        lut_diff_arr = np.abs(cpu_out.astype(np.int16) - gpu_out.astype(np.int16))
        lut_diff = int(lut_diff_arr.max())
        lut_mean = float(lut_diff_arr.mean())
        lut_diff_2 = int(np.abs(gpu_out.astype(np.int16) - gpu_out_2.astype(np.int16)).max())
        assert lut_diff <= 1 and lut_mean < 0.05 and lut_diff_2 == 0, (
            f"GPU/CPU LUT mismatch: max={lut_diff}, mean={lut_mean:.5f}, repeat={lut_diff_2}"
        )

        # ------------------------------------------------------------------
        # 3) Watermark fonts, import, fallback & Smart Snap centerlines
        # ------------------------------------------------------------------
        fonts = list_system_fonts(force_refresh=True)
        assert len(fonts) >= 2, f"Expected >=2 system fonts, got {len(fonts)}"
        # Render with two distinct fonts and confirm glyph pixel difference
        f1_name, f1_path = fonts[0]
        f2_path = fonts[1][1]
        for _lbl, fp in fonts[1:]:
            if Path(fp).resolve() != Path(f1_path).resolve():
                f2_path = fp
                break

        base_canvas = np.full((360, 360, 3), 24, dtype=np.uint8)
        wm_r = WatermarkRenderer()
        img_f1 = wm_r.apply(
            base_canvas,
            WatermarkConfig(
                enabled=True,
                mode="text",
                text="AutoFancam",
                font_path=f1_path,
                font_size_ratio=0.10,
                position="custom",
                custom_x=0.5,
                custom_y=0.5,
            ),
        )
        img_f2 = wm_r.apply(
            base_canvas,
            WatermarkConfig(
                enabled=True,
                mode="text",
                text="AutoFancam",
                font_path=f2_path,
                font_size_ratio=0.10,
                position="custom",
                custom_x=0.5,
                custom_y=0.5,
            ),
        )
        font_diff = float(np.abs(img_f1.astype(np.float32) - img_f2.astype(np.float32)).mean())
        assert font_diff > 0.1, f"Expected distinct font renders, got mean diff={font_diff:.4f}"

        # Import test into fonts/ (and clean up the temporary copied file afterwards)
        copied_src = tmp_dir / f"v32a_testfont_{Path(f1_path).name}"
        shutil.copy2(f1_path, copied_src)
        _imp_name, imp_dest = import_custom_font(copied_src)
        try:
            imp_p = Path(imp_dest)
            assert imp_p.is_file() and imp_p.parent.resolve() == get_fonts_dir().resolve()
            # Missing path safe fallback
            fb_font = _find_font(str(tmp_dir / "nonexistent_font_xyz.ttf"), 24)
            assert fb_font is not None
        finally:
            try:
                Path(imp_dest).unlink(missing_ok=True)
            except Exception:
                pass
            list_system_fonts(force_refresh=True)

        # Smart Snap math tests
        sx, sy, fx, fy = snap_watermark_position(0.508, 0.492)
        assert sx == 0.5 and sy == 0.5 and fx is True and fy is True
        sx2, sy2, fx2, fy2 = snap_watermark_position(0.53, 0.30)
        assert abs(sx2 - 0.53) < 1e-6 and abs(sy2 - 0.30) < 1e-6 and fx2 is False and fy2 is False

        # Legacy 4-corner preset still renders cleanly
        legacy_wm = WatermarkConfig.from_dict(
            {"enabled": True, "mode": "text", "text": "Legacy", "position": "bottom-right"}
        )
        legacy_img = wm_r.apply(base_canvas, legacy_wm)
        assert int(np.abs(legacy_img.astype(np.int16) - base_canvas.astype(np.int16)).max()) > 50

        # ------------------------------------------------------------------
        # 4) Dynamic Auto Zoom (anti-breathing, sustained pull, safeguard, zero black corners)
        # ------------------------------------------------------------------
        src_w, src_h, fps = 3840, 2160, 30.0
        n_frames = 300  # 10s @ 30fps
        pts = [i / fps for i in range(n_frames)]
        base_tp = TransformParams(output_width=1080, output_height=1920, zoom=1.0, rotation_deg=0.0)

        # 4a) Anti-breathing: 1.0s arm raise (+30%) and 0.8s squat (-25%)
        h_breath = np.full(n_frames, 1400.0, dtype=np.float64)
        h_breath[60:90] = 1400.0 * 1.30   # 1.0s arm raise
        h_breath[180:204] = 1400.0 * 0.75 # 0.8s squat
        bb_breath = [(1920.0 - 200.0, 1080.0 - 0.5 * h, 1920.0 + 200.0, 1080.0 + 0.5 * h) for h in h_breath]
        az_cfg = TrajectoryStabilizationConfig(
            stationary_lock=True,
            vertical_lock=True,
            auto_zoom=True,
            auto_zoom_target_height=0.65,
            auto_zoom_max_zoom=2.20,
            auto_zoom_deadzone=0.08,
            auto_zoom_damping=1.0,
        )
        z_breath = solve_auto_zoom_curve(bb_breath, src_w, src_h, base_tp, az_cfg, fps=fps)
        breath_span = float(z_breath.max() - z_breath.min())
        assert breath_span < 0.03, f"Auto Zoom breathed too much on brief gestures: span={breath_span:.4f}x"

        # 4b) Sustained far walk: subject shrinks from 1400px -> 500px and stays for 4s
        n_walk = 360  # 12s
        pts_walk = [i / fps for i in range(n_walk)]
        h_walk = np.full(n_walk, 1400.0, dtype=np.float64)
        h_walk[90:150] = np.linspace(1400.0, 500.0, 60)
        h_walk[150:] = 500.0
        bb_walk = [(1920.0 - 200.0, 1080.0 - 0.5 * h, 1920.0 + 200.0, 1080.0 + 0.5 * h) for h in h_walk]
        z_walk = solve_auto_zoom_curve(bb_walk, src_w, src_h, base_tp, az_cfg, fps=fps)
        assert float(z_walk[20]) < 1.10
        assert 1.90 <= float(z_walk[-1]) <= 2.20 + 1e-6, f"Expected zoom toward max 2.20, got {z_walk[-1]:.3f}"
        max_step = float(np.max(np.abs(np.diff(z_walk))))
        assert max_step < 0.04, f"Auto Zoom step too abrupt: max_step={max_step:.4f}x/frame"

        # 4c) Safeguard: base_zoom > max_zoom must not crash or invert clip bounds
        high_base_tp = TransformParams(output_width=1080, output_height=1920, zoom=2.50, rotation_deg=0.0)
        low_cap_cfg = TrajectoryStabilizationConfig(auto_zoom=True, auto_zoom_max_zoom=1.80)
        z_safe = solve_auto_zoom_curve(bb_walk, src_w, src_h, high_base_tp, low_cap_cfg, fps=fps)
        assert np.allclose(z_safe, 2.50, atol=1e-6), "base_zoom > max_zoom safeguard failed"

        # 4d) Zero black corners + cooperation with rotation=8°, Stationary Lock, Vertical Lock & Headroom
        rot_tp = TransformParams(
            output_width=1080,
            output_height=1920,
            zoom=1.0,
            rotation_deg=8.0,
            headroom_x=0.05,
            headroom_y=0.04,
        )
        raw_c = [(1920.0 + 260.0 * math.sin(i / 45.0), 1080.0) for i in range(n_walk)]
        solved = solve_stabilized_trajectory(
            raw_centers=raw_c,
            smoothed_centers=raw_c,
            bboxes=bb_walk,
            pts=pts_walk,
            src_w=src_w,
            src_h=src_h,
            params=rot_tp,
            config=az_cfg,
            fps=fps,
        )
        assert solved.zooms is not None and len(solved.zooms) == n_walk
        dst_corners = np.array(
            [
                [0.0, 0.0, 1.0],
                [1079.0, 0.0, 1.0],
                [0.0, 1919.0, 1.0],
                [1079.0, 1919.0, 1.0],
            ],
            dtype=np.float64,
        ).T
        for i in range(0, n_walk, 3):
            tp_i = TransformParams(
                output_width=1080,
                output_height=1920,
                zoom=solved.zooms[i],
                rotation_deg=8.0,
                headroom_x=0.05,
                headroom_y=0.04,
            )
            m, _ = compute_clamped_affine(src_w, src_h, solved.centers[i], tp_i)
            m_inv = np.linalg.inv(np.vstack([m, [0.0, 0.0, 1.0]]))
            src_pts = (m_inv @ dst_corners)[:2, :]
            assert float(src_pts[0].min()) >= -0.01 and float(src_pts[0].max()) <= src_w - 0.99
            assert float(src_pts[1].min()) >= -0.01 and float(src_pts[1].max()) <= src_h - 0.99

        # 4e) Strict parity when auto_zoom=False
        off_cfg = TrajectoryStabilizationConfig(stationary_lock=False, vertical_lock=False, auto_zoom=False)
        t_frames = [
            TrackFrame(
                frame_index=i,
                pts=pts_walk[i],
                raw_center=raw_c[i],
                smoothed_center=raw_c[i],
                bbox=bb_walk[i],
                state="locked_face",
                confidence=0.95,
                face_similarity=0.9,
                body_similarity=0.9,
            )
            for i in range(45)
        ]
        tr_obj = TrackResult(
            video_meta=src_meta,
            config=TrackerConfig(verbose=False),
            frames=t_frames,
            warnings=[],
        )
        apply_stabilization_to_track(tr_obj, base_tp, off_cfg)
        assert getattr(tr_obj, "auto_zooms", []) == []
        for i, tf in enumerate(tr_obj.frames):
            assert abs(tf.smoothed_center[0] - raw_c[i][0]) == 0.0
            assert abs(tf.smoothed_center[1] - raw_c[i][1]) == 0.0

        # 4f) Export integration with Auto Zoom enabled
        tr_exp = TrackResult(
            video_meta=src_meta,
            config=TrackerConfig(verbose=False),
            frames=[
                TrackFrame(
                    frame_index=i,
                    pts=i / 30.0,
                    raw_center=(960.0, 540.0),
                    smoothed_center=(960.0, 540.0),
                    bbox=(760.0, 260.0, 1160.0, 820.0 - 4.0 * i),
                    state="locked_face",
                    confidence=0.95,
                    face_similarity=0.9,
                    body_similarity=0.9,
                )
                for i in range(45)
            ],
            warnings=[],
        )
        apply_stabilization_to_track(
            tr_exp,
            TransformParams(output_width=720, output_height=1280, zoom=1.0),
            az_cfg,
        )
        assert len(getattr(tr_exp, "auto_zooms", [])) == 45
        az_export_out = tmp_dir / "auto_zoom_out.mp4"
        exp_res = VideoExporter(ffmpeg_path=ffmpeg_path).export(
            source_video=src_mp4,
            output_path=az_export_out,
            track_result=tr_exp,
            transform_params=TransformParams(output_width=720, output_height=1280, zoom=1.0),
            grade_params=ColorGradeParams(),
            watermark_cfg=None,
            export_config=ExportConfig(
                codec=ExportCodec.H264_8BIT,
                rate_control=RateControlMode.CONSTANT_QUALITY,
                cq_value=24,
                verbose=False,
                ffmpeg_path=ffmpeg_path,
            ),
        )
        assert az_export_out.is_file() and exp_res.cfr_frames_written >= 30
        az_meta = VideoReader.probe(az_export_out)
        assert (az_meta.width, az_meta.height) == (720, 1280)

        # ------------------------------------------------------------------
        # 5) Headless UI smoke test + StudioPreset roundtrip + Undo/Redo
        # ------------------------------------------------------------------
        app = QApplication.instance() or QApplication([])
        win = MainWindow()
        try:
            win.inspector.chk_auto_zoom.setChecked(True)
            win.inspector.sl_auto_zoom_target.set_value(72.0, emit=True)
            win.inspector.sl_auto_zoom_max.set_value(2.40, emit=True)
            win.inspector._align_wm_center_x()
            assert abs(win.inspector.spin_wm_x.value() - 50.0) < 0.05
            win.inspector._align_wm_bottom_center()
            assert abs(win.inspector.spin_wm_x.value() - 50.0) < 0.05
            assert abs(win.inspector.spin_wm_y.value() - 90.0) < 0.05

            # Preset roundtrip preserves Auto Zoom & Watermark font_path
            preset = win.get_current_preset()
            preset.watermark.font_path = f1_path
            p_json = tmp_dir / "v32a_preset.json"
            preset.save_json(p_json)
            loaded = StudioPreset.load_json(p_json)
            assert loaded.auto_zoom_enabled is True
            assert abs(loaded.auto_zoom_target_height - 0.72) < 1e-4
            assert abs(loaded.auto_zoom_max_zoom - 2.40) < 1e-4
            assert loaded.watermark.font_path == f1_path

            # Undo restores Auto Zoom back to OFF
            assert win.undo() is True
            assert win.inspector.chk_auto_zoom.isChecked() is True
            win._commit_undo_snapshot("wm_check")
            win.preview.set_proxy_state("building", 42)
            assert "42" in win.preview.btn_proxy.text()
            win.preview.set_proxy_state("active")
            win.preview.set_proxy_state("bypassed")
            win.preview.set_proxy_state("idle")
        finally:
            if win._probe_worker is not None:
                win._probe_worker.wait(5000)
            win.close()
            app.processEvents()

    cuda_ok, _ = safe_cuda_available()
    print(
        f"    OK [v3.2-A]: 720p proxy (build/stream/cancel/cleanup), GPU LUT cache "
        f"(cuda={cuda_ok}, diff={lut_diff}), fonts ({len(fonts)} found) + snap guides, "
        f"Auto Zoom (breath={breath_span:.4f}x, walk_end={z_walk[-1]:.2f}x, max_step={max_step:.4f}x, zero black corners) passed."
    )


def run_v32b_tests() -> None:
    """Verify Phase 3.2-B: Rec.709 Vectorscope, Skin Scope ROI, Color Profiles & Undo isolation."""
    print(
        "\n[v3.2-B] Verifying Rec.709 Vectorscope, Skin Scope ROI, Color Profiles & UI...",
        flush=True,
    )
    import os
    import subprocess as _sp
    import tempfile

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from core.color_grade import ColorGradeParams, ColorSliceAdjustment, write_cube_lut
    from core.scopes import (
        SKIN_TONE_ANGLE_DEG,
        VECTORSCOPE_LIMIT,
        cbcr_angle_deg,
        compute_vectorscope,
        get_rec709_targets_75,
        make_click_skin_roi,
        rgb_to_rec709_cbcr,
    )
    from core.transform import TrajectoryStabilizationConfig
    from core.watermark import WatermarkConfig
    from ui.i18n import SUPPORTED_LANGUAGES, STRINGS, TOOLTIPS
    from ui.main_window import MainWindow
    from ui.preset_io import (
        delete_color_profile,
        list_color_profiles,
        load_color_profile,
        save_color_profile,
    )

    def _ang_diff(a: float, b: float) -> float:
        d = abs(a - b) % 360.0
        return min(d, 360.0 - d)

    # 1) Zero Qt import check for core.scopes
    chk = _sp.run(
        [
            sys.executable,
            "-c",
            "import sys, core.scopes; assert not any('PySide6' in k for k in sys.modules)",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert chk.returncode == 0, f"core.scopes imported PySide6: {chk.stderr}"

    # 2) Rec.709 6 primary/secondary angles (error < 1.0 deg) at both 75% and 100%
    targets = {t.code: t for t in get_rec709_targets_75()}
    assert set(targets.keys()) == {"R", "Mg", "B", "Cy", "G", "Yl"}
    max_ang_err = 0.0
    for code, t in targets.items():
        for scale in (0.75, 1.0):
            r_v = int(round((t.rgb_75[0] / 0.75) * scale * 255.0))
            g_v = int(round((t.rgb_75[1] / 0.75) * scale * 255.0))
            b_v = int(round((t.rgb_75[2] / 0.75) * scale * 255.0))
            patch = np.full((64, 64, 3), (b_v, g_v, r_v), dtype=np.uint8)
            res = compute_vectorscope(patch, grid_size=128)
            assert res is not None and res.sample_count > 0
            err = _ang_diff(res.mean_angle_deg, t.angle_deg)
            max_ang_err = max(max_ang_err, err)
            assert err < 1.0, (
                f"Rec.709 angle mismatch for {code}@{int(scale*100)}%: "
                f"got {res.mean_angle_deg:.2f}°, expected {t.angle_deg:.2f}° (err={err:.2f}°)"
            )

    # 3) Standard skin tone RGB(214, 158, 126) lands near 123 deg Skin Tone Line
    skin_patch = np.full((64, 64, 3), (126, 158, 214), dtype=np.uint8)  # BGR
    skin_res = compute_vectorscope(skin_patch, grid_size=128)
    assert skin_res is not None
    skin_err = _ang_diff(skin_res.mean_angle_deg, SKIN_TONE_ANGLE_DEG)
    assert skin_err < 6.0, (
        f"Skin tone RGB(214,158,126) too far from 123° I-Line: got {skin_res.mean_angle_deg:.2f}°"
    )

    # 4) Performance benchmark on 405x720 preview frame
    rng = np.random.default_rng(42)
    perf_frame = rng.integers(0, 256, size=(720, 405, 3), dtype=np.uint8)
    _ = compute_vectorscope(perf_frame, grid_size=128)  # warmup
    t0 = time.perf_counter()
    for _ in range(25):
        _ = compute_vectorscope(perf_frame, grid_size=128)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 25.0
    assert avg_ms < 5.0, f"Vectorscope too slow on 405x720 frame: {avg_ms:.2f}ms/frame"

    # 5) Red background + central skin patch ROI isolation
    comp = np.full((400, 400, 3), (20, 20, 220), dtype=np.uint8)  # BGR: strong Red
    comp[160:240, 160:240] = (126, 158, 214)  # BGR: central 80x80 skin patch
    full_res = compute_vectorscope(comp, roi=None, grid_size=128)
    roi_res = compute_vectorscope(comp, roi=(0.45, 0.45, 0.10, 0.10), grid_size=128)
    assert full_res is not None and roi_res is not None
    assert _ang_diff(full_res.mean_angle_deg, targets["R"].angle_deg) < 5.0
    assert _ang_diff(roi_res.mean_angle_deg, skin_res.mean_angle_deg) < 0.2
    # Confirm 100% of non-zero density bins in ROI sit inside the skin bin (zero red leak)
    red_cb, red_cr = rgb_to_rec709_cbcr(220.0 / 255.0, 20.0 / 255.0, 20.0 / 255.0)
    ry_nz, rx_nz = np.nonzero(roi_res.counts > 0)
    assert ry_nz.size > 0
    for gy_i, gx_i in zip(ry_nz.tolist(), rx_nz.tolist()):
        bin_cb = ((gx_i / 127.0) * 2.0 - 1.0) * VECTORSCOPE_LIMIT
        bin_cr = (1.0 - (gy_i / 127.0) * 2.0) * VECTORSCOPE_LIMIT
        ang = cbcr_angle_deg(bin_cb, bin_cr)
        assert _ang_diff(ang, skin_res.mean_angle_deg) < 4.0, (
            f"Background leaked into Skin ROI scope at angle {ang:.2f}°"
        )
        assert math.hypot(bin_cb - red_cb, bin_cr - red_cr) > 0.15

    # Click ROI helper clamping
    c_mid = make_click_skin_roi(0.5, 0.5, 0.08)
    assert all(abs(a - b) < 1e-6 for a, b in zip(c_mid, (0.46, 0.46, 0.08, 0.08)))
    c_tl = make_click_skin_roi(0.0, 0.0, 0.08)
    assert all(abs(a - b) < 1e-6 for a, b in zip(c_tl, (0.0, 0.0, 0.08, 0.08)))
    c_br = make_click_skin_roi(1.0, 1.0, 0.08)
    assert all(abs(a - b) < 1e-6 for a, b in zip(c_br, (0.92, 0.92, 0.08, 0.08)))

    # 6) 4-language i18n completeness for all keys
    ref_s = set(STRINGS["en"].keys())
    ref_t = set(TOOLTIPS["en"].keys())
    for lang_code, _ in SUPPORTED_LANGUAGES:
        assert set(STRINGS[lang_code].keys()) == ref_s, f"STRINGS mismatch in {lang_code}"
        assert set(TOOLTIPS[lang_code].keys()) == ref_t, f"TOOLTIPS mismatch in {lang_code}"

    # 7) Standalone Color Profile IO + strict isolation + 1-step Undo without trajectory recompute + UI smoke
    app = QApplication.instance() or QApplication([])
    with tempfile.TemporaryDirectory(prefix="autofancam_v32b_") as tmp_str:
        tmp_dir = Path(tmp_str)
        prof_dir = tmp_dir / "color_profiles"
        cube_path = tmp_dir / "v32b_lut.cube"
        write_cube_lut(
            np.stack(
                np.meshgrid(
                    np.linspace(0, 1, 17, dtype=np.float32),
                    np.linspace(0, 1, 17, dtype=np.float32),
                    np.linspace(0, 1, 17, dtype=np.float32),
                    indexing="ij",
                )[::-1],
                axis=-1,
            ),
            cube_path,
        )

        custom_grade = ColorGradeParams(
            temperature=16.5,
            tint=-5.5,
            exposure=0.45,
            contrast=18.0,
            highlights=-22.0,
            shadows=24.0,
            whites=10.0,
            blacks=-12.0,
            saturation=9.0,
            vibrance=15.0,
            slices={
                "skin": ColorSliceAdjustment(hue=3.5, saturation=-8.0, luminance=6.0),
                "red": ColorSliceAdjustment(hue=-2.0, saturation=12.0, luminance=-4.0),
            },
            lut_path=str(cube_path),
            lut_intensity=0.72,
        )
        saved_path = save_color_profile("Stage Warm Look", custom_grade, profiles_dir=prof_dir)
        listed = list_color_profiles(prof_dir)
        assert len(listed) == 1 and listed[0][0] == "Stage Warm Look"
        reloaded = load_color_profile(saved_path)
        assert reloaded.to_dict()["color"] == custom_grade.to_dict()

        win = MainWindow()
        try:
            win.inspector._color_profiles_dir = prof_dir
            win.inspector.refresh_color_profiles()
            assert win.inspector.combo_color_profile.count() == 2

            # Configure non-default Framing / Aspect / Auto Zoom / Watermark / Export
            idx_23 = win.combo_aspect.findData("2:3")
            win.combo_aspect.setCurrentIndex(idx_23)
            win.inspector.sl_zoom.set_value(1.35, emit=False)
            win.inspector.set_stabilization_config(
                TrajectoryStabilizationConfig(
                    stationary_lock=True,
                    vertical_lock=True,
                    auto_zoom=True,
                    auto_zoom_max_zoom=2.40,
                ),
                emit=False,
            )
            win.inspector.set_watermark_config(
                WatermarkConfig(enabled=True, mode="text", text="TestWM", opacity=0.75)
            )
            win.inspector.set_export_settings(
                codec=ExportCodec.HEVC_10BIT,
                rate_control=RateControlMode.CUSTOM_VBR,
                target_bitrate_mbps=75.0,
            )
            win._undo_mgr.reset(win.get_current_preset().to_dict())
            win._refresh_undo_buttons()

            snap_before = win.get_current_preset().to_dict()
            recompute_calls = [0]
            orig_recompute = win._recompute_trajectory

            def _spy_recompute() -> None:
                recompute_calls[0] += 1
                orig_recompute()

            win._recompute_trajectory = _spy_recompute  # type: ignore[method-assign]

            # Apply standalone Color Profile -> only Color changes, 0 trajectory recomputes, 1 undo step
            assert win.inspector.apply_color_profile_path(saved_path, commit_undo=True) is True
            snap_after = win.get_current_preset().to_dict()
            assert snap_after["color"] == custom_grade.to_dict()
            for key in (
                "aspect_ratio",
                "output_width",
                "output_height",
                "zoom",
                "rotation_deg",
                "headroom_x",
                "headroom_y",
                "auto_zoom_enabled",
                "auto_zoom_max_zoom",
                "watermark",
                "export_codec",
                "rate_control_mode",
                "target_bitrate_mbps",
            ):
                assert snap_after[key] == snap_before[key], (
                    f"Color Profile modified unrelated key '{key}': {snap_before[key]} -> {snap_after[key]}"
                )
            assert recompute_calls[0] == 0, "Applying Color Profile triggered trajectory recompute!"
            assert win._undo_mgr.undo_count() == 1

            # Undo restores previous color without triggering trajectory recompute
            assert win.undo() is True
            snap_undo = win.get_current_preset().to_dict()
            assert snap_undo["color"] == snap_before["color"]
            assert recompute_calls[0] == 0, "Undoing Color Profile triggered trajectory recompute!"

            # Delete Color Profile & refresh combo
            assert delete_color_profile(saved_path) is True
            assert list_color_profiles(prof_dir) == []
            win.inspector.refresh_color_profiles()
            assert win.inspector.combo_color_profile.count() == 1

            # UI Smoke: in-place scope switching & WB Eyedropper <-> Skin ROI mutual exclusion
            cs = win.inspector.color_scope
            assert cs.mode() == "histogram"
            assert cs.histogram.height() == 68
            assert cs.btn_skin_roi.isHidden()

            win.preview.set_eyedropper_mode(True)
            assert win.preview.display.eyedropper_active is True

            cs.set_mode("vectorscope", emit=True)
            assert cs.mode() == "vectorscope"
            assert cs.vectorscope.height() == 156
            assert not cs.btn_skin_roi.isHidden()
            assert cs.histogram.isHidden()

            cs.btn_skin_roi.setChecked(True)
            assert win.preview.display.skin_roi_active is True
            assert win.preview.display.eyedropper_active is False, (
                "Enabling Skin ROI must automatically disable WB Eyedropper"
            )

            # Turning WB Eyedropper back ON disables Skin ROI
            win.preview.set_eyedropper_mode(True)
            assert win.preview.display.eyedropper_active is True
            assert win.preview.display.skin_roi_active is False
            assert cs.btn_skin_roi.isChecked() is False

            # Simulate single click ROI on PreviewCanvas display
            win.set_scope_visible(True, persist=False)
            win.preview.display.set_preview_bgr(comp)
            win.preview.display.resize(400, 400)
            cs.btn_skin_roi.setChecked(True)
            rect = win.preview.display._compute_draw_rect()
            center_pt = QPointF(rect.center().x(), rect.center().y())
            ev_press = QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                center_pt,
                center_pt,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            ev_rel = QMouseEvent(
                QMouseEvent.Type.MouseButtonRelease,
                center_pt,
                center_pt,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
            win.preview._last_graded_bgr = comp
            win.preview.display.mousePressEvent(ev_press)
            win.preview.display.mouseReleaseEvent(ev_rel)
            assert win.preview.skin_roi is not None
            assert cs._skin_roi is not None
            assert not cs.btn_clear_roi.isHidden()
            assert cs.vectorscope._result is not None
            assert _ang_diff(cs.vectorscope._result.mean_angle_deg, skin_res.mean_angle_deg) < 1.0

            # Clear ROI returns to full-frame vectorscope
            cs.btn_clear_roi.click()
            assert win.preview.skin_roi is None
            assert cs._skin_roi is None
            assert cs.btn_clear_roi.isHidden()
            assert cs.vectorscope._result is not None
            assert _ang_diff(cs.vectorscope._result.mean_angle_deg, targets["R"].angle_deg) < 5.0

            # 4-language live retranslate smoke
            for lang_code, _ in SUPPORTED_LANGUAGES:
                win.set_language_code(lang_code, persist=False)
                app.processEvents()
        finally:
            if win._probe_worker is not None:
                win._probe_worker.wait(5000)
            win.close()
            app.processEvents()

    print(
        f"    OK [v3.2-B]: Rec.709 6-primary (max_err={max_ang_err:.2f}°), "
        f"Skin I-Line (err={skin_err:.2f}°), 405x720={avg_ms:.2f}ms/frame, "
        f"ROI isolation (100% skin), Color Profile isolation/undo (0 traj recomputes) & UI smoke passed."
    )


def run_v33_tests() -> None:
    """Phase 3.3 tests: SegmentPlan, playback skip, keep-range tracking, 4 transitions, Batch Split & UI."""
    import os
    import threading
    import av
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication, QLineEdit

    from core.color_grade import ColorGradeParams
    from core.exporter import (
        ExportCodec,
        ExportConfig,
        VideoExporter,
        build_segment_audio_filtergraph,
        quantize_segment_plan,
    )
    from core.paths import safe_cuda_available
    from core.sampler import IdentityBank, PersonDetection, extract_keyframes
    from core.segments import (
        ExportMode,
        SegmentPlan,
        TransitionType,
        build_segment_output_filename,
        clamp_timestamp_to_ranges,
        is_range_covered_by,
        normalize_keep_ranges,
        sample_timestamps_in_ranges,
        sanitize_segment_label,
    )
    from core.tracker import DualLockTracker, TrackFrame, TrackResult, TrackerConfig, recompute_smoothing
    from core.transform import (
        TransformParams,
        apply_stabilization_to_track,
        default_handheld_stabilization_config,
    )
    from core.video_io import VideoReader
    from core.watermark import WatermarkConfig
    from ui.i18n import get_language, set_language
    from ui.main_window import MainWindow
    from ui.undo_manager import StudioUndoManager

    print("\n[v3.3] Running SegmentPlan, playback skip, keep-range tracking, 4 transitions, Batch Split & UI tests...")

    # 1) SegmentPlan model invariants & non-destructive edits
    plan = SegmentPlan.full_video(10.0)
    assert plan.is_full_single_segment(), "Fresh full-video plan must take fast path"
    assert abs(plan.effective_duration_sec() - 10.0) < 1e-6

    # Too-short boundary rejection (< 0.10s)
    assert not plan.set_in(0.05)
    assert not plan.set_out(9.95)
    assert not plan.split_at(0.02)

    assert plan.set_in(1.0)
    assert len(plan.segments) == 2 and not plan.segments[0].enabled and plan.segments[1].enabled
    assert not plan.is_full_single_segment()
    assert plan.set_out(9.0)
    assert len(plan.segments) == 3 and plan.segments[1].enabled and not plan.segments[2].enabled
    assert plan.split_at(4.0) and plan.split_at(6.0)
    assert len(plan.segments) == 5
    # Disable middle segment [4.0, 6.0] (index 2)
    assert plan.toggle_segment_enabled(2)
    assert [round(s.start_sec, 2) for s in plan.enabled_segments()] == [1.0, 6.0]
    assert abs(plan.effective_duration_sec() - 6.0) < 1e-6

    # Cross dissolve overlap deduction & clamp
    plan.set_transition(TransitionType.CROSS_DISSOLVE, 0.5)
    assert abs(plan.effective_duration_sec() - 5.5) < 1e-6
    plan.set_transition(TransitionType.DIP_BLACK, 0.5)
    assert abs(plan.effective_duration_sec() - 6.0) < 1e-6

    # Guard: refuse disabling last remaining enabled segment
    assert plan.set_segment_enabled(1, False)
    assert not plan.set_segment_enabled(3, False), "Must refuse disabling last enabled segment"
    assert plan.set_segment_enabled(1, True)
    assert plan.set_segment_label(1, "intro")
    assert plan.set_segment_label(3, "chorus/final*")

    # Serialization round-trip
    restored = SegmentPlan.from_dict(plan.to_dict())
    assert len(restored.segments) == len(plan.segments)
    assert restored.enabled_ranges() == plan.enabled_ranges()
    assert restored.transition_type == TransitionType.DIP_BLACK
    assert restored.segments[3].label == "chorus/final*"

    # Reset full
    assert plan.reset_full()
    assert plan.is_full_single_segment()

    # Filename sanitization
    assert sanitize_segment_label("CON") == "CON_clip"
    assert sanitize_segment_label('  chorus: part 1 / *?  ') == "chorus_part_1"
    fn1 = build_segment_output_filename("aespa:live*2026", 1, 4, "ending_fairy", "mp4")
    fn2 = build_segment_output_filename("my_fancam", 2, 12, "", ".mov")
    fn3 = build_segment_output_filename("my_fancam", 1, 3, "副歌/特寫", ".mp4")
    assert fn1 == "aespa_live_2026_01_ending_fairy.mp4", fn1
    assert fn2 == "my_fancam_02.mov", fn2
    assert fn3 == "my_fancam_01_副歌_特寫.mp4", fn3
    assert is_range_covered_by(1.0, 3.0, [(0.8, 3.2)])
    assert not is_range_covered_by(1.0, 5.0, [(0.8, 3.2)])

    # 2) WYSIWYG playback skip resolution
    skip_plan = SegmentPlan.full_video(10.0)
    skip_plan.split_at(3.0)
    skip_plan.split_at(6.0)
    skip_plan.set_segment_enabled(1, False)  # Keep [0..3] and [6..10]
    assert abs((skip_plan.resolve_playback_start(4.2) or 0.0) - 6.0) < 1e-6
    assert abs((skip_plan.resolve_playback_start(9.99) or 0.0) - 0.0) < 1e-6
    assert skip_plan.resolve_playback_tick(1.5, fps=30.0) == ("continue", None)
    act, tgt = skip_plan.resolve_playback_tick(2.99, fps=30.0)
    assert act == "jump" and tgt is not None and abs(tgt - 6.0) < 1e-6, (act, tgt)
    act_end, _ = skip_plan.resolve_playback_tick(9.99, fps=30.0)
    assert act_end == "stop", act_end

    # Contiguous enabled split must NOT jump/pause
    contig_plan = SegmentPlan.full_video(10.0)
    contig_plan.split_at(5.0)
    assert contig_plan.resolve_playback_tick(4.99, fps=30.0) == ("continue", None)

    # 3) Enabled-segment keyframe sampling & segmented tracking with 0 AI calls in disabled gap
    ffmpeg_path = find_ffmpeg()
    assert ffmpeg_path is not None, "FFmpeg must be available"
    work_dir = Path("test_outputs") / "v33a"
    work_dir.mkdir(parents=True, exist_ok=True)
    vid = _generate_synthetic_video(work_dir / "synth_trim.mp4", ffmpeg_path)  # 4.0s @ 30fps

    keep_ranges = [(0.4, 1.4), (2.6, 3.6)]
    norm_r = normalize_keep_ranges(keep_ranges, 4.0)
    sampled_ts = sample_timestamps_in_ranges(norm_r, 12)
    assert len(sampled_ts) == 12
    for t in sampled_ts:
        assert any(s - 1e-4 <= t <= e + 1e-4 for s, e in norm_r), f"Out of range ts={t}"
    assert clamp_timestamp_to_ranges(2.0, norm_r) in (
        clamp_timestamp_to_ranges(1.4, norm_r),
        clamp_timestamp_to_ranges(2.6, norm_r),
    )

    class _StubDetector:
        device_summary = "stub"

        def __init__(self) -> None:
            self.calls = 0

        def detect(self, frame_bgr, conf=0.35, scale_to=None):
            self.calls += 1
            h, w = frame_bgr.shape[:2]
            sx = (scale_to[0] / float(w)) if scale_to else 1.0
            sy = (scale_to[1] / float(h)) if scale_to else 1.0
            return [
                PersonDetection(
                    det_id=0,
                    bbox=(80 * sx, 40 * sy, 160 * sx, 200 * sy),
                    confidence=0.95,
                    area=(80 * sx) * (160 * sy),
                )
            ]

        def detect_batch(self, frames_bgr, conf=0.35, scale_to=None):
            return [self.detect(f, conf=conf, scale_to=scale_to) for f in frames_bgr]

    class _StubReID:
        device_summary = "stub"

        def extract(self, frame_bgr, boxes):
            from core.reid import BodyFeature

            vec = np.zeros(8, dtype=np.float32)
            vec[0] = 1.0
            col = np.zeros(8, dtype=np.float32)
            col[0] = 1.0
            return [BodyFeature(deep_embedding=vec, color_descriptor=col) for _ in boxes]

        def extract_batch(self, frames_bgr, boxes_per_frame):
            return [self.extract(f, b) for f, b in zip(frames_bgr, boxes_per_frame)]

    det_kf = _StubDetector()
    _meta, kfs = extract_keyframes(
        vid, num_samples=12, detector=det_kf, keep_ranges=keep_ranges
    )
    assert len(kfs) == 12
    for kf in kfs:
        assert any(s - 0.12 <= kf.timestamp <= e + 0.12 for s, e in keep_ranges), (
            f"Keyframe leaked into skipped range: {kf.timestamp:.3f}s"
        )

    det_trk = _StubDetector()
    bank = IdentityBank()
    bank.add_sample(
        kfs[0].frame_bgr,
        (80.0, 40.0, 160.0, 200.0),
        timestamp=kfs[0].timestamp,
        reid_extractor=_StubReID(),
    )
    tracker = DualLockTracker(
        config=TrackerConfig(detect_stride=1, verbose=False, use_hw_decode=False),
        detector=det_trk,
        reid_extractor=_StubReID(),
        enable_face=False,
    )
    res = tracker.track_video(vid, bank, keep_ranges=keep_ranges)
    assert res.tracked_ranges is not None and len(res.tracked_ranges) == 2
    assert [f.frame_index for f in res.frames] == list(range(len(res.frames)))
    disabled_cnt = sum(1 for f in res.frames if f.state == "untracked_disabled")
    assert disabled_cnt > 30, f"Expected untracked disabled gap frames, got {disabled_cnt}"
    assert det_trk.calls < 90, f"Expected disabled gap to skip AI inference, got {det_trk.calls} calls"

    # Segment-isolated smoothing & stabilization must not crash or bleed
    recompute_smoothing(res, one_euro_min_cutoff=0.35, deadzone_ratio=0.02)
    stab_cfg = default_handheld_stabilization_config()
    stab_cfg.auto_zoom = True
    apply_stabilization_to_track(res, TransformParams.from_aspect("9:16"), stab_cfg)
    assert len(getattr(res, "stabilization_states", [])) == len(res.frames)
    assert len(getattr(res, "auto_zooms", [])) == len(res.frames)

    # Save/load round-trip preserves tracked_ranges
    trk_json = work_dir / "track_seg.json"
    res.save(trk_json)
    res_loaded = res.load(trk_json)
    assert res_loaded.tracked_ranges == res.tracked_ranges

    # 4) Headless Qt UI smoke: onboarding banner, 5 tabs order, Undo/Redo (0 traj recomputes) & focus guard
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    saved_lang = get_language()
    win = MainWindow()
    try:
        assert win.inspector.tabs.count() == 5, f"Expected 5 tabs, got {win.inspector.tabs.count()}"
        win.load_video(str(vid))
        app.processEvents()
        assert not win.onboarding_banner.isHidden(), "Onboarding banner must show after load_video"
        assert win.segment_plan is not None and win.segment_plan.is_full_single_segment()

        # Click "Trim Segments First" -> banner hides & switches to Trim tab (0)
        win.btn_onboard_trim.click()
        app.processEvents()
        assert win.onboarding_banner.isHidden()
        assert win.inspector.tabs.currentIndex() == 0

        # Trim edit + Undo/Redo must require 0 trajectory recomputations
        win.seek_to_frame(40)  # ~2.0s
        win._flush_scrub_seek()
        prev_state = win._capture_undo_state()
        win._on_trim_split()
        app.processEvents()
        assert len(win.segment_plan.segments) == 2
        next_state = win._capture_undo_state()
        assert not StudioUndoManager.needs_trajectory_recompute(prev_state, next_state)

        win._on_trim_toggle_current_segment()
        app.processEvents()
        assert len(win.segment_plan.enabled_segments()) == 1
        assert win.undo()
        assert len(win.segment_plan.enabled_segments()) == 2
        assert win.undo()
        assert len(win.segment_plan.segments) == 1
        assert win.redo()
        assert len(win.segment_plan.segments) == 2

        # Focus guard: typing I / O / S / Delete inside QLineEdit MUST NOT mutate segment_plan
        segs_before = win.segment_plan.to_dict()
        lbl_edit = None
        for row in win.inspector._trim_rows:
            if isinstance(row.get("edit"), QLineEdit):
                lbl_edit = row["edit"]
                break
        assert lbl_edit is not None
        win.show()
        app.processEvents()
        lbl_edit.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
        app.processEvents()
        for qkey, ch in (
            (Qt.Key.Key_I, "i"),
            (Qt.Key.Key_O, "o"),
            (Qt.Key.Key_S, "s"),
            (Qt.Key.Key_Delete, ""),
        ):
            ev = QKeyEvent(QKeyEvent.Type.KeyPress, qkey, Qt.KeyboardModifier.NoModifier, ch)
            win.keyPressEvent(ev)
        assert win.segment_plan.to_dict() == segs_before, "Text-input focus guard failed!"

        # Verify Export Mode card hidden on full video, visible after split/trim
        win.inspector.tabs.setCurrentIndex(4)
        app.processEvents()
        assert not win.inspector.gb_export_mode.isHidden(), "gb_export_mode must show when trimmed"
        # Switch Export Mode to Batch Split -> updates plan, filename preview & Undo (0 traj recompute)
        prev_m = win._capture_undo_state()
        idx_batch = win.inspector.combo_export_mode.findData(ExportMode.BATCH_SPLIT.value)
        assert idx_batch >= 0
        win.inspector.combo_export_mode.setCurrentIndex(idx_batch)
        app.processEvents()
        assert win.segment_plan.export_mode == ExportMode.BATCH_SPLIT
        assert not StudioUndoManager.needs_trajectory_recompute(prev_m, win._capture_undo_state())
        assert "01" in win.inspector.lbl_export_filename_preview.text()
        assert win.undo()
        assert win.segment_plan.export_mode == ExportMode.MERGE

        # Also test with watermark QLineEdit focused
        win.inspector.tabs.setCurrentIndex(3)
        win.inspector.edit_wm_text.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
        app.processEvents()
        win.keyPressEvent(
            QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_S, Qt.KeyboardModifier.NoModifier, "s")
        )
        assert win.segment_plan.to_dict() == segs_before

        # 4-language live switch sanity check
        for lang_code in ("zh_TW", "en", "ja", "ko"):
            win.set_language_code(lang_code, persist=False)
            app.processEvents()
            assert win.inspector.tabs.tabText(0).strip()
            assert win.inspector.combo_export_mode.count() == 2
    finally:
        win.set_language_code(saved_lang, persist=False)
        if win._probe_worker is not None:
            win._probe_worker.wait(5000)
        win.close()
        app.processEvents()

    # 5) Phase 3.3-B real-encode verification: 4 transitions (GPU+CPU), LUT/watermark isolation,
    #    audio click micro-fade, silent video, Batch Split + cancel cleanup, and -c:a copy regression
    b_dir = Path("test_outputs") / "v33b"
    b_dir.mkdir(parents=True, exist_ok=True)
    src_av = b_dir / "synth_dualtone.mp4"
    src_silent = b_dir / "synth_silent.mp4"
    wm_png = b_dir / "green_wm.png"

    # Build opaque green PNG watermark (0, 255, 0, 255)
    wm_arr = np.zeros((48, 48, 4), dtype=np.uint8)
    wm_arr[:, :, 1] = 255
    wm_arr[:, :, 3] = 255
    cv2.imwrite(str(wm_png), wm_arr)

    # Synthetic 4.5s @ 30fps, 320x240: red [0..1.5], green [1.5..3.0], blue [3.0..4.5] + dual-freq audio
    cmd_av = [
        ffmpeg_path,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=0xCC2222:s=320x240:r=30:d=1.5",
        "-f",
        "lavfi",
        "-i",
        "color=c=0x22AA22:s=320x240:r=30:d=1.5",
        "-f",
        "lavfi",
        "-i",
        "color=c=0x2244DD:s=320x240:r=30:d=1.5",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc='0.5*sin(2*PI*(440+440*gte(t,1.5))*t)':s=48000:d=4.5:c=stereo",
        "-filter_complex",
        "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
        "-map",
        "[v]",
        "-map",
        "3:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        str(src_av),
    ]
    subprocess.run(cmd_av, check=True)

    # Silent clone
    subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_av),
            "-c:v",
            "copy",
            "-an",
            str(src_silent),
        ],
        check=True,
    )

    def _probe_stream_durations(path: Path) -> tuple[float, float | None]:
        with av.open(str(path)) as c:
            vs = c.streams.video[0]
            v_dur = float(vs.duration * vs.time_base) if (vs.duration and vs.time_base) else float(c.duration / av.time_base)
            a_dur = None
            if c.streams.audio:
                aus = c.streams.audio[0]
                a_dur = float(aus.duration * aus.time_base) if (aus.duration and aus.time_base) else v_dur
            return v_dur, a_dur

    def _read_frame_at_idx(path: Path, target_idx: int) -> np.ndarray:
        with av.open(str(path)) as c:
            for idx, fr in enumerate(c.decode(video=0)):
                if idx == target_idx:
                    return fr.to_ndarray(format="bgr24")
        raise AssertionError(f"Frame index {target_idx} missing in {path}")

    with VideoReader(src_av) as _r_av:
        meta_av = _r_av.metadata
    with VideoReader(src_silent) as _r_sil:
        meta_silent = _r_sil.metadata

    def _make_static_track(meta_obj):
        n = max(1, int(round(meta_obj.duration * meta_obj.fps)))
        cx, cy = meta_obj.width * 0.5, meta_obj.height * 0.5
        frames = [
            TrackFrame(
                frame_index=i,
                pts=i / meta_obj.fps,
                raw_center=(cx, cy),
                smoothed_center=(cx, cy),
                bbox=(0.0, 0.0, float(meta_obj.width), float(meta_obj.height)),
                state="locked_body",
                confidence=1.0,
                face_similarity=1.0,
                body_similarity=1.0,
            )
            for i in range(n)
        ]
        return TrackResult(
            video_meta=meta_obj,
            frames=frames,
            warnings=[],
            config=TrackerConfig(verbose=False),
        )

    trk_av = _make_static_track(meta_av)
    trk_silent = _make_static_track(meta_silent)
    tp_b = TransformParams(output_width=320, output_height=240, zoom=1.0)
    heavy_grade = ColorGradeParams(
        temperature=0.8,
        tint=0.6,
        shadows=0.6,
        blacks=0.5,
        exposure=0.4,
    )
    wm_cfg_b = WatermarkConfig(
        enabled=True,
        mode="image",
        image_path=str(wm_png),
        image_scale=0.18,
        position="custom",
        custom_x=0.18,
        custom_y=0.18,
        opacity=1.0,
    )
    exporter = VideoExporter(ffmpeg_path=ffmpeg_path)

    # Plan: keep [0.0, 1.5] (red) and [3.0, 4.5] (blue), skip middle green [1.5, 3.0]
    def _make_two_seg_plan(t_type: TransitionType, t_dur: float = 0.40) -> SegmentPlan:
        p = SegmentPlan.full_video(meta_av.duration)
        assert p.split_at(1.5) and p.split_at(3.0)
        assert p.set_segment_enabled(1, False)
        p.set_transition(t_type, t_dur)
        return p

    # Validate audio filtergraph builder syntax for .mp4 and .mov
    fg_mp4, args_mp4, mode_mp4 = build_segment_audio_filtergraph(
        _make_two_seg_plan(TransitionType.CROSS_DISSOLVE, 0.40), 30.0, True, ".mp4"
    )
    assert fg_mp4 and "acrossfade=d=" in fg_mp4 and mode_mp4 == "aac_320k" and "aac" in args_mp4
    fg_mov, args_mov, mode_mov = build_segment_audio_filtergraph(
        _make_two_seg_plan(TransitionType.DIP_BLACK, 0.40), 30.0, True, ".mov"
    )
    assert fg_mov and "afade=" in fg_mov and mode_mov == "pcm_s24le" and "pcm_s24le" in args_mov
    fg_none, _, mode_none = build_segment_audio_filtergraph(
        _make_two_seg_plan(TransitionType.HARD_CUT), 30.0, False, ".mp4"
    )
    assert fg_none is None and mode_none == "none"

    # Run all 4 transitions on both CPU and GPU (if CUDA available)
    cuda_ok, _ = safe_cuda_available()
    backends = [("cpu", False)] + ([("gpu", True)] if cuda_ok else [])
    dip_summary: list[str] = []

    for b_name, use_gpu in backends:
        exp_cfg = ExportConfig(
            codec=ExportCodec.H264_8BIT,
            use_gpu_pipeline=use_gpu,
            use_gpu_grade=use_gpu,
            use_hw_decode=use_gpu,
            verbose=False,
        )
        # Capture reference normal frame watermark pixels from HARD_CUT frame 10
        hc_plan = _make_two_seg_plan(TransitionType.HARD_CUT, 0.40)
        hc_out = b_dir / f"hc_{b_name}.mp4"
        hc_res = exporter.export_segments_merged(
            src_av, hc_out, trk_av, tp_b, segment_plan=hc_plan,
            grade_params=heavy_grade, watermark_cfg=wm_cfg_b, export_config=exp_cfg,
        )
        assert hc_res.audio_mode_used == "aac_320k"
        v_d, a_d = _probe_stream_durations(hc_out)
        assert abs(v_d - 3.0) < 0.06 and a_d is not None and abs(v_d - a_d) < 0.06, (b_name, "hard_cut", v_d, a_d)
        ref_frame = _read_frame_at_idx(hc_out, 10)
        # Watermark center is around (0.18*320=58, 0.18*240=43)
        wm_y0, wm_y1, wm_x0, wm_x1 = 30, 56, 45, 71
        ref_wm = ref_frame[wm_y0:wm_y1, wm_x0:wm_x1].astype(np.float32)

        # Verify HARD_CUT 20ms micro-fade at t=1.50s (no click pop)
        with av.open(str(hc_out)) as c:
            aus = c.streams.audio[0]
            pcm_chunks = []
            for af in c.decode(aus):
                arr = af.to_ndarray()
                if arr.ndim == 2:
                    arr = arr.mean(axis=0)
                pcm_chunks.append(arr.astype(np.float32))
            pcm = np.concatenate(pcm_chunks)
            sr = int(aus.rate or 48000)
        cut_s = int(1.50 * sr)
        norm_rms = float(np.sqrt(np.mean(pcm[int(0.8 * sr) : int(1.2 * sr)] ** 2)))
        win_len = max(1, int(0.005 * sr))
        seam_slice = pcm[max(0, cut_s - int(0.025 * sr)) : min(len(pcm), cut_s + int(0.025 * sr))]
        min_win_rms = min(
            float(np.sqrt(np.mean(seam_slice[j : j + win_len] ** 2)))
            for j in range(0, max(1, len(seam_slice) - win_len + 1), win_len)
        )
        assert min_win_rms < 0.30 * max(1e-6, norm_rms), (
            f"[{b_name}] HARD_CUT missing micro-fade dip: min_rms={min_win_rms:.4f}, norm_rms={norm_rms:.4f}"
        )

        # CROSS_DISSOLVE (2-frame lockstep, overlaps by 12 frames = 0.40s -> total 2.60s)
        cd_plan = _make_two_seg_plan(TransitionType.CROSS_DISSOLVE, 0.40)
        cd_out = b_dir / f"cd_{b_name}.mp4"
        exporter.export_segments_merged(
            src_av, cd_out, trk_av, tp_b, segment_plan=cd_plan,
            grade_params=heavy_grade, watermark_cfg=wm_cfg_b, export_config=exp_cfg,
        )
        v_d, a_d = _probe_stream_durations(cd_out)
        assert abs(v_d - 2.60) < 0.06 and a_d is not None and abs(v_d - a_d) < 0.06, (b_name, "cross", v_d, a_d)
        cd_mid = _read_frame_at_idx(cd_out, 38)  # inside overlap [33..44]
        bg_mid = cd_mid[160:220, 180:280].mean(axis=(0, 1))
        assert bg_mid[0] > 40 and bg_mid[2] > 40, f"[{b_name}] Cross dissolve midpoint not blended: {bg_mid}"

        # DIP_BLACK: midpoint must be pure black (~0) despite heavy lifted/tinted LUT, watermark stays green
        db_plan = _make_two_seg_plan(TransitionType.DIP_BLACK, 0.40)
        db_out = b_dir / f"db_{b_name}.mp4"
        exporter.export_segments_merged(
            src_av, db_out, trk_av, tp_b, segment_plan=db_plan,
            grade_params=heavy_grade, watermark_cfg=wm_cfg_b, export_config=exp_cfg,
        )
        v_d, a_d = _probe_stream_durations(db_out)
        assert abs(v_d - 3.0) < 0.06 and a_d is not None and abs(v_d - a_d) < 0.06, (b_name, "dip_black", v_d, a_d)
        db_mid = _read_frame_at_idx(db_out, 44)  # outgoing tail last frame (w=1.0)
        db_bg = db_mid[140:220, 160:280]
        db_wm = db_mid[wm_y0:wm_y1, wm_x0:wm_x1].astype(np.float32)
        db_bg_mean = float(db_bg.mean())
        db_wm_diff = float(np.mean(np.abs(db_wm - ref_wm)))
        assert db_bg_mean < 5.0 and int(db_bg.max()) < 14, (
            f"[{b_name}] DIP_BLACK not pure black: mean={db_bg_mean:.2f}, max={db_bg.max()}"
        )
        assert db_wm_diff < 12.0 and float(db_wm[:, :, 1].mean()) > 200.0, (
            f"[{b_name}] DIP_BLACK affected watermark: diff={db_wm_diff:.2f}, g_mean={db_wm[:,:,1].mean():.1f}"
        )

        # DIP_WHITE: midpoint must be pure neutral white (~255) despite heavy tinted LUT, watermark stays green
        dw_plan = _make_two_seg_plan(TransitionType.DIP_WHITE, 0.40)
        dw_out = b_dir / f"dw_{b_name}.mp4"
        exporter.export_segments_merged(
            src_av, dw_out, trk_av, tp_b, segment_plan=dw_plan,
            grade_params=heavy_grade, watermark_cfg=wm_cfg_b, export_config=exp_cfg,
        )
        v_d, a_d = _probe_stream_durations(dw_out)
        assert abs(v_d - 3.0) < 0.06 and a_d is not None and abs(v_d - a_d) < 0.06, (b_name, "dip_white", v_d, a_d)
        dw_mid = _read_frame_at_idx(dw_out, 44)
        dw_bg = dw_mid[140:220, 160:280]
        dw_bg_ch = dw_bg.mean(axis=(0, 1))
        dw_spread = float(dw_bg_ch.max() - dw_bg_ch.min())
        dw_wm = dw_mid[wm_y0:wm_y1, wm_x0:wm_x1].astype(np.float32)
        dw_wm_diff = float(np.mean(np.abs(dw_wm - ref_wm)))
        assert float(dw_bg_ch.min()) > 246.0 and dw_spread < 4.5, (
            f"[{b_name}] DIP_WHITE not pure neutral white: ch={dw_bg_ch}, spread={dw_spread:.2f}"
        )
        assert dw_wm_diff < 12.0 and float(dw_wm[:, :, 1].mean()) > 200.0, (
            f"[{b_name}] DIP_WHITE affected watermark: diff={dw_wm_diff:.2f}, g_mean={dw_wm[:,:,1].mean():.1f}"
        )
        dip_summary.append(
            f"{b_name}(black={db_bg_mean:.2f}, white={float(dw_bg_ch.mean()):.2f}, wm_diff={max(db_wm_diff, dw_wm_diff):.2f})"
        )

    # Silent video merge must complete cleanly without audio
    sil_plan = _make_two_seg_plan(TransitionType.CROSS_DISSOLVE, 0.40)
    sil_out = b_dir / "silent_cross.mp4"
    sil_res = exporter.export_segments_merged(
        src_silent, sil_out, trk_silent, tp_b, segment_plan=sil_plan,
        export_config=ExportConfig(codec=ExportCodec.H264_8BIT, use_gpu_pipeline=False, verbose=False),
    )
    assert not sil_res.has_audio and sil_res.audio_mode_used == "none"

    # Batch Split 3-segment test with Chinese/English/special chars & reserved name
    batch_plan = SegmentPlan.full_video(meta_av.duration)
    assert batch_plan.split_at(1.2) and batch_plan.split_at(2.4) and batch_plan.split_at(3.6)
    batch_plan.set_segment_enabled(3, False)  # Keep 3 segments of 1.2s each
    batch_plan.set_segment_label(0, "開場/Intro:1")
    batch_plan.set_segment_label(1, "副歌*Chorus?")
    batch_plan.set_segment_label(2, "CON")
    batch_plan.set_export_mode(ExportMode.BATCH_SPLIT)

    batch_out_dir = b_dir / "batch_out"
    batch_res = exporter.export_segments_batch(
        src_av,
        batch_out_dir,
        trk_av,
        tp_b,
        segment_plan=batch_plan,
        grade_params=heavy_grade,
        watermark_cfg=wm_cfg_b,
        export_config=ExportConfig(codec=ExportCodec.H264_8BIT, use_gpu_pipeline=cuda_ok, verbose=False),
    )
    assert batch_res.total_segments == 3 and len(batch_res.results) == 3
    expected_names = [
        f"{src_av.stem}_01_開場_Intro_1.mp4",
        f"{src_av.stem}_02_副歌_Chorus.mp4",
        f"{src_av.stem}_03_CON_clip.mp4",
    ]
    actual_names = [Path(r.output_path).name for r in batch_res.results]
    assert actual_names == expected_names, (actual_names, expected_names)
    for r in batch_res.results:
        v_d, a_d = _probe_stream_durations(Path(r.output_path))
        assert abs(v_d - 1.20) < 0.06 and a_d is not None and abs(v_d - a_d) < 0.06, (r.output_path, v_d, a_d)

    # Batch Split cancel cleanup test: cancel mid segment 2 -> no residual file for segment 2
    cancel_dir = b_dir / "batch_cancel"
    cancel_ev = threading.Event()
    cancelled_ok = False

    def _cancel_prog(_done: int, _tot: int, seg_idx: int, _n: int, _fn: str) -> None:
        if seg_idx >= 2:
            cancel_ev.set()

    try:
        exporter.export_segments_batch(
            src_av,
            cancel_dir,
            trk_av,
            tp_b,
            segment_plan=batch_plan,
            export_config=ExportConfig(codec=ExportCodec.H264_8BIT, use_gpu_pipeline=False, verbose=False),
            progress_callback=_cancel_prog,
            cancel_event=cancel_ev,
        )
    except InterruptedError:
        cancelled_ok = True
    assert cancelled_ok, "Expected InterruptedError on batch cancel"
    assert not (cancel_dir / expected_names[1]).exists(), "Residual partial file left after cancel!"
    assert not (cancel_dir / expected_names[2]).exists()

    # Unedited single-segment fast-path regression MUST keep -c:a copy
    full_plan = SegmentPlan.full_video(meta_av.duration)
    assert full_plan.is_full_single_segment()
    reg_out = b_dir / "unedited_fastpath.mp4"
    reg_res = exporter.export_segments_merged(
        src_av,
        reg_out,
        trk_av,
        tp_b,
        segment_plan=full_plan,
        export_config=ExportConfig(codec=ExportCodec.H264_8BIT, use_gpu_pipeline=cuda_ok, verbose=False),
    )
    assert reg_res.has_audio and reg_res.audio_mode_used == "copy", (
        f"Unedited single segment lost -c:a copy fast path: {reg_res.audio_mode_used}"
    )

    print(
        f"    OK [v3.3]: SegmentPlan, playback skip, keep-range sampling (12/12), "
        f"segmented tracking (det_calls={det_trk.calls}, disabled_frames={disabled_cnt}), "
        f"4 transitions [{', '.join(dip_summary)}], silent merge, Batch Split (3 sanitized files), "
        f"cancel cleanup, -c:a copy regression & UI smoke passed."
    )


run_v33a_tests = run_v33_tests


def run_v34a_tests() -> None:
    print("\n[v3.4-A] Testing Re-Lock Real Re-Track Fix & Smart Cut Advisor...")
    import os
    import shutil
    import subprocess
    from core.reid import BodyFeature, _l2_normalize
    from core.sampler import IdentityBank, PersonDetection
    from core.segments import ExportMode, SegmentPlan, TransitionType
    from core.smart_cut import (
        CutAdvisorParams,
        analyze_track_for_smart_cuts,
        merge_presence_intervals,
    )
    from core.tracker import (
        DualLockTracker,
        TrackFrame,
        TrackResult,
        TrackerConfig,
        WarningMarker,
        relock_at_frame,
    )
    from core.transform import (
        TransformParams,
        apply_stabilization_to_track,
        default_handheld_stabilization_config,
    )
    from core.video_io import ColorMetadata, VideoMetadata, VideoReader

    out_dir = Path("test_outputs") / "v34a"
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1) Smart Cut Advisor anti-fragmentation math (zero AI cost)
    # ------------------------------------------------------------------
    def _make_meta(dur: float, fps: float = 10.0) -> VideoMetadata:
        return VideoMetadata(
            path="synth.mp4",
            width=1280,
            height=720,
            coded_width=1280,
            coded_height=720,
            rotation=0,
            fps=fps,
            duration=dur,
            frame_count_estimate=int(round(dur * fps)),
            time_base=1.0 / 1000.0,
            color=ColorMetadata(),
        )

    def _make_track_from_spans(
        dur: float, fps: float, present_spans: list[tuple[float, float]]
    ) -> TrackResult:
        n = int(round(dur * fps))
        frames: list[TrackFrame] = []
        for i in range(n):
            t = i / fps
            is_present = any(s <= t < e for s, e in present_spans)
            frames.append(
                TrackFrame(
                    frame_index=i,
                    pts=t,
                    raw_center=(640.0, 360.0),
                    smoothed_center=(640.0, 360.0),
                    bbox=(560.0, 180.0, 720.0, 620.0) if is_present else None,
                    state="locked_body" if is_present else "bridged",
                    confidence=0.85 if is_present else 0.0,
                    face_similarity=0.0,
                    body_similarity=0.85 if is_present else 0.0,
                )
            )
        return TrackResult(
            video_meta=_make_meta(dur, fps),
            frames=frames,
            warnings=[],
            config=TrackerConfig(verbose=False),
        )

    # 1a) Short 2.5s occlusions MUST NOT trigger cuts under default 10s gap
    short_occ_tr = _make_track_from_spans(
        60.0, 4.0, [(0.0, 15.0), (17.5, 35.0), (37.5, 60.0)]
    )
    s_short = analyze_track_for_smart_cuts(short_occ_tr, CutAdvisorParams(10.0, 3.0, 0.5))
    assert not s_short.has_suggestion and len(s_short.keep_ranges) == 1, (
        f"Short 2.5s occlusions should not split: {s_short}"
    )

    # 1b) Two long absences [20..45] (with 1.0s false blip [32..33]) & [70..100] in 120s track
    long_gap_tr = _make_track_from_spans(
        120.0, 4.0, [(0.0, 20.0), (32.0, 33.0), (45.0, 70.0), (100.0, 120.0)]
    )
    base_plan = SegmentPlan.full_video(120.0)
    base_plan.set_transition(TransitionType.CROSS_DISSOLVE, 0.6)
    base_plan.set_export_mode(ExportMode.BATCH_SPLIT)
    s_long = analyze_track_for_smart_cuts(
        long_gap_tr, CutAdvisorParams(10.0, 3.0, 0.5), base_plan=base_plan
    )
    assert s_long.has_suggestion, f"Expected Smart Cut suggestion for long absences: {s_long}"
    assert len(s_long.keep_ranges) == 3, f"Expected 3 keep ranges, got {s_long.keep_ranges}"
    assert len(s_long.missing_ranges) == 2, f"Expected 2 missing ranges, got {s_long.missing_ranges}"
    assert abs(s_long.keep_ranges[0][0] - 0.0) < 0.05 and abs(s_long.keep_ranges[0][1] - 20.5) < 0.30
    assert abs(s_long.keep_ranges[1][0] - 44.5) < 0.30 and abs(s_long.keep_ranges[1][1] - 70.5) < 0.30
    assert abs(s_long.keep_ranges[2][0] - 99.5) < 0.30 and abs(s_long.keep_ranges[2][1] - 120.0) < 0.05
    assert s_long.suggested_plan.transition_type == TransitionType.CROSS_DISSOLVE
    assert abs(s_long.suggested_plan.transition_duration_sec - 0.6) < 1e-4
    assert s_long.suggested_plan.export_mode == ExportMode.BATCH_SPLIT
    assert len(s_long.suggested_plan.enabled_segments()) == 3
    assert len([seg for seg in s_long.suggested_plan.segments if not seg.enabled]) == 2

    # 1c) Padding overlap merge & edge clamp
    s_pad = merge_presence_intervals(
        [(0.3, 10.0), (11.5, 29.7)],
        duration_sec=30.0,
        merge_gap_sec=1.0,
        min_clip_sec=3.0,
        padding_sec=1.0,
    )
    assert not s_pad.has_suggestion and s_pad.keep_ranges == [(0.0, 30.0)], (
        f"Padding should merge close clips and clamp to edges: {s_pad}"
    )

    # 1d) All-missing safe fallback
    empty_tr = _make_track_from_spans(20.0, 4.0, [])
    s_empty = analyze_track_for_smart_cuts(empty_tr, CutAdvisorParams(10.0, 3.0, 0.5))
    assert not s_empty.has_suggestion and len(s_empty.suggested_plan.enabled_segments()) == 1

    # ------------------------------------------------------------------
    # 2) Re-Lock real forward re-track + IdentityBank enrichment + stabilization
    # ------------------------------------------------------------------
    ffmpeg_path = find_ffmpeg()
    assert ffmpeg_path is not None, "FFmpeg required for v3.4-A synthetic video"
    synth_mp4 = out_dir / "relock_synth.mp4"
    fps_s = 30.0
    dur_s = 4.0
    w_s, h_s = 1280, 720
    n_frames = int(round(dur_s * fps_s))

    def _target_box_at(t: float) -> tuple[float, float, float, float]:
        # Target moves cleanly left->center while staying well separated from impostor
        cx = 240.0 + 90.0 * t
        return (cx - 60.0, 140.0, cx + 60.0, 560.0)

    def _impostor_box_at(_t: float) -> tuple[float, float, float, float]:
        return (900.0, 140.0, 1020.0, 560.0)

    enc_cmd = [
        ffmpeg_path,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w_s}x{h_s}",
        "-r",
        f"{fps_s:.0f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(synth_mp4),
    ]
    proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fi in range(n_frames):
        t = fi / fps_s
        canvas = np.full((h_s, w_s, 3), 24, dtype=np.uint8)
        tb = [int(round(v)) for v in _target_box_at(t)]
        ib = [int(round(v)) for v in _impostor_box_at(t)]
        cv2.rectangle(canvas, (tb[0], tb[1]), (tb[2], tb[3]), (40, 220, 40), -1)  # Green = target
        cv2.rectangle(canvas, (ib[0], ib[1]), (ib[2], ib[3]), (40, 40, 230), -1)  # Red = impostor
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0, "Failed to encode synthetic Re-Lock video"

    # Synthetic deterministic models keyed by image color (Green = target, Red = impostor)
    pos_face = np.zeros(512, dtype=np.float32)
    pos_face[:256] = 1.0 / math.sqrt(256.0)
    neg_face = np.zeros(512, dtype=np.float32)
    neg_face[256:] = 1.0 / math.sqrt(256.0)

    pos_deep = np.zeros(960, dtype=np.float32)
    pos_deep[:480] = 1.0 / math.sqrt(480.0)
    neg_deep = np.zeros(960, dtype=np.float32)
    neg_deep[480:] = 1.0 / math.sqrt(480.0)

    pos_col = np.zeros(176, dtype=np.float32)
    pos_col[:88] = 1.0 / math.sqrt(88.0)
    neg_col = np.zeros(176, dtype=np.float32)
    neg_col[88:] = 1.0 / math.sqrt(88.0)

    def _is_green_crop(frame_bgr: np.ndarray, box: Sequence[float]) -> bool:
        h_f, w_f = frame_bgr.shape[:2]
        x1 = max(0, min(w_f - 1, int(round(box[0]))))
        y1 = max(0, min(h_f - 1, int(round(box[1]))))
        x2 = max(x1 + 1, min(w_f, int(round(box[2]))))
        y2 = max(y1 + 1, min(h_f, int(round(box[3]))))
        roi = frame_bgr[y1:y2, x1:x2]
        mean_bgr = roi.mean(axis=(0, 1))
        return float(mean_bgr[1]) > float(mean_bgr[2]) + 20.0

    class _ColorBoxDetector:
        device = "cpu"
        device_summary = "cpu (mock)"

        def _det_one(self, frame_bgr: np.ndarray, scale_to: tuple[int, int] | None):
            h_f, w_f = frame_bgr.shape[:2]
            sx = (scale_to[0] / float(w_f)) if scale_to else 1.0
            sy = (scale_to[1] / float(h_f)) if scale_to else 1.0
            dets: list[PersonDetection] = []
            # Green target mask
            g_mask = (frame_bgr[:, :, 1].astype(np.int16) - frame_bgr[:, :, 2].astype(np.int16)) > 60
            ys, xs = np.nonzero(g_mask)
            if len(xs) > 10:
                bx1, bx2 = float(xs.min()) * sx, float(xs.max() + 1) * sx
                by1, by2 = float(ys.min()) * sy, float(ys.max() + 1) * sy
                dets.append(
                    PersonDetection(0, (bx1, by1, bx2, by2), 0.95, (bx2 - bx1) * (by2 - by1))
                )
            # Red impostor mask
            r_mask = (frame_bgr[:, :, 2].astype(np.int16) - frame_bgr[:, :, 1].astype(np.int16)) > 60
            ys, xs = np.nonzero(r_mask)
            if len(xs) > 10:
                bx1, bx2 = float(xs.min()) * sx, float(xs.max() + 1) * sx
                by1, by2 = float(ys.min()) * sy, float(ys.max() + 1) * sy
                dets.append(
                    PersonDetection(1, (bx1, by1, bx2, by2), 0.95, (bx2 - bx1) * (by2 - by1))
                )
            dets.sort(key=lambda d: d.bbox[0])
            return [
                PersonDetection(i, d.bbox, d.confidence, d.area) for i, d in enumerate(dets)
            ]

        def detect(self, frame_bgr, conf=None, scale_to=None):
            return self._det_one(frame_bgr, scale_to)

        def detect_batch(self, frames_bgr, conf=None, scale_to=None):
            return [self._det_one(fr, scale_to) for fr in frames_bgr]

    class _ColorMockReID:
        device_summary = "cpu (mock)"

        def extract_batch(self, frames_bgr, bboxes_per_frame):
            res = []
            for fr, boxes in zip(frames_bgr, bboxes_per_frame):
                row = []
                for box in boxes:
                    if _is_green_crop(fr, box):
                        row.append(BodyFeature(pos_deep.copy(), pos_col.copy()))
                    else:
                        row.append(BodyFeature(neg_deep.copy(), neg_col.copy()))
                res.append(row)
            return res

        def extract(self, frame_bgr, bboxes):
            return self.extract_batch([frame_bgr], [bboxes])[0]

    class _ColorMockFace:
        device_summary = "cpu (mock)"

        def extract_in_person_crop_detailed(self, frame_bgr, person_bbox):
            emb = pos_face.copy() if _is_green_crop(frame_bgr, person_bbox) else neg_face.copy()
            x1, y1, x2, y2 = person_bbox[:4]
            fbox = (x1 + 20.0, y1 + 10.0, x2 - 20.0, y1 + 60.0)
            return emb, fbox, True

        def extract_in_person_crop_with_box(self, frame_bgr, person_bbox):
            emb, fbox, _ = self.extract_in_person_crop_detailed(frame_bgr, person_bbox)
            return emb, fbox

        def extract_in_person_crop(self, frame_bgr, person_bbox):
            return self.extract_in_person_crop_detailed(frame_bgr, person_bbox)[0]

    meta_s = VideoReader.probe(synth_mp4)
    # Build corrupted TrackResult: frames 0..24 on green target, 25..119 snapped onto red impostor!
    bad_frames: list[TrackFrame] = []
    for fi in range(n_frames):
        t = fi / fps_s
        if fi < 25:
            bb = _target_box_at(t)
            st = "locked_face"
            conf = 0.9
        else:
            bb = _impostor_box_at(t)
            st = "bridged" if fi <= 40 else "locked_body"
            conf = 0.2 if fi <= 40 else 0.72
        cx = 0.5 * (bb[0] + bb[2])
        cy = bb[1] + 0.42 * (bb[3] - bb[1])
        bad_frames.append(
            TrackFrame(
                frame_index=fi,
                pts=t,
                raw_center=(cx, cy),
                smoothed_center=(cx, cy),
                bbox=bb,
                state=st,
                confidence=conf,
                face_similarity=0.8 if fi < 25 else 0.0,
                body_similarity=0.8,
            )
        )
    corrupted_tr = TrackResult(
        video_meta=meta_s,
        frames=bad_frames,
        warnings=[
            WarningMarker(
                start_frame=25,
                end_frame=40,
                start_pts=25 / fps_s,
                end_pts=40 / fps_s,
                duration=15 / fps_s,
                reason="crossing_occlusion",
                min_confidence=0.2,
            )
        ],
        config=TrackerConfig(detect_stride=2, verbose=False),
    )

    relock_idx = 30  # t = 1.0s
    with VideoReader(synth_mp4) as vr:
        relock_fdata = vr.read_frame_at_time(relock_idx / fps_s, proxy_max_dim=None)
    assert relock_fdata is not None and relock_fdata.bgr is not None
    mock_det = _ColorBoxDetector()
    relock_dets = mock_det.detect(relock_fdata.bgr)
    assert len(relock_dets) == 2
    target_det = relock_dets[0]  # left = green target
    sel_center = (
        0.5 * (target_det.bbox[0] + target_det.bbox[2]),
        target_det.bbox[1] + 0.42 * (target_det.bbox[3] - target_det.bbox[1]),
    )

    # Start with an empty IdentityBank so enrichment is strictly verified
    init_bank = IdentityBank()
    rl_tracker = DualLockTracker(
        config=TrackerConfig(detect_stride=2, verbose=False, use_hw_decode=False),
        detector=mock_det,  # type: ignore[arg-type]
        reid_extractor=_ColorMockReID(),  # type: ignore[arg-type]
        face_extractor=_ColorMockFace(),  # type: ignore[arg-type]
        enable_face=True,
    )
    fixed_tr, updated_bank = rl_tracker.relock_and_retrack(
        video_path=synth_mp4,
        track_result=corrupted_tr,
        identity_bank=init_bank,
        frame_index=relock_idx,
        frame_bgr=relock_fdata.bgr,
        selected_center=sel_center,
        selected_bbox=target_det.bbox,
        frame_detections=relock_dets,
        mode="forward",
    )

    assert len(updated_bank.face_embeddings) >= 1, "IdentityBank missing positive face sample"
    assert len(updated_bank.body_embeddings) >= 1, "IdentityBank missing positive body sample"
    assert len(updated_bank.negative_face_embeddings) >= 1, "IdentityBank missing negative face sample"
    assert len(updated_bank.negative_body_embeddings) >= 1, "IdentityBank missing negative body sample"
    assert fixed_tr.frames[relock_idx].state == "locked_manual"
    assert len(fixed_tr.warnings) == 0, f"Expected warning cleared, got {fixed_tr.warnings}"

    # Verify target truly stays locked well past 0.8s (up to t=3.8s!)
    max_raw_err = 0.0
    for fi in range(relock_idx, n_frames - 2):
        exp_bb = _target_box_at(fixed_tr.frames[fi].pts)
        exp_cx = 0.5 * (exp_bb[0] + exp_bb[2])
        err = abs(fixed_tr.frames[fi].raw_center[0] - exp_cx)
        max_raw_err = max(max_raw_err, err)
    assert max_raw_err < 35.0, (
        f"Re-Lock snapped back off target! max_raw_err={max_raw_err:.1f}px"
    )

    # Verify stabilization (Stationary Lock + Vertical Lock + Auto Zoom) respects re-lock
    stab_cfg = default_handheld_stabilization_config()
    stab_cfg.auto_zoom = True
    tp_s = TransformParams(output_width=1080, output_height=1920)
    stab_res = apply_stabilization_to_track(fixed_tr, tp_s, stab_cfg)
    assert stab_res is not None and len(stab_res.centers) == n_frames
    late_cx = fixed_tr.frames[95].smoothed_center[0]
    exp_late_cx = 0.5 * (_target_box_at(95 / fps_s)[0] + _target_box_at(95 / fps_s)[2])
    assert abs(late_cx - exp_late_cx) < 120.0 and late_cx < 720.0, (
        f"Stabilization snapped back to impostor: late_cx={late_cx:.1f} vs exp={exp_late_cx:.1f}"
    )

    # Verify untracked_disabled boundary is respected
    for fi in range(85, n_frames):
        fixed_tr.frames[fi].state = "untracked_disabled"
        fixed_tr.frames[fi].raw_center = (1111.0, 222.0)
        fixed_tr.frames[fi].bbox = None
    rl_tracker.relock_and_retrack(
        video_path=synth_mp4,
        track_result=fixed_tr,
        identity_bank=updated_bank,
        frame_index=relock_idx,
        frame_bgr=relock_fdata.bgr,
        selected_center=sel_center,
        selected_bbox=target_det.bbox,
        frame_detections=relock_dets,
        mode="forward",
    )
    assert fixed_tr.frames[90].state == "untracked_disabled"
    assert abs(fixed_tr.frames[90].raw_center[0] - 1111.0) < 1e-3, (
        "relock_and_retrack crossed an untracked_disabled segment boundary!"
    )

    # Verify legacy relock_at_frame() clears/shifts stale bboxes so stabilization respects it
    legacy_frames = [
        TrackFrame(
            frame_index=i,
            pts=i / 30.0,
            raw_center=(950.0, 350.0),
            smoothed_center=(950.0, 350.0),
            bbox=(890.0, 140.0, 1010.0, 560.0),
            state="locked_body",
            confidence=0.8,
            face_similarity=0.0,
            body_similarity=0.8,
        )
        for i in range(60)
    ]
    legacy_tr = TrackResult(
        video_meta=_make_meta(2.0, 30.0),
        frames=legacy_frames,
        warnings=[WarningMarker(20, 40, 20 / 30.0, 40 / 30.0, 20 / 30.0, "occlusion", 0.1)],
        config=TrackerConfig(verbose=False),
    )
    relock_at_frame(legacy_tr, 30, (300.0, 350.0), new_bbox=(240.0, 140.0, 360.0, 560.0))
    assert legacy_tr.frames[28].bbox is not None and legacy_tr.frames[28].bbox[0] < 600.0, (
        f"Legacy relock left stale distractor bbox on bridged frame: {legacy_tr.frames[28].bbox}"
    )

    # ------------------------------------------------------------------
    # 3) Headless Qt UI Smoke: coordinate mapping, Smart Cut Undo, 4-lang
    # ------------------------------------------------------------------
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from ui.i18n import SUPPORTED_LANGUAGES, get_language, set_language
    from ui.main_window import MainWindow
    from ui.relock_dialog import ReLockDialog, _ReLockCanvas

    app = QApplication.instance() or QApplication([])
    assert app is not None

    # 3a) 4K coordinate normalization on 1280x720 proxy image
    dummy_720 = np.zeros((720, 1280, 3), dtype=np.uint8)
    rcanvas = _ReLockCanvas(dummy_720, src_full_size=(3840, 2160))
    mapped_x, mapped_y = rcanvas.canvas_to_full_coords(rcanvas.disp_w * 0.5, rcanvas.disp_h * 0.25)
    assert abs(mapped_x - 1920.0) < 4.0 and abs(mapped_y - 540.0) < 4.0, (
        f"4K coordinate mapping mismatch: ({mapped_x}, {mapped_y})"
    )

    prev_lang = get_language()
    try:
        dlg = ReLockDialog(
            frame_bgr=dummy_720,
            frame_index=10,
            pts=0.33,
            detector=mock_det,  # type: ignore[arg-type]
            src_full_size=(3840, 2160),
        )
        try:
            assert dlg.selected_mode == "smart_converge"
            assert not dlg.chk_force_forward.isChecked()
            dlg.chk_force_forward.setChecked(True)
            assert dlg.selected_mode == "forward"
            dlg.chk_force_forward.setChecked(False)
            for code, _ in SUPPORTED_LANGUAGES:
                set_language(code, persist=False)
                dlg.retranslate_ui()
        finally:
            dlg.close()
        app.processEvents()

        mw = MainWindow()
        mw.load_video(str(synth_mp4), auto_open_picker=False)
        assert not mw.inspector.gb_smart_cut.isVisible()

        # Apply synthetic long-gap track -> Smart Cut visible & enabled (no auto-apply!)
        gap_tr = _make_track_from_spans(60.0, 4.0, [(0.0, 15.0), (40.0, 60.0)])
        gap_tr.video_meta.path = str(synth_mp4)
        mw.apply_track_result(gap_tr)
        assert mw.inspector.gb_smart_cut.isVisibleTo(mw.inspector) or not mw.inspector.gb_smart_cut.isHidden()
        assert mw.inspector.btn_apply_smart_cut.isEnabled()
        assert mw.segment_plan is not None and mw.segment_plan.is_full_single_segment()

        # Sliding Smart Cut threshold sliders MUST NOT push Undo stack
        undo_before = mw._undo_mgr.can_undo()
        mw.inspector.sl_sc_min_gap.set_value(12.0, emit=True)
        mw.inspector.sl_sc_min_clip.set_value(4.0, emit=True)
        mw.inspector.sl_sc_padding.set_value(0.8, emit=True)
        assert mw._undo_mgr.can_undo() == undo_before, (
            "Smart Cut analysis sliders must not pollute Undo stack"
        )

        # Clicking Apply applies 2 keep segments & Undo restores full video
        mw.inspector.btn_apply_smart_cut.click()
        assert mw.segment_plan is not None and len(mw.segment_plan.enabled_segments()) == 2
        assert mw.undo()
        assert mw.segment_plan is not None and mw.segment_plan.is_full_single_segment()

        for code, _ in SUPPORTED_LANGUAGES:
            mw.set_language_code(code, persist=False)
        mw.close()
        if mw._probe_worker is not None:
            mw._probe_worker.wait(10000)
        app.processEvents()
    finally:
        set_language(prev_lang, persist=False)

    print(
        f"    OK [v3.4-A]: Smart Cut anti-fragmentation (3 keep / 2 gaps, blip filtered), "
        f"Re-Lock real forward re-track (max_raw_err={max_raw_err:.1f}px, warnings=0, "
        f"bank +{len(updated_bank.face_embeddings)}/-{len(updated_bank.negative_face_embeddings)}), "
        f"stabilization & disabled-gap respected, 4K coord mapping & UI Undo smoke passed."
    )


def run_self_test(skip_subsuites: bool = False) -> int:
    print("\n[1/7] Checking environment & core imports...")
    rep = print_environment_report(get_environment_report(probe_hw=True))
    ffmpeg_path = find_ffmpeg()
    assert ffmpeg_path is not None, "FFmpeg must be available"

    work_dir = Path("test_outputs") / "self_test"
    work_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 2. Generate synthetic 16:9 Rec.709 video + audio & test sampling
    # ------------------------------------------------------------------
    print("\n[2/7] Generating synthetic 16:9 video + audio & testing sampler...")
    synth_video = _generate_synthetic_video(work_dir / "synthetic_16x9.mp4", ffmpeg_path)
    meta_probe = VideoReader.probe(synth_video)
    assert meta_probe.width == 1920 and meta_probe.height == 1080
    assert meta_probe.has_audio, "Synthetic test video missing audio stream"
    assert meta_probe.color.primaries == "bt709", f"Unexpected primaries: {meta_probe.color.primaries}"

    synth_det = _SyntheticSceneDetector()
    meta, keyframes = extract_keyframes(
        synth_video, num_samples=12, detector=synth_det, proxy_max_dim=1280  # type: ignore[arg-type]
    )
    assert len(keyframes) == 12, f"Expected 12 keyframes, got {len(keyframes)}"
    sheet_path = save_contact_sheet(keyframes, work_dir / "contact_sheet.jpg")
    assert sheet_path.is_file()

    # Build multi-angle IdentityBank from clean frames (start, early, late)
    reid = AppearanceReIDExtractor(device="auto")
    bank = IdentityBank()
    for kf in (keyframes[0], keyframes[2], keyframes[-1]):
        assert kf.detections, f"No detections in keyframe {kf.sample_index}"
        # Pick the crimson-torso target dancer (never the distractor)
        chosen = min(
            kf.detections,
            key=lambda d: abs(0.5 * (d.bbox[0] + d.bbox[2]) - _scene_positions(kf.timestamp)[0][0]),
        )
        bank.add_sample(
            kf.frame_bgr,
            chosen.bbox,
            timestamp=kf.timestamp,
            angle_label="front" if kf.sample_index == 0 else "side",
            reid_extractor=reid,
        )
    bank_path = bank.save(work_dir / "identity_bank.json")
    bank_loaded = IdentityBank.load(bank_path)
    assert bank_loaded.num_samples == bank.num_samples == 3
    print(f"    OK: {len(keyframes)} keyframes sampled, IdentityBank ({bank.num_samples} samples) saved.")

    # Also smoke-test real YOLO + InsightFace initialization
    print("    Smoke-testing real YOLOPersonDetector & FaceEmbeddingExtractor init...", flush=True)
    real_yolo = YOLOPersonDetector(model_name="yolo11n.pt", conf=0.35, device="auto")
    _ = real_yolo.detect(keyframes[0].frame_bgr[:480, :640])
    face_ext = FaceEmbeddingExtractor(device="auto", verbose=True)
    assert "TensorrtExecutionProvider" not in face_ext.active_providers, (
        f"Forbidden TensorRT provider active: {face_ext.active_providers}"
    )
    assert set(face_ext._app.models.keys()).issubset({"detection", "recognition"}), (
        f"Unexpected InsightFace modules loaded: {list(face_ext._app.models.keys())}"
    )
    _ = face_ext.extract_in_person_crop(keyframes[0].frame_bgr, keyframes[0].detections[0].bbox)
    print(f"    OK: YOLO device={real_yolo.device}, InsightFace providers={face_ext.active_providers}", flush=True)

    # Verify auto detect-stride rules
    assert resolve_detect_stride(60.0, None) == 4
    assert resolve_detect_stride(50.0, None) == 4
    assert resolve_detect_stride(30.0, None) == 2
    assert resolve_detect_stride(24.0, None) == 1
    assert resolve_detect_stride(60.0, 1) == 1

    # Verify FFmpegProxyReader CPU fallback decodes cleanly
    with FFmpegProxyReader(
        synth_video, proxy_max_dim=720, decode_stride=2, use_hw_decode=False
    ) as cpu_proxy:
        cpu_frames = list(cpu_proxy.iter_frames(verbose=False))
        assert cpu_proxy.backend == "ffmpeg_cpu", f"Unexpected backend: {cpu_proxy.backend}"
        assert len(cpu_frames) == 120, f"Expected 120 frames from CPU proxy, got {len(cpu_frames)}"
        assert cpu_frames[0].bgr is not None and cpu_frames[1].bgr is None

    # ------------------------------------------------------------------
    # 3. Anti-occlusion tracking & One-Euro + Deadzone smoothing
    # ------------------------------------------------------------------
    print("\n[3/7] Running Dual-Lock anti-occlusion tracking & smoothing test (detect_stride=2)...", flush=True)
    tracker_cfg = TrackerConfig(
        proxy_max_dim=960,
        body_lock_threshold=0.74,
        occlusion_iou_threshold=0.25,
        deadzone_ratio=0.018,
        one_euro_min_cutoff=0.45,
        one_euro_beta=0.001,
        detect_stride=2,
        verbose=True,
    )
    tracker = DualLockTracker(
        config=tracker_cfg,
        detector=synth_det,  # type: ignore[arg-type]
        reid_extractor=reid,
        enable_face=False,
    )
    track_res = tracker.track_video(synth_video, bank_loaded)
    assert len(track_res.frames) >= 115, f"Too few tracked frames: {len(track_res.frames)}"
    assert any(tf.state == "interpolated" for tf in track_res.frames), "Expected strided interpolated frames"
    assert len(track_res.warnings) >= 1, "Expected at least 1 occlusion WarningMarker during crossing"
    assert track_res.timing is not None and track_res.timing.total_sec > 0.0, "Missing tracking timing telemetry"

    # Regression unit check: confirmed face match must beat higher-body-score no-face distractor
    from core.tracker import _Tracklet, _TrackletManager
    reg_bank = IdentityBank()
    pos_face = np.zeros(512, dtype=np.float32)
    pos_face[0] = 1.0
    reg_bank.face_embeddings.append(pos_face)
    reg_bank.body_embeddings.append(np.ones(960, dtype=np.float32) / math.sqrt(960.0))
    reg_bank.color_descriptors.append(np.ones(176, dtype=np.float32) / math.sqrt(176.0))

    class _StubFaceExt:
        def extract_in_person_crop_with_box(self, frame_bgr, person_bbox):
            if person_bbox[0] < 400:
                return None  # Distractor has no visible face
            return pos_face.copy(), (person_bbox[0] + 20, person_bbox[1] + 10, person_bbox[0] + 60, person_bbox[1] + 50)

    class _StubReID:
        def extract(self, frame_bgr, bboxes):
            from core.reid import BodyFeature
            out = []
            for b in bboxes:
                if b[0] < 400:
                    # Distractor has near-1.0 body score
                    out.append(BodyFeature(np.ones(960, dtype=np.float32) / math.sqrt(960.0), np.ones(176, dtype=np.float32) / math.sqrt(176.0)))
                else:
                    # Target has lower body score (0.72) but confirmed face
                    v = np.zeros(960, dtype=np.float32); v[:500] = 1.0 / math.sqrt(500.0)
                    c = np.zeros(176, dtype=np.float32); c[:90] = 1.0 / math.sqrt(90.0)
                    out.append(BodyFeature(v, c))
            return out

    reg_tracker = DualLockTracker(
        config=TrackerConfig(verbose=False),
        detector=synth_det,  # type: ignore[arg-type]
        reid_extractor=_StubReID(),  # type: ignore[arg-type]
        face_extractor=_StubFaceExt(),  # type: ignore[arg-type]
        enable_face=True,
    )
    stub_dets = [
        PersonDetection(0, (100.0, 100.0, 220.0, 500.0), 0.9, 48000.0),
        PersonDetection(1, (700.0, 100.0, 820.0, 500.0), 0.9, 48000.0),
    ]
    tmgr = _TrackletManager()
    tids = tmgr.update(stub_dets, 0.0, 1280, 720)
    win_idx, _, win_f, _, win_st, _ = reg_tracker._score_candidates(
        proxy_bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
        proxy_dets=stub_dets,
        full_dets=stub_dets,
        det_tids=tids,
        tracklets=tmgr.tracklets,
        active_target_tid=None,
        identity_bank=reg_bank,
        last_confident_bbox=stub_dets[0].bbox,
        last_confident_pts=0.0,
        current_pts=0.03,
        src_w=1280,
        src_h=720,
    )
    assert win_idx == 1 and win_st == "locked_face" and win_f >= 0.99, (
        f"Face-priority regression failed: win_idx={win_idx}, state={win_st}, face={win_f}"
    )

    # Conditional face recognition unit check: skip when isolated + high Re-ID + high IoU,
    # trigger periodically when forced, and trigger immediately when distractor overlaps or Re-ID drops.
    class _CountingFaceExt:
        def __init__(self) -> None:
            self.calls = 0

        def extract_in_person_crop_with_box(self, frame_bgr, person_bbox):
            self.calls += 1
            return pos_face.copy(), (
                person_bbox[0] + 20,
                person_bbox[1] + 10,
                person_bbox[0] + 60,
                person_bbox[1] + 50,
            )

    class _HighLowReID:
        def __init__(self, target_high: bool = True) -> None:
            self.target_high = target_high

        def extract(self, frame_bgr, bboxes):
            from core.reid import BodyFeature

            out = []
            for idx, _ in enumerate(bboxes):
                if idx == 0 and self.target_high:
                    out.append(
                        BodyFeature(
                            np.ones(960, dtype=np.float32) / math.sqrt(960.0),
                            np.ones(176, dtype=np.float32) / math.sqrt(176.0),
                        )
                    )
                else:
                    v = np.zeros(960, dtype=np.float32)
                    v[700:] = 1.0 / math.sqrt(260.0)
                    c = np.zeros(176, dtype=np.float32)
                    c[120:] = 1.0 / math.sqrt(56.0)
                    out.append(BodyFeature(v, c))
            return out

    cnt_face = _CountingFaceExt()
    high_reid = _HighLowReID(target_high=True)
    cond_tracker = DualLockTracker(
        config=TrackerConfig(verbose=False),
        detector=synth_det,  # type: ignore[arg-type]
        reid_extractor=high_reid,  # type: ignore[arg-type]
        face_extractor=cnt_face,  # type: ignore[arg-type]
        enable_face=True,
    )
    iso_det = [PersonDetection(0, (700.0, 100.0, 820.0, 500.0), 0.9, 48000.0)]
    cond_mgr = _TrackletManager()
    cond_tids = cond_mgr.update(iso_det, 0.0, 1280, 720)
    cond_mgr.tracklets[cond_tids[0]].is_target_confirmed = True

    # 1) Isolated + confirmed + high Re-ID + high IoU + force_face_check=False -> skips InsightFace
    cnt_face.calls = 0
    c_idx, _, _, _, c_st, _ = cond_tracker._score_candidates(
        proxy_bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
        proxy_dets=iso_det,
        full_dets=iso_det,
        det_tids=cond_tids,
        tracklets=cond_mgr.tracklets,
        active_target_tid=cond_tids[0],
        identity_bank=reg_bank,
        last_confident_bbox=iso_det[0].bbox,
        last_confident_pts=0.0,
        current_pts=0.05,
        src_w=1280,
        src_h=720,
        force_face_check=False,
    )
    assert c_idx == 0 and c_st == "locked_body" and cnt_face.calls == 0, (
        f"Expected InsightFace skip when isolated, got calls={cnt_face.calls}, state={c_st}"
    )

    # 2) Periodic check (force_face_check=True) -> runs InsightFace on 1 crop
    cnt_face.calls = 0
    c_idx, _, _, _, c_st, _ = cond_tracker._score_candidates(
        proxy_bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
        proxy_dets=iso_det,
        full_dets=iso_det,
        det_tids=cond_tids,
        tracklets=cond_mgr.tracklets,
        active_target_tid=cond_tids[0],
        identity_bank=reg_bank,
        last_confident_bbox=iso_det[0].bbox,
        last_confident_pts=0.0,
        current_pts=0.05,
        src_w=1280,
        src_h=720,
        force_face_check=True,
    )
    assert c_idx == 0 and c_st == "locked_face" and cnt_face.calls == 1, (
        f"Expected 1 InsightFace call on periodic verify, got calls={cnt_face.calls}, state={c_st}"
    )

    # 3) Overlapping distractor -> triggers InsightFace immediately even with force_face_check=False
    crowd_dets = [
        PersonDetection(0, (700.0, 100.0, 820.0, 500.0), 0.9, 48000.0),
        PersonDetection(1, (740.0, 100.0, 860.0, 500.0), 0.9, 48000.0),
    ]
    crowd_tids = cond_mgr.update(crowd_dets, 0.1, 1280, 720)
    cnt_face.calls = 0
    _ = cond_tracker._score_candidates(
        proxy_bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
        proxy_dets=crowd_dets,
        full_dets=crowd_dets,
        det_tids=crowd_tids,
        tracklets=cond_mgr.tracklets,
        active_target_tid=crowd_tids[0],
        identity_bank=reg_bank,
        last_confident_bbox=crowd_dets[0].bbox,
        last_confident_pts=0.05,
        current_pts=0.10,
        src_w=1280,
        src_h=720,
        force_face_check=False,
    )
    assert cnt_face.calls == 2, f"Expected InsightFace on all 2 overlapping candidates, got {cnt_face.calls}"

    # 4) Re-ID confidence drop -> triggers InsightFace immediately even when isolated
    high_reid.target_high = False
    cnt_face.calls = 0
    _ = cond_tracker._score_candidates(
        proxy_bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
        proxy_dets=iso_det,
        full_dets=iso_det,
        det_tids=cond_tids,
        tracklets=cond_mgr.tracklets,
        active_target_tid=cond_tids[0],
        identity_bank=reg_bank,
        last_confident_bbox=iso_det[0].bbox,
        last_confident_pts=0.05,
        current_pts=0.10,
        src_w=1280,
        src_h=720,
        force_face_check=False,
    )
    assert cnt_face.calls == 1, f"Expected InsightFace when Re-ID drops, got {cnt_face.calls}"

    # 5) Profile-safe confirmed-tracklet protection: a single unreliable side-profile face
    # (is_frontal_reliable=False, low sim) must NOT ban an already-confirmed target tracklet.
    class _UnreliableProfileFaceExt:
        def extract_in_person_crop_detailed(self, frame_bgr, person_bbox):
            bad_emb = np.zeros(512, dtype=np.float32)
            bad_emb[10] = 1.0
            return bad_emb, (
                person_bbox[0] + 20,
                person_bbox[1] + 10,
                person_bbox[0] + 60,
                person_bbox[1] + 50,
            ), False

    prof_tracker = DualLockTracker(
        config=TrackerConfig(verbose=False),
        detector=synth_det,  # type: ignore[arg-type]
        reid_extractor=_HighLowReID(target_high=True),  # type: ignore[arg-type]
        face_extractor=_UnreliableProfileFaceExt(),  # type: ignore[arg-type]
        enable_face=True,
    )
    prof_mgr = _TrackletManager()
    prof_tids = prof_mgr.update(iso_det, 0.0, 1280, 720)
    prof_mgr.tracklets[prof_tids[0]].is_target_confirmed = True
    p_idx, _, _, _, p_st, _ = prof_tracker._score_candidates(
        proxy_bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
        proxy_dets=iso_det,
        full_dets=iso_det,
        det_tids=prof_tids,
        tracklets=prof_mgr.tracklets,
        active_target_tid=prof_tids[0],
        identity_bank=reg_bank,
        last_confident_bbox=iso_det[0].bbox,
        last_confident_pts=0.0,
        current_pts=0.05,
        src_w=1280,
        src_h=720,
        force_face_check=True,
    )
    assert p_idx == 0 and not prof_mgr.tracklets[prof_tids[0]].is_impostor_confirmed, (
        f"Unreliable profile falsely vetoed confirmed target: p_idx={p_idx}, st={p_st}"
    )

    # 6) Negative body veto: reject non-active candidate matching negative body gallery
    neg_body_bank = IdentityBank()
    pos_b = np.zeros(960, dtype=np.float32); pos_b[:480] = 1.0 / math.sqrt(480.0)
    pos_c = np.zeros(176, dtype=np.float32); pos_c[:88] = 1.0 / math.sqrt(88.0)
    neg_b = np.zeros(960, dtype=np.float32); neg_b[480:] = 1.0 / math.sqrt(480.0)
    neg_c = np.zeros(176, dtype=np.float32); neg_c[88:] = 1.0 / math.sqrt(88.0)
    neg_body_bank.body_embeddings.append(pos_b)
    neg_body_bank.color_descriptors.append(pos_c)
    neg_body_bank.negative_body_embeddings.append(neg_b)
    neg_body_bank.negative_color_descriptors.append(neg_c)

    class _NegBodyReID:
        def extract(self, frame_bgr, bboxes):
            from core.reid import BodyFeature
            return [BodyFeature(neg_b.copy(), neg_c.copy()) for _ in bboxes]

    nb_tracker = DualLockTracker(
        config=TrackerConfig(verbose=False, body_lock_threshold=0.0),
        detector=synth_det,  # type: ignore[arg-type]
        reid_extractor=_NegBodyReID(),  # type: ignore[arg-type]
        enable_face=False,
    )
    nb_mgr = _TrackletManager()
    nb_tids = nb_mgr.update(iso_det, 0.0, 1280, 720)
    nb_idx, _, _, _, nb_reason, _ = nb_tracker._score_candidates(
        proxy_bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
        proxy_dets=iso_det,
        full_dets=iso_det,
        det_tids=nb_tids,
        tracklets=nb_mgr.tracklets,
        active_target_tid=None,
        identity_bank=neg_body_bank,
        last_confident_bbox=iso_det[0].bbox,
        last_confident_pts=0.0,
        current_pts=0.05,
        src_w=1280,
        src_h=720,
    )
    assert nb_idx is None and nb_reason == "impostor_veto", (
        f"Expected negative body veto, got idx={nb_idx}, reason={nb_reason}"
    )

    # Verify tracker never snapped to the crossing distractor during t in [1.7, 2.2]
    max_target_err = 0.0
    for tf in track_res.frames:
        expected_ax, _ = _scene_positions(tf.pts)[0]
        err = abs(tf.smoothed_center[0] - expected_ax)
        max_target_err = max(max_target_err, err)
        assert err < 95.0, (
            f"Tracker snapped off target at t={tf.pts:.2f}s (x={tf.smoothed_center[0]:.1f} vs {expected_ax:.1f})"
        )

    track_res.save(work_dir / "track_result.json")
    print(
        f"    OK: tracked {len(track_res.frames)} frames, warnings={len(track_res.warnings)} "
        f"(first @ {track_res.warnings[0].start_pts:.2f}s-{track_res.warnings[0].end_pts:.2f}s), "
        f"max_x_err={max_target_err:.1f}px."
    )

    # ------------------------------------------------------------------
    # 4. Color Grading + White Balance Eyedropper
    # ------------------------------------------------------------------
    print("\n[4/7] Verifying float32 color grading & white balance eyedropper...")
    cast_img = np.full((64, 64, 3), (160, 185, 220), dtype=np.uint8)  # BGR -> RGB=(220,185,160)
    wb = pick_white_balance(cast_img, 32, 32)
    assert not wb.clipped_warning
    wb_grade = ColorGradeParams(temperature=wb.temperature, tint=wb.tint)
    corrected = apply_grade(cast_img, wb_grade, use_gpu=False)
    cb, cg, cr = [float(v) for v in corrected[32, 32]]
    assert max(abs(cr - cg), abs(cg - cb)) <= 2.5, f"WB correction not neutral: RGB=({cr},{cg},{cb})"
    luma_in = 0.2126 * 220 + 0.7152 * 185 + 0.0722 * 160
    luma_out = 0.2126 * cr + 0.7152 * cg + 0.0722 * cb
    assert abs(luma_in - luma_out) <= 2.5, f"WB altered luminance: {luma_in:.1f} -> {luma_out:.1f}"

    clipped_img = np.full((32, 32, 3), (250, 250, 250), dtype=np.uint8)
    wb_clip = pick_white_balance(clipped_img, 16, 16)
    assert wb_clip.clipped_warning and wb_clip.warning_message, "Expected >245 clipping warning"

    full_grade = ColorGradeParams(
        temperature=wb.temperature,
        tint=wb.tint,
        exposure=0.18,
        contrast=12.0,
        highlights=-15.0,
        shadows=18.0,
        saturation=8.0,
        vibrance=15.0,
    )
    cpu_out = apply_grade(keyframes[0].frame_bgr, full_grade, use_gpu=False)
    if rep["torch"]["cuda_available"]:
        gpu_out = apply_grade(keyframes[0].frame_bgr, full_grade, use_gpu=True)
        max_parity_diff = int(np.abs(cpu_out.astype(np.int16) - gpu_out.astype(np.int16)).max())
        assert max_parity_diff <= 1, f"CPU vs GPU grading parity diff={max_parity_diff}"
        print(f"    OK: WB neutral RGB=({cr:.1f},{cg:.1f},{cb:.1f}), clipped warning active, GPU/CPU max diff={max_parity_diff}.")
    else:
        print(f"    OK: WB neutral RGB=({cr:.1f},{cg:.1f},{cb:.1f}), clipped warning active.")

    # ------------------------------------------------------------------
    # 5. Single-pass warpAffine Zero-Black-Corner Proof
    # ------------------------------------------------------------------
    print("\n[5/7] Proving zero black corners across rotations (-35..+35 deg) & extreme centers...")
    white_frame = np.full((1080, 1920, 3), 255, dtype=np.uint8)
    extreme_centers = [(0.0, 0.0), (1919.0, 0.0), (0.0, 1079.0), (1919.0, 1079.0), (960.0, 540.0)]
    for rot in (-35.0, -15.0, -8.5, 0.0, 8.5, 15.0, 35.0):
        for zoom in (1.0, 1.35):
            tp = TransformParams.from_aspect("9:16", zoom=zoom, rotation_deg=rot, headroom_y=0.15)
            for ctr in extreme_centers:
                warped = transform_frame(
                    white_frame, ctr, tp, border_mode=cv2.BORDER_CONSTANT
                )
                min_px = int(warped.min())
                assert min_px >= 200, (
                    f"Black/dark corner detected (min={min_px}) for rot={rot}, zoom={zoom}, ctr={ctr}"
                )
    print("    OK: Zero black corners across all tested rotations, zooms, and edge centers.")
    run_phase1_stabilization_tests()

    # Verify apply_stabilization_to_track leaves real track_res untouched when OFF
    orig_centers = [tf.smoothed_center for tf in track_res.frames]
    apply_stabilization_to_track(
        track_res,
        TransformParams.from_aspect("9:16"),
        TrajectoryStabilizationConfig(stationary_lock=False, vertical_lock=False),
    )
    assert [tf.smoothed_center for tf in track_res.frames] == orig_centers, (
        "apply_stabilization_to_track mutated TrackResult when switches are OFF"
    )

    # ------------------------------------------------------------------
    # 6. Watermark PNG Alpha + Text + JSON Preset Roundtrip
    # ------------------------------------------------------------------
    print("\n[6/7] Verifying watermark PNG alpha, text & JSON preset save/load...")
    logo_path = _create_test_png_logo(work_dir / "logo.png")
    wm_cfg = WatermarkConfig(
        enabled=True,
        mode="both",
        image_path=str(logo_path),
        image_scale=0.14,
        text="AutoFancam",
        font_size_ratio=0.032,
        opacity=0.85,
        position="bottom-right",
    )
    wm_json = wm_cfg.save_json(work_dir / "watermark_preset.json")
    wm_reloaded = WatermarkConfig.load_json(wm_json)
    assert wm_reloaded.to_dict() == wm_cfg.to_dict()
    wm_renderer = WatermarkRenderer()
    sample_out = np.zeros((1920, 1080, 3), dtype=np.uint8)
    wm_applied = wm_renderer.apply(sample_out, wm_reloaded)
    assert int(wm_applied.max()) > 150, "Watermark failed to composite onto frame"
    print("    OK: Watermark RGBA + text composited and JSON preset roundtrip passed.")

    # ------------------------------------------------------------------
    # 7. FFmpeg Subprocess Pipe Export (HEVC + ProRes 422) & Probe Audit
    # ------------------------------------------------------------------
    print("\n[7/7] Running FFmpeg pipe export (HEVC near-lossless + ProRes 422) with 8.5 deg rotation...")
    if not skip_subsuites:
        run_phase2_export_tests()
        run_i18n_tests()
        run_phase_ab_tests()
        run_phase_cd_tests()
        run_phase_e_tests()
        run_v31_tests()
        run_v32a_tests()
        run_v32b_tests()
        run_v33_tests()
        run_v34a_tests()
        run_v30_polish_tests()
        run_timeline_pro_tests()
        run_fp16_nan_tests()
        run_gpu_async_export_tests()
        run_v310_tests()
        run_v311_tests()
        run_v320_tests()
        run_v330_tests()
        run_v340_tests()
    exporter = VideoExporter(ffmpeg_path=ffmpeg_path)
    export_transform = TransformParams.from_aspect(
        "9:16", zoom=1.10, rotation_deg=8.5, headroom_y=0.08
    )

    if rep["torch"]["cuda_available"]:
        gpu_renderer = GPUFrameRenderer(
            transform_params=export_transform,
            grade_params=full_grade,
            watermark_cfg=wm_reloaded,
            color_meta=meta_probe.color,
            apply_grade_on_gpu=True,
        )
        cpu_ref = wm_renderer.apply(
            apply_grade(
                transform_frame(keyframes[0].frame_bgr, (960.0, 540.0), export_transform),
                full_grade,
                use_gpu=False,
            ),
            wm_reloaded,
        )
        gpu_out, _ = gpu_renderer.render_bgr(keyframes[0].frame_bgr, (960.0, 540.0))
        mean_abs_diff = float(np.abs(gpu_out.astype(np.float32) - cpu_ref.astype(np.float32)).mean())
        assert mean_abs_diff <= 1.0, (
            f"GPU vs CPU export parity mean_abs_diff={mean_abs_diff:.3f} > 1.0/255"
        )
        white_1080 = np.full((1080, 1920, 3), 255, dtype=np.uint8)
        gpu_corner_renderer = GPUFrameRenderer(
            transform_params=export_transform,
            grade_params=ColorGradeParams(),
            watermark_cfg=None,
            color_meta=meta_probe.color,
        )
        for ctr in ((0.0, 0.0), (1919.0, 0.0), (0.0, 1079.0), (1919.0, 1079.0), (960.0, 540.0)):
            gpu_w, _ = gpu_corner_renderer.render_bgr(white_1080, ctr)
            assert int(gpu_w.min()) >= 200, (
                f"GPU warp black/dark corner (min={int(gpu_w.min())}) at ctr={ctr}"
            )
        print(
            f"    OK [GPU Parity]: mean_abs_diff={mean_abs_diff:.3f}/255, zero black corners verified."
        )

    hevc_res = exporter.export(
        source_video=synth_video,
        output_path=work_dir / "export_9x16_hevc.mp4",
        track_result=track_res,
        transform_params=export_transform,
        grade_params=full_grade,
        watermark_cfg=wm_reloaded,
        export_config=ExportConfig(
            preset=ExportPreset.HEVC_NEAR_LOSSLESS,
            use_gpu_grade=rep["torch"]["cuda_available"],
        ),
    )
    h264_res = exporter.export(
        source_video=synth_video,
        output_path=work_dir / "export_9x16_h264.mp4",
        track_result=track_res,
        transform_params=export_transform,
        grade_params=full_grade,
        watermark_cfg=wm_reloaded,
        export_config=ExportConfig(
            preset=ExportPreset.H264_HIGH_QUALITY,
            use_gpu_grade=rep["torch"]["cuda_available"],
        ),
    )
    prores_res = exporter.export(
        source_video=synth_video,
        output_path=work_dir / "export_9x16_prores.mov",
        track_result=track_res,
        transform_params=export_transform,
        grade_params=full_grade,
        watermark_cfg=wm_reloaded,
        export_config=ExportConfig(
            preset=ExportPreset.PRORES_422,
            use_gpu_grade=rep["torch"]["cuda_available"],
        ),
    )

    for label, res in (("HEVC", hevc_res), ("H264", h264_res), ("ProRes422", prores_res)):
        assert res.timing is not None and res.timing.total_sec > 0.0, (
            f"{label} missing ExportTiming telemetry"
        )
        pmeta = VideoReader.probe(res.output_path)
        assert pmeta.width == 1080 and pmeta.height == 1920, f"{label} wrong size: {pmeta.width}x{pmeta.height}"
        assert pmeta.has_audio, f"{label} missing audio stream"
        assert pmeta.color.primaries == "bt709", f"{label} lost bt709 primaries: {pmeta.color}"
        with VideoReader(res.output_path) as vr:
            first = next(vr.iter_frames())
            corners = [
                first.bgr[0, 0],
                first.bgr[0, -1],
                first.bgr[-1, 0],
                first.bgr[-1, -1],
            ]
            assert all(int(c.max()) > 10 for c in corners), f"{label} has black corner: {corners}"
        print(
            f"    OK [{label}]: encoder={res.encoder_used}, {pmeta.width}x{pmeta.height}, "
            f"audio={pmeta.audio_codec}, frames={res.cfr_frames_written}, elapsed={res.elapsed_sec:.2f}s"
        )

    print("\nALL PHASE 1 SELF-TESTS PASSED.")
    return 0


# ---------------------------------------------------------------------------
# Real-Video CLI Pipeline Mode
# ---------------------------------------------------------------------------


def _parse_selection_pairs(spec: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Expected 'sample_idx:det_id' pair, got '{item}'")
        s_str, d_str = item.split(":", 1)
        pairs.append((int(s_str.strip()), int(d_str.strip())))
    return pairs


def _format_eta(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    m, s = divmod(secs, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def run_video_pipeline(args: argparse.Namespace) -> int:
    video_path = Path(args.video)
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    out_path = Path(args.output) if args.output else video_path.with_name(f"{video_path.stem}_fancam.mp4")
    work_dir = out_path.parent / f".{video_path.stem}_cache"
    work_dir.mkdir(parents=True, exist_ok=True)

    print_environment_report()
    print(f"\n[1/4] Extracting {args.samples} keyframes from {video_path}...", flush=True)
    print(f"[Model] Loading YOLO '{args.yolo_model}'...", flush=True)
    detector = YOLOPersonDetector(model_name=args.yolo_model, conf=args.yolo_conf)
    print(f"[Model] YOLO ready (device={detector.device}).", flush=True)

    meta, keyframes = extract_keyframes(
        video_path,
        num_samples=args.samples,
        detector=detector,
        conf=args.yolo_conf,
        proxy_max_dim=args.proxy_max_dim,
    )
    sheet_path = save_contact_sheet(keyframes, work_dir / "contact_sheet.jpg")
    print(
        f"    Source: {meta.width}x{meta.height} @ {meta.fps:.3f}fps, "
        f"duration={meta.duration:.2f}s, audio={meta.has_audio} ({meta.audio_codec})",
        flush=True,
    )
    print(f"    Contact sheet saved to: {sheet_path}", flush=True)

    for kf in keyframes:
        dets_desc = ", ".join(f"[{d.det_id}] conf={d.confidence:.2f}" for d in kf.detections)
        print(
            f"      Sample #{kf.sample_index} @ {kf.timestamp:6.2f}s -> {dets_desc or 'no detections'}",
            flush=True,
        )

    if args.select:
        pairs = _parse_selection_pairs(args.select)
    else:
        raw = input(
            "\nInspect the contact sheet and enter target selections as 'sample:det,sample:det' "
            "(e.g. '0:0,4:0,9:1'): "
        ).strip()
        pairs = _parse_selection_pairs(raw)

    if not pairs:
        raise ValueError("No target selections provided.")

    print("[Model] Loading Appearance Re-ID extractor...", flush=True)
    reid = AppearanceReIDExtractor()
    print(f"[Model] Appearance Re-ID ready (device={reid.device}).", flush=True)

    if args.no_face:
        face_ext = None
        print("[Model] InsightFace disabled (--no-face).", flush=True)
    else:
        face_ext = FaceEmbeddingExtractor(device=args.face_device, verbose=True)

    bank = IdentityBank()
    kf_map = {kf.sample_index: kf for kf in keyframes}

    for s_idx, d_id in pairs:
        kf = kf_map.get(s_idx)
        if kf is None:
            raise ValueError(f"Invalid sample index: {s_idx}")
        rec, neg_cnt = bank.add_keyframe_selection(
            kf,
            d_id,
            angle_label="user",
            face_extractor=face_ext,
            reid_extractor=reid,
        )
        print(
            f"    Added sample #{s_idx}[{d_id}] (has_face={rec.has_face}, has_body={rec.has_body}, "
            f"harvested_neg_faces={neg_cnt})",
            flush=True,
        )
    print(
        f"    IdentityBank ready: {len(bank.face_embeddings)} target faces, "
        f"{len(bank.negative_face_embeddings)} negative faces, "
        f"{len(bank.body_embeddings)} body samples.",
        flush=True,
    )

    resolved_stride = resolve_detect_stride(meta.fps, args.detect_stride)
    print(
        f"\n[2/4] Tracking subject with Dual-Lock Anti-Occlusion Engine "
        f"(detect_stride={resolved_stride})...",
        flush=True,
    )
    tracker = DualLockTracker(
        config=TrackerConfig(
            proxy_max_dim=args.proxy_max_dim,
            yolo_model=args.yolo_model,
            detect_stride=resolved_stride,
            face_device=args.face_device,
            verbose=True,
        ),
        detector=detector,
        reid_extractor=reid,
        face_extractor=face_ext,
        enable_face=not args.no_face,
    )

    track_t0 = time.perf_counter()
    last_print_t = track_t0
    is_tty = sys.stdout.isatty()

    def _on_track_progress(done: int, total: int) -> None:
        nonlocal last_print_t
        now = time.perf_counter()
        if done < total and (now - last_print_t) < 1.0:
            return
        last_print_t = now
        elapsed = max(1e-6, now - track_t0)
        proc_fps = done / elapsed
        pct = min(100.0, 100.0 * done / float(max(1, total)))
        eta_sec = max(0, total - done) / max(1e-3, proc_fps)
        msg = f"    [Tracking] {done}/{total} ({pct:5.1f}%) | {proc_fps:5.1f} fps | ETA {_format_eta(eta_sec)}"
        if is_tty:
            end_ch = "\n" if done >= total else ""
            print(f"\r{msg:<72}", end=end_ch, flush=True)
        else:
            print(msg, flush=True)

    track_result = tracker.track_video(video_path, bank, progress_callback=_on_track_progress)
    if is_tty:
        print("", flush=True)
    if args.save_track:
        track_result.save(args.save_track)

    print(
        f"    Tracked {len(track_result.frames)} frames in {time.perf_counter() - track_t0:.1f}s; "
        f"warning markers: {len(track_result.warnings)}",
        flush=True,
    )
    for w in track_result.warnings:
        print(
            f"      [RED MARKER] {w.start_pts:.2f}s - {w.end_pts:.2f}s "
            f"({w.duration:.2f}s) reason={w.reason}",
            flush=True,
        )

    print("\n[3/4] Configuring reframing, color grade & watermark...")
    transform_params = TransformParams.from_aspect(
        args.aspect,
        zoom=args.zoom,
        rotation_deg=args.rotate,
        headroom_x=args.headroom_x,
        headroom_y=args.headroom_y,
    )

    temp, tint = args.temperature, args.tint
    if args.wb_pick:
        px_s, py_s = args.wb_pick.split(",", 1)
        wb_res = pick_white_balance(keyframes[0].frame_bgr, int(px_s), int(py_s))
        print(
            f"    WB Pick @ ({wb_res.x}, {wb_res.y}) -> Temp={wb_res.temperature:.1f}, "
            f"Tint={wb_res.tint:.1f}"
        )
        if wb_res.clipped_warning:
            print(f"    WARNING: {wb_res.warning_message}")
        temp, tint = wb_res.temperature, wb_res.tint

    grade_params = ColorGradeParams(
        temperature=temp,
        tint=tint,
        exposure=args.exposure,
        contrast=args.contrast,
        highlights=args.highlights,
        shadows=args.shadows,
        saturation=args.saturation,
        vibrance=args.vibrance,
    )

    wm_mode = "none"
    if args.watermark_image and args.watermark_text:
        wm_mode = "both"
    elif args.watermark_image:
        wm_mode = "image"
    elif args.watermark_text:
        wm_mode = "text"

    wm_cfg = WatermarkConfig(
        enabled=wm_mode != "none",
        mode=wm_mode,
        image_path=args.watermark_image,
        text=args.watermark_text or "",
        opacity=args.watermark_opacity,
        position=args.watermark_pos,
    )

    print("\n[4/4] Exporting via FFmpeg pipe...")
    exporter = VideoExporter()
    res = exporter.export(
        source_video=video_path,
        output_path=out_path,
        track_result=track_result,
        transform_params=transform_params,
        grade_params=grade_params,
        watermark_cfg=wm_cfg,
        export_config=ExportConfig(preset=ExportPreset(args.preset)),
    )
    print(
        f"\nExport complete: {res.output_path}\n"
        f"  Encoder: {res.encoder_used} | Resolution: {res.width}x{res.height} @ {res.target_fps:.3f}fps\n"
        f"  Frames: {res.cfr_frames_written} (dup={res.frames_duplicated}, drop={res.frames_dropped}) | "
        f"Audio copied: {res.has_audio} | Time: {res.elapsed_sec:.2f}s"
    )
    return 0


def run_v30_polish_tests() -> None:
    """Offline tests for v3.0.0 polish: Anti-LED Guard, real-time preview transitions & dark UI."""
    import os
    from types import SimpleNamespace

    from core.segments import ExportMode, SegmentPlan, TransitionType, VideoSegment
    from core.tracker import (
        BodyFeature,
        DualLockTracker,
        TrackerConfig,
        WarningMarker,
        _TargetGeometryBaseline,
        _TrackletManager,
    )

    print("\n=== v3.0.0 Pre-Release Polish Verification ===")

    # ------------------------------------------------------------------
    # A. Anti-LED Jumbotron Guard (core/tracker.py)
    # ------------------------------------------------------------------
    print("[A] Testing Anti-LED Jumbotron Guard (Scale Jump, Continuity, Floor Gate, Recovery)...")

    def _unit(seed: int, dim: int) -> np.ndarray:
        vec = np.zeros(dim, dtype=np.float32)
        vec[seed % dim] = 1.0
        return vec

    class _StubReID:
        def extract(self, _img: np.ndarray, boxes: Sequence[Sequence[float]]) -> list[BodyFeature]:
            return [BodyFeature(_unit(0, 16), _unit(0, 16)) for _ in boxes]

    class _StubFace:
        def __init__(self, map_fn):
            self._map_fn = map_fn

        def extract_in_person_crop_detailed(
            self, _img: np.ndarray, box: Sequence[float]
        ) -> tuple[np.ndarray, tuple[float, float, float, float], bool] | None:
            return self._map_fn(box)

    src_w, src_h = 1920, 1080
    proxy_bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
    sx, sy = src_w / 1280.0, src_h / 720.0

    def _make_det_pair(full_boxes: list[tuple[float, float, float, float]]):
        p_dets = [
            PersonDetection(
                det_id=i,
                bbox=(b[0] / sx, b[1] / sy, b[2] / sx, b[3] / sy),
                confidence=0.95,
                area=((b[2] - b[0]) * (b[3] - b[1])) / (sx * sy),
            )
            for i, b in enumerate(full_boxes)
        ]
        f_dets = [
            PersonDetection(
                det_id=i,
                bbox=b,
                confidence=0.95,
                area=(b[2] - b[0]) * (b[3] - b[1]),
            )
            for i, b in enumerate(full_boxes)
        ]
        return p_dets, f_dets

    target_face = _unit(0, 64)
    impostor_face = _unit(1, 64)
    target_body = BodyFeature(_unit(0, 16), _unit(0, 16))
    side_body = BodyFeature(0.76 * _unit(0, 16) + 0.65 * _unit(2, 16), _unit(0, 16))

    bank = IdentityBank()
    bank.face_embeddings.append(target_face)
    bank.negative_face_embeddings.append(impostor_face)
    bank.body_embeddings.append(target_body.deep_embedding)
    bank.color_descriptors.append(target_body.color_descriptor)
    bank.samples.append(
        SimpleNamespace(bbox=(400.0, 720.0, 520.0, 960.0), timestamp=0.0)  # type: ignore[arg-type]
    )

    real_box = (400.0, 720.0, 520.0, 960.0)  # h=240, y2=960
    giant_led_box = (1200.0, 120.0, 1440.0, 600.0)  # h=480 (2.0x), area=4.0x
    med_led_box = (1250.0, 560.0, 1418.0, 896.0)  # h=336 (1.4x), distant
    elevated_led_box = (1300.0, 260.0, 1430.0, 520.0)  # y2=520 (elevated floor_lift=1.83)
    distant_real_box = (1100.0, 720.0, 1220.0, 960.0)  # stage height/floor

    def _new_tracker(face_fn) -> DualLockTracker:
        return DualLockTracker(
            config=TrackerConfig(verbose=False),
            detector=SimpleNamespace(),  # type: ignore[arg-type]
            reid_extractor=_StubReID(),  # type: ignore[arg-type]
            face_extractor=_StubFace(face_fn),  # type: ignore[arg-type]
            enable_face=True,
        )

    # 1) Scale Jump Guard: giant 2.0x LED with high face score must NOT beat real performer (and rejected alone)
    p_dets, f_dets = _make_det_pair([real_box, giant_led_box])
    tm = _TrackletManager(max_age_sec=1.0)
    tids = tm.update(f_dets, 0.5, src_w, src_h)
    tm.tracklets[tids[0]].is_target_confirmed = True
    gb = _TargetGeometryBaseline()
    gb.seed_from_boxes([real_box], src_w, src_h)

    def _face_all_target(pbox):
        cx = 0.5 * (pbox[0] + pbox[2]) * sx
        fbox = (pbox[0] + 5.0, pbox[1] + 5.0, pbox[0] + 35.0, pbox[1] + 35.0)
        if cx > 900.0:
            return (0.95 * target_face + 0.05 * _unit(3, 64), fbox, True)
        return (0.55 * target_face + 0.83 * _unit(4, 64), fbox, True)

    tr1 = _new_tracker(_face_all_target)
    best_idx, *_rest = tr1._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_dets,
        full_dets=f_dets,
        det_tids=tids,
        tracklets=tm.tracklets,
        active_target_tid=tids[0],
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.5,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body, target_body],
        force_face_check=True,
        geom_baseline=gb,
        has_causal_lock=True,
    )
    assert best_idx == 0, f"Scale Jump Guard failed: picked {best_idx} instead of real performer (0)"
    assert not tm.tracklets[tids[1]].is_target_confirmed, "Giant LED must not confirm tracklet"

    # Giant LED alone on frame must also be rejected
    p_alone, f_alone = _make_det_pair([giant_led_box])
    tm_a = _TrackletManager(max_age_sec=1.0)
    tids_a = tm_a.update(f_alone, 0.8, src_w, src_h)
    best_alone, *_ = tr1._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_alone,
        full_dets=f_alone,
        det_tids=tids_a,
        tracklets=tm_a.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.8,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb,
        has_causal_lock=True,
    )
    assert best_alone is None, f"Giant LED alone should be rejected, got {best_alone}"

    # 2) Same-Frame Continuity Priority: sideways local performer (no face) vs distant 1.4x high-score LED
    p_dual, f_dual = _make_det_pair([real_box, med_led_box])
    tm2 = _TrackletManager(max_age_sec=1.0)
    tids2 = tm2.update(f_dual, 0.5, src_w, src_h)
    tm2.tracklets[tids2[0]].is_target_confirmed = True

    def _face_only_led(pbox):
        cx = 0.5 * (pbox[0] + pbox[2]) * sx
        if cx > 900.0:
            fbox = (pbox[0] + 5.0, pbox[1] + 5.0, pbox[0] + 35.0, pbox[1] + 35.0)
            return (0.92 * target_face + 0.08 * _unit(3, 64), fbox, True)
        return None

    tr2 = _new_tracker(_face_only_led)
    best_dual, *_ = tr2._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_dual,
        full_dets=f_dual,
        det_tids=tids2,
        tracklets=tm2.tracklets,
        active_target_tid=tids2[0],
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.5,
        src_w=src_w,
        src_h=src_h,
        body_feats=[side_body, target_body],
        force_face_check=True,
        geom_baseline=gb,
        has_causal_lock=True,
    )
    assert best_dual == 0, f"Same-frame continuity failed: jumped to LED ({best_dual})"

    # 3) Stage-Floor & Spatial Gate during 1.5s occlusion -> reject elevated LED, then recover performer
    p_occ, f_occ = _make_det_pair([elevated_led_box])
    tm3 = _TrackletManager(max_age_sec=1.0)
    tids3 = tm3.update(f_occ, 1.9, src_w, src_h)
    tr3 = _new_tracker(_face_only_led)
    best_occ, *_ = tr3._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_occ,
        full_dets=f_occ,
        det_tids=tids3,
        tracklets=tm3.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=1.9,  # 1.5s occlusion gap
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb,
        has_causal_lock=True,
    )
    assert best_occ is None, f"Elevated LED during 1.5s occlusion must be rejected, got {best_occ}"

    # Performer reappears near stage floor
    reappear_box = (450.0, 720.0, 570.0, 960.0)
    p_ret, f_ret = _make_det_pair([reappear_box, elevated_led_box])
    tids3r = tm3.update(f_ret, 2.0, src_w, src_h)
    best_ret, *_ = tr3._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_ret,
        full_dets=f_ret,
        det_tids=tids3r,
        tracklets=tm3.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=2.0,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body, target_body],
        force_face_check=True,
        geom_baseline=gb,
        has_causal_lock=True,
    )
    assert best_ret == 0, f"Failed to re-lock returning performer, got {best_ret}"

    # 4) Impostor Recovery Sanity: local impostor vetoed -> still recovers true performer across stage
    p_rec, f_rec = _make_det_pair([real_box, distant_real_box])
    tm4 = _TrackletManager(max_age_sec=1.0)
    tids4 = tm4.update(f_rec, 0.5, src_w, src_h)

    def _face_imp_vs_real(pbox):
        cx = 0.5 * (pbox[0] + pbox[2]) * sx
        fbox = (pbox[0] + 5.0, pbox[1] + 5.0, pbox[0] + 35.0, pbox[1] + 35.0)
        if cx > 800.0:
            return (0.90 * target_face + 0.10 * _unit(3, 64), fbox, True)
        return (0.85 * impostor_face + 0.15 * _unit(5, 64), fbox, True)

    tr4 = _new_tracker(_face_imp_vs_real)
    best_rec, *_ = tr4._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_rec,
        full_dets=f_rec,
        det_tids=tids4,
        tracklets=tm4.tracklets,
        active_target_tid=tids4[0],
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.5,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body, target_body],
        force_face_check=True,
        geom_baseline=gb,
        has_causal_lock=True,
    )
    assert best_rec == 1, f"Impostor recovery failed: expected 1, got {best_rec}"
    print("    OK: Anti-LED Guard (scale jump, continuity, floor gate, recovery) passed.")

    # 5) Layer 1: Face-Scale Anti-LED Guard A2 + _TargetGeometryBaseline face baseline
    gb_face = _TargetGeometryBaseline()
    gb_face.seed_from_boxes([real_box], src_w, src_h)
    norm_face_box = (440.0, 740.0, 480.0, 790.0)  # 40x50, area=2000
    gb_face.seed_from_face_boxes([norm_face_box], src_w, src_h)
    assert gb_face.ref_face_w == 40.0 and gb_face.ref_face_h == 50.0 and gb_face.ref_face_area == 2000.0
    # Ignore edge-clipped and giant 1.6x faces; accept gradual 1.15x zoom
    gb_face.update_face((0.0, 100.0, 42.0, 152.0), src_w, src_h)
    assert gb_face.ref_face_w == 40.0
    gb_face.update_face((440.0, 740.0, 504.0, 820.0), src_w, src_h)  # 64x80 (1.6x)
    assert gb_face.ref_face_w == 40.0
    gb_face.update_face((440.0, 740.0, 486.0, 797.5), src_w, src_h)  # 46x57.5 (1.15x)
    assert gb_face.ref_face_w == 43.0 and abs((gb_face.ref_face_h or 0.0) - 53.75) < 1e-3

    # Reset baseline cleanly to 40x50 for ratio checks
    gb_face = _TargetGeometryBaseline()
    gb_face.seed_from_boxes([real_box], src_w, src_h)
    gb_face.seed_from_face_boxes([norm_face_box], src_w, src_h)

    # Non-overlapping giant LED face inside a normal-sized person bbox -> Hard Veto
    def _face_giant_normal_box(pbox):
        # 64x80 full-res face => fw_ratio=1.60 >= 1.48, farea_ratio=2.56 >= 2.15
        fbox = (pbox[0] + 10.0 / sx, pbox[1] + 5.0 / sy, pbox[0] + 74.0 / sx, pbox[1] + 85.0 / sy)
        return (0.96 * target_face + 0.04 * _unit(3, 64), fbox, True)

    tr_fg = _new_tracker(_face_giant_normal_box)
    p_fg, f_fg = _make_det_pair([distant_real_box])
    tm_fg = _TrackletManager(max_age_sec=1.0)
    tids_fg = tm_fg.update(f_fg, 0.5, src_w, src_h)
    best_fg, *_ = tr_fg._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_fg,
        full_dets=f_fg,
        det_tids=tids_fg,
        tracklets=tm_fg.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.5,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_fg is None, f"Non-overlapping giant LED face must be hard-vetoed, got {best_fg}"
    assert not tm_fg.tracklets[tids_fg[0]].is_target_confirmed

    # Overlapping giant LED face (iou_with_last >= 0.35) -> disallow_face_lock_led (no locked_face)
    p_fgo, f_fgo = _make_det_pair([real_box])
    tm_fgo = _TrackletManager(max_age_sec=1.0)
    tids_fgo = tm_fgo.update(f_fgo, 0.5, src_w, src_h)
    best_fgo, _, _, _, st_fgo, _ = tr_fg._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_fgo,
        full_dets=f_fgo,
        det_tids=tids_fgo,
        tracklets=tm_fgo.tracklets,
        active_target_tid=tids_fgo[0],
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.5,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert st_fgo != "locked_face", f"Overlapping giant face must not achieve locked_face, got {st_fgo}"
    assert not tm_fgo.tracklets[tids_fgo[0]].is_target_confirmed

    # 6) Layer 2: Floor-level LED (floor_lift < 0) anti-teleport Guard C2 + 2-frame distant re-acquire
    floor_led_box = (1250.0, 760.0, 1390.0, 1040.0)  # y2=1040 > ref_y2=960 -> floor_lift=-0.33 < 0

    def _face_normal_target(pbox):
        fbox = (pbox[0] + 10.0 / sx, pbox[1] + 10.0 / sy, pbox[0] + 50.0 / sx, pbox[1] + 60.0 / sy)
        return (0.92 * target_face + 0.08 * _unit(3, 64), fbox, True)

    tr_c2 = _new_tracker(_face_normal_target)
    p_fl, f_fl = _make_det_pair([floor_led_box])
    tm_c2 = _TrackletManager(max_age_sec=1.0)
    tids_fl = tm_c2.update(f_fl, 0.467, src_w, src_h)
    best_fl, *_ = tr_c2._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_fl,
        full_dets=f_fl,
        det_tids=tids_fl,
        tracklets=tm_c2.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.467,  # 0.067s gap <= 1.2s
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_fl is None, f"Floor-level LED teleport at 0.067s must be vetoed, got {best_fl}"
    assert not tm_c2.tracklets[tids_fl[0]].is_target_confirmed

    # Next frame real performer returns near real_box (0.133s) -> immediate re-lock
    p_back, f_back = _make_det_pair([real_box])
    tids_back = tm_c2.update(f_back, 0.533, src_w, src_h)
    best_back, _, _, _, st_back, _ = tr_c2._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_back,
        full_dets=f_back,
        det_tids=tids_back,
        tracklets=tm_c2.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.533,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_back == 0 and st_back == "locked_face", f"Failed immediate return lock: {best_back}, {st_back}"

    # Distant re-acquire hysteresis after > 1.2s occlusion (2 consecutive frames required)
    tm_dr = _TrackletManager(max_age_sec=1.0)
    p_dr, f_dr = _make_det_pair([distant_real_box])
    tids_dr1 = tm_dr.update(f_dr, 1.9, src_w, src_h)
    best_dr1, _, _, _, st_dr1, _ = tr_c2._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_dr,
        full_dets=f_dr,
        det_tids=tids_dr1,
        tracklets=tm_dr.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=1.9,  # 1.5s > 1.2s
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_dr1 is None and tm_dr.tracklets[tids_dr1[0]].distant_reacquire_streak == 1
    assert not tm_dr.tracklets[tids_dr1[0]].is_target_confirmed

    # Broken streak (no face match) resets streak to 0
    tr_no_face = _new_tracker(lambda _b: None)
    tids_dr_brk = tm_dr.update(f_dr, 1.97, src_w, src_h)
    best_brk, *_ = tr_no_face._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_dr,
        full_dets=f_dr,
        det_tids=tids_dr_brk,
        tracklets=tm_dr.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=1.97,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_brk is None and tm_dr.tracklets[tids_dr_brk[0]].distant_reacquire_streak == 0

    # Two consecutive matching frames -> locked on frame 2
    tids_dr2a = tm_dr.update(f_dr, 2.1, src_w, src_h)
    best_dr2a, *_ = tr_c2._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_dr,
        full_dets=f_dr,
        det_tids=tids_dr2a,
        tracklets=tm_dr.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=2.1,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_dr2a is None and tm_dr.tracklets[tids_dr2a[0]].distant_reacquire_streak == 1
    tids_dr2b = tm_dr.update(f_dr, 2.17, src_w, src_h)
    best_dr2b, _, _, _, st_dr2b, _ = tr_c2._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_dr,
        full_dets=f_dr,
        det_tids=tids_dr2b,
        tracklets=tm_dr.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=2.17,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_dr2b == 0 and st_dr2b == "locked_face"
    assert tm_dr.tracklets[tids_dr2b[0]].is_target_confirmed
    assert tm_dr.tracklets[tids_dr2b[0]].distant_reacquire_streak == 0

    # 7) Layer 3a: strong_override dead-code fix on impostor tracklet
    def _make_sim_face(sim: float, giant: bool = False):
        def _fn(pbox):
            w_px = 64.0 if giant else 40.0
            h_px = 80.0 if giant else 50.0
            fbox = (pbox[0] + 10.0 / sx, pbox[1] + 10.0 / sy, pbox[0] + (10.0 + w_px) / sx, pbox[1] + (10.0 + h_px) / sy)
            orth = math.sqrt(max(0.0, 1.0 - sim * sim))
            return (sim * target_face + orth * _unit(7, 64), fbox, True)
        return _fn

    p_imp, f_imp = _make_det_pair([real_box])
    tm_imp = _TrackletManager(max_age_sec=1.0)
    tids_imp = tm_imp.update(f_imp, 0.5, src_w, src_h)
    tm_imp.tracklets[tids_imp[0]].is_impostor_confirmed = True

    # 0.43 >= 0.40 but < 0.48 -> must stay banned!
    tr_mid = _new_tracker(_make_sim_face(0.43))
    best_mid, *_ = tr_mid._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_imp,
        full_dets=f_imp,
        det_tids=tids_imp,
        tracklets=tm_imp.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.5,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_mid is None and tm_imp.tracklets[tids_imp[0]].is_impostor_confirmed
    assert not tm_imp.tracklets[tids_imp[0]].is_target_confirmed

    # Giant face with 0.90 sim must NOT override impostor ban
    tr_imp_giant = _new_tracker(_make_sim_face(0.90, giant=True))
    best_ig, *_ = tr_imp_giant._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_imp,
        full_dets=f_imp,
        det_tids=tids_imp,
        tracklets=tm_imp.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.5,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert tm_imp.tracklets[tids_imp[0]].is_impostor_confirmed
    assert not tm_imp.tracklets[tids_imp[0]].is_target_confirmed
    assert best_ig is None

    # Normal-sized strong match (0.55 >= 0.48) -> unbans and confirms
    tr_str = _new_tracker(_make_sim_face(0.55))
    best_str, _, _, _, st_str, _ = tr_str._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_imp,
        full_dets=f_imp,
        det_tids=tids_imp,
        tracklets=tm_imp.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.5,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_str == 0 and st_str == "locked_face"
    assert not tm_imp.tracklets[tids_imp[0]].is_impostor_confirmed
    assert tm_imp.tracklets[tids_imp[0]].is_target_confirmed

    # 8) Layer 3b: IdentityBank outlier face filtering & face_bbox save/load backward compat
    import json as _json
    import tempfile as _tf

    class _BankStubFace:
        def __init__(self, embs, boxes):
            self._embs = list(embs)
            self._boxes = list(boxes)
            self._i = 0

        def extract_in_person_crop_with_box(self, _img, _box):
            e, b = self._embs[self._i], self._boxes[self._i]
            self._i += 1
            return e, b

    ob = IdentityBank()
    stub_f = _BankStubFace(
        [
            _unit(0, 16),
            _unit(0, 16),
            _unit(0, 16),
            _unit(5, 16),  # orthogonal outlier (max sim = 0.0 < 0.20)
        ],
        [
            (10.0, 20.0, 50.0, 70.0),
            (12.0, 22.0, 52.0, 72.0),
            (14.0, 24.0, 54.0, 74.0),
            (100.0, 100.0, 220.0, 250.0),
        ],
    )
    stub_r = _StubReID()
    dummy_img = np.zeros((300, 300, 3), dtype=np.uint8)
    for k in range(4):
        ob.add_sample(dummy_img, (0.0, 0.0, 100.0, 200.0), timestamp=float(k), face_extractor=stub_f, reid_extractor=stub_r)  # type: ignore[arg-type]
    assert len(ob.face_embeddings) == 3, f"Expected 3 faces after pruning outlier, got {len(ob.face_embeddings)}"
    assert len(ob.body_embeddings) == 4, "Outlier pruning must keep body embeddings"
    assert ob.samples[3].has_face is False and ob.samples[3].face_bbox is None and ob.samples[3].has_body is True
    assert all(ob.samples[k].has_face and ob.samples[k].face_bbox is not None for k in range(3))

    with _tf.TemporaryDirectory() as td_b:
        bp = Path(td_b) / "bank.json"
        ob.save(bp)
        ob_loaded = IdentityBank.load(bp)
        assert ob_loaded.samples[0].face_bbox == (10.0, 20.0, 50.0, 70.0)
        assert ob_loaded.samples[3].face_bbox is None
        # Backward compat: legacy JSON without face_bbox field
        raw_j = _json.loads(bp.read_text(encoding="utf-8"))
        for s in raw_j["samples"]:
            s.pop("face_bbox", None)
        bp_old = Path(td_b) / "bank_old.json"
        bp_old.write_text(_json.dumps(raw_j), encoding="utf-8")
        ob_old = IdentityBank.load(bp_old)
        assert len(ob_old.samples) == 4 and all(s.face_bbox is None for s in ob_old.samples)
    print("    OK: Layers 1-3 (Face-Scale A2, Floor LED C2, Distant Re-Acquire, strong_override, Outlier Pruning) passed.")

    # 9) Layer 4: Impostor cooldown re-check unlock, healthy active hijack guard, stateful Guard A2 quarantine
    # 9a) Impostor cooldown re-check unlock with faceless bystander present + backward-pass abs(dt)
    bystander_box = (40.0, 680.0, 180.0, 960.0)
    bystander_body = BodyFeature(deep_embedding=_unit(14, 64), color_descriptor=_unit(14, 64))

    def _face_bystander_vs_real(pbox):
        cx = 0.5 * (pbox[0] + pbox[2]) * sx
        if cx < 250.0:
            return None
        fbox = (pbox[0] + 10.0 / sx, pbox[1] + 10.0 / sy, pbox[0] + 50.0 / sx, pbox[1] + 60.0 / sy)
        sim = 0.55
        orth = math.sqrt(max(0.0, 1.0 - sim * sim))
        return (sim * target_face + orth * _unit(7, 64), fbox, True)

    p_rc, f_rc = _make_det_pair([bystander_box, real_box])
    tm_rc = _TrackletManager(max_age_sec=1.0)
    tids_rc = tm_rc.update(f_rc, 0.45, src_w, src_h)
    tm_rc.tracklets[tids_rc[1]].is_impostor_confirmed = True
    tm_rc.tracklets[tids_rc[1]].last_face_check_pts = 0.45

    tr_rc = _new_tracker(_face_bystander_vs_real)
    # Within cooldown (0.05s < 0.25s): bystander keeps non_imp non-empty -> impostor stays skipped
    best_rc_cool, *_ = tr_rc._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_rc,
        full_dets=f_rc,
        det_tids=tids_rc,
        tracklets=tm_rc.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.50,
        src_w=src_w,
        src_h=src_h,
        body_feats=[bystander_body, target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_rc_cool is None and tm_rc.tracklets[tids_rc[1]].is_impostor_confirmed

    # After cooldown (0.35s >= 0.25s): re-checked and unlocked via strong_override
    best_rc_ok, _, _, _, st_rc_ok, _ = tr_rc._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_rc,
        full_dets=f_rc,
        det_tids=tids_rc,
        tracklets=tm_rc.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.80,
        src_w=src_w,
        src_h=src_h,
        body_feats=[bystander_body, target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_rc_ok == 1 and st_rc_ok == "locked_face"
    assert not tm_rc.tracklets[tids_rc[1]].is_impostor_confirmed
    assert tm_rc.tracklets[tids_rc[1]].is_target_confirmed

    # Backward-pass safety: decreasing current_pts (abs(0.10 - 0.45) = 0.35 >= 0.25)
    tm_rc_bw = _TrackletManager(max_age_sec=1.0)
    tids_rc_bw = tm_rc_bw.update(f_rc, 0.45, src_w, src_h)
    tm_rc_bw.tracklets[tids_rc_bw[1]].is_impostor_confirmed = True
    tm_rc_bw.tracklets[tids_rc_bw[1]].last_face_check_pts = 0.45
    best_rc_bw, _, _, _, st_rc_bw, _ = tr_rc._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_rc,
        full_dets=f_rc,
        det_tids=tids_rc_bw,
        tracklets=tm_rc_bw.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.10,
        src_w=src_w,
        src_h=src_h,
        body_feats=[bystander_body, target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_rc_bw == 1 and st_rc_bw == "locked_face"
    assert not tm_rc_bw.tracklets[tids_rc_bw[1]].is_impostor_confirmed

    # 9b) Healthy active target protected from was_impostor hijack (unlocks when active is vetoed)
    from core.tracker import _bbox_iou
    imp_led_box = (480.0, 680.0, 620.0, 960.0)  # overlaps real_box (IoU > 0.15)
    assert _bbox_iou(real_box, imp_led_box) > 0.15
    p_hj, f_hj = _make_det_pair([real_box, imp_led_box])
    tm_hj = _TrackletManager(max_age_sec=1.0)
    tids_hj = tm_hj.update(f_hj, 0.5, src_w, src_h)
    tm_hj.tracklets[tids_hj[0]].is_target_confirmed = True
    tm_hj.tracklets[tids_hj[1]].is_impostor_confirmed = True

    def _make_hj_face(active_sim: float):
        def _fn(pbox):
            cx = 0.5 * (pbox[0] + pbox[2]) * sx
            fbox = (pbox[0] + 10.0 / sx, pbox[1] + 10.0 / sy, pbox[0] + 50.0 / sx, pbox[1] + 60.0 / sy)
            sim = active_sim if cx < 500.0 else 0.58
            orth = math.sqrt(max(0.0, 1.0 - sim * sim))
            return (sim * target_face + orth * _unit(7, 64), fbox, True)
        return _fn

    tr_hj_safe = _new_tracker(_make_hj_face(0.34))
    best_hj_safe, *_ = tr_hj_safe._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_hj,
        full_dets=f_hj,
        det_tids=tids_hj,
        tracklets=tm_hj.tracklets,
        active_target_tid=tids_hj[0],
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.5,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body, target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_hj_safe == 0, f"Healthy active target hijacked by was_impostor tracklet: got {best_hj_safe}"
    assert tm_hj.tracklets[tids_hj[1]].is_impostor_confirmed

    # When active target receives a frontal low face (vetoed), impostor tracklet is allowed to override
    tr_hj_veto = _new_tracker(_make_hj_face(0.15))
    best_hj_veto, _, _, _, st_hj_veto, _ = tr_hj_veto._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_hj,
        full_dets=f_hj,
        det_tids=tids_hj,
        tracklets=tm_hj.tracklets,
        active_target_tid=tids_hj[0],
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.57,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body, target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_hj_veto == 1 and st_hj_veto == "locked_face"

    # 9b2) Non-impostor nearby disjoint LED box cannot steal from healthy confirmed active target
    disjoint_led_box = (660.0, 680.0, 800.0, 960.0)  # inside gate, IoU=0.0 < 0.25
    assert _bbox_iou(real_box, disjoint_led_box) == 0.0
    p_dl, f_dl = _make_det_pair([real_box, disjoint_led_box])
    tm_dl = _TrackletManager(max_age_sec=1.0)
    tids_dl = tm_dl.update(f_dl, 0.5, src_w, src_h)
    tm_dl.tracklets[tids_dl[0]].is_target_confirmed = True
    tm_dl.tracklets[tids_dl[1]].is_impostor_confirmed = False

    tr_dl_safe = _new_tracker(_make_hj_face(0.34))
    best_dl_safe, *_ = tr_dl_safe._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_dl,
        full_dets=f_dl,
        det_tids=tids_dl,
        tracklets=tm_dl.tracklets,
        active_target_tid=tids_dl[0],
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.5,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body, target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_dl_safe == 0, f"Healthy active target stolen by non-impostor disjoint box: got {best_dl_safe}"
    assert not tm_dl.tracklets[tids_dl[1]].is_target_confirmed

    tr_dl_veto = _new_tracker(_make_hj_face(0.15))
    best_dl_veto, _, _, _, st_dl_veto, _ = tr_dl_veto._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_dl,
        full_dets=f_dl,
        det_tids=tids_dl,
        tracklets=tm_dl.tracklets,
        active_target_tid=tids_dl[0],
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.57,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body, target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_dl_veto == 1 and st_dl_veto == "locked_face"

    # 9c) Stateful Guard A2 LED quarantine (zoom-out + backward-pass abs(dt) + expiry)
    q_led_box = (660.0, 680.0, 800.0, 960.0)  # dist=260px inside gate, IoU=0.0 < 0.35
    p_ql, f_ql = _make_det_pair([q_led_box])
    tm_ql = _TrackletManager(max_age_sec=5.0)
    tids_ql = tm_ql.update(f_ql, 1.00, src_w, src_h)

    tr_ql_giant = _new_tracker(_make_sim_face(0.90, giant=True))
    best_ql1, *_ = tr_ql_giant._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_ql,
        full_dets=f_ql,
        det_tids=tids_ql,
        tracklets=tm_ql.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=1.00,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    tr_q_obj = tm_ql.tracklets[tids_ql[0]]
    assert best_ql1 is None and tr_q_obj.led_veto_hits >= 1 and abs(tr_q_obj.led_last_veto_pts - 1.00) < 1e-6

    # Frame 2 (forward zoom-out to 1.0x face, t=1.10): must remain quarantined
    tr_ql_norm = _new_tracker(_make_sim_face(0.60, giant=False))
    best_ql2, *_ = tr_ql_norm._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_ql,
        full_dets=f_ql,
        det_tids=tids_ql,
        tracklets=tm_ql.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=1.10,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_ql2 is None and not tr_q_obj.is_target_confirmed

    # Frame 2b (backward-pass t=0.90, abs(dt)=0.10 <= 2.5s): must remain quarantined
    best_ql2b, *_ = tr_ql_norm._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_ql,
        full_dets=f_ql,
        det_tids=tids_ql,
        tracklets=tm_ql.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=0.90,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_ql2b is None and not tr_q_obj.is_target_confirmed

    # Frame 3 (t=4.00, abs(dt)=3.0s > 2.5s): quarantine expired -> locks normally
    best_ql3, _, _, _, st_ql3, _ = tr_ql_norm._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_ql,
        full_dets=f_ql,
        det_tids=tids_ql,
        tracklets=tm_ql.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.4,
        current_pts=4.00,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_ql3 == 0 and st_ql3 == "locked_face"

    # Ordering regression: Guard A2 must still quarantine a giant LED face even while active target is healthy
    # IoU(real_box, ord_led_box) = 0.231: > 0.15 (triggers Case B face check) and < 0.25 (blocked by continuity guard)
    ord_led_box = (475.0, 720.0, 595.0, 960.0)
    ord_iou = _bbox_iou(real_box, ord_led_box)
    assert 0.15 < ord_iou < 0.25, f"Expected 0.15 < IoU < 0.25, got {ord_iou:.3f}"
    p_ord, f_ord = _make_det_pair([real_box, ord_led_box])
    tm_ord = _TrackletManager(max_age_sec=5.0)
    tids_ord = tm_ord.update(f_ord, 1.00, src_w, src_h)
    tm_ord.tracklets[tids_ord[0]].is_target_confirmed = True

    def _face_healthy_and_giant(pbox):
        cx = 0.5 * (pbox[0] + pbox[2]) * sx
        if cx < 500.0:
            fbox = (pbox[0] + 10.0 / sx, pbox[1] + 10.0 / sy, pbox[0] + 50.0 / sx, pbox[1] + 60.0 / sy)
            sim = 0.34
            orth = math.sqrt(max(0.0, 1.0 - sim * sim))
            return (sim * target_face + orth * _unit(7, 64), fbox, True)
        return _make_sim_face(0.90, giant=True)(pbox)

    tr_ord = _new_tracker(_face_healthy_and_giant)
    best_ord1, *_ = tr_ord._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_ord,
        full_dets=f_ord,
        det_tids=tids_ord,
        tracklets=tm_ord.tracklets,
        active_target_tid=tids_ord[0],
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=0.93,
        current_pts=1.00,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body, target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_ord1 == 0
    tr_ord_led = tm_ord.tracklets[tids_ord[1]]
    assert tr_ord_led.led_veto_hits >= 1 and abs(tr_ord_led.led_last_veto_pts - 1.00) < 1e-6

    # Frame 2 (t=1.10): real_box disappears and ord_led_box zooms out to 1.0x face -> must STAY quarantined
    p_ord2, f_ord2 = _make_det_pair([ord_led_box])
    tids_ord2 = tm_ord.update(f_ord2, 1.10, src_w, src_h)
    best_ord2, *_ = tr_ql_norm._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_ord2,
        full_dets=f_ord2,
        det_tids=tids_ord2,
        tracklets=tm_ord.tracklets,
        active_target_tid=None,
        identity_bank=bank,
        last_confident_bbox=real_box,
        last_confident_pts=1.00,
        current_pts=1.10,
        src_w=src_w,
        src_h=src_h,
        body_feats=[target_body],
        force_face_check=True,
        geom_baseline=gb_face,
        has_causal_lock=True,
    )
    assert best_ord2 is None and not tr_ord_led.is_target_confirmed
    print("    OK: Layer 4 (Impostor cooldown recheck, healthy hijack guard, stateful LED quarantine + ordering + backward pass) passed.")

    # ------------------------------------------------------------------
    # B. Real-Time Preview Transitions & Watermark Isolation
    # ------------------------------------------------------------------
    print("[B] Testing Preview real-time transitions (Dip Black/White, Cross Dissolve, Hard Cut)...")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from ui.i18n import LANG_EN, LANG_JA, LANG_KO, LANG_ZH_TW, STRINGS, TOOLTIPS
    from ui.main_window import MainWindow
    from ui.preview_canvas import (
        PreviewCanvas,
        PreviewTransitionEffect,
        evaluate_preview_dip,
    )
    from ui.theme import DARK_STUDIO_QSS

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(DARK_STUDIO_QSS)

    canvas = PreviewCanvas(proxy_max_dim=640)
    tp = TransformParams(output_width=360, output_height=640, zoom=1.0)
    strong_grade = ColorGradeParams(exposure=1.5, temperature=80.0)
    wm_cfg = WatermarkConfig(
        enabled=True,
        mode="text",
        text="TEST",
        font_size_ratio=0.06,
        opacity=1.0,
        position="bottom-right",
    )
    frame_a = np.full((640, 360, 3), (20, 20, 220), dtype=np.uint8)
    frame_b = np.full((640, 360, 3), (220, 40, 20), dtype=np.uint8)

    plan = SegmentPlan(
        duration_sec=6.0,
        segments=[
            VideoSegment("seg_1", 0.0, 2.0, enabled=True),
            VideoSegment("seg_2", 2.0, 4.0, enabled=False),
            VideoSegment("seg_3", 4.0, 6.0, enabled=True),
        ],
        transition_type=TransitionType.DIP_BLACK,
        transition_duration_sec=0.40,
        export_mode=ExportMode.MERGE,
    )

    def _wm_peak_diff(img_a: np.ndarray, img_b: np.ndarray) -> float:
        # Compare brightest text watermark pixels in bottom-right corner ROI
        h, w = img_a.shape[:2]
        roi_a = img_a[int(h * 0.80):, int(w * 0.50):]
        roi_b = img_b[int(h * 0.80):, int(w * 0.50):]
        lum_a = roi_a.mean(axis=2)
        mask = lum_a >= 245.0
        assert int(mask.sum()) > 20, "Watermark text pixels not found in bottom-right ROI"
        return float(np.abs(roi_a[mask].astype(np.float32) - roi_b[mask].astype(np.float32)).mean())

    # Mid-segment baseline (no dip)
    eff_mid = evaluate_preview_dip(plan, 1.0)
    assert eff_mid.kind == "none"
    canvas.render_frame(frame_a, 360, 640, (180.0, 320.0), tp, strong_grade, wm_cfg, transition_effect=eff_mid)
    base_mid = canvas.last_rendered_bgr.copy()  # type: ignore[union-attr]
    clean_a = canvas.last_clean_graded_bgr.copy()  # type: ignore[union-attr]

    # Dip to Black at cut point (pts=2.0 -> alpha=1.0)
    eff_blk = evaluate_preview_dip(plan, 2.0)
    assert eff_blk.kind == "dip_black" and eff_blk.alpha > 0.99
    canvas.render_frame(frame_a, 360, 640, (180.0, 320.0), tp, strong_grade, wm_cfg, transition_effect=eff_blk)
    out_blk = canvas.last_rendered_bgr.copy()  # type: ignore[union-attr]
    blk_mean = float(out_blk[100:400, 60:300].mean())
    wm_diff_blk = _wm_peak_diff(base_mid, out_blk)
    assert blk_mean < 8.0, f"Dip to Black not black under +1.5EV grade: mean={blk_mean:.2f}"
    assert wm_diff_blk <= 1.0, f"Watermark drifted during Dip to Black: diff={wm_diff_blk:.2f}"

    # Dip to White at cut point (pts=2.0 -> alpha=1.0)
    plan.transition_type = TransitionType.DIP_WHITE
    eff_wht = evaluate_preview_dip(plan, 2.0)
    assert eff_wht.kind == "dip_white" and eff_wht.alpha > 0.99
    canvas.render_frame(frame_a, 360, 640, (180.0, 320.0), tp, strong_grade, wm_cfg, transition_effect=eff_wht)
    out_wht = canvas.last_rendered_bgr.copy()  # type: ignore[union-attr]
    wht_mean = float(out_wht[100:400, 60:300].mean())
    wm_diff_wht = _wm_peak_diff(base_mid, out_wht)
    assert wht_mean > 247.0, f"Dip to White not white: mean={wht_mean:.2f}"
    assert wm_diff_wht <= 1.0, f"Watermark drifted during Dip to White: diff={wm_diff_wht:.2f}"

    # Cross Dissolve (clean_a -> graded frame_b)
    canvas.render_frame(frame_b, 360, 640, (180.0, 320.0), tp, strong_grade, wm_cfg)
    clean_b = canvas.last_clean_graded_bgr.copy()  # type: ignore[union-attr]
    out_b = canvas.last_rendered_bgr.copy()  # type: ignore[union-attr]

    canvas.render_frame(
        frame_b, 360, 640, (180.0, 320.0), tp, strong_grade, wm_cfg,
        transition_effect=PreviewTransitionEffect("cross_dissolve", 0.5),
        dissolve_from_bgr=clean_a,
    )
    out_diss = canvas.last_rendered_bgr.copy()  # type: ignore[union-attr]
    expected_mid = 0.5 * clean_a[100:400, 60:300].astype(np.float32) + 0.5 * clean_b[100:400, 60:300].astype(np.float32)
    diss_err = float(np.abs(out_diss[100:400, 60:300].astype(np.float32) - expected_mid).mean())
    wm_diff_diss = _wm_peak_diff(out_b, out_diss)
    assert diss_err < 3.0, f"Cross Dissolve 50% blend error too high: {diss_err:.2f}"
    assert wm_diff_diss <= 1.0, f"Watermark drifted during Cross Dissolve: diff={wm_diff_diss:.2f}"

    # Hard Cut -> exact match with unblended graded B
    canvas.render_frame(
        frame_b, 360, 640, (180.0, 320.0), tp, strong_grade, wm_cfg,
        transition_effect=PreviewTransitionEffect("hard_cut", 0.5),
        dissolve_from_bgr=clean_a,
    )
    out_hc = canvas.last_rendered_bgr.copy()  # type: ignore[union-attr]
    assert int(np.abs(out_hc.astype(np.int16) - out_b.astype(np.int16)).max()) == 0
    print(
        f"    OK: Preview transitions passed (black={blk_mean:.2f}, white={wht_mean:.2f}, "
        f"diss_err={diss_err:.2f}, wm_diff<=1.0)."
    )

    # ------------------------------------------------------------------
    # C. Headless UI Polish, Ghost Buttons, 5-Tab Width, Pill & 4-Lang
    # ------------------------------------------------------------------
    print("[C] Testing Pro Dark QSS, Ghost buttons, 360px 5-tab bar, status pill & 4 languages...")
    for tok in ("#0E1015", "#151820", "#1C202B", "#293040", "GhostButton", "TimecodeLabel"):
        assert tok in DARK_STUDIO_QSS, f"Missing theme token {tok} in DARK_STUDIO_QSS"

    # 4-language key alignment check
    ref_s = set(STRINGS[LANG_ZH_TW].keys())
    ref_t = set(TOOLTIPS[LANG_ZH_TW].keys())
    for lc in (LANG_EN, LANG_JA, LANG_KO):
        assert set(STRINGS[lc].keys()) == ref_s, f"STRINGS mismatch for {lc}"
        assert set(TOOLTIPS[lc].keys()) == ref_t, f"TOOLTIPS mismatch for {lc}"

    win = MainWindow()
    try:
        for ghost_btn in (
            win.btn_undo,
            win.btn_redo,
        ):
            assert ghost_btn.objectName() == "GhostButton", f"Expected GhostButton on {ghost_btn.text()}"
        assert not hasattr(win, "btn_save_preset") and not hasattr(win, "btn_about")
        assert win.btn_open.objectName() == "PrimaryButton"
        assert win.btn_export.objectName() == "SuccessButton"

        # Verify 5 tabs fit within 360px across all 4 languages without scroll buttons
        from PySide6.QtCore import Qt as _Qt
        tb = win.inspector.tabs.tabBar()
        assert tb.count() == 5
        assert not tb.usesScrollButtons()
        assert tb.elideMode() == _Qt.TextElideMode.ElideNone
        tab_widths: dict[str, int] = {}
        for lc in (LANG_ZH_TW, LANG_EN, LANG_JA, LANG_KO):
            win.set_language_code(lc, persist=False)
            win.inspector.resize(360, 720)
            app.processEvents()
            if lc == LANG_EN:
                # Qt offscreen uses a 12px/char fixed bitmap fallback font; measure real Segoe UI width on Windows
                en_w: int | None = None
                for fp in (r"C:\Windows\Fonts\seguisb.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
                    if Path(fp).is_file():
                        from PIL import ImageFont
                        pil_font = ImageFont.truetype(fp, 12)
                        en_w = int(
                            sum(
                                round(pil_font.getlength(tb.tabText(i))) + 11
                                for i in range(5)
                            )
                        )
                        break
                if en_w is not None:
                    tab_widths[lc] = en_w
                    assert en_w <= 344, f"5 tabs overflow 344px in en (Segoe UI): total_w={en_w}px"
                else:
                    joined = "".join(tb.tabText(i) for i in range(5))
                    tab_widths[lc] = len(joined)
                    assert len(joined) <= 40, f"5 tab titles too long in en: {joined!r}"
            else:
                tot_w = sum(tb.tabRect(i).width() for i in range(5))
                tab_widths[lc] = tot_w
                assert tot_w <= 360, f"5 tabs overflow 360px in {lc}: total_w={tot_w}px"
        win.set_language_code(LANG_ZH_TW, persist=False)

        # Verify status pill renders cleanly across all states
        win.preview.render_frame(frame_b, 360, 640, (180.0, 320.0), tp, ColorGradeParams(), WatermarkConfig(), tracking_status="locked")
        for st in ("locked", "following", "lost", ""):
            win.preview.display.set_tracking_status(st)
            pm = win.preview.display.grab()
            assert not pm.isNull() and pm.width() > 0

        # Verify monospace timecode & new NLE playhead render
        tc_style = win.timeline.lbl_timecode.styleSheet()
        assert "Cascadia Mono" in tc_style or "Consolas" in tc_style
        win.timeline.scrubber.set_segments(plan.segments, 6.0)
        win.timeline.scrubber.set_track_data(180, [WarningMarker(40, 60, 1.33, 2.0, 0.67, "occlusion", 0.1)], [100])
        win.timeline.scrubber.set_current_frame(50, pts=1.67)
        sc_pm = win.timeline.scrubber.grab()
        assert not sc_pm.isNull() and sc_pm.width() > 0

        print(f"    OK: UI polish passed (5-tab widths @ 360px: {tab_widths}).")
    finally:
        win.close()
        app.processEvents()


def run_timeline_pro_tests() -> None:
    """Verify v3.0.0 Timeline Pro: Segment bounds fine-tune, audio waveform, 1x-20x zoom/pan & UI."""
    print(
        "\n[Timeline Pro] Verifying boundary fine-tune, audio waveform, 1x-20x zoom/pan & UI...",
        flush=True,
    )
    import os
    import subprocess as _sp
    import tempfile
    import threading

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent
    from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QLineEdit, QPushButton

    from core.env_check import find_ffmpeg
    from core.paths import subprocess_no_window_kwargs
    from core.segments import MIN_SEGMENT_DURATION_SEC, SegmentPlan, VideoSegment
    from core.tracker import WarningMarker
    from core.waveform import DEFAULT_WAVEFORM_BINS, extract_audio_waveform
    from ui.main_window import MainWindow
    from ui.timeline_bar import TimelineScrubber
    from ui.workers import AudioWaveformWorker

    # 1) Zero Qt import check for core.waveform
    chk = _sp.run(
        [
            sys.executable,
            "-c",
            "import sys, core.waveform; assert not any('PySide6' in k for k in sys.modules)",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert chk.returncode == 0, f"core.waveform imported PySide6: {chk.stderr}"

    # 2) SegmentPlan.adjust_segment_bounds() invariants
    plan = SegmentPlan(
        duration_sec=10.0,
        segments=[
            VideoSegment("seg_1", 0.0, 2.0, enabled=False),
            VideoSegment("seg_2", 2.0, 5.0, enabled=True, label="A"),
            VideoSegment("seg_3", 5.0, 8.0, enabled=True, label="B"),
            VideoSegment("seg_4", 8.0, 10.0, enabled=False),
        ],
    )
    # Clamps at left disabled gap start (0.0), consumes gap cleanly
    assert plan.adjust_segment_bounds("seg_2", new_start=-1.0) is True
    assert len(plan.segments) == 3 and plan.segments[0].seg_id == "seg_2"
    assert abs(plan.segments[0].start_sec - 0.0) < 1e-4
    # Cannot push right into adjacent enabled seg_3
    assert plan.adjust_segment_bounds("seg_2", new_end=7.0) is False
    assert abs(plan.segments[0].end_sec - 5.0) < 1e-4
    # Shrinking seg_2 from left inserts a new leading disabled gap; seg_id stays stable
    assert plan.adjust_segment_bounds("seg_2", new_start=1.5) is True
    assert len(plan.segments) == 4 and not plan.segments[0].enabled
    assert abs(plan.segments[0].end_sec - 1.5) < 1e-4
    assert plan.segment_index_by_id("seg_2") == 1
    # Shrinking seg_2 from right inserts disabled gap between seg_2 and seg_3
    assert plan.adjust_segment_bounds("seg_2", new_end=4.2) is True
    assert len(plan.segments) == 5 and not plan.segments[2].enabled
    assert abs(plan.segments[1].end_sec - 4.2) < 1e-4
    assert abs(plan.segments[2].start_sec - 4.2) < 1e-4
    assert abs(plan.segments[2].end_sec - 5.0) < 1e-4
    # Min segment duration enforced (>= 0.10s)
    assert plan.adjust_segment_bounds("seg_2", new_start=9.9) is True
    idx2 = plan.segment_index_by_id("seg_2")
    assert plan.segments[idx2].duration_sec >= MIN_SEGMENT_DURATION_SEC - 1e-4
    # Extend seg_3 to end of video consumes trailing disabled gap
    assert plan.adjust_segment_bounds("seg_3", new_end=12.0) is True
    idx3 = plan.segment_index_by_id("seg_3")
    assert abs(plan.segments[idx3].end_sec - 10.0) < 1e-4
    # Contiguous coverage [0, duration]
    assert abs(plan.segments[0].start_sec - 0.0) < 1e-4
    assert abs(plan.segments[-1].end_sec - 10.0) < 1e-4
    for a, b in zip(plan.segments, plan.segments[1:]):
        assert abs(a.end_sec - b.start_sec) < 1e-4
    # Disabled segments refuse direct adjust_segment_bounds
    assert plan.adjust_segment_bounds(plan.segments[0].seg_id, new_end=2.0) is False
    print("    OK: SegmentPlan.adjust_segment_bounds() invariants passed.")

    # 3) Audio waveform extraction on FFmpeg-synthesized clips (silence + 440Hz + silence, and no-audio)
    ff = find_ffmpeg()
    assert ff, "FFmpeg required for waveform test"
    app = QApplication.instance() or QApplication([])

    with tempfile.TemporaryDirectory(prefix="af_timeline_pro_") as td:
        tmp = Path(td)
        av_mp4 = tmp / "wave_test.mp4"
        no_audio_mp4 = tmp / "no_audio.mp4"

        cmd_av = [
            ff,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=30:d=3.0",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono:d=1.0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=1.0",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono:d=1.0",
            "-filter_complex",
            "[2:a]volume=6.0[tone];[1:a][tone][3:a]concat=n=3:v=0:a=1[aout]",
            "-map",
            "0:v",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(av_mp4),
        ]
        r1 = _sp.run(
            cmd_av,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            **subprocess_no_window_kwargs(),
        )
        assert r1.returncode == 0, f"FFmpeg synth audio clip failed: {r1.stderr}"

        cmd_noa = [
            ff,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=30:d=1.5",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(no_audio_mp4),
        ]
        r2 = _sp.run(
            cmd_noa,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            **subprocess_no_window_kwargs(),
        )
        assert r2.returncode == 0, f"FFmpeg synth no-audio clip failed: {r2.stderr}"

        wf = extract_audio_waveform(av_mp4, duration_sec=3.0, target_bins=DEFAULT_WAVEFORM_BINS, ffmpeg_path=ff)
        assert wf is not None and wf.num_bins == DEFAULT_WAVEFORM_BINS
        n = wf.num_bins
        sil_a_max = float(max(wf.peaks_max[int(0.15 / 3.0 * n) : int(0.85 / 3.0 * n)].max(), abs(wf.peaks_min[int(0.15 / 3.0 * n) : int(0.85 / 3.0 * n)].min())))
        tone_max = float(wf.peaks_max[int(1.15 / 3.0 * n) : int(1.85 / 3.0 * n)].max())
        sil_b_max = float(max(wf.peaks_max[int(2.15 / 3.0 * n) : int(2.85 / 3.0 * n)].max(), abs(wf.peaks_min[int(2.15 / 3.0 * n) : int(2.85 / 3.0 * n)].min())))
        assert sil_a_max < 1e-4, f"Leading silence peak too high: {sil_a_max}"
        assert tone_max > 0.50, f"440Hz tone peak too low: {tone_max}"
        assert sil_b_max < 1e-4, f"Trailing silence peak too high: {sil_b_max}"
        assert extract_audio_waveform(no_audio_mp4, duration_sec=1.5, ffmpeg_path=ff) is None
        ev = threading.Event()
        ev.set()
        assert extract_audio_waveform(av_mp4, duration_sec=3.0, ffmpeg_path=ff, cancel_event=ev) is None

        # Verify AudioWaveformWorker emits finished_ok
        got_wf: list[object] = []
        w_thr = AudioWaveformWorker(str(av_mp4), duration_sec=3.0, ffmpeg_path=ff)
        w_thr.finished_ok.connect(lambda p, d: got_wf.append((p, d)))
        w_thr.start()
        assert w_thr.wait(8000), "AudioWaveformWorker timed out"
        app.processEvents()
        assert len(got_wf) == 1 and got_wf[0][0] == str(av_mp4) and got_wf[0][1] is not None
        print(
            f"    OK: Waveform extraction passed (bins={wf.num_bins}, sil_a={sil_a_max:.5f}, "
            f"tone={tone_max:.3f}, sil_b={sil_b_max:.5f}, no_audio=None)."
        )

        # 4) Zoom/pan coordinate mapping, anchor invariance, hit-test & auto-scroll
        sc = TimelineScrubber()
        sc.resize(820, 48)
        sc.set_track_data(900, [], [])
        sc.set_segments(
            [
                VideoSegment("s1", 0.0, 10.0, enabled=False),
                VideoSegment("s2", 10.0, 20.0, enabled=True),
                VideoSegment("s3", 20.0, 30.0, enabled=False),
            ],
            30.0,
        )
        for z in (1.0, 5.0, 20.0):
            sc.set_zoom(z, anchor_sec=14.0)
            if z > 1.0:
                sc.set_view_start(min(12.0, 30.0 - sc.view_span_sec()))
            for t_probe in (sc.view_start_sec + 0.1, sc.view_start_sec + 0.5 * sc.view_span_sec(), sc.view_end_sec() - 0.1):
                err = abs(sc.x_to_time(sc.time_to_x(t_probe)) - t_probe)
                assert err < 1e-3, f"Roundtrip mapping error at zoom={z}: {err}"
        # Anchor invariance
        sc.reset_zoom()
        x_before = sc.time_to_x(12.0)
        sc.set_zoom(8.0, anchor_sec=12.0)
        x_after = sc.time_to_x(12.0)
        assert abs(x_after - x_before) < 1.0, f"Zoom anchor drifted: before={x_before}, after={x_after}"
        # Hit test at 10x zoom
        sc.set_zoom(10.0, anchor_sec=10.0)
        ex = sc.time_to_x(10.0)
        assert sc.hit_test_segment_edge(ex + 2.0) == ("s2", "start")
        assert sc.hit_test_segment_edge(ex + 18.0) is None
        # Pan clamping
        sc.pan_by_sec(-999.0)
        assert abs(sc.view_start_sec - 0.0) < 1e-6
        sc.pan_by_sec(999.0)
        assert abs(sc.view_end_sec() - 30.0) < 1e-4
        # Auto-scroll when playhead exits window
        sc.set_view_start(0.0)
        sc.ensure_time_visible(15.0, playing=True)
        assert sc.view_start_sec <= 15.0 <= sc.view_end_sec()
        # Reset zoom
        sc.reset_zoom()
        assert abs(sc.zoom_factor - 1.0) < 1e-6 and abs(sc.view_start_sec - 0.0) < 1e-6
        print("    OK: Timeline 1x-20x mapping, anchor zoom, pan clamp, hit-test & auto-scroll passed.")

        # 5) Headless MainWindow UI smoke + Undo/Redo + shortcut protection + waveform grab
        win = MainWindow()
        try:
            win.resize(1500, 920)
            win.load_video(str(av_mp4))
            deadline = time.perf_counter() + 8.0
            while win._waveform_worker is not None and time.perf_counter() < deadline:
                app.processEvents()
                time.sleep(0.02)
            app.processEvents()
            assert win.timeline.scrubber.waveform is not None, "Waveform failed to load into MainWindow"
            assert win.timeline.scrubber.waveform.num_bins == DEFAULT_WAVEFORM_BINS

            # Split into 2 segments at 1.5s and disable nothing
            win.seek_to_frame(45)
            win._on_trim_split()
            assert win.segment_plan is not None and len(win.segment_plan.segments) == 2
            seg0_id = win.segment_plan.segments[0].seg_id
            orig_start = win.segment_plan.segments[0].start_sec

            # Simulated edge drag preview (x2) + single commit => exactly 1 Undo step
            win._on_segment_edge_previewed(seg0_id, "start", 0.30)
            win._on_segment_edge_previewed(seg0_id, "start", 0.60)
            win._on_segment_edge_committed(seg0_id, "start", 0.60)
            idx_after = win.segment_plan.segment_index_by_id(seg0_id)
            assert abs(win.segment_plan.segments[idx_after].start_sec - 0.60) < 1e-3
            assert win.undo() is True
            idx_undo = win.segment_plan.segment_index_by_id(seg0_id)
            assert abs(win.segment_plan.segments[idx_undo].start_sec - orig_start) < 1e-3
            assert win.redo() is True
            idx_redo = win.segment_plan.segment_index_by_id(seg0_id)
            assert abs(win.segment_plan.segments[idx_redo].start_sec - 0.60) < 1e-3

            # Trim panel nudge button (+0.1) & SpinBox sync + Undo/Redo
            win.inspector.tabs.setCurrentIndex(0)
            app.processEvents()
            row_seg0 = next(r for r in win.inspector._trim_rows if r.get("seg_id") == seg0_id)
            btn_s_inc = row_seg0["btn_s_inc"]
            spin_s = row_seg0["spin_s"]
            assert isinstance(btn_s_inc, QPushButton) and isinstance(spin_s, QDoubleSpinBox)
            btn_s_inc.click()
            app.processEvents()
            idx_n = win.segment_plan.segment_index_by_id(seg0_id)
            assert abs(win.segment_plan.segments[idx_n].start_sec - 0.70) < 1e-3
            assert abs(spin_s.value() - 0.70) < 1e-3
            assert win.undo() is True
            idx_nu = win.segment_plan.segment_index_by_id(seg0_id)
            assert abs(win.segment_plan.segments[idx_nu].start_sec - 0.60) < 1e-3

            # Keyboard shortcuts & text-input guard
            win.timeline.scrubber.set_zoom(4.0, anchor_sec=1.5)
            assert win.timeline.hscroll.isVisible() or not win.timeline.hscroll.isHidden()
            edit = row_seg0["edit"]
            assert isinstance(edit, QLineEdit)
            win.show()
            app.processEvents()
            edit.setFocus()
            app.processEvents()
            assert win._is_text_input_focused() is True
            win.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Z, Qt.KeyboardModifier.ShiftModifier, "Z"))
            assert abs(win.timeline.scrubber.zoom_factor - 4.0) < 1e-4, "Shift+Z fired while typing!"
            win.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Equal, Qt.KeyboardModifier.ControlModifier, "="))
            assert abs(win.timeline.scrubber.zoom_factor - 4.0) < 1e-4, "Ctrl+= fired while typing!"
            edit.clearFocus()
            app.processEvents()
            win.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Equal, Qt.KeyboardModifier.ControlModifier, "="))
            assert win.timeline.scrubber.zoom_factor > 4.5, "Ctrl+= did not zoom in"
            win.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Minus, Qt.KeyboardModifier.ControlModifier, "-"))
            assert abs(win.timeline.scrubber.zoom_factor - 4.0) < 0.05, "Ctrl+- did not zoom out"
            win.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Z, Qt.KeyboardModifier.ShiftModifier, "Z"))
            assert abs(win.timeline.scrubber.zoom_factor - 1.0) < 1e-4, "Shift+Z did not reset zoom"
            assert win.timeline.hscroll.isHidden()

            # Grab painted timeline with waveform, segments, 5x zoom & warnings
            win.timeline.scrubber.set_track_data(90, [WarningMarker(20, 35, 0.67, 1.17, 0.5, "occlusion", 0.1)], [50])
            win.timeline.scrubber.set_zoom(5.0, anchor_sec=1.5)
            pm = win.timeline.scrubber.grab()
            assert not pm.isNull() and pm.width() > 0 and pm.height() > 0
            print("    OK: Headless MainWindow Timeline Pro UI smoke & Undo/Redo passed.")
        finally:
            win.close()
            app.processEvents()


def run_v35_tests() -> None:
    """Verify v3.5 upgrades: 2K default resolution, bit-depth Smart Auto, Social 2K preset & Spotlight Tour."""
    print(
        "\n[v3.5] Verifying 2K default, bit-depth Smart Auto, Social 2K preset & Spotlight Tour...",
        flush=True,
    )
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from core.exporter import recommend_export_profile
    from ui.i18n import LANG_EN, LANG_ZH_TW, get_language, set_language
    from ui.main_window import MainWindow
    from ui.tutorial_overlay import (
        TUTORIAL_SEEN_KEY,
        get_tutorial_settings,
        is_tutorial_seen,
        set_tutorial_seen,
        should_suppress_auto_tutorial,
    )

    def _mk_meta(
        w: int, h: int, fps: float, pix_fmt: str, bps: int, codec: str
    ) -> VideoMetadata:
        return VideoMetadata(
            path="sample.mp4",
            width=w,
            height=h,
            coded_width=w,
            coded_height=h,
            rotation=0,
            fps=fps,
            duration=60.0,
            frame_count_estimate=int(round(60.0 * fps)),
            time_base=1.0 / fps,
            pix_fmt=pix_fmt,
            video_codec=codec,
            video_bitrate_bps=bps,
        )

    nvenc_caps = {
        "h264_nvenc": True,
        "hevc_nvenc": True,
        "hevc_nvenc_10bit": True,
        "av1_nvenc": False,
    }
    cpu_caps = {
        "h264_nvenc": False,
        "hevc_nvenc": False,
        "hevc_nvenc_10bit": False,
        "av1_nvenc": False,
    }

    # 1) Smart Auto Export rules: 4K 9:16 -> 1440x2560, 8-bit -> H.264 (CQ 19), 10-bit -> HEVC 10-bit (CQ 16)
    rec_4k_8bit = recommend_export_profile(
        _mk_meta(3840, 2160, 60.0, "yuv420p", 60_000_000, "h264"), "9:16", nvenc_caps
    )
    assert (rec_4k_8bit.output_width, rec_4k_8bit.output_height) == (1440, 2560)
    assert rec_4k_8bit.codec == ExportCodec.H264_8BIT
    assert rec_4k_8bit.encoder_backend == "h264_nvenc"
    assert rec_4k_8bit.codec_reason_key == "codec_h264_nvenc"
    assert rec_4k_8bit.cq_value == 19

    rec_4k_8bit_cpu = recommend_export_profile(
        _mk_meta(3840, 2160, 60.0, "yuv420p", 60_000_000, "h264"), "9:16", cpu_caps
    )
    assert (rec_4k_8bit_cpu.output_width, rec_4k_8bit_cpu.output_height) == (1440, 2560)
    assert rec_4k_8bit_cpu.codec == ExportCodec.H264_8BIT
    assert rec_4k_8bit_cpu.encoder_backend == "libx264"
    assert rec_4k_8bit_cpu.codec_reason_key == "codec_h264_cpu"
    assert rec_4k_8bit_cpu.cq_value == 19

    rec_4k_10bit = recommend_export_profile(
        _mk_meta(3840, 2160, 59.94, "yuv420p10le", 120_000_000, "hevc"), "9:16", nvenc_caps
    )
    assert (rec_4k_10bit.output_width, rec_4k_10bit.output_height) == (1440, 2560)
    assert rec_4k_10bit.codec == ExportCodec.HEVC_10BIT
    assert rec_4k_10bit.encoder_backend == "hevc_nvenc"
    assert rec_4k_10bit.codec_reason_key == "codec_hevc10_nvenc"
    assert rec_4k_10bit.cq_value == 16

    rec_4k_10bit_cpu = recommend_export_profile(
        _mk_meta(3840, 2160, 59.94, "p010le", 120_000_000, "hevc"), "9:16", cpu_caps
    )
    assert rec_4k_10bit_cpu.codec == ExportCodec.HEVC_10BIT
    assert rec_4k_10bit_cpu.encoder_backend == "libx265"
    assert rec_4k_10bit_cpu.codec_reason_key == "codec_hevc10_cpu"
    assert rec_4k_10bit_cpu.cq_value == 16

    # 2) Quick Export Presets: Social 2K (CQ 19) + all 3 legacy presets preserved
    assert "social_2k" in QUICK_EXPORT_PRESETS
    s2k = QUICK_EXPORT_PRESETS["social_2k"]
    assert s2k.target_aspect == "9:16"
    assert s2k.target_resolution == (1440, 2560)
    assert s2k.codec == ExportCodec.H264_8BIT
    assert s2k.rate_control == RateControlMode.CONSTANT_QUALITY
    assert s2k.cq_value == 19
    for k in ("youtube_4k60_master", "social_media", "editing_mezzanine"):
        assert k in QUICK_EXPORT_PRESETS

    # 2b) Pure-text Tour button across all 4 languages (no '?' prefix)
    from ui.i18n import LANG_JA, LANG_KO, STRINGS

    assert STRINGS[LANG_ZH_TW]["top.tutorial"] == "教學"
    assert STRINGS[LANG_EN]["top.tutorial"] == "Tour"
    assert STRINGS[LANG_JA]["top.tutorial"] == "ガイド"
    assert STRINGS[LANG_KO]["top.tutorial"] == "가이드"

    # 3) Auto-suppression guard in headless / smoke-test environments
    assert should_suppress_auto_tutorial(argv=["--smoke-test"]) is True
    assert should_suppress_auto_tutorial(argv=["--test-v35"]) is True
    assert should_suppress_auto_tutorial(argv=[]) is True  # QT_QPA_PLATFORM=offscreen

    # 4) Offscreen UI & TutorialOverlay lifecycle (with safe QSettings backup/restore)
    st = get_tutorial_settings()
    had_prev_key = st.contains(TUTORIAL_SEEN_KEY)
    prev_val = st.value(TUTORIAL_SEEN_KEY) if had_prev_key else None
    orig_lang = get_language()

    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QSpinBox
    from ui.theme import apply_dark_theme

    app = QApplication.instance() or QApplication([])
    apply_dark_theme(app)

    # 3b) Pixel-level check: SpinBox up/down arrows render bright silver-white on dark surface
    sb_test = QSpinBox()
    sb_test.resize(90, 28)
    sb_test.setValue(19)
    sb_test.show()
    app.processEvents()
    sb_img = sb_test.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    sb_arr = np.frombuffer(
        sb_img.constBits(), dtype=np.uint8
    ).reshape((sb_img.height(), sb_img.width(), 4))
    arrow_strip = sb_arr[:, sb_img.width() - 18 :, :3]
    assert int(arrow_strip.max()) >= 160, (
        f"SpinBox arrows not visible on dark theme (max RGB={int(arrow_strip.max())})"
    )
    sb_test.close()

    win = MainWindow()
    try:
        # 4a) Startup 9:16 default resolution = 1440x2560 while keeping 1216x2160 option
        assert win.get_output_resolution() == (1440, 2560)
        res_items = [win.combo_res.itemData(i) for i in range(win.combo_res.count())]
        assert (1440, 2560) in res_items
        assert (1216, 2160) in res_items

        # 4b) One-click Social 2K preset button + rate-control modes intact
        assert set(win.inspector._quick_preset_buttons.keys()) == {
            "social_2k",
            "youtube_4k60_master",
            "social_media",
            "editing_mezzanine",
        }
        win.inspector.apply_quick_export_preset("social_2k")
        assert win.get_output_resolution() == (1440, 2560)
        cfg = win.inspector.get_export_config()
        assert cfg.effective_codec() == ExportCodec.H264_8BIT
        assert cfg.rate_control == RateControlMode.CONSTANT_QUALITY
        assert cfg.effective_cq() == 19
        rc_values = {
            win.inspector.combo_rate_control.itemData(i)
            for i in range(win.inspector.combo_rate_control.count())
        }
        assert rc_values == {
            RateControlMode.AUTO_MATCH_SOURCE.value,
            RateControlMode.CUSTOM_VBR.value,
            RateControlMode.CONSTANT_QUALITY.value,
        }

        # 4c) Offscreen show() MUST NOT auto-launch tutorial
        set_tutorial_seen(False, settings=st)
        win.show()
        app.processEvents()
        assert win._tutorial_overlay.is_active is False

        # 4d) Manual launch, 6-step navigation, tab auto-switch, i18n refresh, and tab restore on finish
        win.inspector.tabs.setCurrentIndex(3)  # Start on Watermark tab
        win.start_tutorial(manual=True, persist_on_close=True)
        app.processEvents()
        ov = win._tutorial_overlay
        assert ov.is_active is True
        assert ov.total_steps == 6
        assert ov.current_step_index == 0
        assert ov.btn_prev.isHidden()

        ov.next_step()  # Step 2: Timeline
        assert ov.current_step_index == 1 and not ov.btn_prev.isHidden()
        ov.next_step()  # Step 3: Pick Target
        assert ov.current_step_index == 2
        ov.next_step()  # Step 4: Framing (tab 1)
        assert ov.current_step_index == 3 and win.inspector.tabs.currentIndex() == 1
        ov.next_step()  # Step 5: Color & Watermark (tab 2)
        assert ov.current_step_index == 4 and win.inspector.tabs.currentIndex() == 2
        ov.next_step()  # Step 6: Smart Export (tab 4)
        assert ov.current_step_index == 5 and win.inspector.tabs.currentIndex() == 4

        # Live language switch updates overlay card text & paint renders cleanly
        win.set_language_code(LANG_EN, persist=False)
        en_done = ov.btn_next.text()
        win.set_language_code(LANG_ZH_TW, persist=False)
        zh_done = ov.btn_next.text()
        assert en_done != zh_done and en_done == "Done" and zh_done == "完成"
        pm = ov.grab()
        assert not pm.isNull() and pm.width() > 0 and pm.height() > 0

        # Back button returns to Step 5 (Color tab 2), then advance & finish restores tab 3
        ov.prev_step()
        assert ov.current_step_index == 4 and win.inspector.tabs.currentIndex() == 2
        ov.next_step()
        assert ov.current_step_index == 5 and win.inspector.tabs.currentIndex() == 4
        ov.next_step()  # Finish on last step
        app.processEvents()
        assert ov.is_active is False and ov.isHidden()
        assert win.inspector.tabs.currentIndex() == 3, "Did not restore original tab after Finish"
        assert is_tutorial_seen(settings=st) is True

        # 4e) Skip also restores original tab and marks tutorial_seen
        set_tutorial_seen(False, settings=st)
        win.inspector.tabs.setCurrentIndex(0)  # Trim tab
        win.start_tutorial(manual=True, persist_on_close=True)
        ov.go_to_step(5)  # Export tab
        assert win.inspector.tabs.currentIndex() == 4
        ov.skip()
        app.processEvents()
        assert ov.is_active is False and ov.isHidden()
        assert win.inspector.tabs.currentIndex() == 0, "Did not restore original tab after Skip"
        assert is_tutorial_seen(settings=st) is True
    finally:
        if win._probe_worker is not None:
            win._probe_worker.wait(5000)
        set_language(orig_lang, persist=False)
        if had_prev_key:
            st.setValue(TUTORIAL_SEEN_KEY, prev_val)
        else:
            st.remove(TUTORIAL_SEEN_KEY)
        st.sync()
        win.close()
        app.processEvents()

    print(
        "    OK [v3.5]: 2K default (1440x2560), bit-depth Smart Auto, Social 2K preset & "
        "6-step Spotlight Tour (with tab restore & QSettings cleanup) passed.",
        flush=True,
    )


def run_release_prep_tests() -> None:
    """Verify v3.0.0 open-source release prep: OS locale, written zh_TW, model downloader, About links & docs."""
    import io
    import os
    import re
    import tempfile
    import zipfile

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QDialog

    import build_v1_portable
    from core.model_downloader import (
        DownloadCancelledError,
        check_missing_models,
        create_ssl_context,
        download_model_spec,
        extract_zip_members_safe,
        get_required_model_specs,
        open_url_with_ssl,
        should_suppress_model_setup,
    )
    from ui.i18n import (
        LANG_EN,
        LANG_JA,
        LANG_KO,
        LANG_ZH_TW,
        STRINGS,
        TOOLTIPS,
        detect_system_language,
        get_language,
        load_saved_language,
        set_language,
    )
    from ui.main_window import MainWindow
    from ui.model_setup_dialog import ModelSetupDialog

    print(
        "\n[Release Prep] Verifying OS locale auto-detect, written zh_TW, AI model downloader, "
        "About links & open-source compliance...",
        flush=True,
    )

    # 1) OS locale auto-detection & isolated QSettings preference persistence
    assert detect_system_language("zh_HK") == LANG_ZH_TW
    assert detect_system_language("zh_TW") == LANG_ZH_TW
    assert detect_system_language("zh_CN") == LANG_ZH_TW
    assert detect_system_language("zh-Hant-HK") == LANG_ZH_TW
    assert detect_system_language("ja_JP") == LANG_JA
    assert detect_system_language("ko_KR") == LANG_KO
    assert detect_system_language("en_US") == LANG_EN
    assert detect_system_language("fr_FR") == LANG_EN
    assert detect_system_language("") == LANG_EN

    orig_lang = get_language()
    try:
        with tempfile.TemporaryDirectory(prefix="af_rel_prep_") as td:
            td_path = Path(td)
            ini_path = td_path / "isolated_settings.ini"
            tmp_st = QSettings(str(ini_path), QSettings.Format.IniFormat)
            tmp_st.clear()
            tmp_st.sync()

            # First launch (no saved key): auto-detect without polluting QSettings
            assert load_saved_language(settings=tmp_st, system_locale="ja_JP") == LANG_JA
            assert not tmp_st.contains("ui/language")
            assert load_saved_language(settings=tmp_st, system_locale="en_GB") == LANG_EN
            assert not tmp_st.contains("ui/language")

            # Saved preference overrides OS locale
            tmp_st.setValue("ui/language", LANG_KO)
            tmp_st.sync()
            assert load_saved_language(settings=tmp_st, system_locale="zh_HK") == LANG_KO

            # 2) Full zh_TW written Traditional Chinese audit + 4-lang placeholder parity
            cantonese_re = re.compile(
                r"[嘅唔喺啲搵撳睇冇咗俾啱掣粒嗰仲慳]|呢個|跟住|塊面|行遠|行近|計出|廢幀|乜嘢|點樣|邊度"
            )
            placeholder_re = re.compile(r"\{[a-zA-Z0-9_]+(?::[^}]+)?\}")
            base_keys = set(STRINGS[LANG_EN].keys())
            for lang in (LANG_ZH_TW, LANG_EN, LANG_JA, LANG_KO):
                assert set(STRINGS[lang].keys()) == base_keys
                assert set(TOOLTIPS[lang].keys()) == set(TOOLTIPS[LANG_EN].keys())

            for k, v in STRINGS[LANG_ZH_TW].items():
                hits = cantonese_re.findall(v)
                assert not hits, f"Cantonese colloquialism {hits} found in STRINGS[zh_TW][{k}]: {v!r}"
                en_ph = sorted(placeholder_re.findall(STRINGS[LANG_EN][k]))
                for lang in (LANG_ZH_TW, LANG_JA, LANG_KO):
                    assert sorted(placeholder_re.findall(STRINGS[lang][k])) == en_ph, (
                        f"Placeholder mismatch for key {k} in {lang}"
                    )

            for k, v in TOOLTIPS[LANG_ZH_TW].items():
                hits = cantonese_re.findall(v)
                assert not hits, f"Cantonese colloquialism {hits} found in TOOLTIPS[zh_TW][{k}]: {v!r}"

            for pub_flag in (False, True):
                readme_txt = build_v1_portable.build_readme_text(public_release=pub_flag)
                hits = cantonese_re.findall(readme_txt)
                assert not hits, f"Cantonese colloquialism {hits} found in portable README (public={pub_flag})"

            # 3) About dialog open-source & sponsor links in all 4 languages
            for lang in (LANG_ZH_TW, LANG_EN, LANG_JA, LANG_KO):
                body = STRINGS[lang]["dialog.about_body"]
                assert "https://x.com/maplensakura" in body
                assert "https://github.com/maplensakura/AutoFancamStudio" in body
                assert "https://buymeacoffee.com/maplensakura" in body

            # 4) Offline AI Model Downloader checks
            assert should_suppress_model_setup(argv=["--smoke-test"], environ={}) is True
            assert should_suppress_model_setup(argv=["--test-release-prep"], environ={}) is True
            assert should_suppress_model_setup(argv=[], environ={"QT_QPA_PLATFORM": "offscreen"}) is True
            assert should_suppress_model_setup(argv=[], environ={"AUTOFANCAM_SKIP_MODEL_SETUP": "1"}) is True
            assert should_suppress_model_setup(argv=[], environ={}) is False

            fake_app_dir = td_path / "portable_app"
            fake_app_dir.mkdir(parents=True, exist_ok=True)
            missing = check_missing_models(app_dir=fake_app_dir, check_global_cache=False)
            assert [s.key for s in missing] == ["yolo11n", "reid_mobilenet", "insightface_buffalo_l"]

            # Prepare mock payloads (including realistic buffalo_l.zip with extra unused file)
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("buffalo_l/det_10g.onnx", b"FAKE_DET_ONNX" * 64)
                zf.writestr("buffalo_l/w600k_r50.onnx", b"FAKE_REC_ONNX" * 64)
                zf.writestr("buffalo_l/genderage.onnx", b"UNUSED_ONNX" * 16)
            buffalo_zip_bytes = zip_buf.getvalue()

            payloads = {
                "yolo11n.pt": b"FAKE_YOLO11N" * 64,
                "mobilenet_v3_large-5c1a4163.pth": b"FAKE_MOBILENET" * 64,
                "buffalo_l.zip": buffalo_zip_bytes,
            }

            class _FakeResp(io.BytesIO):
                def __init__(self, data: bytes) -> None:
                    super().__init__(data)
                    self.headers = {"Content-Length": str(len(data))}

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    self.close()
                    return False

            def _mock_urlopen(req, timeout=30.0):
                url = getattr(req, "full_url", str(req))
                for suffix, data in payloads.items():
                    if url.endswith(suffix):
                        return _FakeResp(data)
                raise ValueError(f"Unexpected test URL: {url}")

            # 4a) Zip-Slip attack rejection
            evil_zip = td_path / "evil.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("../escape.onnx", b"BAD")
            zip_slip_blocked = False
            try:
                extract_zip_members_safe(evil_zip, td_path / "safe_out", ["escape.onnx"])
            except ValueError:
                zip_slip_blocked = True
            assert zip_slip_blocked, "Zip-Slip path traversal was not rejected!"

            # 4b) Cancel cleanup (no .part leftover)
            cancel_dir = td_path / "cancel_models"
            cancelled_ok = False
            try:
                download_model_spec(
                    spec=get_required_model_specs()[0],
                    models_dir=cancel_dir,
                    cancel_check=lambda: True,
                    urlopen_fn=_mock_urlopen,
                )
            except DownloadCancelledError:
                cancelled_ok = True
            assert cancelled_ok
            assert not list(cancel_dir.rglob("*.part")) if cancel_dir.exists() else True

            # 4c) Full offscreen ModelSetupDialog flow with mock urlopen
            app = QApplication.instance() or QApplication([])
            dlg = ModelSetupDialog(
                missing_specs=missing,
                models_dir=fake_app_dir / "models",
                urlopen_fn=_mock_urlopen,
            )
            try:
                # License checkbox must gate download when InsightFace is missing
                assert dlg.chk_accept_license.isChecked() is False
                assert dlg.btn_download.isEnabled() is False
                dlg.chk_accept_license.setChecked(True)
                assert dlg.btn_download.isEnabled() is True

                dlg.btn_download.click()
                deadline = time.monotonic() + 10.0
                while dlg._worker is not None and time.monotonic() < deadline:
                    app.processEvents()
                    time.sleep(0.01)
                app.processEvents()

                assert dlg._state == "done", f"Expected dialog state 'done', got {dlg._state!r}"
                assert dlg.result() == int(QDialog.DialogCode.Accepted)
            finally:
                dlg.close()
                app.processEvents()

            # Verify extracted files: ONLY det_10g.onnx and w600k_r50.onnx (not genderage.onnx)
            ins_dir = fake_app_dir / "models" / "insightface" / "models" / "buffalo_l"
            assert (ins_dir / "det_10g.onnx").is_file()
            assert (ins_dir / "w600k_r50.onnx").is_file()
            assert not (ins_dir / "genderage.onnx").exists()
            assert check_missing_models(app_dir=fake_app_dir, check_global_cache=False) == []

            # MainWindow silent skip in offscreen mode
            win = MainWindow()
            try:
                assert win._should_auto_show_model_setup() is False
            finally:
                if win._probe_worker is not None:
                    win._probe_worker.wait(5000)
                win.close()
                app.processEvents()

            # 4d) Shared SSL context (certifi first, system fallback on missing CA or SSLError)
            import ssl
            import urllib.error
            import urllib.request
            from unittest import mock

            ssl_ctx = create_ssl_context()
            assert isinstance(ssl_ctx, ssl.SSLContext)
            with mock.patch("certifi.where", return_value=str(td_path / "missing_cacert.pem")):
                fb_ctx = create_ssl_context()
                assert isinstance(fb_ctx, ssl.SSLContext)

            calls: list[bool] = []

            def _flaky_urlopen(req, timeout=30.0, context=None):
                calls.append(context is not None)
                if len(calls) == 1:
                    raise urllib.error.URLError(ssl.SSLCertVerificationError("certificate has expired"))
                return _FakeResp(b"OK")

            fake_req = urllib.request.Request("https://example.com/model.pt")
            with mock.patch("urllib.request.urlopen", side_effect=_flaky_urlopen):
                with open_url_with_ssl(fake_req, timeout=5.0) as resp:
                    assert resp.read() == b"OK"
            assert len(calls) == 2, f"Expected SSL retry fallback (2 calls), got {len(calls)}"

            # Non-SSL URLError must NOT trigger a second retry
            non_ssl_calls = 0

            def _non_ssl_urlopen(req, timeout=30.0, context=None):
                nonlocal non_ssl_calls
                non_ssl_calls += 1
                raise urllib.error.URLError(OSError("connection refused"))

            non_ssl_raised = False
            with mock.patch("urllib.request.urlopen", side_effect=_non_ssl_urlopen):
                try:
                    open_url_with_ssl(fake_req, timeout=5.0)
                except urllib.error.URLError:
                    non_ssl_raised = True
            assert non_ssl_raised and non_ssl_calls == 1

            # High-DPI safe row labels in ModelSetupDialog (no tight fixed height, transparent bg)
            qwidgetsize_max = 16777215  # Qt QWIDGETSIZE_MAX
            dlg_dpi = ModelSetupDialog(
                missing_specs=missing,
                models_dir=fake_app_dir / "models",
                urlopen_fn=_mock_urlopen,
            )
            try:
                assert dlg_dpi.maximumWidth() == qwidgetsize_max
                assert len(dlg_dpi._name_labels) == len(missing)
                assert len(dlg_dpi._meta_labels) == len(missing)
                for key in dlg_dpi._name_labels:
                    for lbl in (dlg_dpi._name_labels[key], dlg_dpi._meta_labels[key]):
                        assert lbl.maximumHeight() == qwidgetsize_max
                        assert lbl.wordWrap() is True
                        assert "background: transparent" in lbl.styleSheet()
                        assert lbl.sizeHint().height() >= lbl.fontMetrics().height()
            finally:
                dlg_dpi.close()
                app.processEvents()

            # 5) Build script flags, spec hiddenimports, and GitHub open-source compliance files
            assert build_v1_portable._parse_args([]).public_release is False
            assert build_v1_portable._parse_args(["--public-release"]).public_release is True
            assert build_v1_portable._parse_args(["--no-models"]).public_release is True

            root = Path(__file__).resolve().parent
            spec_txt = (root / "AutoFancamStudio.spec").read_text(encoding="utf-8")
            assert "core.model_downloader" in spec_txt
            assert "ui.model_setup_dialog" in spec_txt
            assert 'collect_data_files("certifi")' in spec_txt
            assert '"certifi"' in spec_txt
            uc_txt = (root / "core" / "update_checker.py").read_text(encoding="utf-8")
            assert "open_url_with_ssl" in uc_txt

            gitignore_txt = (root / ".gitignore").read_text(encoding="utf-8")
            for rule in (
                "Test_diff/",
                "models/",
                "dist/",
                "build/",
                "logs/",
                ".venv/",
                "*.mp4",
                "*.mov",
                "*.mkv",
                "*.pt",
                "*.onnx",
                "*.pth",
            ):
                assert rule in gitignore_txt, f"Missing .gitignore rule: {rule}"

            license_txt = (root / "LICENSE").read_text(encoding="utf-8")
            assert "GNU AFFERO GENERAL PUBLIC LICENSE" in license_txt and "Version 3" in license_txt

            tp_txt = (root / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
            for kw in ("Ultralytics", "FFmpeg", "PySide6", "PyTorch", "OpenCV", "PyAV", "InsightFace", "Non-Commercial"):
                assert kw in tp_txt, f"Missing '{kw}' in THIRD_PARTY_LICENSES.md"

            funding_txt = (root / ".github" / "FUNDING.yml").read_text(encoding="utf-8")
            assert "buy_me_a_coffee: maplensakura" in funding_txt

            readme_root = (root / "README.md").read_text(encoding="utf-8")
            assert "https://github.com/maplensakura/AutoFancamStudio" in readme_root
            assert "https://buymeacoffee.com/maplensakura" in readme_root
            assert "@maplensakura" in readme_root

            # Static architecture guardrails (.antigravityignore is local-only)
            ag_ignore_path = root / ".antigravityignore"
            if ag_ignore_path.is_file():
                ag_ignore_txt = ag_ignore_path.read_text(encoding="utf-8")
                for rule in (
                    "dist/",
                    "build/",
                    ".venv/",
                    "models/",
                    "logs/",
                    "sample/",
                    "*.mp4",
                    "*.onnx",
                    "*.pt",
                ):
                    assert rule in ag_ignore_txt, f"Missing .antigravityignore rule: {rule}"

            assert len(STRINGS[LANG_ZH_TW]) == 670, (
                f"Expected 670 i18n UI strings, got {len(STRINGS[LANG_ZH_TW])}"
            )
            assert len(TOOLTIPS[LANG_ZH_TW]) == 166, (
                f"Expected 166 i18n tooltips, got {len(TOOLTIPS[LANG_ZH_TW])}"
            )

            proj_io_txt = (root / "core" / "project_io.py").read_text(encoding="utf-8")
            assert "PySide6" not in proj_io_txt, "core/project_io.py must not import PySide6"
            assert "import pickle" not in proj_io_txt, "core/project_io.py must not use pickle"

            # PyInstaller bloat & dynamic version guardrails
            spec_guard_txt = (root / "AutoFancamStudio.spec").read_text(encoding="utf-8")
            assert '"polars"' in spec_guard_txt, "AutoFancamStudio.spec must exclude polars"
            assert '"imageio_ffmpeg"' in spec_guard_txt, (
                "AutoFancamStudio.spec must exclude imageio_ffmpeg"
            )
            assert 'f"AutoFancamStudio_v{APP_VERSION}"' in spec_guard_txt, (
                "AutoFancamStudio.spec COLLECT name must use dynamic APP_VERSION"
            )
    finally:
        set_language(orig_lang, persist=False)

    print(
        f"    OK [Release Prep]: OS locale detect, {len(STRINGS[LANG_ZH_TW])} written zh_TW strings / "
        f"{len(TOOLTIPS[LANG_ZH_TW])} tooltips, offline AI model downloader/dialog, About links & "
        "GitHub open-source compliance passed.",
        flush=True,
    )


def run_v301_tests() -> None:
    """Offline regression suite for v3.0.1 tracking, Re-Lock, UTF-8 cp950, and 4:2:2 decode fixes."""
    import io
    import json
    import re
    import subprocess as _sp
    from unittest.mock import patch

    from core.paths import APP_VERSION
    from core.preview_player import PreviewVideoStream
    from core.reid import BodyFeature, _l2_normalize
    from core.sampler import IdentityBank, PersonDetection
    from core.tracker import (
        DualLockTracker,
        FaceEmbeddingExtractor,
        TrackFrame,
        TrackResult,
        TrackerConfig,
        _TargetGeometryBaseline,
        _Tracklet,
    )
    from core.video_io import (
        ColorMetadata,
        FFmpegProxyReader,
        VideoMetadata,
        probe_media_with_ffprobe,
    )

    print(
        "\n[v3.0.1] Verifying close-up Guard C2 cap, multi-face LED ranking, "
        "LED impostor-hit immunity, neighbor-face theft guard, Re-Lock hard-neg + bridge, "
        "cp950 UTF-8 subprocess safety & 10-bit 4:2:2 CUDA bypass/timeout...",
        flush=True,
    )

    ver_tuple = tuple(int(p) for p in APP_VERSION.split("."))
    assert len(ver_tuple) == 3 and ver_tuple >= (1, 0, 0), (
        f"Expected semantic APP_VERSION >= 1.0.0, got {APP_VERSION!r}"
    )

    # Shared synthetic unit-vector embeddings
    def _unit(seed: int, dim: int = 16) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return _l2_normalize(rng.normal(size=dim).astype(np.float32))

    target_emb = _unit(101)
    # Build a lookalike teammate embedding with exact cosine similarity ~0.55 to target_emb
    ortho = _unit(202)
    ortho = _l2_normalize(ortho - float(np.dot(ortho, target_emb)) * target_emb)
    lookalike_emb = _l2_normalize(0.55 * target_emb + math.sqrt(1.0 - 0.55**2) * ortho)
    led_other_emb = _l2_normalize(0.05 * target_emb + math.sqrt(1.0 - 0.05**2) * ortho)
    body_vec = _unit(303, dim=32)
    col_vec = _unit(404, dim=16)

    class _DummyReID:
        device_summary = "cpu"

        def extract(self, frame_bgr, boxes):
            return [BodyFeature(deep_embedding=body_vec.copy(), color_descriptor=col_vec.copy()) for _ in boxes]

        def extract_batch(self, frames, boxes_per_frame):
            return [self.extract(f, bs) for f, bs in zip(frames, boxes_per_frame)]

    class _DummyDet:
        device_summary = "cpu"

        def detect(self, frame_bgr, conf=None, scale_to=None):
            return []

        def detect_batch(self, frames, conf=None, scale_to=None):
            return [[] for _ in frames]

    # 1) Close-up Guard C2 cap at 0.35 * src_w (prevents 1-frame teleport in 4K close-ups)
    bank1 = IdentityBank()
    bank1.face_embeddings = [target_emb.copy()]
    bank1.body_embeddings = [body_vec.copy()]
    bank1.color_descriptors = [col_vec.copy()]

    class _StaticFaceExt:
        def __init__(self, face_map):
            self._face_map = face_map

        def extract_in_person_crops_batch(self, frame_bgr, person_bboxes, **_kwargs):
            return [self._face_map.get(tuple(round(x, 1) for x in pb)) for pb in person_bboxes]

    src_w, src_h = 3840, 2160
    proxy_bgr = np.zeros((404, 720, 3), dtype=np.uint8)
    sx, sy = src_w / 720.0, src_h / 404.0
    # Target was at x=[1806..2757], h=1791 (close-up). Next frame (dt=0.067s), target occluded;
    # lookalike at far left x=[3..932] (dist=1818px = 47.3% src_w < 1.5*1791=2687px, but > 0.35*3840=1344px).
    left_full = (3.0, 411.0, 932.0, 2142.0)
    left_proxy = (left_full[0] / sx, left_full[1] / sy, left_full[2] / sx, left_full[3] / sy)
    left_fbox_p = (40.0, 90.0, 90.0, 160.0)
    face_ext1 = _StaticFaceExt(
        {tuple(round(x, 1) for x in left_proxy): (lookalike_emb, left_fbox_p, True)}
    )
    tracker1 = DualLockTracker(
        config=TrackerConfig(verbose=False),
        detector=_DummyDet(),
        reid_extractor=_DummyReID(),
        face_extractor=face_ext1,
        enable_face=True,
    )
    gb1 = _TargetGeometryBaseline()
    gb1.seed_from_boxes([(1806.0, 350.0, 2757.0, 2141.0)], src_w, src_h)
    gb1.seed_from_face_boxes([(2100.0, 650.0, 2380.0, 1040.0)], src_w, src_h)
    tr_left = _Tracklet(track_id=2, bbox=left_full, vx=0.0, vy=0.0, last_pts=138.605)
    best_idx, _, _, _, status1, _ = tracker1._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=[PersonDetection(det_id=0, bbox=left_proxy, confidence=0.92, area=1000.0)],
        full_dets=[PersonDetection(det_id=0, bbox=left_full, confidence=0.92, area=1.6e6)],
        det_tids=[2],
        tracklets={2: tr_left},
        active_target_tid=1,
        identity_bank=bank1,
        last_confident_bbox=(1806.0, 648.0, 2757.0, 2143.0),
        last_confident_pts=138.538,
        current_pts=138.605,
        src_w=src_w,
        src_h=src_h,
        force_face_check=True,
        geom_baseline=gb1,
        has_causal_lock=True,
    )
    assert best_idx is None and status1 == "impostor_veto", (
        f"Close-up Guard C2 failed to block 1818px cross-frame teleport: idx={best_idx}, status={status1}"
    )

    # 2) Scale-normalized multi-face geometric ranking beats oversized background LED faces
    # Case 2a: 156.16s (foreground sharp face vs larger off-center LED face)
    pbox_156 = (144.6, 47.0, 586.7, 401.3)
    s_fg_156, ov_fg_156 = FaceEmbeddingExtractor._score_face_candidate_geom(
        (298.1, 85.3, 355.5, 162.5), pbox_156, det_score=0.80, ref_face_size=(54.0, 74.0)
    )
    s_led_156, ov_led_156 = FaceEmbeddingExtractor._score_face_candidate_geom(
        (197.0, 98.3, 254.6, 197.4), pbox_156, det_score=0.66, ref_face_size=(54.0, 74.0)
    )
    assert not ov_fg_156 and s_fg_156 > s_led_156, (
        f"Foreground face lost to background LED face at 156s: fg={s_fg_156:.3f} vs led={s_led_156:.3f}"
    )
    # Case 2b: 183.18s (foreground face vs giant LED face protruding above frame top y1=-42)
    pbox_183 = (130.9, 17.2, 500.1, 401.1)
    s_fg_183, ov_fg_183 = FaceEmbeddingExtractor._score_face_candidate_geom(
        (309.1, 48.6, 368.2, 123.2), pbox_183, det_score=0.84, ref_face_size=(64.0, 83.0)
    )
    s_led_183, ov_led_183 = FaceEmbeddingExtractor._score_face_candidate_geom(
        (186.9, -42.0, 322.1, 171.7), pbox_183, det_score=0.68, ref_face_size=(64.0, 83.0)
    )
    assert not ov_fg_183 and ov_led_183 and s_fg_183 > s_led_183 + 2.0, (
        f"Giant LED face was not heavily penalized: fg={s_fg_183:.3f} vs led={s_led_183:.3f}, ov={ov_led_183}"
    )

    # 3) disallow_face_lock_led MUST NOT increment impostor_hits or revoke confirmed target
    tgt_full = (1000.0, 200.0, 2500.0, 2135.0)
    tgt_proxy = (tgt_full[0] / sx, tgt_full[1] / sy, tgt_full[2] / sx, tgt_full[3] / sy)
    # Giant LED face inside target box (> 1.8x ref face size) with low similarity 0.05
    giant_fbox_p = (220.0, 40.0, 330.0, 200.0)
    face_ext3 = _StaticFaceExt(
        {tuple(round(x, 1) for x in tgt_proxy): (led_other_emb, giant_fbox_p, True)}
    )
    tracker3 = DualLockTracker(
        config=TrackerConfig(verbose=False),
        detector=_DummyDet(),
        reid_extractor=_DummyReID(),
        face_extractor=face_ext3,
        enable_face=True,
    )
    tr_act = _Tracklet(
        track_id=10,
        bbox=tgt_full,
        vx=0.0,
        vy=0.0,
        last_pts=182.45,
        face_hits=50,
        is_target_confirmed=True,
        is_impostor_confirmed=False,
    )
    gb3 = _TargetGeometryBaseline()
    gb3.seed_from_boxes([tgt_full], src_w, src_h)
    gb3.seed_from_face_boxes([(1500.0, 300.0, 1800.0, 700.0)], src_w, src_h)
    for step_i in range(4):
        bi3, _, _, _, st3, _ = tracker3._score_candidates(
            proxy_bgr=proxy_bgr,
            proxy_dets=[PersonDetection(det_id=0, bbox=tgt_proxy, confidence=0.88, area=2e5)],
            full_dets=[PersonDetection(det_id=0, bbox=tgt_full, confidence=0.88, area=2.8e6)],
            det_tids=[10],
            tracklets={10: tr_act},
            active_target_tid=10,
            identity_bank=bank1,
            last_confident_bbox=tgt_full,
            last_confident_pts=182.45 + step_i * 0.067,
            current_pts=182.45 + (step_i + 1) * 0.067,
            src_w=src_w,
            src_h=src_h,
            force_face_check=True,
            geom_baseline=gb3,
            has_causal_lock=True,
        )
        assert bi3 == 0 and st3 == "locked_body", f"Expected safe locked_body fallback, got idx={bi3}, st={st3}"
        assert tr_act.consecutive_impostor_hits == 0 and tr_act.is_target_confirmed and not tr_act.is_impostor_confirmed

    # 4) Cross-box neighbor-face theft guard (back-facing box cannot steal quarantined/skipped neighbor's face)
    d_back = PersonDetection(det_id=0, bbox=(0.0, 140.0, 127.0, 400.0), confidence=0.89, area=33020.0)
    d_nbr = PersonDetection(det_id=1, bbox=(74.0, 98.0, 212.0, 398.0), confidence=0.83, area=41400.0)
    # Face sits at x=[102..126] (right edge of d_back, squarely near d_nbr's head center x=143)
    stolen_face = (lookalike_emb, (102.0, 128.0, 126.0, 168.0), True)
    deduped = DualLockTracker._deduplicate_frame_faces([d_back, d_nbr], [stolen_face, None])
    assert deduped[0] is None, "Back-facing box stole face from skipped/quarantined neighbor!"
    # Normal centered face inside d_back must still be preserved
    own_face = (target_emb, (48.0, 160.0, 82.0, 200.0), True)
    deduped_ok = DualLockTracker._deduplicate_frame_faces([d_back, d_nbr], [own_face, None])
    assert deduped_ok[0] is not None, "Legitimate centered face was wrongly dropped!"

    # 5) Re-Lock: relaxed negative guard (0.65) for disjoint co-visible lookalike + backward wrong-jump bridge
    bank5 = IdentityBank()
    bank5.face_embeddings = [target_emb.copy()]
    bank5.body_embeddings = [body_vec.copy()]
    bank5.color_descriptors = [col_vec.copy()]

    class _RelockFaceExt:
        def extract_in_person_crop_with_box(self, frame_bgr, box):
            cx = 0.5 * (box[0] + box[2])
            if cx < 1000.0:
                # Lookalike teammate (normal face size, cos=0.55)
                return (lookalike_emb, (300.0, 500.0, 560.0, 880.0))
            if cx > 2800.0:
                # Giant LED close-up of target herself (1.7x face size, cos=0.60)
                return (lookalike_emb, (3000.0, 100.0, 3480.0, 760.0))
            return (target_emb, (2100.0, 650.0, 2360.0, 1030.0))

        def extract_in_person_crop(self, frame_bgr, box):
            res = self.extract_in_person_crop_with_box(frame_bgr, box)
            return res[0] if res is not None else None

        def extract_in_person_crops_batch(self, frame_bgr, person_bboxes, **_kwargs):
            return [None for _ in person_bboxes]

    relock_fext = _RelockFaceExt()
    # Default 0.45 guard blocks lookalike (cos=0.55), while relaxed 0.65 accepts it
    assert not bank5.add_negative_face(np.zeros((10, 10, 3), np.uint8), (10.0, 400.0, 900.0, 2100.0), relock_fext)
    assert bank5.add_negative_face(
        np.zeros((10, 10, 3), np.uint8), (10.0, 400.0, 900.0, 2100.0), relock_fext, pos_guard_threshold=0.65
    )

    # Full relock_and_retrack() test with mocked empty forward stream: verify both hard-neg harvesting
    # (disjoint teammate captured, giant LED face skipped) AND backward wrong-jump gap bridging!
    bank5b = IdentityBank()
    bank5b.face_embeddings = [target_emb.copy()]
    bank5b.body_embeddings = [body_vec.copy()]
    bank5b.color_descriptors = [col_vec.copy()]
    meta5 = VideoMetadata(
        path="synthetic.mov",
        width=3840,
        height=2160,
        coded_width=3840,
        coded_height=2160,
        rotation=0,
        fps=30.0,
        duration=2.0,
        frame_count_estimate=60,
        time_base=1.0 / 30.0,
        color=ColorMetadata("bt709", "bt709", "bt709", "tv"),
    )
    syn_frames: list[TrackFrame] = []
    for fi in range(40):
        # Frames 0..10: right-side protagonist (x=2300); 11..19: wrong jump to left (x=470); 20..39: right
        if 11 <= fi <= 19:
            rc = (470.0, 1140.0)
            bx = (10.0, 410.0, 930.0, 2140.0)
            st = "locked_body"
        else:
            rc = (2300.0, 1300.0)
            bx = (1800.0, 640.0, 2800.0, 2140.0)
            st = "locked_manual" if fi == 10 else "locked_face"
        syn_frames.append(
            TrackFrame(
                frame_index=fi,
                pts=fi / 30.0,
                raw_center=rc,
                smoothed_center=rc,
                bbox=bx,
                state=st,
                confidence=0.9,
                face_similarity=0.7,
                body_similarity=0.8,
            )
        )
    tr_res5 = TrackResult(video_meta=meta5, frames=syn_frames, warnings=[], config=TrackerConfig(verbose=False))

    class _EmptyProxyReader:
        def __init__(self, *args, **kwargs):
            self.backend = "mock"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def iter_frames(self, verbose=False):
            return iter([])

    tracker5 = DualLockTracker(
        config=TrackerConfig(verbose=False),
        detector=_DummyDet(),
        reid_extractor=_DummyReID(),
        face_extractor=relock_fext,
        enable_face=True,
    )
    dets5 = [
        PersonDetection(det_id=0, bbox=(10.0, 410.0, 930.0, 2140.0), confidence=0.90, area=1.5e6),
        PersonDetection(det_id=1, bbox=(1800.0, 640.0, 2800.0, 2140.0), confidence=0.85, area=1.5e6),
        PersonDetection(det_id=2, bbox=(2900.0, 50.0, 3800.0, 2100.0), confidence=0.80, area=1.8e6),
    ]
    with patch("core.tracker.FFmpegProxyReader", _EmptyProxyReader):
        tr_res5, bank5b = tracker5.relock_and_retrack(
            video_path="synthetic.mov",
            track_result=tr_res5,
            identity_bank=bank5b,
            frame_index=20,
            frame_bgr=np.zeros((2160, 3840, 3), dtype=np.uint8),
            selected_center=(2300.0, 1300.0),
            selected_bbox=(1800.0, 640.0, 2800.0, 2140.0),
            frame_detections=dets5,
            mode="local_warning",
        )
    # Disjoint normal-scale teammate (det 0) captured; giant LED face (det 2) rejected -> exact count = 1
    assert len(bank5b.negative_face_embeddings) == 1, (
        f"Expected exactly 1 hard-negative face (teammate only, not giant LED), got {len(bank5b.negative_face_embeddings)}"
    )
    # Wrong-person gap frames 11..19 must be smoothly bridged back to ~2300 (no residual x=470 jump!)
    for fi in range(11, 20):
        assert tr_res5.frames[fi].state == "bridged", f"Frame {fi} not bridged: {tr_res5.frames[fi].state}"
        assert tr_res5.frames[fi].raw_center[0] > 2100.0, (
            f"Frame {fi} still stuck on wrong left person: raw_center={tr_res5.frames[fi].raw_center}"
        )

    # 6) cp950 UTF-8 subprocess safety audit + non-ASCII ffprobe metadata test
    root = Path(__file__).resolve().parent
    for rel_file in ("core/env_check.py", "core/paths.py", "core/tracker.py", "core/video_io.py", "core/preview_player.py"):
        src_txt = (root / rel_file).read_text(encoding="utf-8")
        for m in re.finditer(r"subprocess\.(?:run|Popen)\((.*?)\)", src_txt, flags=re.S):
            call_body = m.group(1)
            if "text=True" in call_body:
                assert 'encoding="utf-8"' in call_body and 'errors="replace"' in call_body, (
                    f"Missing UTF-8 encoding/errors in {rel_file} text=True subprocess call"
                )

    utf8_json = json.dumps(
        {"format": {"tags": {"title": "아이브 4K 직캠 🎬 日本語テスト"}}, "streams": []},
        ensure_ascii=False,
    )

    def _fake_ffprobe_run(cmd, **kwargs):
        assert kwargs.get("encoding") == "utf-8" and kwargs.get("errors") == "replace"
        return _sp.CompletedProcess(cmd, 0, stdout=utf8_json, stderr="")

    with patch("core.video_io.find_ffprobe", return_value="ffprobe"), patch(
        "core.video_io.subprocess.run", side_effect=_fake_ffprobe_run
    ):
        probed = probe_media_with_ffprobe("아이브_테스트.MOV")
        assert probed["format"]["tags"]["title"] == "아이브 4K 직캠 🎬 日本語テスト"

    # 7) 10-bit 4:2:2 CUDA bypass + FFmpegProxyReader first-frame timeout fallback
    def _mk_meta(pix_fmt: str | None, codec: str | None = "hevc") -> VideoMetadata:
        return VideoMetadata(
            path="clip.mov",
            width=3840,
            height=2160,
            coded_width=3840,
            coded_height=2160,
            rotation=0,
            fps=59.94,
            duration=10.0,
            frame_count_estimate=600,
            time_base=1.0 / 60000.0,
            pix_fmt=pix_fmt,
            video_codec=codec,
        )

    assert _mk_meta("yuv420p10le", "hevc").supports_cuda_hwdecode() is True
    assert _mk_meta("yuv420p", "h264").supports_cuda_hwdecode() is True
    assert _mk_meta("yuv422p10le", "hevc").supports_cuda_hwdecode() is False
    assert _mk_meta("yuv422p", "h264").supports_cuda_hwdecode() is False
    assert _mk_meta("yuv444p10le", "hevc").supports_cuda_hwdecode() is False
    assert _mk_meta("yuv422p10le", "prores").supports_cuda_hwdecode() is False

    meta_422 = _mk_meta("yuv422p10le", "hevc")
    with patch("core.video_io.VideoReader.probe", return_value=meta_422):
        pr_422 = FFmpegProxyReader("DSC_0912.MOV", use_hw_decode=True, ffmpeg_path="ffmpeg")
        assert pr_422._resolve_decode_modes(verbose=False) == ["cpu"], (
            f"10-bit 4:2:2 should bypass CUDA decode, got {pr_422._resolve_decode_modes(verbose=False)}"
        )
    pvs_422 = PreviewVideoStream("DSC_0912.MOV", meta_422, use_hw_decode=True, ffmpeg_path="ffmpeg")
    assert pvs_422._candidate_modes() == ["ffmpeg_cpu"], (
        f"PreviewVideoStream should bypass CUDA for 4:2:2, got {pvs_422._candidate_modes()}"
    )

    # Timeout fallback test: spawn a hanging python subprocess that outputs nothing on stdout
    meta_420 = _mk_meta("yuv420p10le", "hevc")
    with patch("core.video_io.VideoReader.probe", return_value=meta_420):
        pr_to = FFmpegProxyReader(
            "hang.mov",
            proxy_max_dim=64,
            use_hw_decode=True,
            ffmpeg_path=sys.executable,
            first_frame_timeout=0.5,
        )
        t_to0 = time.perf_counter()
        with patch.object(
            pr_to,
            "_build_ffmpeg_cmd",
            return_value=[sys.executable, "-c", "import time; time.sleep(15)"],
        ):
            res_to = pr_to._start_ffmpeg(sys.executable, "cuda_gpu_scale", verbose=False)
        elapsed_to = time.perf_counter() - t_to0
        assert res_to is None, "Hanging decoder should fail and return None"
        assert elapsed_to < 3.5, f"First-frame timeout took too long: {elapsed_to:.2f}s"

    print(
        "    OK [v3.0.1]: Close-up Guard C2 cap, multi-face LED ranking, LED impostor-hit immunity, "
        "neighbor-face theft guard, Re-Lock hard-neg + bridge, cp950 UTF-8 subprocess safety & "
        "10-bit 4:2:2 CUDA bypass/timeout all passed.",
        flush=True,
    )


def run_fp16_nan_tests() -> None:
    """Offline tests for FP16 GPU policy, runtime NaN->FP32 fallback, NaN guards, VRAM cap & traceback logs."""
    import logging
    import os
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch
    import torch.nn as nn

    import core.paths as paths_mod
    from core.paths import check_gpu_fp16_policy, safe_fp16_available
    from core.reid import AppearanceReIDExtractor, BodyFeature, _l2_normalize
    from core.sampler import (
        IdentityBank,
        PersonDetection,
        SampledKeyframe,
        YOLOPersonDetector,
        draw_keyframe_detections,
    )
    from core.tracker import (
        FaceEmbeddingExtractor,
        TrackFrame,
        TrackerConfig,
        _TargetGeometryBaseline,
        _resolve_effective_batch_size,
        _smooth_track_slice,
    )
    from core.video_io import VideoMetadata

    print("\n[FP16/NaN] Testing GTX 16xx FP16 policy, runtime FP32 fallback, NaN guards & traceback logging...")

    # 1) Static GPU FP16 architecture policy
    ok_1660s, reason_1660s = check_gpu_fp16_policy("NVIDIA GeForce GTX 1660 SUPER", 7, 5)
    assert not ok_1660s and "TU116" in reason_1660s, f"GTX 1660 SUPER must disable FP16: {(ok_1660s, reason_1660s)}"
    ok_1650, _ = check_gpu_fp16_policy("NVIDIA GeForce GTX 1650", 7, 5)
    assert not ok_1650, "GTX 1650 must disable FP16"
    ok_1080ti, _ = check_gpu_fp16_policy("NVIDIA GeForce GTX 1080 Ti", 6, 1)
    assert not ok_1080ti, "Pascal (sm_61) must disable FP16"
    ok_2060, _ = check_gpu_fp16_policy("NVIDIA GeForce RTX 2060", 7, 5)
    assert ok_2060, "RTX 2060 (TU106 with Tensor Cores) should allow FP16"
    ok_3060, _ = check_gpu_fp16_policy("NVIDIA GeForce RTX 3060", 8, 6)
    assert ok_3060, "RTX 3060 (sm_86) should allow FP16"

    # Mocked safe_fp16_available() on GTX 1660 SUPER & on NaN-producing conv kernel
    saved_fp16 = paths_mod._FP16_PROBE_RESULT
    try:
        paths_mod._FP16_PROBE_RESULT = None
        fake_1660 = SimpleNamespace(name="NVIDIA GeForce GTX 1660 SUPER", major=7, minor=5, total_memory=6 * 1024**3)
        with (
            patch.object(paths_mod, "is_force_cpu", return_value=False),
            patch.object(paths_mod, "safe_cuda_available", return_value=(True, "GPU (GTX 1660 SUPER, 6.0 GB)")),
            patch("torch.cuda.get_device_properties", return_value=fake_1660),
        ):
            fp_ok, fp_msg = safe_fp16_available()
            assert not fp_ok and "GTX 1660 SUPER" in fp_msg, f"Expected GTX 1660 SUPER FP16 block, got {(fp_ok, fp_msg)}"

        paths_mod._FP16_PROBE_RESULT = None
        fake_rtx = SimpleNamespace(name="NVIDIA GeForce RTX 3060", major=8, minor=6, total_memory=12 * 1024**3)
        nan_conv_out = torch.full((2, 16, 16, 16), float("nan"), dtype=torch.float32)
        zero_x = torch.zeros(2 * 3 * 16 * 16, dtype=torch.float32)
        zero_w = torch.zeros((16, 3, 3, 3), dtype=torch.float32)
        with (
            patch.object(paths_mod, "is_force_cpu", return_value=False),
            patch.object(paths_mod, "safe_cuda_available", return_value=(True, "GPU (RTX 3060, 12.0 GB)")),
            patch("torch.cuda.get_device_properties", return_value=fake_rtx),
            patch("torch.linspace", return_value=zero_x),
            patch("torch.full", return_value=zero_w),
            patch("torch.nn.functional.conv2d", return_value=nan_conv_out),
            patch("torch.cuda.synchronize", return_value=None),
        ):
            fp_ok2, fp_msg2 = safe_fp16_available()
            assert not fp_ok2 and "non-finite" in fp_msg2, f"Expected NaN kernel block, got {(fp_ok2, fp_msg2)}"
    finally:
        paths_mod._FP16_PROBE_RESULT = saved_fp16

    # GPUFrameRenderer respects safe_fp16_available() when CUDA is present
    if torch.cuda.is_available():
        with patch("core.exporter.safe_fp16_available", return_value=(False, "GTX 1660 SUPER mock")):
            g_rend = GPUFrameRenderer(
                transform_params=TransformParams.from_aspect("9:16"),
                grade_params=ColorGradeParams(contrast=10.0),
                use_fp16_lut=True,
            )
            assert g_rend.use_fp16_lut is False, "GPUFrameRenderer must disable FP16 LUT when safe_fp16_available is False"
            assert g_rend._lut_tensor is not None and g_rend._lut_tensor.dtype == torch.float32, (
                f"Expected FP32 LUT tensor, got {getattr(g_rend._lut_tensor, 'dtype', None)}"
            )

    # 2) YOLO _parse_result NaN/Inf filtering & runtime FP16 -> FP32 retry
    class _FakeBoxes:
        def __init__(self, xyxy_np: np.ndarray, conf_np: np.ndarray) -> None:
            self.xyxy = torch.from_numpy(xyxy_np.astype(np.float32))
            self.conf = torch.from_numpy(conf_np.astype(np.float32))

        def __len__(self) -> int:
            return int(self.xyxy.shape[0])

    mixed_boxes = _FakeBoxes(
        np.array(
            [
                [float("nan"), 10.0, 100.0, 200.0],
                [300.0, 40.0, 380.0, 240.0],
                [float("inf"), 10.0, 120.0, 200.0],
                [50.0, 20.0, 140.0, 220.0],
                [200.0, 200.0, 180.0, 220.0],  # inverted x2 < x1
            ],
            dtype=np.float32,
        ),
        np.array([0.9, 0.85, 0.7, 0.92, 0.8], dtype=np.float32),
    )
    parsed = YOLOPersonDetector._parse_result(SimpleNamespace(boxes=mixed_boxes), sx=2.0, sy=2.0)
    assert len(parsed) == 2, f"Expected 2 finite valid boxes, got {len(parsed)}"
    assert [d.det_id for d in parsed] == [0, 1], f"det_id should be re-indexed contiguously: {parsed}"
    assert parsed[0].bbox == (100.0, 40.0, 280.0, 440.0)

    # Runtime YOLO FP16 -> FP32 fallback & retry
    det_stub = YOLOPersonDetector.__new__(YOLOPersonDetector)
    det_stub._supports_quantize = False
    det_stub.conf = 0.30
    det_stub.device = "cuda:0"
    det_stub.use_fp16 = True
    det_stub._fp16_kwargs = {"half": True}

    class _FakeInnerModel:
        def __init__(self) -> None:
            self.float_called = False

        def float(self) -> None:
            self.float_called = True

    class _FakeYOLO:
        def __init__(self) -> None:
            self.predictor = object()
            self.model = _FakeInnerModel()
            self.calls: list[dict[str, object]] = []

        def predict(self, **kwargs):
            self.calls.append(dict(kwargs))
            if kwargs.get("half") or kwargs.get("quantize") == "fp16":
                return [
                    SimpleNamespace(
                        boxes=_FakeBoxes(
                            np.array([[float("nan"), 10.0, 80.0, 180.0]], dtype=np.float32),
                            np.array([0.9], dtype=np.float32),
                        )
                    )
                ]
            return [
                SimpleNamespace(
                    boxes=_FakeBoxes(
                        np.array([[20.0, 30.0, 100.0, 210.0]], dtype=np.float32),
                        np.array([0.88], dtype=np.float32),
                    )
                )
            ]

    det_stub.model = _FakeYOLO()  # type: ignore[assignment]
    dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    retry_res = det_stub.detect_batch([dummy_frame])
    assert det_stub.use_fp16 is False, "YOLO must switch permanently to FP32 after NaN output"
    assert det_stub.model.predictor is None, "Ultralytics cached FP16 predictor must be cleared"
    assert det_stub.model.model.float_called is True, "Inner YOLO model.float() must be called"
    assert len(det_stub.model.calls) == 2, f"Expected 2 predict calls (FP16 + FP32 retry), got {len(det_stub.model.calls)}"
    assert len(retry_res[0]) == 1 and retry_res[0][0].bbox == (20.0, 30.0, 100.0, 210.0)

    # 3) Re-ID NaN box protection, runtime FP16 -> FP32 fallback, chunking equivalence, and similarity NaN safety
    class _ToyReIDNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
            self.nan_on_fp16 = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.nan_on_fp16 and x.dtype == torch.float16:
                return torch.full((x.shape[0], 960), float("nan"), device=x.device, dtype=torch.float32)
            v = self.conv(x.float()).mean(dim=(2, 3))
            out = torch.zeros((x.shape[0], 960), device=x.device, dtype=torch.float32)
            out[:, :8] = v
            return torch.nn.functional.normalize(out, p=2, dim=1)

    reid_stub = AppearanceReIDExtractor.__new__(AppearanceReIDExtractor)
    reid_stub.input_size = (64, 32)
    reid_stub.max_crops_per_forward = 64
    reid_stub.device = torch.device("cpu")
    reid_stub.use_fp16 = True
    reid_stub._dtype = torch.float16
    reid_stub._use_osnet = False
    toy_net = _ToyReIDNet().eval()
    toy_net.nan_on_fp16 = True
    reid_stub.model = toy_net
    reid_stub._mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float16).view(1, 3, 1, 1)
    reid_stub._std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float16).view(1, 3, 1, 1)

    grad_frame = np.tile(np.linspace(20, 220, 320, dtype=np.uint8), (240, 1))
    grad_bgr = np.stack([grad_frame, grad_frame // 2, 255 - grad_frame], axis=-1)
    nan_and_ok_boxes = [
        (float("nan"), 10.0, 100.0, 200.0),
        (10.0, float("inf"), 100.0, 200.0),
        (40.0, 20.0, 120.0, 200.0),
    ]
    reid_out = reid_stub.extract_batch([grad_bgr], [nan_and_ok_boxes])[0]
    assert len(reid_out) == 3, "extract_batch must preserve 1:1 detection count"
    assert reid_stub.use_fp16 is False and reid_stub._dtype == torch.float32, (
        "Re-ID must permanently fall back to FP32 on NaN output"
    )
    assert float(np.linalg.norm(reid_out[0].deep_embedding)) == 0.0
    assert float(np.linalg.norm(reid_out[1].deep_embedding)) == 0.0
    assert np.all(np.isfinite(reid_out[2].deep_embedding)) and float(np.linalg.norm(reid_out[2].deep_embedding)) > 0.99

    # Chunking equivalence test (70 crops: chunk=16 vs chunk=128)
    many_boxes = [(float(10 + (i % 10) * 15), 20.0, float(70 + (i % 10) * 15), 200.0) for i in range(70)]
    reid_stub.max_crops_per_forward = 128
    feats_single = reid_stub.extract_batch([grad_bgr], [many_boxes])[0]
    reid_stub.max_crops_per_forward = 16
    feats_chunked = reid_stub.extract_batch([grad_bgr], [many_boxes])[0]
    max_chunk_diff = max(
        float(np.abs(a.deep_embedding - b.deep_embedding).max())
        for a, b in zip(feats_single, feats_chunked)
    )
    assert max_chunk_diff < 1e-5, f"Chunked Re-ID mismatch: {max_chunk_diff}"

    # _l2_normalize / compute_similarity / IdentityBank.match_face NaN must return 0.0 (never 1.0!)
    nan_vec = np.array([float("nan"), 1.0, 0.0], dtype=np.float32)
    unit_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    assert float(np.linalg.norm(_l2_normalize(nan_vec))) == 0.0
    sim_nan = AppearanceReIDExtractor.compute_similarity(
        BodyFeature(nan_vec, nan_vec), BodyFeature(unit_vec, unit_vec)
    )
    assert sim_nan == 0.0, f"compute_similarity on NaN must be 0.0, got {sim_nan}"
    bank_nan = IdentityBank()
    bank_nan.face_embeddings.append(unit_vec)
    bank_nan.negative_face_embeddings.append(unit_vec)
    assert bank_nan.match_face(nan_vec) == 0.0, "match_face(NaN) must be 0.0"
    assert bank_nan.match_negative_face(nan_vec) == 0.0, "match_negative_face(NaN) must be 0.0"

    # 4) FaceEmbeddingExtractor, draw_keyframe_detections, _TargetGeometryBaseline, _smooth_track_slice NaN safety
    face_stub = FaceEmbeddingExtractor.__new__(FaceEmbeddingExtractor)
    face_stub._det_model = SimpleNamespace(
        detect=lambda crop, max_num=0, metric="default": (
            np.array([[float("nan"), 5.0, 40.0, 45.0, 0.9], [10.0, 5.0, 50.0, 45.0, 0.9]], dtype=np.float32),
            np.array([[[float("nan"), 1.0]] * 5, [[20.0, 15.0], [40.0, 15.0], [30.0, 25.0], [22.0, 35.0], [38.0, 35.0]]], dtype=np.float32),
        )
    )
    face_stub._rec_model = SimpleNamespace(
        input_size=(112, 112),
        get_feat=lambda imgs: np.full((len(imgs), 512), float("nan"), dtype=np.float32),
    )
    face_stub._face_align = SimpleNamespace(norm_crop=lambda crop, landmark, image_size: np.zeros((112, 112, 3), dtype=np.uint8))
    face_stub._app = SimpleNamespace(get=lambda crop: [])
    face_out = face_stub.extract_in_person_crops_batch(
        grad_bgr,
        [(float("nan"), 0.0, 100.0, 200.0), (40.0, 20.0, 160.0, 220.0)],
    )
    assert face_out == [None, None], f"NaN person box / NaN rec feat should safely return None: {face_out}"
    assert face_stub._extract_single_fallback(grad_bgr, (float("inf"), 0.0, 100.0, 200.0)) is None

    kf_nan = SampledKeyframe(
        sample_index=0,
        timestamp=0.0,
        frame_bgr=grad_bgr,
        detections=[
            PersonDetection(0, (float("nan"), 10.0, 100.0, 200.0), 0.9, 1000.0),
            PersonDetection(1, (40.0, 20.0, 120.0, 200.0), 0.9, 14400.0),
        ],
    )
    vis = draw_keyframe_detections(kf_nan)
    assert vis.shape == grad_bgr.shape

    gb = _TargetGeometryBaseline()
    gb.seed_from_boxes([(float("nan"), 0.0, 100.0, 200.0), (50.0, 20.0, 150.0, 220.0)], 320, 240)
    gb.update((float("inf"), 0.0, 100.0, 200.0))
    gb.seed_from_face_boxes([(float("nan"), 0.0, 30.0, 30.0), (70.0, 30.0, 110.0, 70.0)], 320, 240)
    gb.update_face((float("nan"), 0.0, 30.0, 30.0), 320, 240)
    assert gb.ref_h == 200.0 and gb.ref_face_w == 40.0

    meta_sm = VideoMetadata(
        path="s.mp4",
        width=1920,
        height=1080,
        coded_width=1920,
        coded_height=1080,
        rotation=0,
        fps=30.0,
        duration=1.0,
        time_base=1.0 / 30.0,
        frame_count_estimate=6,
    )
    sm_frames = [
        TrackFrame(i, i / 30.0, (float("nan"), 540.0) if i == 2 else (900.0 + i * 5.0, 540.0), (900.0, 540.0), None, "locked_body", 0.9, 0.0, 0.9)
        for i in range(6)
    ]
    _smooth_track_slice(sm_frames, meta_sm, TrackerConfig(verbose=False))
    assert all(
        math.isfinite(tf.smoothed_center[0]) and math.isfinite(tf.smoothed_center[1])
        for tf in sm_frames
    ), "Smoothed trajectory must stay finite even if a raw_center was NaN"

    # 5) VRAM-aware effective batch_size caps
    assert _resolve_effective_batch_size(16, use_fp16=False, vram_gb=6.0)[0] == 8
    assert _resolve_effective_batch_size(16, use_fp16=True, vram_gb=6.0)[0] == 16
    assert _resolve_effective_batch_size(16, use_fp16=True, vram_gb=4.0)[0] == 4
    assert _resolve_effective_batch_size(16, use_fp16=False, vram_gb=12.0)[0] == 16
    assert _resolve_effective_batch_size(16, use_fp16=False, vram_gb=None)[0] == 16

    # 6) Traceback logging verification in TrackingWorker -> "autofancam" logger
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from ui.workers import TrackingWorker

    _app = QApplication.instance() or QApplication([])
    captured_logs: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_logs.append(self.format(record))

    app_logger = logging.getLogger("autofancam")
    mem_handler = _ListHandler()
    mem_handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    app_logger.addHandler(mem_handler)
    emitted_errors: list[str] = []
    try:
        worker = TrackingWorker(
            video_path="nonexistent_test.mp4",
            keyframes=[],
            selections=[],
            tracker_config=TrackerConfig(verbose=False),
            detector=det_stub,  # type: ignore[arg-type]
            reid_extractor=reid_stub,
            enable_face=False,
        )
        worker.failed.connect(emitted_errors.append)
        worker.run()
    finally:
        app_logger.removeHandler(mem_handler)

    assert len(emitted_errors) == 1 and "No valid target samples" in emitted_errors[0]
    joined_logs = "\n".join(captured_logs)
    assert "TrackingWorker failed" in joined_logs and "Traceback (most recent call last):" in joined_logs, (
        f"Expected full traceback in 'autofancam' logger, got:\n{joined_logs}"
    )

    print(
        "    OK [FP16/NaN]: GTX 16xx FP16 policy, runtime YOLO/ReID FP32 fallback, full-chain NaN guards, "
        "64-crop ReID chunking, 6GB VRAM batch cap & TrackingWorker traceback logging all passed.",
        flush=True,
    )


def run_gpu_async_export_tests() -> None:
    """Multi-frame async GPU export regression tests preventing H2D pinned DMA overwrite races."""
    import tempfile
    from unittest.mock import patch

    import av
    import torch

    from core.env_check import find_ffmpeg
    from core.exporter import ExportCodec, RateControlMode
    from core.tracker import TrackFrame, TrackResult
    from core.transform import compute_clamped_affine

    print("  [GPU Async Export] Running multi-frame H2D ring-buffer parity tests...", flush=True)

    if not torch.cuda.is_available():
        print("    SKIP [GPU Async Export]: CUDA unavailable on this host.", flush=True)
        return

    ffmpeg_path = find_ffmpeg()
    assert ffmpeg_path, "FFmpeg is required for GPU async export regression tests"

    # 1) Structural & dynamic reallocation safety check on GPUFrameRenderer 3-slot ring
    tp_roi = TransformParams(output_width=720, output_height=1280)
    r_unit = GPUFrameRenderer(
        transform_params=tp_roi,
        grade_params=ColorGradeParams(),
        watermark_cfg=None,
    )
    assert not hasattr(r_unit, "_nv12_gpu_buf"), "Unused _nv12_gpu_buf must be removed"
    assert r_unit._pin_ring_size >= 3, f"Expected >=3 pinned ring slots, got {r_unit._pin_ring_size}"

    # Upload 6 frames with alternating & growing shapes; verify every slot has a recorded CUDA Event
    for step_i, (h_s, w_s) in enumerate([(128, 126), (128, 128), (128, 130), (140, 144), (128, 126), (160, 162)]):
        arr_s = np.full((h_s, w_s), (step_i * 37 + 19) % 256, dtype=np.uint8)
        t_dev = r_unit._pinned_upload_flat("_pin_y_flat", arr_s)
        assert tuple(t_dev.shape) == (h_s, w_s)
        assert int(t_dev.cpu().numpy().min()) == int(arr_s[0, 0])
        assert int(t_dev.cpu().numpy().max()) == int(arr_s[0, 0])
    ring_state = r_unit._pin_rings["_pin_y_flat"]
    assert all(slot[0] is not None and slot[1] is not None for slot in ring_state[1]), (
        "All ring slots must hold allocated pinned buffers and CUDA events"
    )

    # 2) Synthesize high-contrast 1920x1080 @ 60fps (75 frames) H.264 yuv420p video
    # Sharp diagonal/vertical color bars + moving marker make any stride shear or DMA tear jump to MAE > 20
    with tempfile.TemporaryDirectory(prefix="autofancam_gpu_async_") as tmp_dir:
        tmp = Path(tmp_dir)
        src_mp4 = tmp / "synth_1080p60.mp4"
        src_w, src_h, src_fps, n_frames = 1920, 1080, 60.0, 75

        enc_cmd = [
            ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{src_w}x{src_h}",
            "-r",
            f"{src_fps:.3f}",
            "-i",
            "-",
            "-vf",
            "scale=out_color_matrix=smpte170m:out_range=tv",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-color_primaries",
            "smpte170m",
            "-color_trc",
            "smpte170m",
            "-colorspace",
            "smpte170m",
            "-color_range",
            "tv",
            str(src_mp4),
        ]
        # Prebuild base high-frequency pattern (vertical stripes + horizontal color blocks)
        xs = np.arange(src_w, dtype=np.int32)[None, :]
        ys = np.arange(src_h, dtype=np.int32)[:, None]
        base = np.zeros((src_h, src_w, 3), dtype=np.uint8)
        base[:, :, 0] = (((xs // 48) % 2) * 180 + 35).astype(np.uint8)
        base[:, :, 1] = (((ys // 60) % 2) * 170 + 40).astype(np.uint8)
        base[:, :, 2] = ((((xs + ys) // 96) % 2) * 190 + 30).astype(np.uint8)

        proc_in = subprocess.Popen(
            enc_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert proc_in.stdin is not None
        for i in range(n_frames):
            fr = np.roll(base, shift=i * 11, axis=1)
            # Draw moving high-contrast block & horizontal bar so cross-frame overwrite is obvious
            bx = 520 + int(340 * math.sin(2.0 * math.pi * i / float(n_frames)))
            by = 220 + int(180 * math.cos(2.0 * math.pi * i / float(n_frames)))
            cv2.rectangle(fr, (bx, by), (bx + 220, by + 320), (245, 220, 40), -1)
            cv2.rectangle(fr, (bx + 40, by + 60), (bx + 180, by + 260), (30, 40, 235), -1)
            cv2.putText(
                fr,
                f"F{i:03d}",
                (bx + 30, by + 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                2.2,
                (250, 250, 250),
                5,
                cv2.LINE_AA,
            )
            proc_in.stdin.write(np.ascontiguousarray(fr).tobytes())
        proc_in.stdin.close()
        rc_in = proc_in.wait()
        assert rc_in == 0, f"Synthetic video creation failed (rc={rc_in})"

        meta = VideoReader.probe(src_mp4)
        # Moving trajectory deliberately induces rw +- 2px ROI width transitions
        tr_frames = []
        for i in range(n_frames + 2):
            pts = i / src_fps
            cx = src_w * 0.5 + 140.0 * math.sin(2.0 * math.pi * i / 40.0)
            cy = src_h * 0.5 + 30.0 * math.cos(2.0 * math.pi * i / 40.0)
            tr_frames.append(
                TrackFrame(
                    frame_index=i,
                    pts=pts,
                    raw_center=(cx, cy),
                    smoothed_center=(cx, cy),
                    bbox=(cx - 120.0, cy - 220.0, cx + 120.0, cy + 220.0),
                    state="locked_body",
                    confidence=0.95,
                    face_similarity=0.0,
                    body_similarity=0.95,
                )
            )
        tr_move = TrackResult(video_meta=meta, frames=tr_frames, warnings=[], config=TrackerConfig())

        # Confirm ROI width genuinely fluctuates (rw +- 2px) during this trajectory
        tp_916 = TransformParams(output_width=720, output_height=1280, zoom=1.05)
        r_chk = GPUFrameRenderer(tp_916, ColorGradeParams(), None, color_meta=meta.color)
        roi_widths = set()
        for tf in tr_frames[:n_frames]:
            mat, _ = compute_clamped_affine(src_w, src_h, tf.smoothed_center, tp_916)
            box = r_chk._compute_roi_aabb(mat, src_w, src_h, align_even=True)
            assert box is not None, "Expected active ROI box for 16:9 -> 9:16 crop"
            roi_widths.add(box[2] - box[0])
        assert len(roi_widths) >= 2, f"Expected dynamic ROI width jitter >=2 widths, got {roi_widths}"

        def _decode_subset(video_file: Path, indices: set[int]) -> dict[int, np.ndarray]:
            out_map: dict[int, np.ndarray] = {}
            with av.open(str(video_file)) as c:
                st = c.streams.video[0]
                for idx, fr in enumerate(c.decode(st)):
                    if idx in indices:
                        out_map[idx] = fr.to_ndarray(format="bgr24")
            return out_map

        def _assert_parity(label: str, gpu_mp4: Path, cpu_mp4: Path, indices: set[int]) -> tuple[float, float]:
            g_map = _decode_subset(gpu_mp4, indices)
            c_map = _decode_subset(cpu_mp4, indices)
            assert len(g_map) == len(indices) and len(c_map) == len(indices), (
                f"{label}: decoded frame count mismatch gpu={len(g_map)} cpu={len(c_map)}"
            )
            worst_mae = 0.0
            worst_out_pct = 0.0
            for idx in sorted(indices):
                diff = np.abs(g_map[idx].astype(np.float32) - c_map[idx].astype(np.float32))
                mae = float(diff.mean())
                out_pct = float((diff.max(axis=2) > 25.0).mean() * 100.0)
                worst_mae = max(worst_mae, mae)
                worst_out_pct = max(worst_out_pct, out_pct)
                assert mae <= 6.5 and out_pct <= 4.0, (
                    f"{label} frame {idx} corrupted: MAE={mae:.2f} (>6.5) or >25px={out_pct:.2f}% (>4.0%)"
                )
            return worst_mae, worst_out_pct

        exporter = VideoExporter(ffmpeg_path=ffmpeg_path)
        check_ids = {0, 12, 24, 36, 48, 60, 70}
        cfg_gpu = ExportConfig(
            codec=ExportCodec.H264_8BIT,
            rate_control=RateControlMode.CONSTANT_QUALITY,
            cq_value=18,
            use_gpu_pipeline=True,
            use_hw_decode=True,
            verbose=False,
        )
        cfg_cpu = ExportConfig(
            codec=ExportCodec.H264_8BIT,
            rate_control=RateControlMode.CONSTANT_QUALITY,
            cq_value=18,
            use_gpu_pipeline=False,
            use_hw_decode=False,
            verbose=False,
        )

        # Case A: Moving ROI (rw +- 2px) FP16 NV12 fast path vs CPU
        g_roi = tmp / "gpu_roi_fp16.mp4"
        c_roi = tmp / "cpu_roi.mp4"
        exporter.export(src_mp4, g_roi, tr_move, tp_916, ColorGradeParams(), None, cfg_gpu)
        exporter.export(src_mp4, c_roi, tr_move, tp_916, ColorGradeParams(), None, cfg_cpu)
        mae_a, out_a = _assert_parity("ROI-FP16-NV12", g_roi, c_roi, check_ids)

        # Case B: Full-frame 16:9 -> 16:9 (roi_box=None -> _pinned_upload path) vs CPU
        tp_full = TransformParams(output_width=1920, output_height=1080, zoom=1.0)
        g_full = tmp / "gpu_full_169.mp4"
        c_full = tmp / "cpu_full_169.mp4"
        exporter.export(src_mp4, g_full, tr_move, tp_full, ColorGradeParams(), None, cfg_gpu)
        exporter.export(src_mp4, c_full, tr_move, tp_full, ColorGradeParams(), None, cfg_cpu)
        mae_b, out_b = _assert_parity("FullFrame-NoROI", g_full, c_full, check_ids)

        # Case C: FP32 / GTX 1660 SUPER path (use_fp16_lut=False + active 33^3 LUT + moving ROI) vs CPU
        grade_nonid = ColorGradeParams(exposure=0.15, contrast=12.0, saturation=15.0)
        g_fp32 = tmp / "gpu_roi_fp32_lut.mp4"
        c_fp32 = tmp / "cpu_roi_lut.mp4"
        with patch("core.exporter.safe_fp16_available", return_value=(False, "GTX 1660 SUPER mock")):
            exporter.export(src_mp4, g_fp32, tr_move, tp_916, grade_nonid, None, cfg_gpu)
        exporter.export(src_mp4, c_fp32, tr_move, tp_916, grade_nonid, None, cfg_cpu)
        mae_c, out_c = _assert_parity("ROI-FP32-LUT", g_fp32, c_fp32, check_ids)

    print(
        f"    OK [GPU Async Export]: 75f parity passed | "
        f"ROI-FP16(widths={sorted(roi_widths)}, max_MAE={mae_a:.2f}, >25px={out_a:.2f}%) | "
        f"FullFrame(max_MAE={mae_b:.2f}, >25px={out_b:.2f}%) | "
        f"ROI-FP32-LUT(max_MAE={mae_c:.2f}, >25px={out_c:.2f}%).",
        flush=True,
    )


def run_v310_tests() -> None:
    """Offline verification suite for v3.1.0:
    1. Preview A/V sync, low-latency audio buffer & instant Pause reset().
    2. Anti-arm-sway anchor (with & without face_bbox) + overhead-arm anti-breathing.
    3. Display-matrix rotate=90/270 full-pipeline parity + Vertical Stabilize Mode + UI/i18n.
    """
    import collections
    import json
    import os
    import subprocess
    import tempfile

    from core.paths import safe_cuda_available, subprocess_no_window_kwargs
    from core.preview_player import (
        PlaybackClock,
        PreviewAudioPlayer,
        PreviewVideoStream,
        generate_preview_proxy,
    )
    from core.tracker import TrackFrame, TrackResult, TrackerConfig, _tracking_anchor
    from core.transform import (
        ANCHOR_SMART_CORE,
        STABILIZATION_LOCKED,
        VERTICAL_STABILIZE_DEFAULT_ZOOM,
        TrajectoryStabilizationConfig,
        TransformParams,
        apply_stabilization_to_track,
        compute_clamped_affine,
        is_vertical_source,
        solve_auto_zoom_curve,
        solve_stabilized_trajectory,
        transform_frame,
    )
    from core.video_io import FFmpegProxyReader, VideoFrameData, VideoMetadata, VideoReader
    from ui.i18n import (
        LANG_EN,
        LANG_JA,
        LANG_KO,
        LANG_ZH_TW,
        STRINGS,
        TOOLTIPS,
        tr,
    )
    from ui.preset_io import StudioPreset
    from ui.undo_manager import StudioUndoManager

    print("\n[v3.1.0 Test 1] Preview audio instant silence, master clock & offset A/V sync...", flush=True)
    # 1a) Low-latency buffer <= 100ms and instant reset() stop order
    assert PreviewAudioPlayer.SINK_BUFFER_MS <= 100, (
        f"Expected audio sink buffer <= 100ms, got {PreviewAudioPlayer.SINK_BUFFER_MS}ms"
    )
    assert PreviewAudioPlayer.SINK_BUFFER_BYTES % 4 == 0

    calls: list[tuple[str, object]] = []

    class _MockSink:
        def setVolume(self, v: float) -> None:
            calls.append(("setVolume", float(v)))

        def reset(self) -> None:
            calls.append(("reset", None))

        def suspend(self) -> None:
            calls.append(("suspend", None))

        def stop(self) -> None:
            calls.append(("stop", None))

        def deleteLater(self) -> None:
            calls.append(("deleteLater", None))

    ap = PreviewAudioPlayer()
    ap._sink = _MockSink()
    ap._active = True
    ap.stop()
    assert not ap.is_active
    call_names = [c[0] for c in calls]
    assert call_names == ["setVolume", "reset", "suspend"], (
        f"Expected persistent-sink silence+reset+suspend stop sequence, got {calls}"
    )
    assert calls[0][1] == 0.0, f"Expected volume muted to 0.0 before reset, got {calls[0]}"
    assert ap._sink is not None, "stop() must retain persistent QAudioSink for instant replay"

    # Full shutdown via close() must silence, reset, stop, and deleteLater the sink
    calls.clear()
    ap.close()
    assert ap._sink is None
    close_names = [c[0] for c in calls]
    assert close_names[-4:] == ["setVolume", "reset", "stop", "deleteLater"], (
        f"Expected close() to dispose persistent sink cleanly, got {calls}"
    )

    # 1a-2) PySide6 6.7+ QtAudio.State != QAudio.State enum compatibility & output latency compensation
    from enum import Enum as _Enum

    class _FakeQtAudioState(_Enum):
        ActiveState = 0
        SuspendedState = 1
        StoppedState = 2
        IdleState = 3

    class _MockClockSink(_MockSink):
        def __init__(self, st, proc_us: int) -> None:
            self._st = st
            self._proc_us = proc_us

        def state(self):
            return self._st

        def processedUSecs(self) -> int:
            return self._proc_us

    ap._sink = _MockClockSink(_FakeQtAudioState.ActiveState, 500_000)
    ap._active = True
    el_active = ap.elapsed_sec()
    expected_el = 0.500 - PreviewAudioPlayer.OUTPUT_LATENCY_SEC
    assert el_active is not None and abs(el_active - expected_el) < 1e-6, (
        f"Expected latency-compensated elapsed_sec={expected_el}, got {el_active}"
    )
    # Early tick (< OUTPUT_LATENCY_SEC) still locks PlaybackClock as audio master without racing ahead
    ap._sink = _MockClockSink(_FakeQtAudioState.ActiveState, 10_000)
    el_early = ap.elapsed_sec()
    assert el_early is not None and 0.0 < el_early <= 1e-4, f"Unexpected early elapsed_sec: {el_early}"
    ap._sink = _MockClockSink(_FakeQtAudioState.StoppedState, 500_000)
    assert ap.elapsed_sec() is None, "StoppedState must return None"
    # Verify non-blocking async_cleanup stop path
    calls.clear()
    ap._sink = _MockClockSink(_FakeQtAudioState.ActiveState, 500_000)
    ap._active = True
    ap.stop(async_cleanup=True)
    assert not ap.is_active and [c[0] for c in calls] == ["setVolume", "reset", "suspend"]

    # 1b) Audio Pending master clock discipline (wall clock must not race ahead during WASAPI startup)
    fake_now = [10.0]
    clk = PlaybackClock(wall_clock_fn=lambda: fake_now[0])
    clk.start(2.0, expect_audio=True, audio_startup_timeout=0.25)
    for dt in (0.02, 0.05, 0.08):
        fake_now[0] = 10.0 + dt
        clk.update_audio_elapsed(None)
        assert abs(clk.current_pts() - 2.0) < 1e-6, (
            f"Clock raced ahead while audio pending: pts={clk.current_pts()}"
        )
    # First audio tick arrives at 0.010s -> locks strictly to Audio Clock
    fake_now[0] = 10.09
    clk.update_audio_elapsed(0.010)
    assert clk.is_audio_master
    assert abs(clk.current_pts() - 2.010) < 1e-6
    # Simulated 35ms slow LUT render: frame queue drops stale frames to catch up without drift
    fake_now[0] = 10.125
    clk.update_audio_elapsed(0.100)
    now_pts = clk.current_pts()
    assert abs(now_pts - 2.100) <= 0.013
    q = collections.deque(
        [VideoFrameData(index=i, pts=2.0 + i / 60.0, dts=None, bgr=None) for i in range(15)]
    )
    picked, dropped = PlaybackClock.select_frame_from_queue(q, fps=60.0, now_pts=now_pts)
    assert picked is not None and dropped >= 4 and abs(picked.pts - now_pts) < 0.025, (
        f"Expected catch-up frame drop, got picked={picked}, dropped={dropped}, now={now_pts}"
    )

    # 1c) Real FFmpeg clip with 0.25s video/audio start_time offset: orig vs 720p proxy vs audio seek parity
    ff = find_ffmpeg()
    assert ff is not None, "FFmpeg required for v3.1.0 tests"
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        base_av = td_path / "av_base.mp4"
        subprocess.run(
            [
                ff, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i",
                "color=c=black:s=320x180:r=60:d=5,drawbox=x=0:y=0:w=320:h=180:color=white:t=fill:enable='gte(t,3.0)'",
                "-f", "lavfi", "-i",
                "sine=frequency=1000:duration=5:sample_rate=48000,volume=0:enable='lt(t,3.0)'",
                "-c:v", "libx264", "-g", "60", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k",
                str(base_av),
            ],
            check=True,
            **subprocess_no_window_kwargs(),
        )
        off_av = td_path / "av_offset.mp4"
        subprocess.run(
            [
                ff, "-y", "-hide_banner", "-loglevel", "error",
                "-itsoffset", "0.25", "-i", str(base_av), "-i", str(base_av),
                "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
                str(off_av),
            ],
            check=True,
            **subprocess_no_window_kwargs(),
        )
        off_meta = VideoReader.probe(off_av)
        assert abs(off_meta.video_start_time - 0.25) < 0.03, (
            f"Expected video_start_time~0.25s, got {off_meta.video_start_time}"
        )
        assert abs(off_meta.audio_start_time) < 0.05, (
            f"Expected audio_start_time~0.0s, got {off_meta.audio_start_time}"
        )
        proxy_mp4 = generate_preview_proxy(
            off_av, off_meta, output_path=td_path / "proxy_off.mp4", proxy_max_dim=320, prefer_nvenc=False
        )

        def _first_white_pts(stream_path: str, start_t: float, start_offset: float) -> float:
            st = PreviewVideoStream(
                stream_path,
                off_meta,
                start_time=start_t,
                proxy_max_dim=320,
                use_hw_decode=False,
                source_start_offset=start_offset,
            )
            cmd = st._build_ffmpeg_cmd(ff, "ffmpeg_cpu")
            raw = subprocess.check_output(cmd, **subprocess_no_window_kwargs())
            fb = st.proxy_size[0] * st.proxy_size[1] * 3
            n_fr = len(raw) // fb
            for k in range(n_fr):
                arr = np.frombuffer(raw[k * fb : (k + 1) * fb], dtype=np.uint8)
                if float(arr.mean()) > 128.0:
                    return st._pts_for_offset(k)
            raise AssertionError(f"White flash not found in {stream_path} from {start_t}s")

        for start_t in (0.0, 2.5):
            pts_orig = _first_white_pts(str(off_av), start_t, 0.0)
            pts_proxy = _first_white_pts(str(proxy_mp4), start_t, off_meta.video_start_time)
            assert abs(pts_orig - 3.25) < 0.04, f"orig white PTS off at start={start_t}: {pts_orig}"
            assert abs(pts_proxy - pts_orig) < 0.035, (
                f"proxy vs orig PTS mismatch at start={start_t}: proxy={pts_proxy}, orig={pts_orig}"
            )
            acmd = PreviewAudioPlayer.build_ffmpeg_audio_cmd(ff, str(off_av), start_t)
            raw_a = subprocess.check_output(acmd, **subprocess_no_window_kwargs())
            pcm = np.frombuffer(raw_a, dtype=np.int16).reshape(-1, 2)
            nz = np.flatnonzero(np.abs(pcm[:, 0]) > 500)
            assert len(nz) > 0, f"No audio beep found at start={start_t}"
            beep_t = start_t + float(nz[0]) / float(PreviewAudioPlayer.SAMPLE_RATE)
            if start_t > 0.0:
                assert abs(beep_t - 3.00) < 0.04, f"audio seek off at start={start_t}: {beep_t}"

    print("    OK [Preview Sync & Instant Pause]: buffer=80ms, reset() order, Audio Pending & orig/proxy parity passed.", flush=True)

    print("\n[v3.1.0 Test 2] Anti-arm-sway anchor (face + no-face) & overhead-arm anti-breathing...", flush=True)
    # 2a) _tracking_anchor favors locked face center when bbox expands asymmetrically
    face_box = (930.0, 240.0, 990.0, 310.0)  # fcx = 960.0
    wide_arm_box = (860.0, 200.0, 1220.0, 820.0)  # left edge anchored, right arm +160px -> bcx = 1040.0
    anc_x, _ = _tracking_anchor(wide_arm_box, face_box)
    assert abs(anc_x - 960.0) < 16.0, f"Expected face-anchored cx near 960, got {anc_x:.1f}"

    # 2b) TrackResult save/load round-trip preserves face_bbox & stays backward-compatible
    fps = 60.0
    n_fr = int(6.0 * fps)
    pts_arr = [i / fps for i in range(n_fr)]
    raw_c: list[tuple[float, float]] = []
    bboxes_wave: list[tuple[float, float, float, float]] = []
    faces_wave: list[tuple[float, float, float, float] | None] = []
    for i in range(n_fr):
        t = pts_arr[i]
        # Single-sided right-arm wave at 2.0s..2.6s: x1 stays 860, x2 shoots from 1060 to 1180 (+60% width)
        if 2.0 <= t <= 2.6:
            phase = math.sin(math.pi * (t - 2.0) / 0.6)
            x2 = 1060.0 + 120.0 * phase
        else:
            x2 = 1060.0
        bb = (860.0, 220.0, x2, 820.0)
        fb = (935.0, 250.0, 985.0, 310.0) if (i % 4 == 0) else None
        bboxes_wave.append(bb)
        faces_wave.append(fb)
        raw_c.append(_tracking_anchor(bb, fb))

    tp_916 = TransformParams(output_width=1080, output_height=1920, zoom=1.0)
    stab_cfg = TrajectoryStabilizationConfig(
        stationary_lock=True,
        deadzone_width_ratio=0.08,
        anchor_mode=ANCHOR_SMART_CORE,
        vertical_lock=True,
    )
    res_with_face = solve_stabilized_trajectory(
        raw_centers=raw_c,
        smoothed_centers=raw_c,
        bboxes=bboxes_wave,
        pts=pts_arr,
        src_w=1920,
        src_h=1080,
        params=tp_916,
        config=stab_cfg,
        fps=fps,
        face_bboxes=faces_wave,
    )
    res_no_face = solve_stabilized_trajectory(
        raw_centers=[(0.5 * (b[0] + b[2]), 520.0) for b in bboxes_wave],
        smoothed_centers=[(0.5 * (b[0] + b[2]), 520.0) for b in bboxes_wave],
        bboxes=bboxes_wave,
        pts=pts_arr,
        src_w=1920,
        src_h=1080,
        params=tp_916,
        config=stab_cfg,
        fps=fps,
        face_bboxes=None,
    )
    xs_face = np.array([c[0] for c in res_with_face.centers])
    xs_noface = np.array([c[0] for c in res_no_face.centers])
    peak_face = float(np.max(np.abs(xs_face - 960.0)))
    peak_noface = float(np.max(np.abs(xs_noface - 960.0)))
    assert peak_face < 4.0, f"Arm wave twitched camera (with face): peak={peak_face:.2f}px"
    assert peak_noface < 4.0, f"Arm wave twitched camera (no face): peak={peak_noface:.2f}px"
    assert all(s == STABILIZATION_LOCKED for s in res_with_face.states[60:-60])
    assert all(s == STABILIZATION_LOCKED for s in res_no_face.states[60:-60])

    # 2c) Genuine stage walking (constant width, moving +300px) still tracks cleanly
    walk_bb = []
    walk_c = []
    for i in range(n_fr):
        t = pts_arr[i]
        cx = 760.0 + 300.0 * max(0.0, min(1.0, (t - 1.5) / 2.5))
        walk_bb.append((cx - 100.0, 220.0, cx + 100.0, 820.0))
        walk_c.append((cx, 472.0))
    res_walk = solve_stabilized_trajectory(
        raw_centers=walk_c,
        smoothed_centers=walk_c,
        bboxes=walk_bb,
        pts=pts_arr,
        src_w=1920,
        src_h=1080,
        params=tp_916,
        config=stab_cfg,
        fps=fps,
    )
    assert abs(res_walk.centers[-1][0] - 1060.0) < 15.0, (
        f"Stage walk tracking lagged: end_x={res_walk.centers[-1][0]:.1f}"
    )

    # 2d) Overhead arm raise does not yank Vertical Lock or cause Auto Zoom breathing
    raise_bb = []
    raise_fb = []
    raise_c = []
    for i in range(n_fr):
        t = pts_arr[i]
        y1 = 80.0 if (2.0 <= t <= 3.5) else 240.0  # arms raised 160px above head for 1.5s
        bb = (860.0, y1, 1060.0, 840.0)
        fb = (935.0, 265.0, 985.0, 325.0)
        raise_bb.append(bb)
        raise_fb.append(fb)
        raise_c.append(_tracking_anchor(bb, fb))
    az_cfg = TrajectoryStabilizationConfig(
        stationary_lock=True,
        vertical_lock=True,
        auto_zoom=True,
        auto_zoom_target_height=0.65,
        auto_zoom_max_zoom=2.20,
        auto_zoom_deadzone=0.08,
        auto_zoom_damping=1.0,
    )
    res_raise = solve_stabilized_trajectory(
        raw_centers=raise_c,
        smoothed_centers=raise_c,
        bboxes=raise_bb,
        pts=pts_arr,
        src_w=1920,
        src_h=1080,
        params=tp_916,
        config=az_cfg,
        fps=fps,
        face_bboxes=raise_fb,
    )
    ys_raise = np.array([c[1] for c in res_raise.centers])
    y_drift = float(np.max(ys_raise) - np.min(ys_raise))
    assert y_drift < 8.0, f"Overhead arm raise yanked Vertical Lock: drift={y_drift:.2f}px"
    assert res_raise.zooms is not None
    z_breath = float(max(res_raise.zooms) - min(res_raise.zooms))
    assert z_breath < 0.03, f"Overhead arm raise caused Auto Zoom breathing: {z_breath:.4f}x"

    # Backward-compatible TrackResult JSON round-trip (with and without face_bbox)
    with tempfile.TemporaryDirectory() as td:
        tr_json = Path(td) / "track_face.json"
        dummy_meta = VideoMetadata(
            path="dummy.mp4", width=1920, height=1080, coded_width=1920, coded_height=1080,
            rotation=0, fps=60.0, duration=1.0, frame_count_estimate=2, time_base=1.0 / 60.0,
        )
        tr_obj = TrackResult(
            video_meta=dummy_meta,
            frames=[
                TrackFrame(0, 0.0, (960.0, 540.0), (960.0, 540.0), (860.0, 220.0, 1060.0, 820.0), "locked_face", 0.9, 0.8, 0.8, face_bbox=face_box),
                TrackFrame(1, 1.0 / 60.0, (960.0, 540.0), (960.0, 540.0), (860.0, 220.0, 1060.0, 820.0), "locked_body", 0.8, 0.0, 0.8, face_bbox=None),
            ],
            warnings=[],
            config=TrackerConfig(),
        )
        tr_obj.save(tr_json)
        reloaded = TrackResult.load(tr_json)
        assert reloaded.frames[0].face_bbox == face_box and reloaded.frames[1].face_bbox is None
        # Strip face_bbox to verify legacy JSON compatibility
        legacy_data = json.loads(tr_json.read_text(encoding="utf-8"))
        for fr_d in legacy_data["frames"]:
            fr_d.pop("face_bbox", None)
        tr_json.write_text(json.dumps(legacy_data), encoding="utf-8")
        reloaded_legacy = TrackResult.load(tr_json)
        assert reloaded_legacy.frames[0].face_bbox is None

    print(
        f"    OK [Anti-Arm-Sway]: face_peak={peak_face:.2f}px, no_face_peak={peak_noface:.2f}px, "
        f"raise_y_drift={y_drift:.2f}px, az_breath={z_breath:.4f}x.",
        flush=True,
    )

    print("\n[v3.1.0 Test 3] Display-matrix rotate=90/270 parity, Vertical Stabilize Mode & UI/i18n...", flush=True)
    # 3a) Display-matrix rotate=90/270 full-pipeline parity (VideoReader, FFmpegProxyReader, Proxy, Exporter GPU+CPU)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        base_land = td_path / "base_land.mp4"
        subprocess.run(
            [
                ff, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=duration=0.4:size=320x180:rate=30",
                "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709",
                "-color_trc", "bt709", "-color_range", "tv",
                str(base_land),
            ],
            check=True,
            **subprocess_no_window_kwargs(),
        )
        exporter = VideoExporter(ffmpeg_path=ff)
        cuda_ok, _ = safe_cuda_available()
        for dm_arg, expected_cw in ((-90, 90), (90, 270)):
            rot_mp4 = td_path / f"portrait_dm_{expected_cw}.mp4"
            subprocess.run(
                [
                    ff, "-y", "-hide_banner", "-loglevel", "error",
                    "-display_rotation:v:0", str(dm_arg), "-i", str(base_land),
                    "-c", "copy", str(rot_mp4),
                ],
                check=True,
                **subprocess_no_window_kwargs(),
            )
            rmeta = VideoReader.probe(rot_mp4)
            assert rmeta.rotation == expected_cw, f"Expected rotation={expected_cw}, got {rmeta.rotation}"
            assert (rmeta.width, rmeta.height) == (180, 320), (
                f"Expected portrait (180, 320), got ({rmeta.width}, {rmeta.height})"
            )
            assert is_vertical_source(rmeta.width, rmeta.height)

            raw_ref = subprocess.check_output(
                [
                    ff, "-hide_banner", "-loglevel", "error", "-i", str(rot_mp4),
                    "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
                ],
                **subprocess_no_window_kwargs(),
            )
            ref_bgr = np.frombuffer(raw_ref, dtype=np.uint8).reshape((320, 180, 3))

            with VideoReader(rot_mp4) as vr:
                vr_fr = vr.read_frame_at_time(0.0)
            assert vr_fr is not None and vr_fr.bgr is not None and vr_fr.bgr.shape == (320, 180, 3)
            mae_vr = float(np.mean(np.abs(vr_fr.bgr.astype(np.float32) - ref_bgr.astype(np.float32))))
            assert mae_vr < 1.0, f"VideoReader rotation MAE too high ({expected_cw}): {mae_vr:.2f}"

            with FFmpegProxyReader(rot_mp4, proxy_max_dim=320, use_hw_decode=False) as fpr:
                fpr_fr = next(fpr.iter_frames(verbose=False))
            assert fpr_fr.bgr is not None and fpr_fr.bgr.shape == (320, 180, 3)
            mae_fpr = float(np.mean(np.abs(fpr_fr.bgr.astype(np.float32) - ref_bgr.astype(np.float32))))
            assert mae_fpr < 1.0, f"FFmpegProxyReader rotation MAE too high ({expected_cw}): {mae_fpr:.2f}"

            p_proxy = generate_preview_proxy(
                rot_mp4, rmeta, output_path=td_path / f"proxy_{expected_cw}.mp4", proxy_max_dim=320, prefer_nvenc=False
            )
            p_meta = VideoReader.probe(p_proxy)
            assert (p_meta.width, p_meta.height) == (180, 320) and p_meta.rotation == 0

            # Export on both CPU and GPU (if CUDA available) and confirm upright portrait output
            tr_rot = TrackResult(
                video_meta=rmeta,
                frames=[
                    TrackFrame(i, i / 30.0, (90.0, 160.0), (90.0, 160.0), (40.0, 60.0, 140.0, 260.0), "locked_body", 0.9, 0.0, 0.9)
                    for i in range(12)
                ],
                warnings=[],
                config=TrackerConfig(),
            )
            tp_rot = TransformParams(output_width=180, output_height=320, zoom=1.0)
            out_cpu = td_path / f"exp_cpu_{expected_cw}.mp4"
            exporter.export(
                rot_mp4, out_cpu, tr_rot, tp_rot, ColorGradeParams(), None,
                ExportConfig(
                    codec=ExportCodec.H264_8BIT,
                    use_gpu_pipeline=False,
                    use_hw_decode=False,
                    copy_audio=False,
                    cq_value=14,
                    h264_cq=14,
                    verbose=False,
                ),
            )
            with VideoReader(out_cpu) as vr_c:
                c_fr = vr_c.read_frame_at_time(0.0)
            assert c_fr is not None and c_fr.bgr is not None and c_fr.bgr.shape == (320, 180, 3)
            mae_cpu_exp = float(np.mean(np.abs(c_fr.bgr.astype(np.float32) - ref_bgr.astype(np.float32))))
            mae_cpu_flip = float(
                np.mean(np.abs(cv2.rotate(c_fr.bgr, cv2.ROTATE_180).astype(np.float32) - ref_bgr.astype(np.float32)))
            )
            assert mae_cpu_exp < 14.0 and mae_cpu_exp < mae_cpu_flip * 0.25, (
                f"CPU rotated export mismatch ({expected_cw}): MAE={mae_cpu_exp:.2f}, flip={mae_cpu_flip:.2f}"
            )

            if cuda_ok:
                out_gpu = td_path / f"exp_gpu_{expected_cw}.mp4"
                exporter.export(
                    rot_mp4, out_gpu, tr_rot, tp_rot, ColorGradeParams(), None,
                    ExportConfig(
                        codec=ExportCodec.H264_8BIT,
                        use_gpu_pipeline=True,
                        use_hw_decode=True,
                        copy_audio=False,
                        cq_value=14,
                        h264_cq=14,
                        verbose=False,
                    ),
                )
                with VideoReader(out_gpu) as vr_g:
                    g_fr = vr_g.read_frame_at_time(0.0)
                assert g_fr is not None and g_fr.bgr is not None and g_fr.bgr.shape == (320, 180, 3)
                mae_gpu_exp = float(np.mean(np.abs(g_fr.bgr.astype(np.float32) - ref_bgr.astype(np.float32))))
                mae_gpu_cpu = float(np.mean(np.abs(g_fr.bgr.astype(np.float32) - c_fr.bgr.astype(np.float32))))
                assert mae_gpu_exp < 12.0 and mae_gpu_cpu < 10.0, (
                    f"GPU rotated export mismatch ({expected_cw}): vs_ref={mae_gpu_exp:.2f}, vs_cpu={mae_gpu_cpu:.2f}"
                )

    # 3b) Vertical Stabilize Mode dual-axis shake reduction & zero black borders
    n_v = 300  # 5s @ 60fps
    pts_v = [i / 60.0 for i in range(n_v)]
    rng = np.random.default_rng(42)
    raw_v: list[tuple[float, float]] = []
    bb_v: list[tuple[float, float, float, float]] = []
    fb_v: list[tuple[float, float, float, float]] = []
    shake_x_list: list[float] = []
    shake_y_list: list[float] = []
    for i in range(n_v):
        t = pts_v[i]
        # Slow genuine camera drift + 3-6 Hz handheld telephoto tremor (±18px)
        base_x = 540.0 + 35.0 * math.sin(2.0 * math.pi * 0.15 * t)
        base_y = 920.0 + 30.0 * math.cos(2.0 * math.pi * 0.12 * t)
        sx = 14.0 * math.sin(2.0 * math.pi * 4.2 * t) + float(rng.normal(0.0, 4.0))
        sy = 14.0 * math.cos(2.0 * math.pi * 5.1 * t) + float(rng.normal(0.0, 4.0))
        shake_x_list.append(sx)
        shake_y_list.append(sy)
        cx = base_x + sx
        cy = base_y + sy
        bb_v.append((cx - 180.0, cy - 420.0, cx + 180.0, cy + 520.0))
        fb_v.append((cx - 55.0, cy - 340.0, cx + 55.0, cy - 210.0))
        raw_v.append((cx, cy))

    tp_vstab = TransformParams(output_width=1080, output_height=1920, zoom=VERTICAL_STABILIZE_DEFAULT_ZOOM)
    cfg_vstab = TrajectoryStabilizationConfig(vertical_stabilize=True, deadzone_width_ratio=0.08)
    res_vstab = solve_stabilized_trajectory(
        raw_centers=raw_v,
        smoothed_centers=raw_v,
        bboxes=bb_v,
        pts=pts_v,
        src_w=1080,
        src_h=1920,
        params=tp_vstab,
        config=cfg_vstab,
        fps=60.0,
        face_bboxes=fb_v,
    )
    raw_dx = np.diff([c[0] for c in raw_v])
    raw_dy = np.diff([c[1] for c in raw_v])
    stab_dx = np.diff([c[0] for c in res_vstab.centers])
    stab_dy = np.diff([c[1] for c in res_vstab.centers])
    red_x = 1.0 - float(np.std(stab_dx)) / max(1e-6, float(np.std(raw_dx)))
    red_y = 1.0 - float(np.std(stab_dy)) / max(1e-6, float(np.std(raw_dy)))
    assert red_x > 0.75 and red_y > 0.75, (
        f"Vertical stabilize shake reduction insufficient: X={red_x*100:.1f}%, Y={red_y*100:.1f}%"
    )
    # Zero-black-border verification across all frames
    bright_portrait = np.full((1920, 1080, 3), 200, dtype=np.uint8)
    for idx in (0, 75, 150, 225, 299):
        out_f = transform_frame(
            bright_portrait, res_vstab.centers[idx], tp_vstab, border_mode=cv2.BORDER_CONSTANT
        )
        assert int(out_f.min()) >= 190, f"Black border pixel detected at frame {idx}: min={out_f.min()}"

    # 3c) Preset JSON round-trip + Undo trajectory key + 4-language i18n parity + headless UI smoke
    preset_v = StudioPreset(vertical_stabilize_enabled=True, zoom=1.18)
    preset_rt = StudioPreset.from_dict(preset_v.to_dict())
    assert preset_rt.vertical_stabilize_enabled is True
    assert StudioPreset.from_dict({}).vertical_stabilize_enabled is False
    assert StudioUndoManager.needs_trajectory_recompute(
        {"vertical_stabilize_enabled": False}, {"vertical_stabilize_enabled": True}
    )

    en_keys = set(STRINGS[LANG_EN].keys())
    en_tips = set(TOOLTIPS[LANG_EN].keys())
    for lang_code in (LANG_ZH_TW, LANG_JA, LANG_KO):
        assert set(STRINGS[lang_code].keys()) == en_keys, f"i18n STRINGS mismatch for {lang_code}"
        assert set(TOOLTIPS[lang_code].keys()) == en_tips, f"i18n TOOLTIPS mismatch for {lang_code}"
    # Ensure standard written Traditional Chinese (no Cantonese colloquialisms) in new keys
    cantonese_banned = ("嘅", "喺", "唔", "咗", "嚟", "冇", "係", "哋", "撳")
    for k in (
        "framing.vertical_stabilize",
        "framing.vstab_hint_active",
        "framing.vstab_hint_low_zoom",
        "framing.vstab_hint_detected",
    ):
        txt = STRINGS[LANG_ZH_TW][k]
        assert not any(ch in txt for ch in cantonese_banned), f"Colloquial zh_TW in {k}: {txt}"
    tip_zh = TOOLTIPS[LANG_ZH_TW]["framing.vertical_stabilize"]
    assert not any(ch in tip_zh for ch in cantonese_banned), f"Colloquial zh_TW in tooltip: {tip_zh}"

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow(suppress_tutorial=True, suppress_model_setup=True)
    try:
        assert not win.inspector.chk_vertical_stabilize.isChecked()
        assert abs(win.inspector.sl_zoom.value() - 1.00) < 1e-4
        win.inspector.chk_vertical_stabilize.setChecked(True)
        app.processEvents()
        assert win.inspector.chk_vertical_stabilize.isChecked()
        assert abs(win.inspector.sl_zoom.value() - VERTICAL_STABILIZE_DEFAULT_ZOOM) < 1e-4, (
            f"Expected auto zoom {VERTICAL_STABILIZE_DEFAULT_ZOOM}, got {win.inspector.sl_zoom.value()}"
        )
        assert not win.inspector.chk_stationary_lock.isEnabled()
        assert not win.inspector.chk_vertical_lock.isEnabled()
        assert win.undo()
        app.processEvents()
        assert not win.inspector.chk_vertical_stabilize.isChecked()
        assert abs(win.inspector.sl_zoom.value() - 1.00) < 1e-4
        assert win.inspector.chk_stationary_lock.isEnabled()
        assert win.redo()
        app.processEvents()
        assert win.inspector.chk_vertical_stabilize.isChecked()
        assert abs(win.inspector.sl_zoom.value() - VERTICAL_STABILIZE_DEFAULT_ZOOM) < 1e-4
    finally:
        win.close()
        app.processEvents()

    print(
        f"    OK [Rotate 90/270 & Vertical Stabilize]: displaymatrix 90/270 parity verified, "
        f"dual-axis shake reduction X={red_x*100:.1f}% / Y={red_y*100:.1f}%, zero black borders, UI+Undo+i18n passed.",
        flush=True,
    )


def run_v311_tests() -> None:
    """Regression suite for Core 1 (arm-sway + face-dropout + short-gap kinematic clamp) and Core 2 (wide-stage crossing + post-crossing swap)."""
    from core.reid import BodyFeature, _l2_normalize
    from core.sampler import (
        IdentityBank,
        IdentitySampleRecord,
        PersonDetection,
    )
    from core.tracker import (
        DualLockTracker,
        OneEuroFilter1D,
        TrackerConfig,
        _TargetGeometryBaseline,
        _TrackingStateMachine,
        _TrackletManager,
        _compute_outfit_separability,
        _resolve_adaptive_proxy_max_dim,
        _tracking_anchor,
    )
    from core.transform import (
        ANCHOR_SMART_CORE,
        TrajectoryStabilizationConfig,
        TransformParams,
        solve_stabilized_trajectory,
    )

    print(
        "\n[v3.1.1] Verifying single-edge arm-wave + face-dropout hold, short-gap kinematic clamp, "
        "left-edge directional clamp, wide-stage adaptive 1280p proxy, crossing immunity, "
        "2-frame pardon & post-crossing sibling swap...",
        flush=True,
    )

    # 1) Core 1a: Single-edge arm expansion + face dropout + short-gap Stationary Lock snap suppression
    fps = 30.0
    n = 210  # 7.0s
    pts = [i / fps for i in range(n)]
    bboxes = []
    faces = []
    raw_c = []
    for i in range(n):
        t = pts[i]
        if t < 3.50:
            base_x = 1600.0
        elif t < 3.63:
            u = (t - 3.50) / 0.13
            base_x = 1600.0 + 140.0 * u
        else:
            base_x = 1740.0
        if 1.2 <= t <= 2.2:
            ext = 180.0 * math.sin(math.pi * (t - 1.2) / 1.0)
            bb = (base_x - 160.0, 500.0, base_x + 160.0 + ext, 1500.0)
            fb = None
        else:
            bb = (base_x - 160.0, 500.0, base_x + 160.0, 1500.0)
            fb = (base_x - 50.0, 550.0, base_x + 30.0, 650.0)
        bboxes.append(bb)
        faces.append(fb)
        raw_c.append(_tracking_anchor(bb, fb))

    tp = TransformParams(output_width=1440, output_height=2560, zoom=1.0)
    scfg = TrajectoryStabilizationConfig(
        stationary_lock=True,
        deadzone_width_ratio=0.08,
        anchor_mode=ANCHOR_SMART_CORE,
        vertical_lock=True,
    )
    sol = solve_stabilized_trajectory(
        raw_centers=raw_c,
        smoothed_centers=raw_c,
        bboxes=bboxes,
        pts=pts,
        src_w=3840,
        src_h=2160,
        params=tp,
        config=scfg,
        fps=fps,
        face_bboxes=faces,
    )
    xs = np.array([c[0] for c in sol.centers], dtype=np.float64)
    ddx = np.diff(np.diff(xs))
    max_ddx = float(np.max(np.abs(ddx)))
    wave_span = float(np.max(xs[30:75]) - np.min(xs[30:75]))
    assert wave_span < 6.0, f"Single-edge arm wave + face dropout twitched camera: span={wave_span:.2f}px"
    assert max_ddx < 4.5, f"Short-gap Stationary Lock produced violent snap: max_ddx={max_ddx:.2f}px/f^2"

    # 2) Core 1b: Step 5 directional safety clamp near left source edge (regression for +128px reversal bug)
    n_edge = 120
    pts_e = [i / 60.0 for i in range(n_edge)]
    bb_e = []
    raw_e = []
    for i in range(n_edge):
        cx = 750.0 - 580.0 * (i / float(n_edge - 1))
        bb_e.append((max(0.0, cx - 250.0), 300.0, cx + 250.0, 2100.0))
        raw_e.append((cx, 1100.0))
    sol_e = solve_stabilized_trajectory(
        raw_centers=raw_e,
        smoothed_centers=raw_e,
        bboxes=bb_e,
        pts=pts_e,
        src_w=3840,
        src_h=2160,
        params=tp,
        config=scfg,
        fps=60.0,
    )
    xs_e = np.array([c[0] for c in sol_e.centers], dtype=np.float64)
    max_pos_jump = float(np.max(np.diff(xs_e)))
    assert max_pos_jump < 5.0, f"Directional safety clamp reversed rightward near left edge: +{max_pos_jump:.2f}px"

    # 3) Core 1c: One-Euro beta soft-damping caps cutoff under extreme velocity spike
    oe = OneEuroFilter1D(min_cutoff=0.30, beta=0.005, d_cutoff=1.0)
    oe.filter(1000.0, 0.0)
    oe.filter(2500.0, 1.0 / 60.0)
    assert oe.last_cutoff <= 1.55, f"One-Euro cutoff exploded instead of soft-capping: {oe.last_cutoff:.3f}Hz"

    # 4) Core 2a: Adaptive proxy resolution & outfit separability
    wide_bank = IdentityBank()
    wide_bank.samples = [
        IdentitySampleRecord(0.5, (1000.0, 600.0, 1380.0, 1600.0), "auto", True, True, (1120.0, 640.0, 1200.0, 750.0)),
        IdentitySampleRecord(5.0, (1200.0, 600.0, 1580.0, 1600.0), "auto", True, True, (1320.0, 640.0, 1402.0, 752.0)),
    ]
    up_dim, up_reason = _resolve_adaptive_proxy_max_dim(TrackerConfig(proxy_max_dim=720), wide_bank, 3840, 2160)
    assert up_dim == 1280 and up_reason is not None, f"Expected 720->1280 upgrade for wide 4K, got {up_dim}"

    close_bank = IdentityBank()
    close_bank.samples = [
        IdentitySampleRecord(0.5, (1200.0, 100.0, 2200.0, 2140.0), "auto", True, True, (1550.0, 220.0, 1800.0, 560.0)),
    ]
    keep_dim, _ = _resolve_adaptive_proxy_max_dim(TrackerConfig(proxy_max_dim=720), close_bank, 3840, 2160)
    assert keep_dim == 720, f"Expected close-up to stay 720, got {keep_dim}"

    def _u(seed: int, dim: int = 32) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return _l2_normalize(rng.normal(size=dim).astype(np.float32))

    uni_bank = IdentityBank()
    c_base = _u(10, 16)
    uni_bank.color_descriptors = [c_base]
    uni_bank.negative_color_descriptors = [_l2_normalize(0.80 * c_base + 0.20 * _u(11, 16))]
    sep_u, dw_u, cw_u = _compute_outfit_separability(uni_bank)
    assert sep_u < 0.35 and dw_u > 0.70 and cw_u < 0.30, f"Uniform separability wrong: {sep_u}, {dw_u}, {cw_u}"

    # 5) Core 2b: Wide-stage crossing immunity + Post-Crossing Sibling Swap + 2-frame pardon
    target_f = _u(201, 64)
    impostor_f = _u(202, 64)
    same_body = BodyFeature(deep_embedding=_u(203, 64), color_descriptor=_u(204, 16))
    bank2 = IdentityBank()
    bank2.face_embeddings = [target_f]
    bank2.negative_face_embeddings = [impostor_f]
    bank2.body_embeddings = [same_body.deep_embedding]
    bank2.color_descriptors = [same_body.color_descriptor]
    bank2.negative_body_embeddings = [same_body.deep_embedding]
    bank2.negative_color_descriptors = [same_body.color_descriptor]

    class _StubDet:
        device_summary = "cpu"

    class _StubReID:
        device_summary = "cpu"

    class _MapFaceExt:
        def __init__(self, fn):
            self._fn = fn

        def extract_in_person_crops_batch(self, frame_bgr, person_bboxes, **_kw):
            return [self._fn(pb) for pb in person_bboxes]

    src_w, src_h = 3840, 2160
    proxy_bgr = np.full((720, 1280, 3), 90, dtype=np.uint8)
    sx, sy = src_w / 1280.0, src_h / 720.0
    box_a = (1200.0, 600.0, 1560.0, 1600.0)
    box_b_overlap = (1320.0, 600.0, 1680.0, 1600.0)
    p_a = (box_a[0] / sx, box_a[1] / sy, box_a[2] / sx, box_a[3] / sy)
    p_bo = (box_b_overlap[0] / sx, box_b_overlap[1] / sy, box_b_overlap[2] / sx, box_b_overlap[3] / sy)
    gb2 = _TargetGeometryBaseline()
    gb2.seed_from_boxes([box_a], src_w, src_h)

    tm = _TrackletManager(max_age_sec=1.5)
    f_dets_ov = [
        PersonDetection(0, box_a, 0.9, 360000.0),
        PersonDetection(1, box_b_overlap, 0.9, 360000.0),
    ]
    p_dets_ov = [
        PersonDetection(0, p_a, 0.9, 40000.0),
        PersonDetection(1, p_bo, 0.9, 40000.0),
    ]
    tids = tm.update(f_dets_ov, 1.0, src_w, src_h, body_feats=[same_body, same_body])
    tm.tracklets[tids[0]].is_target_confirmed = True
    sm = _TrackingStateMachine()

    def _noisy_cross_face(pb):
        fbox = (pb[0] + 30.0, pb[1] + 20.0, pb[0] + 58.0, pb[1] + 56.0)
        return (_l2_normalize(0.55 * impostor_f + 0.20 * target_f + 0.81 * _u(209, 64)), fbox, True)

    tr_cross = DualLockTracker(
        config=TrackerConfig(verbose=False),
        detector=_StubDet(),  # type: ignore[arg-type]
        reid_extractor=_StubReID(),  # type: ignore[arg-type]
        face_extractor=_MapFaceExt(_noisy_cross_face),  # type: ignore[arg-type]
        enable_face=True,
    )
    b_idx, _, _, _, b_st, _ = tr_cross._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_dets_ov,
        full_dets=f_dets_ov,
        det_tids=tids,
        tracklets=tm.tracklets,
        active_target_tid=tids[0],
        identity_bank=bank2,
        last_confident_bbox=box_a,
        last_confident_pts=0.93,
        current_pts=1.0,
        src_w=src_w,
        src_h=src_h,
        body_feats=[same_body, same_body],
        force_face_check=True,
        geom_baseline=gb2,
        has_causal_lock=True,
        state_machine=sm,
    )
    assert b_idx == 0 and tm.tracklets[tids[0]].is_target_confirmed and not tm.tracklets[tids[0]].is_impostor_confirmed, (
        f"Crossing overlap wrongly revoked/killed active target: idx={b_idx}, st={b_st}"
    )

    sm.crossing_sibling_tids = {tids[0], tids[1]}
    sm.post_crossing_verify_until = 2.0
    box_sep_target = (900.0, 600.0, 1260.0, 1600.0)
    box_sep_imp = (1750.0, 600.0, 2110.0, 1600.0)
    p_sep_t = (box_sep_target[0] / sx, box_sep_target[1] / sy, box_sep_target[2] / sx, box_sep_target[3] / sy)
    p_sep_i = (box_sep_imp[0] / sx, box_sep_imp[1] / sy, box_sep_imp[2] / sx, box_sep_imp[3] / sy)
    f_dets_sep = [
        PersonDetection(0, box_sep_target, 0.9, 360000.0),
        PersonDetection(1, box_sep_imp, 0.9, 360000.0),
    ]
    p_dets_sep = [
        PersonDetection(0, p_sep_t, 0.9, 40000.0),
        PersonDetection(1, p_sep_i, 0.9, 40000.0),
    ]
    tm.tracklets[tids[0]].bbox = box_sep_target
    tm.tracklets[tids[1]].bbox = box_sep_imp
    tm.tracklets[tids[1]].is_target_confirmed = True

    def _swap_face(pb):
        fbox = (pb[0] + 30.0, pb[1] + 20.0, pb[0] + 58.0, pb[1] + 56.0)
        if pb[0] < 450.0:
            return (_l2_normalize(0.60 * target_f + 0.80 * _u(211, 64)), fbox, True)
        return (_l2_normalize(0.60 * impostor_f + 0.80 * _u(212, 64)), fbox, True)

    tr_swap = DualLockTracker(
        config=TrackerConfig(verbose=False),
        detector=_StubDet(),  # type: ignore[arg-type]
        reid_extractor=_StubReID(),  # type: ignore[arg-type]
        face_extractor=_MapFaceExt(_swap_face),  # type: ignore[arg-type]
        enable_face=True,
    )
    sw_idx, _, _, _, sw_st, _ = tr_swap._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_dets_sep,
        full_dets=f_dets_sep,
        det_tids=tids,
        tracklets=tm.tracklets,
        active_target_tid=tids[1],
        identity_bank=bank2,
        last_confident_bbox=box_sep_imp,
        last_confident_pts=1.07,
        current_pts=1.14,
        src_w=src_w,
        src_h=src_h,
        body_feats=[same_body, same_body],
        force_face_check=True,
        geom_baseline=gb2,
        has_causal_lock=True,
        state_machine=sm,
    )
    assert sw_idx == 0 and sw_st == "locked_face", (
        f"Post-crossing sibling swap failed to recover true target: idx={sw_idx}, st={sw_st}"
    )

    # 6) Core 2c: 2-frame clean face pardon rescues wrongly-banned impostor tracklet
    tm_p = _TrackletManager(max_age_sec=1.5)
    tids_p = tm_p.update([PersonDetection(0, box_a, 0.9, 360000.0)], 2.0, src_w, src_h)
    tm_p.tracklets[tids_p[0]].is_impostor_confirmed = True

    def _pardon_face(pb):
        fbox = (pb[0] + 30.0, pb[1] + 20.0, pb[0] + 58.0, pb[1] + 56.0)
        return (_l2_normalize(0.43 * target_f + math.sqrt(1.0 - 0.43**2) * _u(215, 64)), fbox, True)

    tr_p = DualLockTracker(
        config=TrackerConfig(verbose=False),
        detector=_StubDet(),  # type: ignore[arg-type]
        reid_extractor=_StubReID(),  # type: ignore[arg-type]
        face_extractor=_MapFaceExt(_pardon_face),  # type: ignore[arg-type]
        enable_face=True,
    )
    p1, *_ = tr_p._score_candidates(
        proxy_bgr=proxy_bgr, proxy_dets=[p_dets_ov[0]], full_dets=[f_dets_ov[0]],
        det_tids=tids_p, tracklets=tm_p.tracklets, active_target_tid=None,
        identity_bank=bank2, last_confident_bbox=box_a, last_confident_pts=1.93,
        current_pts=2.0, src_w=src_w, src_h=src_h, body_feats=[same_body],
        force_face_check=True, geom_baseline=gb2, has_causal_lock=True,
    )
    assert p1 is None and tm_p.tracklets[tids_p[0]].pardon_face_streak == 1
    p2, _, _, _, p2_st, _ = tr_p._score_candidates(
        proxy_bgr=proxy_bgr, proxy_dets=[p_dets_ov[0]], full_dets=[f_dets_ov[0]],
        det_tids=tids_p, tracklets=tm_p.tracklets, active_target_tid=None,
        identity_bank=bank2, last_confident_bbox=box_a, last_confident_pts=1.93,
        current_pts=2.07, src_w=src_w, src_h=src_h, body_feats=[same_body],
        force_face_check=True, geom_baseline=gb2, has_causal_lock=True,
    )
    assert p2 == 0 and p2_st == "locked_face" and not tm_p.tracklets[tids_p[0]].is_impostor_confirmed, (
        f"2-frame pardon failed: idx={p2}, st={p2_st}"
    )

    # 7) Core 2d: Pending impostor yellow-alert (consecutive_impostor_hits == 1) forces immediate next-step recheck
    sm_idle = _TrackingStateMachine()
    tm_y = _TrackletManager(max_age_sec=1.5)
    tids_y = tm_y.update(f_dets_sep, 5.0, src_w, src_h)
    tm_y.tracklets[tids_y[1]].is_target_confirmed = True  # Wrongly locked onto separated impostor after back-view swap
    assert not tr_swap._should_force_face_check(0, 5.0, sm_idle, tm_y.tracklets, tids_y[1]), (
        "Healthy confirmed target with frames_since_face=0 must not force face check"
    )
    # First periodic check hits yellow alert (consecutive_impostor_hits -> 1) without revoking yet
    y1_idx, *_ = tr_swap._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_dets_sep,
        full_dets=f_dets_sep,
        det_tids=tids_y,
        tracklets=tm_y.tracklets,
        active_target_tid=tids_y[1],
        identity_bank=bank2,
        last_confident_bbox=box_sep_imp,
        last_confident_pts=4.93,
        current_pts=5.0,
        src_w=src_w,
        src_h=src_h,
        body_feats=[same_body, same_body],
        force_face_check=True,
        geom_baseline=gb2,
        has_causal_lock=True,
        state_machine=sm_idle,
    )
    assert y1_idx == 1 and tm_y.tracklets[tids_y[1]].consecutive_impostor_hits == 1, (
        f"Expected single yellow-alert strike before revoke: idx={y1_idx}, "
        f"consec={tm_y.tracklets[tids_y[1]].consecutive_impostor_hits}"
    )
    # Even after frames_since_face resets to 0, pending yellow-alert MUST force immediate recheck on next step
    force_next = tr_swap._should_force_face_check(0, 5.07, sm_idle, tm_y.tracklets, tids_y[1])
    assert force_next, "Pending impostor yellow-alert must force immediate next-step face verification"
    y2_idx, _, _, _, y2_st, _ = tr_swap._score_candidates(
        proxy_bgr=proxy_bgr,
        proxy_dets=p_dets_sep,
        full_dets=f_dets_sep,
        det_tids=tids_y,
        tracklets=tm_y.tracklets,
        active_target_tid=tids_y[1],
        identity_bank=bank2,
        last_confident_bbox=box_sep_imp,
        last_confident_pts=5.0,
        current_pts=5.07,
        src_w=src_w,
        src_h=src_h,
        body_feats=[same_body, same_body],
        force_face_check=force_next,
        geom_baseline=gb2,
        has_causal_lock=True,
        state_machine=sm_idle,
    )
    assert y2_idx == 0 and y2_st == "locked_face" and tm_y.tracklets[tids_y[1]].is_impostor_confirmed, (
        f"Pending impostor immediate recheck failed to revoke & recover true target: idx={y2_idx}, st={y2_st}"
    )

    print(
        f"    OK [v3.1.1]: wave_span={wave_span:.2f}px, max_ddx={max_ddx:.2f}px/f^2, "
        f"edge_rev={max_pos_jump:.2f}px, oe_fc={oe.last_cutoff:.2f}Hz, "
        f"adaptive_proxy=720->{up_dim}, crossing_immunity=OK, post_crossing_swap=OK, "
        f"2f_pardon=OK, pending_recheck=OK.",
        flush=True,
    )


def run_v320_tests() -> None:
    """Offline verification suite for v3.2.0:
    1. Short-GOP (-g 15 -bf 0) NVENC/CPU preview proxy & fast zero-margin scrub latency.
    2. RAM-adaptive FrameLRUCache & AsyncFrameScrubber coalescing + Zoom>1.5x proxy-during-scrub.
    3. Localized Re-Track + Smart Converge Early-Stop (plus uniform anti-false-converge guard).
    4. Two-tier Yellow/Red warning severity (including <0.8s impostor_veto refinement) & Red-only jump.
    5. 'Not Target / Exclude' session exclusion (zero IdentityBank mutation, missing-target coast -> reacquire).
    """
    import json
    import os
    import subprocess
    import tempfile
    import threading
    from unittest.mock import patch

    from core.env_check import find_ffmpeg, find_ffprobe
    from core.preview_player import (
        AsyncFrameScrubber,
        FrameLRUCache,
        compute_adaptive_frame_cache_bytes,
        generate_preview_proxy,
    )
    from core.reid import BodyFeature, _l2_normalize
    from core.sampler import IdentityBank, IdentitySampleRecord, PersonDetection
    from core.tracker import (
        DualLockTracker,
        SessionImpostorExclusions,
        TrackFrame,
        TrackResult,
        TrackerConfig,
        WarningMarker,
        classify_warning_severity,
    )
    from core.video_io import ColorMetadata, VideoFrameData, VideoMetadata, VideoReader

    print("  [v3.2.0] Running Proxy/Scrub, Smart-Converge Re-Lock, Two-Tier Warnings & Exclude tests...", flush=True)

    # 1) Short-GOP (-g 15 -bf 0) preview proxy + fast scrub accuracy & speed
    ffmpeg_path = find_ffmpeg()
    ffprobe_path = find_ffprobe()
    assert ffmpeg_path and ffprobe_path, "FFmpeg & FFprobe are required for v3.2.0 tests"

    with tempfile.TemporaryDirectory(prefix="autofancam_v320_") as tmp_dir:
        tmp = Path(tmp_dir)
        src_mp4 = tmp / "src_1080p60.mp4"
        proxy_mp4 = tmp / "proxy_720p_g15.mp4"
        sw, sh, sfps, sn = 1920, 1080, 60.0, 180
        enc_cmd = [
            ffmpeg_path, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{sw}x{sh}", "-r", f"{sfps:.2f}",
            "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "22",
            "-g", "120", "-pix_fmt", "yuv420p", str(src_mp4),
        ]
        p_in = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert p_in.stdin is not None
        base_f = np.zeros((sh, sw, 3), dtype=np.uint8)
        for fi in range(sn):
            base_f[:, :, 0] = (fi * 3) % 256
            base_f[:, :, 1] = (255 - fi) % 256
            base_f[:, :, 2] = 128
            p_in.stdin.write(base_f.tobytes())
        p_in.stdin.close()
        assert p_in.wait() == 0, "Failed to synthesize 1080p60 video"

        meta_s = VideoReader.probe(src_mp4)
        t_p0 = time.perf_counter()
        out_p = generate_preview_proxy(
            src_mp4, meta_s, output_path=proxy_mp4, proxy_max_dim=1280, prefer_nvenc=True, gop_size=15
        )
        proxy_elapsed = time.perf_counter() - t_p0
        assert out_p.is_file() and out_p.stat().st_size > 0

        # Inspect generated proxy frames via ffprobe: zero B-frames and max GOP <= 15
        probe_out = subprocess.run(
            [
                ffprobe_path, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "frame=key_frame,pict_type", "-of", "json", str(out_p),
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
        )
        frames_info = json.loads(probe_out.stdout).get("frames", [])
        assert len(frames_info) >= sn - 2, f"Expected ~{sn} proxy frames, got {len(frames_info)}"
        b_frames = [f for f in frames_info if str(f.get("pict_type", "")).upper() == "B"]
        assert len(b_frames) == 0, f"Short-GOP proxy must have 0 B-frames, found {len(b_frames)}"
        key_positions = [i for i, f in enumerate(frames_info) if int(f.get("key_frame", 0)) == 1]
        assert len(key_positions) >= 10, f"Expected frequent keyframes (g=15), got {len(key_positions)}"
        max_gop = max(
            (key_positions[i + 1] - key_positions[i] for i in range(len(key_positions) - 1)),
            default=len(frames_info),
        )
        assert max_gop <= 16, f"Expected GOP <= 15 (+1 tol), got max_gop={max_gop}"

        # Benchmark old 1.0s-back original seek vs new 0.0s-margin short-GOP proxy seek
        probe_ts = [0.6, 1.35, 2.1, 2.75, 1.05, 2.4]
        with VideoReader(src_mp4) as vr_orig:
            t_old0 = time.perf_counter()
            for ts in probe_ts:
                fd_o = vr_orig.read_frame_at_time(ts, proxy_max_dim=1280, seek_back_margin=1.0)
                assert fd_o is not None and abs(fd_o.pts - ts) <= 0.05
            old_ms = (time.perf_counter() - t_old0) * 1000.0 / len(probe_ts)

        with VideoReader(out_p) as vr_prx:
            t_new0 = time.perf_counter()
            for ts in probe_ts:
                fd_n = vr_prx.read_frame_at_time(
                    ts, proxy_max_dim=1280, seek_back_margin=0.0, allow_sequential=True
                )
                assert fd_n is not None and abs(fd_n.pts - ts) <= 0.05
            new_ms = (time.perf_counter() - t_new0) * 1000.0 / len(probe_ts)

        # 2) RAM-adaptive FrameLRUCache + AsyncFrameScrubber coalescing & proxy/hires switching
        gib = 1024 ** 3
        assert compute_adaptive_frame_cache_bytes(32 * gib) == 1024 * 1024 * 1024
        assert compute_adaptive_frame_cache_bytes(16 * gib) == 512 * 1024 * 1024
        assert compute_adaptive_frame_cache_bytes(8 * gib) == 256 * 1024 * 1024

        lru = FrameLRUCache(max_bytes=20 * 1024 * 1024)  # 20 MB cap
        sample_arr = np.zeros((720, 1280, 3), dtype=np.uint8)  # ~2.76 MB each
        for k in range(15):
            lru.put(k, k * 0.03, sample_arr.copy(), high_res=False)
        assert lru.used_bytes <= lru.max_bytes, f"LRU exceeded budget: {lru.used_bytes} > {lru.max_bytes}"
        assert lru.get(0, high_res=False) is None, "Oldest entry must be evicted"
        assert lru.get(14, high_res=False) is not None, "Newest entry must remain cached"

        delivered: list[tuple[int, int, float, tuple[int, int], bool]] = []
        done_evt = threading.Event()

        def _on_ready(gen: int, fidx: int, pts: float, bgr: np.ndarray, hi: bool) -> None:
            delivered.append((gen, fidx, pts, bgr.shape[:2], hi))
            if fidx == 149 or hi:
                done_evt.set()

        scrubber = AsyncFrameScrubber(on_frame_ready=_on_ready, normal_max_dim=1280, hires_max_dim=1920)
        try:
            scrubber.configure(str(src_mp4), proxy_path=str(out_p), proxy_enabled=True, source_start_offset=0.0)
            # Blast 50 rapid scrub seeks; coalescing must drop obsolete intermediate seeks
            for k in range(100, 150):
                scrubber.request(k, k / sfps, high_res=False)
            assert done_evt.wait(timeout=5.0), "AsyncFrameScrubber did not deliver final coalesced frame"
            assert scrubber.coalesced_count >= 20, f"Expected heavy coalescing, got {scrubber.coalesced_count}"
            assert scrubber.decode_count < 30, f"Expected far fewer decodes than 50, got {scrubber.decode_count}"
            assert delivered[-1][1] == 149 and delivered[-1][4] is False
            assert scrubber.last_used_proxy is True

            # Verify high_res=True bypasses proxy and reads 1920x1080 original
            done_evt.clear()
            scrubber.request(90, 90 / sfps, high_res=True)
            assert done_evt.wait(timeout=5.0), "AsyncFrameScrubber did not deliver high-res frame"
            assert delivered[-1][1] == 90 and delivered[-1][4] is True
            assert delivered[-1][3] == (1080, 1920), f"Expected 1080x1920 hi-res, got {delivered[-1][3]}"
            assert scrubber.last_used_proxy is False
        finally:
            scrubber.close()

        # 3) Localized Re-Track + Smart Converge Early-Stop (plus uniform anti-false-converge guard)
        target_face = _l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        imp_face = _l2_normalize(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
        target_deep = _l2_normalize(np.array([1.0, 0.1, 0.0, 0.0], dtype=np.float32))
        imp_deep = _l2_normalize(np.array([0.0, 0.1, 1.0, 0.0], dtype=np.float32))
        uniform_col = _l2_normalize(np.array([0.6, 0.6, 0.5, 0.1], dtype=np.float32))

        bank = IdentityBank()
        bank.face_embeddings = [target_face.copy()]
        bank.negative_face_embeddings = [imp_face.copy()]
        bank.body_embeddings = [target_deep.copy()]
        bank.color_descriptors = [uniform_col.copy()]
        bank.samples = [
            IdentitySampleRecord(
                timestamp=0.0,
                bbox=(1300.0, 200.0, 1500.0, 820.0),
                angle_label="user",
                has_face=True,
                has_body=True,
                face_bbox=(1365.0, 230.0, 1435.0, 310.0),
            )
        ]

        box_target = (1300.0, 200.0, 1500.0, 820.0)
        box_imp = (400.0, 200.0, 600.0, 820.0)
        syn_meta = VideoMetadata(
            path="syn_v320.mp4",
            width=1920, height=1080, coded_width=1920, coded_height=1080,
            rotation=0, fps=30.0, duration=10.0, frame_count_estimate=300,
            time_base=1.0 / 30.0, color=ColorMetadata("bt709", "bt709", "bt709", "tv"),
        )

        class _MockDet:
            device = "cpu"
            use_fp16 = False

            def __init__(self, missing_target_until_pts: float = -1.0) -> None:
                self.missing_target_until_pts = missing_target_until_pts
                self.calls = 0

            def detect_batch(self, frames_bgr, conf=0.3, scale_to=None):
                out = []
                for fb in frames_bgr:
                    self.calls += 1
                    # Encode frame index inside pixel (0,0) as (fi // 256, fi % 256)
                    fi = int(fb[0, 0, 0]) * 256 + int(fb[0, 0, 1])
                    pts = fi / 30.0
                    dets = [PersonDetection(0, box_imp, 0.92, 200.0 * 620.0)]
                    if pts >= self.missing_target_until_pts:
                        dets.append(PersonDetection(1, box_target, 0.94, 200.0 * 620.0))
                    out.append(dets)
                return out

            def detect(self, frame_bgr, conf=0.3, scale_to=None):
                return self.detect_batch([frame_bgr], conf=conf, scale_to=scale_to)[0]

        class _MockReID:
            device = "cpu"
            use_fp16 = False

            def extract(self, _bgr, boxes):
                feats = []
                for bx in boxes:
                    cx = 0.5 * (bx[0] + bx[2])
                    deep = target_deep if cx > 900.0 else imp_deep
                    feats.append(BodyFeature(deep_embedding=deep.copy(), color_descriptor=uniform_col.copy()))
                return feats

            def extract_batch(self, frames_bgr, boxes_per_frame):
                return [self.extract(fb, bxs) for fb, bxs in zip(frames_bgr, boxes_per_frame)]

        class _MockFace:
            device_summary = "mock"

            def __init__(self, impostor_at_target_box: bool = False) -> None:
                self.impostor_at_target_box = impostor_at_target_box

            def extract_in_person_crop_with_box(self, _bgr, box):
                cx = 0.5 * (box[0] + box[2])
                fbox = (box[0] + 65.0, box[1] + 30.0, box[0] + 135.0, box[1] + 110.0)
                if cx > 900.0:
                    emb = imp_face if self.impostor_at_target_box else target_face
                else:
                    emb = imp_face
                return emb.copy(), fbox

            def extract_in_person_crop(self, bgr, box):
                return self.extract_in_person_crop_with_box(bgr, box)[0]

            def extract_in_person_crops_batch(self, bgr, boxes, **_kw):
                res = []
                for bx in boxes:
                    emb, fbox = self.extract_in_person_crop_with_box(bgr, bx)
                    res.append((emb, fbox, True))
                return res

        class _MockStreamReader:
            decoded_frames = 0

            def __init__(self, _path, start_time=0.0, end_time=None, decode_stride=2, **_kw):
                self.start_time = float(start_time)
                self.end_time = float(end_time) if end_time is not None else 10.0
                self.stride = max(1, int(decode_stride))
                self.backend = "mock"
                self.proxy_size = (1920, 1080)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def iter_frames(self, verbose=False):
                s_i = max(0, int(round(self.start_time * 30.0)))
                e_i = min(299, int(round(self.end_time * 30.0)))
                for k, fi in enumerate(range(s_i, e_i + 1)):
                    _MockStreamReader.decoded_frames += 1
                    bgr = None
                    if k % self.stride == 0:
                        bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
                        bgr[0, 0, 0] = fi // 256
                        bgr[0, 0, 1] = fi % 256
                    yield VideoFrameData(index=fi, pts=fi / 30.0, dts=None, bgr=bgr)

        def _make_base_track(downstream_imp: bool = False) -> TrackResult:
            tfs = []
            for fi in range(300):
                if fi < 60:
                    rc, bx, st, fsim, bsim = (500.0, 510.0), box_imp, "locked_body", 0.0, 0.72
                else:
                    if downstream_imp:
                        rc, bx, st, fsim, bsim = (500.0, 510.0), box_imp, "locked_body", 0.05, 0.50
                    else:
                        rc, bx, st, fsim, bsim = (1400.0, 510.0), box_target, "locked_face", 0.85, 0.90
                tfs.append(
                    TrackFrame(
                        frame_index=fi, pts=fi / 30.0, raw_center=rc, smoothed_center=rc,
                        bbox=bx, state=st, confidence=0.85, face_similarity=fsim, body_similarity=bsim,
                    )
                )
            tail_warn = WarningMarker(
                start_frame=240, end_frame=275, start_pts=8.0, end_pts=9.17,
                duration=1.17, reason="occlusion", min_confidence=0.1, severity="high",
            )
            return TrackResult(
                video_meta=syn_meta, frames=tfs, warnings=[tail_warn],
                config=TrackerConfig(verbose=False, detect_stride=2, batch_size=8),
            )

        # 3a) Smart Converge Early-Stop triggers well before frame 299 and keeps downstream warning intact
        tr_conv = _make_base_track(downstream_imp=False)
        _MockStreamReader.decoded_frames = 0
        tracker_conv = DualLockTracker(
            config=tr_conv.config, detector=_MockDet(), reid_extractor=_MockReID(),
            face_extractor=_MockFace(), enable_face=True,
        )
        with patch("core.tracker.FFmpegProxyReader", _MockStreamReader):
            tr_conv, _ = tracker_conv.relock_and_retrack(
                video_path="syn_v320.mp4", track_result=tr_conv, identity_bank=bank,
                frame_index=20, frame_bgr=np.zeros((1080, 1920, 3), dtype=np.uint8),
                selected_center=(1400.0, 510.0), selected_bbox=box_target,
                mode="smart_converge",
            )
        assert tracker_conv.last_relock_summary.get("early_stopped") is True, (
            f"Smart converge should early-stop: {tracker_conv.last_relock_summary}"
        )
        assert _MockStreamReader.decoded_frames < 150, (
            f"Expected early-stop decode savings (<150 frames), decoded {_MockStreamReader.decoded_frames}"
        )
        assert tracker_conv.last_relock_summary.get("saved_sec", 0.0) > 3.0
        assert any(w.start_frame == 240 for w in tr_conv.warnings), "Downstream warning after splice must stay untouched"

        # 3b) Uniform anti-false-converge: downstream is stuck on impostor -> MUST NOT falsely early-stop!
        tr_no_conv = _make_base_track(downstream_imp=True)
        _MockStreamReader.decoded_frames = 0
        with patch("core.tracker.FFmpegProxyReader", _MockStreamReader):
            tr_no_conv, _ = tracker_conv.relock_and_retrack(
                video_path="syn_v320.mp4", track_result=tr_no_conv, identity_bank=bank,
                frame_index=20, frame_bgr=np.zeros((1080, 1920, 3), dtype=np.uint8),
                selected_center=(1400.0, 510.0), selected_bbox=box_target,
                mode="smart_converge",
            )
        assert tracker_conv.last_relock_summary.get("early_stopped") is False, (
            "Must NEVER early-stop when downstream trajectory is tracking a different person!"
        )
        assert tr_no_conv.frames[280].raw_center[0] > 1200.0, "Full tail should be repaired to real target"

        # 3c) Backward compat: mode='forward' still runs to end without early-stop
        tr_fwd = _make_base_track(downstream_imp=False)
        _MockStreamReader.decoded_frames = 0
        with patch("core.tracker.FFmpegProxyReader", _MockStreamReader):
            tracker_conv.relock_and_retrack(
                video_path="syn_v320.mp4", track_result=tr_fwd, identity_bank=bank,
                frame_index=20, frame_bgr=np.zeros((1080, 1920, 3), dtype=np.uint8),
                selected_center=(1400.0, 510.0), selected_bbox=box_target,
                mode="forward",
            )
        assert tracker_conv.last_relock_summary.get("early_stopped") is False
        assert _MockStreamReader.decoded_frames >= 270

        # 4) Two-tier warning severity classification (including UX Refinement #2: <0.8s impostor_veto -> low)
        sev_frames = [
            TrackFrame(
                frame_index=fi, pts=fi / 30.0, raw_center=(960.0, 540.0), smoothed_center=(960.0, 540.0),
                bbox=(860.0, 200.0, 1060.0, 820.0), state="locked_face", confidence=0.9,
                face_similarity=0.8, body_similarity=0.85,
            )
            for fi in range(150)
        ]
        # Brief 0.4s occlusion cleanly recovered -> low
        w_brief = WarningMarker(10, 22, 10 / 30.0, 22 / 30.0, 0.40, "crossing_occlusion", 0.2)
        assert classify_warning_severity(w_brief, sev_frames, 1920.0) == "low"
        # Long 1.2s occlusion -> high
        w_long = WarningMarker(30, 66, 1.0, 2.2, 1.20, "crossing_occlusion", 0.1)
        assert classify_warning_severity(w_long, sev_frames, 1920.0) == "high"
        # Brief impostor_veto (<0.8s) cleanly recovered without big jump -> low (Refinement #2!)
        w_imp_short = WarningMarker(70, 83, 70 / 30.0, 83 / 30.0, 0.43, "impostor_veto", 0.1)
        assert classify_warning_severity(w_imp_short, sev_frames, 1920.0) == "low"
        # Longer impostor_veto (>=0.8s) -> high
        w_imp_long = WarningMarker(70, 96, 70 / 30.0, 96 / 30.0, 0.87, "impostor_veto", 0.1)
        assert classify_warning_severity(w_imp_long, sev_frames, 1920.0) == "high"
        # Brief impostor_veto with huge spatial jump (>0.25*1920=480px) -> high
        sev_jump = list(sev_frames)
        sev_jump[84] = TrackFrame(
            84, 84 / 30.0, (1600.0, 540.0), (1600.0, 540.0), (1500.0, 200.0, 1700.0, 820.0),
            "locked_body", 0.8, 0.0, 0.8,
        )
        assert classify_warning_severity(w_imp_short, sev_jump, 1920.0) == "high"
        # user_excluded -> high
        w_excl = WarningMarker(10, 19, 10 / 30.0, 19 / 30.0, 0.30, "user_excluded", 0.0)
        assert classify_warning_severity(w_excl, sev_frames, 1920.0) == "high"
        # Unrecovered to end -> high
        w_tail = WarningMarker(140, 149, 140 / 30.0, 149 / 30.0, 0.30, "occlusion", 0.1)
        assert classify_warning_severity(w_tail, sev_frames, 1920.0) == "high"

        # 5) End-to-End 'Not Target / Exclude': wrong person at frame 30, real target missing 0.5s, reappears at frame 45
        tr_excl = _make_base_track(downstream_imp=False)
        bank_pos_n = len(bank.face_embeddings)
        bank_neg_n = len(bank.negative_face_embeddings)
        bank_body_n = len(bank.body_embeddings)
        sess_excl = SessionImpostorExclusions()
        tracker_excl = DualLockTracker(
            config=tr_excl.config,
            detector=_MockDet(missing_target_until_pts=1.5),  # Target missing frames 30..44 (1.0s..1.47s)
            reid_extractor=_MockReID(),
            face_extractor=_MockFace(),
            enable_face=True,
        )
        _MockStreamReader.decoded_frames = 0
        with patch("core.tracker.FFmpegProxyReader", _MockStreamReader):
            tr_excl, entry = tracker_excl.exclude_and_retrack(
                video_path="syn_v320.mp4",
                track_result=tr_excl,
                identity_bank=bank,
                session_exclusions=sess_excl,
                frame_index=30,
                frame_bgr=np.zeros((1080, 1920, 3), dtype=np.uint8),
                excluded_bbox=box_imp,
                mode="smart_converge",
            )
        # Original IdentityBank MUST remain 100% untouched!
        assert len(bank.face_embeddings) == bank_pos_n
        assert len(bank.negative_face_embeddings) == bank_neg_n
        assert len(bank.body_embeddings) == bank_body_n
        assert entry is not None and sess_excl.count == 1
        # During frames 30..42 (real target missing), tracker MUST NOT lock onto excluded Teammate B (x=500)
        for fi in range(30, 43):
            assert tr_excl.frames[fi].state in ("occluded", "bridged"), (
                f"Frame {fi} wrongly locked onto excluded teammate: state={tr_excl.frames[fi].state}, center={tr_excl.frames[fi].raw_center}"
            )
        # Once real target reappears at frame 46+, tracker locks back onto Target A (x=1400) and early-stops
        assert tr_excl.frames[48].raw_center[0] > 1200.0 and tr_excl.frames[48].state in ("locked_face", "locked_body", "interpolated")
        assert tracker_excl.last_relock_summary.get("early_stopped") is True
        assert sess_excl.undo_last() is not None and sess_excl.count == 0
        sess_excl.add_entry(entry)
        assert sess_excl.clear() == 1 and sess_excl.count == 0

        # 6) Headless PySide6 UI tests: TimelineBar two-tier red/yellow, ReLockDialog, MainWindow Zoom>1.5x proxy scrub
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow
        from ui.relock_dialog import ReLockDialog
        from ui.timeline_bar import TimelineBar

        app = QApplication.instance() or QApplication([])
        tb = TimelineBar()
        tr_ui = _make_base_track(downstream_imp=False)
        tr_ui.warnings = [
            WarningMarker(20, 28, 20 / 30.0, 28 / 30.0, 0.27, "crossing_occlusion", 0.2, severity="low"),
            WarningMarker(60, 100, 2.0, 3.33, 1.33, "occlusion", 0.1, severity="high"),
            WarningMarker(130, 140, 130 / 30.0, 140 / 30.0, 0.33, "impostor_veto", 0.2, severity="low"),
            WarningMarker(200, 240, 200 / 30.0, 240 / 30.0, 1.33, "impostor_veto", 0.1, severity="high"),
        ]
        tb.set_track_result(tr_ui, len(tr_ui.frames), 30.0)
        assert len(tb._red_warnings()) == 2 and len(tb._yellow_warnings()) == 2
        assert tb.btn_prev_issue.isEnabled() and tb.btn_next_issue.isEnabled()
        assert not tb.lbl_warn_hint.isHidden()

        jumped: list[int] = []
        tb.frame_seeked.connect(jumped.append)
        tb.set_current_frame(0)
        tb._jump_next_issue()
        assert jumped[-1] == 80, f"Next Red should skip yellow(24) and jump to red(80), got {jumped[-1]}"
        tb.set_current_frame(80)
        tb._jump_next_issue()
        assert jumped[-1] == 220, f"Next Red should skip yellow(135) and jump to red(220), got {jumped[-1]}"

        # When 0 red warnings exist (only yellow), Red Jump buttons must disable cleanly
        tr_ui.warnings = [tr_ui.warnings[0], tr_ui.warnings[2]]
        tb.set_track_result(tr_ui, len(tr_ui.frames), 30.0)
        assert len(tb._red_warnings()) == 0 and len(tb._yellow_warnings()) == 2
        assert not tb.btn_prev_issue.isEnabled() and not tb.btn_next_issue.isEnabled()

        # TimelineBar must no longer expose removed Not Target button
        assert not hasattr(tb, "btn_exclude"), "TimelineBar must not expose removed btn_exclude"

        # ReLockDialog: simplified checkbox (default smart_converge, checked=forward),
        # bottom red Not Target button removed, right-click box exclude & conditional Clear kept
        dlg_rl = ReLockDialog(
            frame_bgr=np.zeros((360, 640, 3), dtype=np.uint8),
            frame_index=10, pts=0.33, detector=_MockDet(),
            src_full_size=(1920, 1080), current_tracked_bbox=box_imp, exclusion_count=2,
        )
        assert not hasattr(dlg_rl, "combo_mode"), "3-option combo_mode must be replaced by checkbox"
        assert not hasattr(dlg_rl, "btn_exclude"), "Bottom red btn_exclude must be removed"
        assert dlg_rl.selected_mode == "smart_converge"
        dlg_rl.chk_force_forward.setChecked(True)
        assert dlg_rl.selected_mode == "forward"
        assert not dlg_rl.btn_clear_exclusions.isHidden()
        # Verify right-click person box exclusion signal still triggers exclude action
        imp_area = float((box_imp[2] - box_imp[0]) * (box_imp[3] - box_imp[1]))
        dlg_rl.canvas.exclude_box_requested.emit(
            PersonDetection(det_id=7, bbox=box_imp, confidence=0.9, area=imp_area)
        )
        assert dlg_rl.action == "exclude" and dlg_rl.excluded_bbox == box_imp
        dlg_rl.close()

        dlg_rl0 = ReLockDialog(
            frame_bgr=np.zeros((360, 640, 3), dtype=np.uint8),
            frame_index=10, pts=0.33, detector=_MockDet(),
            src_full_size=(1920, 1080), exclusion_count=0,
        )
        assert dlg_rl0.btn_clear_exclusions.isHidden(), "Clear Exclusions must be hidden when count==0"
        dlg_rl0.close()

        # 7) End-to-end headless PySide6 MainWindow pixel verification:
        #    Real video load -> paused scrub to EOF & back -> step frame -> Next Red jump ->
        #    Proxy toggle -> Zoom 2.0x settle & cancel -> clean closeEvent shutdown.
        def _wait_for_render(
            win_obj: MainWindow,
            target_idx: int,
            expected_g: float | None = None,
            prev_sig: tuple[float, float, float] | None = None,
            expect_hires_h: int | None = None,
            expected_status: str | None = None,
            min_diff: float = 4.0,
            timeout_s: float = 4.0,
        ) -> tuple[float, float, float]:
            t0 = time.perf_counter()
            while (time.perf_counter() - t0) < timeout_s:
                app.processEvents()
                arr = win_obj.preview.last_rendered_bgr
                pm = win_obj.preview.display._pixmap
                if arr is not None and pm is not None and not pm.isNull():
                    sig = (
                        float(arr[:, :, 0].mean()),
                        float(arr[:, :, 1].mean()),
                        float(arr[:, :, 2].mean()),
                    )
                    hires_ok = (expect_hires_h is None) or (max(arr.shape[:2]) >= expect_hires_h)
                    g_ok = (expected_g is None) or (abs(sig[1] - expected_g) <= 8.0)
                    diff_ok = (prev_sig is None) or (
                        max(abs(sig[c] - prev_sig[c]) for c in range(3)) >= min_diff
                    )
                    st_ok = (expected_status is None) or (
                        win_obj.preview.display._tracking_status == expected_status
                    )
                    if win_obj._current_frame_idx == target_idx and hires_ok and g_ok and diff_ok and st_ok:
                        # Also verify QPixmap actual pixel matches rendered BGR (R,G,B)
                        qimg = pm.toImage()
                        qc = qimg.pixelColor(qimg.width() // 2, qimg.height() // 2)
                        assert abs(qc.green() - sig[1]) <= 12.0, (
                            f"QPixmap green {qc.green()} diverged from rendered frame {sig[1]:.1f}"
                        )
                        return sig
                time.sleep(0.01)
            raise AssertionError(
                f"MainWindow preview did not render frame {target_idx} "
                f"(expected_g={expected_g}, prev={prev_sig}, hires_h={expect_hires_h}, "
                f"expected_status={expected_status}, actual_status={win_obj.preview.display._tracking_status!r})"
            )

        win = MainWindow(suppress_tutorial=True, suppress_model_setup=True)
        try:
            win.load_video(str(src_mp4))
            assert win._scrubber_async.is_alive, "AsyncFrameScrubber worker thread must remain alive after load_video()"
            # Attach synthetic track result with locked & lost (EOF + mid red warning) states
            tr_e2e_frames = []
            for fi in range(sn):
                is_lost = (120 <= fi <= 145) or (fi >= 165)
                tr_e2e_frames.append(
                    TrackFrame(
                        frame_index=fi,
                        pts=fi / sfps,
                        raw_center=(sw * 0.5, sh * 0.5),
                        smoothed_center=(sw * 0.5, sh * 0.5),
                        bbox=(760.0, 140.0, 1160.0, 940.0) if not is_lost else None,
                        confidence=0.1 if is_lost else 0.92,
                        face_similarity=0.0 if is_lost else 0.72,
                        body_similarity=0.0 if is_lost else 0.85,
                        state="occluded" if is_lost else "locked_face",
                    )
                )
            tr_e2e = TrackResult(
                video_meta=meta_s,
                config=TrackerConfig(),
                frames=tr_e2e_frames,
                warnings=[
                    WarningMarker(120, 145, 120 / sfps, 145 / sfps, 25 / sfps, "occlusion", 0.1, severity="high"),
                ],
            )
            win.apply_track_result(tr_e2e)
            sig0 = _wait_for_render(win, 0, expected_g=255.0)
            assert win.preview.display._tracking_status == "locked"

            # Scrub to EOF (frame 179 -> green=76, status=lost)
            win.seek_to_frame(sn - 1)
            sig_eof = _wait_for_render(win, sn - 1, expected_g=float(255 - (sn - 1)), prev_sig=sig0)
            assert win.preview.display._tracking_status == "lost", (
                f"Expected 'lost' pill at EOF, got {win.preview.display._tracking_status!r}"
            )

            # Pull back from EOF to middle (frame 45 -> green=210, status=locked)
            win.seek_to_frame(45)
            sig_45 = _wait_for_render(win, 45, expected_g=float(255 - 45), prev_sig=sig_eof)
            assert win.preview.display._tracking_status == "locked", (
                f"Expected 'locked' pill after seeking back from EOF, got {win.preview.display._tracking_status!r}"
            )

            # Scrub to a 3rd position (frame 90 -> green=165) & step forward (+1 -> frame 91)
            win.seek_to_frame(90)
            sig_90 = _wait_for_render(win, 90, expected_g=float(255 - 90), prev_sig=sig_45)
            win.step_frame(1)
            sig_91 = _wait_for_render(win, 91, expected_g=float(255 - 91), prev_sig=sig_90, min_diff=1.5)
            assert abs(sig_91[0] - sig_90[0]) >= 1.5, (
                f"step_frame(+1) must update rendered canvas pixels: {sig_90} -> {sig_91}"
            )

            # Jump to Next Red issue (mid=132 -> green=123, status=lost)
            win.timeline._jump_next_issue()
            sig_red = _wait_for_render(win, 132, expected_g=float(255 - 132), prev_sig=sig_90)
            assert win.preview.display._tracking_status == "lost"

            # Enable proxy & verify paused scrub renders fresh frame via proxy, then toggle proxy OFF
            win._on_proxy_ready(str(out_p))
            win.seek_to_frame(60)
            sig_prx = _wait_for_render(win, 60, expected_g=float(255 - 60), prev_sig=sig_red)
            assert win.preview.display._tracking_status == "locked"
            win._on_proxy_button_clicked()  # bypass proxy -> original
            win.seek_to_frame(105)
            _wait_for_render(win, 105, expected_g=float(255 - 105), prev_sig=sig_prx)
            win._on_proxy_button_clicked()  # re-enable proxy

            # Zoom 2.0x active scrub requests fast proxy (high_res=False), play cancels settle timer,
            # and post-release settle upgrades rendered canvas to hi-res (1080px).
            win.preview.display.set_view_zoom(2.0)
            assert win.preview.needs_high_res_preview() is True
            req_calls: list[tuple[int, float, bool]] = []
            orig_req = win._scrubber_async.request

            def _spy_req(fidx: int, pts: float, high_res: bool = False) -> int:
                req_calls.append((fidx, pts, high_res))
                return orig_req(fidx, pts, high_res=high_res)

            win._scrubber_async.request = _spy_req  # type: ignore[method-assign]
            win.timeline.scrubber._drag_mode = "seek"
            win.seek_to_frame(75)
            assert req_calls and req_calls[-1][2] is False, (
                f"Active scrub at Zoom 2.0x must request fast proxy (high_res=False), got {req_calls}"
            )
            assert win._hires_settle_timer.isActive(), "Settle timer must be armed for post-scrub 4K upgrade"
            _wait_for_render(win, 75, expected_g=float(255 - 75))

            # Starting playback before 150ms must cancel the settle timer immediately
            win._start_playback()
            assert not win._hires_settle_timer.isActive(), "Playback start must cancel 150ms hi-res settle timer"
            win._stop_playback()

            # Seek to fresh frame 78, release mouse, trigger settle timeout -> renders 1080px hi-res frame
            win.timeline.scrubber._drag_mode = "seek"
            win.seek_to_frame(78)
            assert win._hires_settle_timer.isActive()
            win.timeline.scrubber._drag_mode = ""
            win._on_hires_settle_timeout()
            assert req_calls[-1][0] == 78 and req_calls[-1][2] is True, (
                f"Settle timeout at Zoom 2.0x must request hi-res original (high_res=True), got {req_calls[-1]}"
            )
            _wait_for_render(win, 78, expected_g=float(255 - 78), expect_hires_h=1000)
        finally:
            win.close()
            app.processEvents()
        assert not win._scrubber_async.is_alive, "AsyncFrameScrubber thread must exit cleanly on closeEvent()"

    print(
        f"    OK [v3.2.0]: proxy(180f, g<={max_gop}, bf=0, {proxy_elapsed:.2f}s) | "
        f"scrub_ms({old_ms:.1f}ms -> {new_ms:.1f}ms) | coalesced={scrubber.coalesced_count} | "
        f"smart_converge=OK(anti_false_conv=OK) | yellow_red_tier=OK | exclude_reacquire=OK | zoom2x_settle=OK.",
        flush=True,
    )


def run_v330_tests() -> None:
    """Comprehensive v3.3.0 verification: HDR->SDR 4-path PQ/HLG parity, Intro/Outro master fade,
    0-freeze background warmup, async non-blocking playback (<50ms), audio fade gain & Auto Proxy."""
    import os
    import subprocess
    import tempfile
    import threading
    import time

    from core.color_grade import ColorGradeParams
    from core.env_check import find_ffmpeg
    from core.exporter import ExportCodec, ExportConfig, VideoExporter
    from core.hdr_tonemap import is_hdr_color, tonemap_bgr_numpy
    from core.paths import safe_cuda_available, subprocess_no_window_kwargs
    from core.preview_player import (
        AsyncFrameScrubber,
        PreviewAudioPlayer,
        PreviewVideoStream,
        auto_proxy_reason,
        generate_preview_proxy,
        should_auto_generate_proxy,
    )
    from core.segments import (
        ExportMode,
        SegmentPlan,
        TransitionType,
        VideoSegment,
        evaluate_master_fade_gain,
        resolve_master_fade_durations,
    )
    from core.tracker import TrackFrame, TrackResult, TrackerConfig
    from core.transform import TransformParams
    from core.video_io import ColorMetadata, FFmpegProxyReader, VideoMetadata, VideoReader
    from core.watermark import WatermarkConfig

    print("[Test-v330] Running v3.3.0 HDR->SDR, Intro/Outro Fade, Warmup, Async Play & Auto Proxy tests...", flush=True)

    ff = find_ffmpeg()
    assert ff, "FFmpeg is required for --test-v330"

    # ------------------------------------------------------------------
    # 1) HDR Detection & Zero-Touch SDR Guard + CUDA vs CPU Shaper Parity
    # ------------------------------------------------------------------
    c_pq = ColorMetadata(primaries="bt2020", trc="smpte2084", colorspace="bt2020nc", color_range="tv")
    c_hlg = ColorMetadata(primaries="bt2020", trc="arib-std-b67", colorspace="bt2020nc", color_range="tv")
    c_sdr_709 = ColorMetadata(primaries="bt709", trc="bt709", colorspace="bt709", color_range="tv")
    c_sdr_2020 = ColorMetadata(primaries="bt2020", trc="bt2020-10", colorspace="bt2020nc", color_range="tv")
    assert c_pq.is_hdr() and c_pq.hdr_format() == "pq" and is_hdr_color(c_pq)
    assert c_hlg.is_hdr() and c_hlg.hdr_format() == "hlg" and is_hdr_color(c_hlg)
    assert (not c_sdr_709.is_hdr()) and (not is_hdr_color(c_sdr_709))
    assert (not c_sdr_2020.is_hdr()) and (not is_hdr_color(c_sdr_2020)), "Plain BT.2020 SDR must NOT trigger HDR tone-mapping"

    # 16-bit synthetic ramp CUDA vs CPU parity
    ramp16 = np.zeros((64, 64, 3), dtype=np.uint16)
    vals = np.linspace(0, 65535, 64, dtype=np.uint16)
    ramp16[:, :, 0] = vals[None, :]
    ramp16[:, :, 1] = vals[:, None]
    ramp16[:, :, 2] = ((vals[None, :].astype(np.uint32) + vals[:, None].astype(np.uint32)) // 2).astype(np.uint16)
    for tag, cm in (("pq", c_pq), ("hlg", c_hlg)):
        out_cpu = tonemap_bgr_numpy(ramp16, cm, use_gpu=False)
        assert out_cpu.dtype == np.uint8 and out_cpu.shape == (64, 64, 3)
        if safe_cuda_available()[0]:
            out_gpu = tonemap_bgr_numpy(ramp16, cm, use_gpu=True)
            diff = np.abs(out_cpu.astype(np.int16) - out_gpu.astype(np.int16))
            assert int(diff.max()) <= 1 and float(diff.mean()) < 0.05, (
                f"{tag.upper()} CUDA vs CPU shaper diverged: max={diff.max()}, mean={diff.mean():.4f}"
            )
    # SDR input must pass through untouched
    sdr_sample = np.full((16, 16, 3), 123, dtype=np.uint8)
    assert np.array_equal(tonemap_bgr_numpy(sdr_sample, c_sdr_709, use_gpu=False), sdr_sample)
    assert np.array_equal(tonemap_bgr_numpy(sdr_sample, c_sdr_2020, use_gpu=False), sdr_sample)

    # ------------------------------------------------------------------
    # 2) Auto Proxy Threshold Truth Table (4 triggers + SDR negatives)
    # ------------------------------------------------------------------
    def _mk_meta(
        w: int, h: int, fps: float, pix_fmt: str = "yuv420p",
        br_mbps: float = 30.0, color: ColorMetadata | None = None, codec: str = "hevc",
    ) -> VideoMetadata:
        return VideoMetadata(
            path="dummy.mp4", width=w, height=h, coded_width=w, coded_height=h,
            rotation=0, fps=fps, duration=10.0, frame_count_estimate=int(fps * 10),
            time_base=1.0 / 90000.0, color=color or c_sdr_709, has_audio=True,
            pix_fmt=pix_fmt, video_bitrate_bps=int(br_mbps * 1_000_000), video_codec=codec,
        )

    assert should_auto_generate_proxy(_mk_meta(3840, 2160, 59.94, "yuv420p", 40.0)) is True
    assert auto_proxy_reason(_mk_meta(3840, 2160, 59.94, "yuv420p", 40.0)) == "4k60"
    assert should_auto_generate_proxy(_mk_meta(1920, 1080, 60.0, "yuv420p", 95.0)) is True
    assert auto_proxy_reason(_mk_meta(1920, 1080, 60.0, "yuv420p", 95.0)) == "high_bitrate"
    assert should_auto_generate_proxy(_mk_meta(3840, 2160, 30.0, "yuv422p10le", 50.0)) is True
    assert auto_proxy_reason(_mk_meta(3840, 2160, 30.0, "yuv422p10le", 50.0)) == "4k_10bit_422"
    assert should_auto_generate_proxy(_mk_meta(3840, 2160, 30.0, "yuv420p10le", 45.0, color=c_pq)) is True
    assert auto_proxy_reason(_mk_meta(3840, 2160, 30.0, "yuv420p10le", 45.0, color=c_pq)) == "4k_10bit_hdr"
    assert should_auto_generate_proxy(_mk_meta(3840, 2160, 30.0, "yuv420p10le", 45.0, color=c_hlg)) is True
    assert auto_proxy_reason(_mk_meta(3840, 2160, 30.0, "yuv420p10le", 45.0, color=c_hlg)) == "4k_10bit_hdr"
    assert should_auto_generate_proxy(_mk_meta(1920, 1080, 30.0, "yuv420p", 20.0)) is False
    assert should_auto_generate_proxy(_mk_meta(3840, 2160, 30.0, "yuv420p", 45.0)) is False

    # ------------------------------------------------------------------
    # 3) Master Fade Pure-Math Unit Checks
    # ------------------------------------------------------------------
    i_eff, o_eff = resolve_master_fade_durations(True, 2.0, True, 2.0, 1.0)
    assert abs(i_eff - 0.5) < 1e-4 and abs(o_eff - 0.5) < 1e-4, f"Short clip fade clamp failed: {(i_eff, o_eff)}"
    plan_f = SegmentPlan.full_video(3.0)
    plan_f.set_master_fade(True, 0.5, True, 0.5)
    assert evaluate_master_fade_gain(plan_f, 0.0) <= 1e-4
    assert abs(evaluate_master_fade_gain(plan_f, 0.25) - 0.5) < 0.02
    assert abs(evaluate_master_fade_gain(plan_f, 1.5) - 1.0) < 1e-4
    assert abs(evaluate_master_fade_gain(plan_f, 2.75) - 0.5) < 0.02
    assert evaluate_master_fade_gain(plan_f, 3.0) <= 1e-4

    def _extract_audio_rms(video_p: Path, start_s: float, dur_s: float) -> float:
        cmd = [
            ff, "-hide_banner", "-loglevel", "error",
            "-ss", f"{start_s:.4f}", "-t", f"{dur_s:.4f}", "-i", str(video_p),
            "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, check=True, **subprocess_no_window_kwargs())
        pcm = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        return float(np.sqrt(np.mean(pcm * pcm))) if pcm.size > 0 else 0.0

    def _make_hdr_clip(out_p: Path, trc_tag: str, n_frames: int = 15, w: int = 640, h: int = 360) -> None:
        # 4 distinct 16-bit BGR patches: skin-like, mid-gray, warm highlight, deep blue
        img16 = np.zeros((h, w, 3), dtype=np.uint16)
        img16[: h // 2, : w // 2] = (24000, 31000, 41000)
        img16[: h // 2, w // 2 :] = (32000, 32000, 32000)
        img16[h // 2 :, : w // 2] = (26000, 46000, 56000)
        img16[h // 2 :, w // 2 :] = (42000, 26000, 18000)
        raw_one = img16.tobytes()
        cmd = [
            ff, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr48le", "-s", f"{w}x{h}", "-r", "30", "-i", "pipe:0",
            "-vf", (
                f"scale=out_color_matrix=bt2020:out_range=tv,"
                f"format=yuv420p10le,"
                f"setparams=color_primaries=bt2020:color_trc={trc_tag}:colorspace=bt2020nc:range=tv"
            ),
            "-c:v", "libx265", "-preset", "ultrafast", "-crf", "16",
            "-x265-params", f"log-level=error:colorprim=bt2020:transfer={trc_tag}:colormatrix=bt2020nc",
            "-color_primaries", "bt2020", "-color_trc", trc_tag, "-colorspace", "bt2020nc", "-color_range", "tv",
            str(out_p),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, **subprocess_no_window_kwargs())
        assert proc.stdin is not None
        for _ in range(n_frames):
            proc.stdin.write(raw_one)
        proc.stdin.close()
        rc = proc.wait(timeout=30)
        assert rc == 0 and out_p.is_file(), f"Failed to synthesize {trc_tag} HDR clip (rc={rc})"

    def _patch_means(bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        m = []
        for ry0, ry1, rx0, rx1 in (
            (int(h * 0.12), int(h * 0.38), int(w * 0.12), int(w * 0.38)),
            (int(h * 0.12), int(h * 0.38), int(w * 0.62), int(w * 0.88)),
            (int(h * 0.62), int(h * 0.88), int(w * 0.12), int(w * 0.38)),
            (int(h * 0.62), int(h * 0.88), int(w * 0.62), int(w * 0.88)),
        ):
            m.append(bgr[ry0:ry1, rx0:rx1].mean(axis=(0, 1)))
        return np.array(m, dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="autofancam_v330_") as td:
        tdp = Path(td)
        exporter = VideoExporter(ffmpeg_path=ff)
        pq_summary = ""
        hlg_summary = ""

        # ------------------------------------------------------------------
        # 4) PQ & HLG 4-Path Consistency + bt709 Tags + HDR-OFF Proxy Bypass
        # ------------------------------------------------------------------
        pq_clip = tdp / "src_pq.mp4"
        hlg_clip = tdp / "src_hlg.mp4"
        _make_hdr_clip(pq_clip, "smpte2084", n_frames=12)
        _make_hdr_clip(hlg_clip, "arib-std-b67", n_frames=12)

        for fmt_name, clip_p, proxy_tol in (("pq", pq_clip, 4.5), ("hlg", hlg_clip, 10.0)):
            meta_h = VideoReader.probe(clip_p)
            assert meta_h.is_hdr_source() and meta_h.color.hdr_format() == fmt_name

            # Path 1a: Direct VideoReader
            with VideoReader(clip_p, precomputed_meta=meta_h, hdr_tonemap=True) as vr:
                f_vr = vr.read_frame_at_time(0.1, proxy_max_dim=None, seek_back_margin=0.0)
            assert f_vr is not None and f_vr.bgr is not None
            pm_vr = _patch_means(f_vr.bgr)

            # Path 1b: PreviewVideoStream direct
            pvs = PreviewVideoStream(str(clip_p), meta_h, start_time=0.0, proxy_max_dim=640, hdr_tonemap=True)
            assert pvs.start()
            f_pvs = None
            t0 = time.perf_counter()
            while (time.perf_counter() - t0) < 3.0:
                f_pvs, _ = pvs.pop_for_time(0.05)
                if f_pvs is not None:
                    break
                time.sleep(0.01)
            pvs.close()
            assert f_pvs is not None and f_pvs.bgr is not None
            mae_pvs = float(np.abs(_patch_means(f_pvs.bgr) - pm_vr).mean())
            assert mae_pvs <= 3.0, f"{fmt_name.upper()} PreviewVideoStream MAE too high: {mae_pvs:.2f}"

            # Path 2: Preview Proxy (baked BT.709 SDR)
            prx_p = generate_preview_proxy(clip_p, meta_h, output_path=tdp / f"proxy_{fmt_name}.mp4", proxy_max_dim=640, hdr_tonemap=True)
            meta_prx = VideoReader.probe(prx_p)
            assert not meta_prx.is_hdr_source(), f"{fmt_name.upper()} proxy must be SDR BT.709"
            assert meta_prx.color.trc == "bt709" and meta_prx.color.primaries == "bt709"
            with VideoReader(prx_p, hdr_tonemap=False) as vr_p:
                f_prx = vr_p.read_frame_at_time(0.1, proxy_max_dim=None, seek_back_margin=0.0)
            assert f_prx is not None and f_prx.bgr is not None
            mae_prx = float(np.abs(_patch_means(f_prx.bgr) - pm_vr).mean())
            assert mae_prx <= proxy_tol, f"{fmt_name.upper()} Proxy MAE too high: {mae_prx:.2f} > {proxy_tol}"

            # Path 3: AI Tracking FFmpegProxyReader
            with FFmpegProxyReader(clip_p, proxy_max_dim=640, precomputed_meta=meta_h, hdr_tonemap=True) as fpr:
                f_ai = next(iter(fpr.iter_frames()))
            assert f_ai.bgr is not None
            mae_ai = float(np.abs(_patch_means(f_ai.bgr) - pm_vr).mean())
            assert mae_ai <= proxy_tol, f"{fmt_name.upper()} AI ProxyReader MAE too high: {mae_ai:.2f} > {proxy_tol}"

            # Path 4: Final Export (GPU & CPU) + BT.709 tag check
            tf_list = [
                TrackFrame(
                    frame_index=i, pts=i / meta_h.fps,
                    raw_center=(meta_h.width * 0.5, meta_h.height * 0.5),
                    smoothed_center=(meta_h.width * 0.5, meta_h.height * 0.5),
                    bbox=(160.0, 40.0, 480.0, 320.0), confidence=0.95,
                    face_similarity=0.8, body_similarity=0.8, state="locked_face",
                )
                for i in range(12)
            ]
            tr_h = TrackResult(video_meta=meta_h, config=TrackerConfig(), frames=tf_list, warnings=[])
            tp_h = TransformParams(output_width=640, output_height=360, zoom=1.0)
            exp_maes: dict[str, float] = {}
            backends = [("cpu", False)] + ([("gpu", True)] if safe_cuda_available()[0] else [])
            for b_lbl, use_gpu_b in backends:
                out_e = tdp / f"exp_{fmt_name}_{b_lbl}.mp4"
                ecfg = ExportConfig(
                    codec=ExportCodec.H264_8BIT,
                    use_gpu_pipeline=use_gpu_b,
                    use_gpu_grade=use_gpu_b,
                    hdr_to_sdr=True,
                    copy_audio=False,
                    verbose=False,
                )
                exporter.export(
                    source_video=clip_p, output_path=out_e, track_result=tr_h,
                    transform_params=tp_h, grade_params=ColorGradeParams(),
                    watermark_cfg=WatermarkConfig(enabled=False), export_config=ecfg,
                )
                em = VideoReader.probe(out_e)
                assert em.color.primaries == "bt709" and em.color.trc == "bt709" and em.color.colorspace == "bt709", (
                    f"{fmt_name.upper()} {b_lbl} export missing bt709 tags: {em.color}"
                )
                with VideoReader(out_e, hdr_tonemap=False) as vr_e:
                    f_e = vr_e.read_frame_at_time(0.1, proxy_max_dim=None, seek_back_margin=0.0)
                assert f_e is not None and f_e.bgr is not None
                exp_maes[b_lbl] = float(np.abs(_patch_means(f_e.bgr) - pm_vr).mean())
                assert exp_maes[b_lbl] <= 4.0, f"{fmt_name.upper()} {b_lbl} export MAE too high: {exp_maes[b_lbl]:.2f}"

            msg = f"{fmt_name.upper()}(pvs={mae_pvs:.2f},prx={mae_prx:.2f},ai={mae_ai:.2f},cpu={exp_maes['cpu']:.2f}" + (
                f",gpu={exp_maes['gpu']:.2f})" if "gpu" in exp_maes else ")"
            )
            if fmt_name == "pq":
                pq_summary = msg
                # Verify Scrubber bypasses baked-SDR proxy when user turns HDR->SDR OFF
                ev_s = threading.Event()
                sc_b = AsyncFrameScrubber(on_frame_ready=lambda *_a: ev_s.set())
                try:
                    sc_b.configure(str(clip_p), proxy_path=str(prx_p), proxy_enabled=True, source_meta=meta_h, hdr_tonemap=True, proxy_baked_sdr=True)
                    sc_b.request(2, 2 / 30.0)
                    assert ev_s.wait(timeout=3.0) and sc_b.last_used_proxy is True
                    ev_s.clear()
                    sc_b.set_hdr_tonemap(False)
                    sc_b.request(4, 4 / 30.0)
                    assert ev_s.wait(timeout=3.0) and sc_b.last_used_proxy is False, "Disabling HDR->SDR must bypass baked-SDR proxy"
                finally:
                    sc_b.close()
            else:
                hlg_summary = msg

        # ------------------------------------------------------------------
        # 5) Intro/Outro Post-Watermark Master Fade (Single / Merge / Batch Split)
        # ------------------------------------------------------------------
        sdr_clip = tdp / "sdr_audio_3s.mp4"
        cmd_sdr = [
            ff, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=0x5090D0:s=640x360:r=30:d=3.0",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3.0",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(sdr_clip),
        ]
        subprocess.run(cmd_sdr, check=True, **subprocess_no_window_kwargs())
        meta_s = VideoReader.probe(sdr_clip)
        sn = 90
        tr_s = TrackResult(
            video_meta=meta_s,
            config=TrackerConfig(),
            frames=[
                TrackFrame(
                    frame_index=i, pts=i / 30.0,
                    raw_center=(320.0, 180.0), smoothed_center=(320.0, 180.0),
                    bbox=(220.0, 40.0, 420.0, 320.0), confidence=0.95,
                    face_similarity=0.8, body_similarity=0.8, state="locked_face",
                )
                for i in range(sn)
            ],
            warnings=[],
        )
        tp_s = TransformParams(output_width=360, output_height=640, zoom=1.0)
        lift_grade = ColorGradeParams(blacks=80.0, shadows=60.0)
        wm_white = WatermarkConfig(
            enabled=True, mode="text", text="FADE TEST",
            text_color=(255, 255, 255), opacity=1.0,
            position="custom", custom_x=0.5, custom_y=0.5, font_size_ratio=0.06,
        )

        def _assert_black_ends_and_audio_fade(out_p: Path, label: str) -> None:
            with VideoReader(out_p, hdr_tonemap=False) as vr_c:
                frames_c = [f.bgr for f in vr_c.iter_frames(proxy_max_dim=None) if f.bgr is not None]
            assert len(frames_c) >= 15, f"{label}: too few frames ({len(frames_c)})"
            first_max = int(frames_c[0].max())
            last_max = int(frames_c[-1].max())
            mid_mean = float(frames_c[len(frames_c) // 2].mean())
            assert first_max <= 3 and last_max <= 3, (
                f"{label}: first/last frame (incl. watermark) must be pure black, got first_max={first_max}, last_max={last_max}"
            )
            assert mid_mean >= 60.0, f"{label}: mid frame unexpectedly dark ({mid_mean:.1f})"
            dur_c = VideoReader.probe(out_p).duration
            rms_head = _extract_audio_rms(out_p, 0.0, 0.12)
            rms_mid = _extract_audio_rms(out_p, max(0.3, dur_c * 0.45), 0.20)
            rms_tail = _extract_audio_rms(out_p, max(0.0, dur_c - 0.12), 0.12)
            assert rms_mid > 0.05, f"{label}: mid audio RMS too quiet ({rms_mid:.4f})"
            assert rms_head < rms_mid * 0.40 and rms_tail < rms_mid * 0.40, (
                f"{label}: audio did not fade cleanly (head={rms_head:.4f}, mid={rms_mid:.4f}, tail={rms_tail:.4f})"
            )

        # 5a) Single unedited with Intro/Outro OFF preserves -c:a copy
        out_copy = tdp / "single_copy.mp4"
        res_copy = exporter.export(
            source_video=sdr_clip, output_path=out_copy, track_result=tr_s,
            transform_params=tp_s, grade_params=ColorGradeParams(),
            watermark_cfg=WatermarkConfig(enabled=False),
            export_config=ExportConfig(
                codec=ExportCodec.H264_8BIT,
                use_gpu_pipeline=False,
                use_gpu_grade=False,
                copy_audio=True,
                verbose=False,
            ),
        )
        assert res_copy.audio_mode_used == "copy", f"Single unedited no-fade must preserve copy, got {res_copy.audio_mode_used}"

        # 5b) Single segment with Intro/Outro ON (GPU if CUDA, plus CPU)
        plan_single_fade = SegmentPlan.full_video(3.0)
        plan_single_fade.set_master_fade(True, 0.5, True, 0.5)
        out_sf = tdp / "single_fade.mp4"
        exporter.export_segments_merged(
            source_video=sdr_clip, output_path=out_sf, track_result=tr_s,
            transform_params=tp_s, segment_plan=plan_single_fade,
            grade_params=lift_grade, watermark_cfg=wm_white,
            export_config=ExportConfig(
                codec=ExportCodec.H264_8BIT,
                use_gpu_pipeline=safe_cuda_available()[0],
                use_gpu_grade=safe_cuda_available()[0],
                copy_audio=True,
                verbose=False,
            ),
        )
        _assert_black_ends_and_audio_fade(out_sf, "Single+Fade")

        # 5c) Multi-segment Merge + Cross Dissolve + Intro/Outro
        plan_merge = SegmentPlan(
            duration_sec=3.0,
            segments=[
                VideoSegment("s1", 0.0, 1.35, True, "part1"),
                VideoSegment("s2", 1.35, 1.65, False, "cut"),
                VideoSegment("s3", 1.65, 3.0, True, "part2"),
            ],
            transition_type=TransitionType.CROSS_DISSOLVE,
            transition_duration_sec=0.30,
            export_mode=ExportMode.MERGE,
            intro_fade_enabled=True, intro_fade_sec=0.40,
            outro_fade_enabled=True, outro_fade_sec=0.40,
        )
        out_mg = tdp / "merge_fade.mp4"
        exporter.export_segments_merged(
            source_video=sdr_clip, output_path=out_mg, track_result=tr_s,
            transform_params=tp_s, segment_plan=plan_merge,
            grade_params=lift_grade, watermark_cfg=wm_white,
            export_config=ExportConfig(
                codec=ExportCodec.H264_8BIT,
                use_gpu_pipeline=safe_cuda_available()[0],
                use_gpu_grade=safe_cuda_available()[0],
                copy_audio=True,
                verbose=False,
            ),
        )
        _assert_black_ends_and_audio_fade(out_mg, "Merge+CrossDissolve+Fade")

        # 5d) Batch Split + Independent Intro/Outro per clip
        plan_batch = SegmentPlan(
            duration_sec=3.0,
            segments=[
                VideoSegment("b1", 0.0, 1.3, True, "clipA"),
                VideoSegment("b2", 1.3, 1.7, False, "skip"),
                VideoSegment("b3", 1.7, 3.0, True, "clipB"),
            ],
            export_mode=ExportMode.BATCH_SPLIT,
            intro_fade_enabled=True, intro_fade_sec=0.35,
            outro_fade_enabled=True, outro_fade_sec=0.35,
        )
        batch_dir = tdp / "batch_fade"
        batch_res = exporter.export_segments_batch(
            source_video=sdr_clip, output_dir=batch_dir, track_result=tr_s,
            transform_params=tp_s, segment_plan=plan_batch,
            grade_params=lift_grade, watermark_cfg=wm_white,
            export_config=ExportConfig(
                codec=ExportCodec.H264_8BIT,
                use_gpu_pipeline=False,
                use_gpu_grade=False,
                copy_audio=True,
                verbose=False,
            ),
        )
        assert batch_res.total_segments == 2
        for bi, b_item in enumerate(batch_res.results):
            _assert_black_ends_and_audio_fade(Path(b_item.output_path), f"BatchSplit[{bi}]")

        # ------------------------------------------------------------------
        # 6) Scrubber Background Warmup + Preemption & Audio Fade Gain API
        # ------------------------------------------------------------------
        warmed_ids: list[int] = []
        warm_ev = threading.Event()
        user_ev = threading.Event()

        def _on_w_frame(_gen: int, fidx: int, _pts: float, _bgr: np.ndarray, _hi: bool) -> None:
            warmed_ids.append(fidx)
            if len(warmed_ids) >= 6:
                warm_ev.set()
            if fidx == 60:
                user_ev.set()

        sc_w = AsyncFrameScrubber(on_frame_ready=_on_w_frame)
        try:
            sc_w.configure(str(sdr_clip), precomputed_meta=meta_s, hdr_tonemap=False)
            sc_w.warmup(6)
            assert warm_ev.wait(timeout=4.0), f"Warmup did not decode 6 frames (got {warmed_ids})"
            assert sc_w.warmup_decode_count >= 6

            # Preemption: enqueue warmup then immediately issue user scrub request(60)
            sc_w.warmup([(i, i / 30.0) for i in range(10, 26)])
            sc_w.request(60, 60 / 30.0)
            assert user_ev.wait(timeout=3.0), "User scrub request must preempt warmup queue promptly"
        finally:
            sc_w.close()

        # PreviewAudioPlayer.set_fade_gain() unit check
        ap = PreviewAudioPlayer()
        ap.set_volume(0.8)
        ap.set_fade_gain(0.5)
        assert abs(ap.fade_gain - 0.5) < 1e-6 and abs(ap.effective_volume - 0.4) < 1e-6
        ap.set_muted(True)
        assert ap.effective_volume == 0.0
        ap.set_muted(False)
        ap.stop()
        assert abs(ap.fade_gain - 1.0) < 1e-6 and abs(ap.effective_volume - 0.8) < 1e-6

        # ------------------------------------------------------------------
        # 7) Headless MainWindow UI Integration: Warmup, Async Play (<50ms),
        #    Proxy Ready No-Interrupt, HDR Badge Toggle + Undo, QSettings Auto Proxy
        # ------------------------------------------------------------------
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from ui.i18n import tr
        from ui.main_window import MainWindow, load_auto_proxy_setting, save_auto_proxy_setting

        app = QApplication.instance() or QApplication([])

        # Isolated QSettings persistence check (never modifies user registry)
        tmp_ini = tdp / "test_settings.ini"
        st_iso = QSettings(str(tmp_ini), QSettings.Format.IniFormat)
        assert load_auto_proxy_setting(st_iso) is True, "Auto Proxy must default to True"
        save_auto_proxy_setting(False, st_iso)
        assert load_auto_proxy_setting(st_iso) is False
        save_auto_proxy_setting(True, st_iso)
        assert load_auto_proxy_setting(st_iso) is True

        win = MainWindow(suppress_tutorial=True, suppress_model_setup=True)
        try:
            # Load ordinary SDR clip -> HDR badge hidden, warmup fills PTS & cache
            win.load_video(str(sdr_clip))
            assert win.preview.btn_hdr_sdr.isHidden(), "HDR->SDR badge must stay hidden on SDR video"
            t_wait0 = time.perf_counter()
            while (time.perf_counter() - t_wait0) < 4.0:
                app.processEvents()
                if win._demuxed_pts_table and len(win._frame_cache) >= 5:
                    break
                time.sleep(0.01)
            assert win._demuxed_pts_table and len(win._demuxed_pts_table) >= 60, (
                "VideoWarmupWorker must pre-demux PTS table in background"
            )
            assert len(win._frame_cache) >= 5, f"AsyncFrameScrubber.warmup must prefill cache (got {len(win._frame_cache)})"

            # Enable Intro Fade so we verify audio fade gain during async playback & reset on stop
            win.inspector.chk_intro_fade.setChecked(True)
            win.inspector.spin_intro_fade.setValue(0.5)

            # Non-blocking async playback start (<50ms UI main-thread return!)
            t_play0 = time.perf_counter()
            win._start_playback()
            start_call_ms = (time.perf_counter() - t_play0) * 1000.0
            assert start_call_ms < 50.0, f"_start_playback() blocked UI thread for {start_call_ms:.1f}ms (>=50ms)"
            assert win._is_starting_playback is True and win.timeline.btn_play.text() == tr("timeline.play_loading")

            # Wait for PlaybackStartWorker to finish and hand off to Qt main thread
            t_rdy0 = time.perf_counter()
            while (time.perf_counter() - t_rdy0) < 4.0:
                app.processEvents()
                if win._is_playing:
                    break
                time.sleep(0.01)
            assert win._is_playing is True and win._play_stream is not None
            assert win._audio_player.fade_gain < 0.2, (
                f"Starting at t=0 with Intro Fade ON should initialize low audio fade_gain, got {win._audio_player.fade_gain}"
            )

            # Background proxy finishing while playing must NOT interrupt active _play_stream
            stream_before = win._play_stream
            fake_prx = tdp / "proxy_pq.mp4"
            win._on_proxy_ready(str(fake_prx))
            assert win._is_playing is True and win._play_stream is stream_before, (
                "Proxy completion during playback must not stop or restart active stream"
            )

            # Pause resets audio fade_gain immediately to 1.0
            win._stop_playback()
            assert not win._is_playing and abs(win._audio_player.fade_gain - 1.0) < 1e-6

            # Race protection: rapid start -> immediate cancel leaves no active stream
            win._start_playback()
            win._stop_playback()
            t_race0 = time.perf_counter()
            while (time.perf_counter() - t_race0) < 0.6:
                app.processEvents()
                time.sleep(0.01)
            assert not win._is_playing and win._play_stream is None

            # Load PQ HDR clip -> HDR->SDR badge auto-shown, toggleable, synced to Export & Undo
            win.load_video(str(pq_clip))
            assert not win.preview.btn_hdr_sdr.isHidden(), "HDR->SDR badge must auto-show on PQ HDR clip"
            assert win.preview.btn_hdr_sdr.isChecked() is True
            assert win.inspector.get_export_config().hdr_to_sdr is True
            win.preview.btn_hdr_sdr.setChecked(False)
            app.processEvents()
            assert win.inspector.get_export_config().hdr_to_sdr is False
            assert win.undo() is True
            app.processEvents()
            assert win.preview.btn_hdr_sdr.isChecked() is True
            assert win.inspector.get_export_config().hdr_to_sdr is True

            # ------------------------------------------------------------------
            # 8) Segment Delete + Undo/Redo + Transition Auto-Disable +
            #    Strict Keep-Range 12-Keyframe Sampling & Single-Tile Refresh
            # ------------------------------------------------------------------
            from core.sampler import extract_keyframes, resample_single_keyframe
            from core.segments import clamp_timestamp_to_owning_range
            import ui.main_window as _mw_mod

            class _StubDet:
                def detect(self, _frame, **_kw):
                    return []

            # 8a) Pure-Python SegmentPlan delete & non-contiguous bounds checks
            p_del = SegmentPlan(
                duration_sec=10.0,
                segments=[
                    VideoSegment("a", 0.0, 3.0, True, "p1"),
                    VideoSegment("b", 3.0, 6.0, False, "cut"),
                    VideoSegment("c", 6.0, 10.0, True, "p2"),
                ],
            )
            assert p_del.can_delete_segment("b") is True
            assert p_del.delete_segment("b") is True
            assert [s.seg_id for s in p_del.segments] == ["a", "c"]
            assert p_del.find_segment_index_at(4.5, strict=True) == -1
            # Expanding 'c' start into deleted gap [3.0, 6.0] is allowed down to 3.0
            lo_c, _hi_c = p_del.segment_bound_limits("c", "start")
            assert abs(lo_c - 3.0) < 1e-4, f"Expected lo=3.0 into deleted gap, got {lo_c}"
            assert p_del.adjust_segment_bounds("c", new_start=4.0) is True
            assert abs(p_del.segments[1].start_sec - 4.0) < 1e-4 and len(p_del.segments) == 2
            # Deleting 'c' leaves only 1 segment 'a', which must refuse further deletion
            assert p_del.delete_segment("c") is True
            assert len(p_del.segments) == 1 and p_del.can_delete_segment("a") is False
            assert p_del.delete_segment("a") is False
            # Protecting sole enabled segment when disabled segments exist
            p_guard = SegmentPlan(
                duration_sec=10.0,
                segments=[
                    VideoSegment("d1", 0.0, 4.0, False, ""),
                    VideoSegment("e1", 4.0, 8.0, True, ""),
                ],
            )
            assert p_guard.can_delete_segment("e1") is False
            assert p_guard.delete_segment("e1") is False
            assert p_guard.can_delete_segment("d1") is True

            # 8b) Strict 12-keyframe extraction & single-tile refresh inside owning keep segment
            stub_det = _StubDet()
            single_keep = [(0.80, 2.20)]
            _m1, kfs_single = extract_keyframes(
                sdr_clip, num_samples=12, detector=stub_det, keep_ranges=single_keep, hdr_tonemap=False
            )
            assert len(kfs_single) == 12, f"Expected 12 keyframes, got {len(kfs_single)}"
            for kf in kfs_single:
                assert 0.80 - 1e-3 <= kf.timestamp <= 2.20 + 1e-3, (
                    f"Single-keep keyframe leaked outside [0.80, 2.20]: {kf.timestamp:.3f}s"
                )

            multi_keep = [(0.20, 1.00), (2.00, 2.80)]
            _m2, kfs_multi = extract_keyframes(
                sdr_clip, num_samples=12, detector=stub_det, keep_ranges=multi_keep, hdr_tonemap=False
            )
            assert len(kfs_multi) == 12
            in_seg1 = sum(1 for kf in kfs_multi if 0.20 - 1e-3 <= kf.timestamp <= 1.00 + 1e-3)
            in_seg2 = sum(1 for kf in kfs_multi if 2.00 - 1e-3 <= kf.timestamp <= 2.80 + 1e-3)
            assert in_seg1 + in_seg2 == 12 and in_seg1 >= 4 and in_seg2 >= 4, (
                f"Multi-keep keyframes leaked or unbalanced: seg1={in_seg1}, seg2={in_seg2}, "
                f"ts={[round(k.timestamp, 3) for k in kfs_multi]}"
            )
            # Single-tile refresh anchored in seg1 (0.90s) with +3.0s offset must stay in seg1 [0.20, 1.00]
            clamped_own = clamp_timestamp_to_owning_range(0.90, 3.90, multi_keep)
            assert 0.20 <= clamped_own <= 1.00, f"Owning clamp jumped across gap: {clamped_own}"
            kf_ref = resample_single_keyframe(
                sdr_clip,
                sample_index=0,
                target_timestamp=3.90,
                detector=stub_det,
                keep_ranges=multi_keep,
                anchor_timestamp=0.90,
                hdr_tonemap=False,
            )
            assert kf_ref is not None and 0.20 - 1e-3 <= kf_ref.timestamp <= 1.00 + 1e-3, (
                f"Single-tile refresh leaked out of owning segment [0.20, 1.00]: {kf_ref.timestamp if kf_ref else None}"
            )

            # 8c) Headless MainWindow delete button, transition disable, Undo/Redo, Reset & Top-Bar Pick Target
            win.load_video(str(sdr_clip))
            app.processEvents()
            assert win.segment_plan is not None
            # Initially 1 segment -> delete button must be disabled
            assert len(win.inspector._trim_rows) == 1
            assert win.inspector._trim_rows[0]["btn_del"].isEnabled() is False

            # Split into 3 enabled segments -> transitions enabled, delete buttons enabled
            assert win.segment_plan.split_at(1.0) is True
            win._apply_trim_mutation(True, "test_split1")
            assert win.segment_plan.split_at(2.0) is True
            win._apply_trim_mutation(True, "test_split2")
            app.processEvents()
            assert len(win.segment_plan.segments) == 3
            assert win.inspector.combo_transition.isEnabled() is True
            assert all(r["btn_del"].isEnabled() for r in win.inspector._trim_rows)

            # Delete middle & last segment via UI signal -> 1 segment left
            mid_id = win.segment_plan.segments[1].seg_id
            last_id = win.segment_plan.segments[2].seg_id
            win.inspector.segment_delete_requested.emit(mid_id)
            app.processEvents()
            assert len(win.segment_plan.segments) == 2
            win.inspector.segment_delete_requested.emit(last_id)
            app.processEvents()
            assert len(win.segment_plan.segments) == 1
            assert win.inspector._trim_rows[0]["btn_del"].isEnabled() is False, "Last segment delete button must disable"
            assert win.inspector.combo_transition.isEnabled() is False, "Transition must grey out when 1 segment remains"
            assert win.inspector.chk_intro_fade.isEnabled() is True and win.inspector.chk_outro_fade.isEnabled() is True

            # Top-Bar Pick Target click (emits clicked(False)) must still pass active keep_ranges [(0.0, 1.0)]
            captured_keep: list[object] = []

            class _FakePicker:
                class DialogCode:
                    Accepted = 1

                def __init__(self, **kwargs) -> None:
                    captured_keep.append(kwargs.get("keep_ranges"))
                    self.keyframes = []
                    self.detector = kwargs.get("detector")
                    self.reid_extractor = None
                    self.face_extractor = None
                    self.track_result = None
                    self.identity_bank = None

                def active_keep_ranges(self):
                    return captured_keep[-1]

                def exec(self) -> int:
                    return 0

            orig_picker_cls = _mw_mod.TargetPickerDialog
            _mw_mod.TargetPickerDialog = _FakePicker  # type: ignore[assignment]
            try:
                win.btn_pick_target.click()
                app.processEvents()
            finally:
                _mw_mod.TargetPickerDialog = orig_picker_cls  # type: ignore[assignment]
            assert len(captured_keep) == 1 and captured_keep[0] is not None, (
                f"Top Bar btn_pick_target dropped keep_ranges: {captured_keep}"
            )
            kr0 = captured_keep[0]
            assert len(kr0) == 1 and abs(kr0[0][0] - 0.0) < 0.05 and abs(kr0[0][1] - 1.0) < 0.05, (
                f"Unexpected keep_ranges from Top Bar Pick Target: {kr0}"
            )

            # Ctrl+Z Undo restores deleted segments; Redo re-deletes; Reset restores full video
            assert win.undo() is True
            app.processEvents()
            assert len(win.segment_plan.segments) == 2 and win.inspector.combo_transition.isEnabled() is True
            assert win.redo() is True
            app.processEvents()
            assert len(win.segment_plan.segments) == 1 and win.inspector.combo_transition.isEnabled() is False
            win._on_segment_reset_requested()
            app.processEvents()
            assert win.segment_plan.is_full_single_segment() is True

            # ------------------------------------------------------------------
            # 9. HDR VRAM Scale / Clock-Aware Drop, Segmented Proxy, Edge Audition & Audio Scrubbing
            # ------------------------------------------------------------------
            print("    [9/9] Verifying HDR VRAM scale, clock-aware drop, range proxy, edge audition & audio scrub...", flush=True)
            from PySide6.QtCore import QSettings as _QSettings
            from core.preview_player import (
                AudioScrubPlayer,
                PreviewVideoStream,
                ProxyCoverageMap,
                compute_proxy_target_ranges,
                generate_segmented_preview_proxy,
            )
            from core.waveform import (
                DEFAULT_SCRUB_SAMPLE_RATE,
                MAX_SCRUB_AUDIO_BYTES,
                choose_scrub_sample_rate,
                extract_audio_waveform,
                slice_scrub_audio_chunk,
            )
            from ui.main_window import load_audio_scrub_setting, save_audio_scrub_setting

            # 9a) HDR VRAM scale ladder & 0.8s hybrid seek command + clock-aware producer drop
            if safe_cuda_available()[0]:
                pq_meta_9 = VideoReader.probe(pq_clip)
                hdr_stream = PreviewVideoStream(
                    path=str(pq_clip),
                    meta=pq_meta_9,
                    start_time=2.2,
                    proxy_max_dim=960,
                    hdr_tonemap=True,
                )
                hdr_modes = hdr_stream._candidate_modes()
                assert hdr_modes[0] == "hdr_cuda_scale_bgr48", f"Expected VRAM scale first: {hdr_modes}"
                cmd_vram = hdr_stream._build_ffmpeg_cmd(ff, "hdr_cuda_scale_bgr48")
                cmd_str = " ".join(cmd_vram)
                assert "scale_cuda=" in cmd_str and "format=p010le,hwdownload,format=p010le" in cmd_str
                assert "0.800000" in cmd_vram

            # 9b) Synthesize 10s A/V clip for segmented proxy & audio scrubbing tests
            import subprocess as _sp

            av10_clip = tdp / "av_10s.mp4"
            _sp.run(
                [
                    ff, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=10",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=10",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k",
                    str(av10_clip),
                ],
                check=True,
                **subprocess_no_window_kwargs(),
            )
            av10_meta = VideoReader.probe(av10_clip)

            # Clock-aware producer drop check: push master_pts well ahead and confirm stream drops stale frames
            drop_stream = PreviewVideoStream(
                path=str(av10_clip),
                meta=av10_meta,
                start_time=0.0,
                proxy_max_dim=320,
                hdr_tonemap=False,
                use_hw_decode=False,
            )
            drop_stream.update_master_pts(4.0)
            assert drop_stream.start() is True
            try:
                t_wait = time.perf_counter()
                while drop_stream.producer_dropped_count == 0 and (time.perf_counter() - t_wait) < 2.0:
                    time.sleep(0.02)
                assert drop_stream.producer_dropped_count > 0, "Expected clock-aware producer frame drops"
            finally:
                drop_stream.close()

            # Compute buffered kept-segment ranges (+/-2.5s pad) & full-coverage bypass
            plan_cut = SegmentPlan(
                duration_sec=10.0,
                segments=[VideoSegment("seg_1", 4.0, 6.0, enabled=True)],
            )
            r_buf = compute_proxy_target_ranges(plan_cut, 10.0, pad_sec=2.5)
            assert r_buf == [(1.5, 8.5)], f"Unexpected buffered proxy range: {r_buf}"
            plan_wide = SegmentPlan(
                duration_sec=10.0,
                segments=[VideoSegment("seg_1", 1.0, 9.5, enabled=True)],
            )
            assert compute_proxy_target_ranges(plan_wide, 10.0, pad_sec=2.5) is None

            # Real segmented proxy generation & ProxyCoverageMap PTS resolution
            pmap = generate_segmented_preview_proxy(
                source_path=av10_clip,
                meta=av10_meta,
                target_ranges=[(4.0, 6.0)],
                proxy_max_dim=320,
                prefer_nvenc=False,
                hdr_tonemap=False,
                low_priority=True,
            )
            try:
                assert not pmap.is_full and len(pmap.spans) == 1
                sp_hit = pmap.resolve(5.0)
                assert sp_hit is not None and abs(sp_hit.src_start - 4.0) < 1e-3
                assert pmap.resolve(1.0) is None
                prx_meta = VideoReader.probe(sp_hit.proxy_path)
                assert 1.7 <= prx_meta.duration <= 2.3, f"Unexpected segmented proxy dur: {prx_meta.duration}"
            finally:
                pmap.cleanup()
                assert not pmap

            # 9c) In-memory scrub PCM cache, 64MB cap, 5ms raised-cosine envelope & AudioScrubPlayer
            wf_scrub = extract_audio_waveform(
                av10_clip,
                duration_sec=10.0,
                sample_rate=DEFAULT_SCRUB_SAMPLE_RATE,
                retain_scrub_pcm=True,
            )
            assert wf_scrub is not None and wf_scrub.num_bins == 3000
            assert wf_scrub.has_scrub_audio and wf_scrub.scrub_sample_rate == DEFAULT_SCRUB_SAMPLE_RATE
            assert wf_scrub.scrub_pcm_i16 is not None and wf_scrub.scrub_pcm_i16.nbytes <= MAX_SCRUB_AUDIO_BYTES

            # Long-clip RAM safety: 1-hour clip drops sample rate so total stays <= 64MB
            sr_long = choose_scrub_sample_rate(3600.0)
            assert 8000 <= sr_long < DEFAULT_SCRUB_SAMPLE_RATE
            assert int(sr_long * 2 * 3600.0) <= MAX_SCRUB_AUDIO_BYTES

            chunk_start = slice_scrub_audio_chunk(
                wf_scrub.scrub_pcm_i16, wf_scrub.scrub_sample_rate, 3.0, duration_ms=120.0, fade_ms=5.0, anchor="start"
            )
            chunk_end = slice_scrub_audio_chunk(
                wf_scrub.scrub_pcm_i16, wf_scrub.scrub_sample_rate, 6.0, duration_ms=120.0, fade_ms=5.0, anchor="end"
            )
            assert len(chunk_start) > 1000 and len(chunk_end) > 1000
            arr_s = np.frombuffer(chunk_start, dtype="<i2")
            arr_e = np.frombuffer(chunk_end, dtype="<i2")
            assert int(arr_s[0]) == 0 and int(arr_s[-1]) == 0, "Start scrub chunk must fade cleanly to zero"
            assert int(arr_e[0]) == 0 and int(arr_e[-1]) == 0, "End scrub chunk must fade cleanly to zero"
            assert int(np.abs(arr_s).max()) > 500 and int(np.abs(arr_e).max()) > 500
            assert slice_scrub_audio_chunk(
                wf_scrub.scrub_pcm_i16, wf_scrub.scrub_sample_rate, 3.0, volume=0.0
            ) == b""

            sp_player = AudioScrubPlayer()
            sp_player.set_waveform(wf_scrub)
            assert sp_player.play_snippet(2.0, duration_ms=100.0, throttle_ms=80.0, anchor="start") is True
            assert sp_player.play_snippet(2.1, duration_ms=100.0, throttle_ms=80.0, anchor="start") is False  # throttled
            sp_player.set_muted(True)
            assert sp_player.play_snippet(2.2, duration_ms=100.0, throttle_ms=0.0, anchor="start") is False
            sp_player.set_muted(False)
            sp_player.set_enabled(False)
            assert sp_player.play_snippet(2.2, duration_ms=100.0, throttle_ms=0.0, anchor="start") is False
            sp_player.stop()

            # QSettings persistence for audio scrub toggle
            qs_scrub = _QSettings(str(tdp / "audio_scrub_test.ini"), _QSettings.Format.IniFormat)
            assert load_audio_scrub_setting(qs_scrub) is True
            save_audio_scrub_setting(False, qs_scrub)
            assert load_audio_scrub_setting(qs_scrub) is False
            save_audio_scrub_setting(True, qs_scrub)
            assert load_audio_scrub_setting(qs_scrub) is True

            # 9d) Headless MainWindow: Live Scrub + directional 120ms scrub audio + Head/Tail 2.5s audition
            win.load_video(str(av10_clip))
            app.processEvents()
            win._audio_scrub_player.set_waveform(wf_scrub)
            win.segment_plan = SegmentPlan(
                duration_sec=10.0,
                segments=[VideoSegment("seg_1", 3.0, 7.0, enabled=True)],
                outro_fade_enabled=True,
                outro_fade_sec=1.0,
            )
            win._sync_segment_ui()
            app.processEvents()
            assert len(win.inspector._trim_rows) == 1
            row0 = win.inspector._trim_rows[0]
            assert "btn_s_prev" in row0 and "btn_e_prev" in row0

            # Nudge Start +0.1s -> Live Scrub jumps to 3.1s & triggers 120ms 'start' audio snippet
            win._audio_scrub_player._last_trigger_ts = 0.0
            win.inspector._emit_segment_nudge("seg_1", "start", +0.10)
            app.processEvents()
            assert abs(win._pts_for_frame(win._current_frame_idx) - 3.10) < 0.08
            info_s = win._audio_scrub_player.last_snippet_info
            assert info_s is not None and info_s[2] == "start" and abs(info_s[1] - 120.0) < 1e-3

            # Nudge End -0.1s -> Live Scrub jumps to 6.9s & triggers 120ms 'end' audio snippet
            win._audio_scrub_player._last_trigger_ts = 0.0
            win.inspector._emit_segment_nudge("seg_1", "end", -0.10)
            app.processEvents()
            assert abs(win._pts_for_frame(win._current_frame_idx) - 6.90) < 0.08
            info_e = win._audio_scrub_player.last_snippet_info
            assert info_e is not None and info_e[2] == "end" and abs(info_e[1] - 120.0) < 1e-3

            # One-click Head (2.5s) & Tail (2.5s to end with Outro fade) audition
            win.inspector.segment_preview_edge_requested.emit("seg_1", "head")
            app.processEvents()
            assert win._preview_stop_pts is not None and abs(win._preview_stop_pts - (3.10 + 2.5)) < 0.05
            win._stop_playback()
            assert win._preview_stop_pts is None

            win.inspector.segment_preview_edge_requested.emit("seg_1", "tail")
            app.processEvents()
            assert win._preview_stop_pts is not None and abs(win._preview_stop_pts - 6.90) < 0.05
            assert abs(win._pts_for_frame(win._current_frame_idx) - (6.90 - 2.5)) < 0.08
            win._stop_playback()
            assert win._preview_stop_pts is None

            # Toolbar Audio Scrub toggle sync
            win.preview.set_audio_scrub_enabled(False, emit=True)
            app.processEvents()
            assert win._audio_scrub_enabled is False and win._audio_scrub_player.is_enabled is False
            win.preview.set_audio_scrub_enabled(True, emit=True)
            app.processEvents()
            assert win._audio_scrub_enabled is True and win._audio_scrub_player.is_enabled is True
        finally:
            win.close()
            app.processEvents()
        assert not win._scrubber_async.is_alive
        assert len(win._orphan_playback_workers) == 0

    print(
        f"    OK [v3.3.0]: {pq_summary} | {hlg_summary} | "
        f"master_fade(single/merge/batch+RMS)=OK | warmup=OK | async_play={start_call_ms:.1f}ms(<50ms) | "
        f"auto_proxy_gates=OK | hdr_badge+undo=OK | seg_delete+keep_range_12kf=OK | "
        f"hdr_vram_scale+drop+range_proxy+edge_audition+audio_scrub=OK.",
        flush=True,
    )


def run_v340_tests() -> None:
    """v3.4.0 Phase 1 + Phase 2 verification: 5-column Menu Bar, de-duplication, 6 View toggles,
    Output Folder UX (Export tab only, Color tab untouched), GitHub Update Checker,
    PyInstaller native Splash PNG, Single-Instance Guard, and Source <-> Output smart preview."""
    import io
    import json
    import os
    import tempfile
    import time
    import uuid

    import numpy as np
    from PIL import Image
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from core.paths import (
        APP_NAME,
        APP_VERSION,
        SingleInstanceGuard,
        build_reveal_in_explorer_cmd,
        should_bypass_single_instance,
    )
    from core.update_checker import (
        UpdateCheckResult,
        check_github_latest_release,
        is_newer_version,
        parse_version_tuple,
        should_suppress_auto_update_check,
    )
    from scripts.generate_splash import SPLASH_HEIGHT, SPLASH_WIDTH, generate_splash_image
    from ui.i18n import LANG_EN, LANG_JA, LANG_KO, LANG_ZH_TW, get_language, set_language
    from ui.main_window import (
        MainWindow,
        ShortcutsDialog,
        UpdateAvailableDialog,
        load_view_setting,
        save_view_setting,
    )
    from ui.theme import DARK_STUDIO_QSS

    print(
        "[Test-v340] Running v3.4.0 Phase 1+2+3 (Menu Bar, View Toggles, Output Folder, Update Checker, Splash, Mutex, Source<->Output & .afproj Project IO)...",
        flush=True,
    )

    # 1) Explorer reveal command builder
    with tempfile.TemporaryDirectory(prefix="af_v340_") as td:
        td_path = Path(td)
        fake_mp4 = td_path / "sakura fancam.mp4"
        fake_mp4.write_bytes(b"fake")
        cmd_file = build_reveal_in_explorer_cmd(fake_mp4)
        cmd_dir = build_reveal_in_explorer_cmd(td_path)
        if os.name == "nt":
            assert cmd_file[0].lower() == "explorer.exe"
            assert cmd_file[1].startswith("/select,") and "sakura fancam.mp4" in cmd_file[1]
            assert cmd_dir[0].lower() == "explorer.exe"
            assert not cmd_dir[1].startswith("/select,")

        # 2) GitHub Update Checker version parsing & offline/mock API handling
        assert parse_version_tuple("v3.4.0") == (3, 4, 0)
        assert parse_version_tuple("3.10.2-beta.1") == (3, 10, 2)
        assert is_newer_version("3.4.0", "3.3.0") is True
        assert is_newer_version("v3.10.0", "3.4.0") is True
        assert is_newer_version("v3.3.0", "3.3.0") is False
        assert is_newer_version("3.2.9", "3.3.0") is False

        assert should_suppress_auto_update_check(argv=["--smoke-test"], environ={}) is True
        assert should_suppress_auto_update_check(argv=["--test-v340"], environ={}) is True
        assert should_suppress_auto_update_check(argv=[], environ={"QT_QPA_PLATFORM": "offscreen"}) is True
        assert should_suppress_auto_update_check(argv=[], environ={"AUTOFANCAM_SKIP_UPDATE_CHECK": "1"}) is True
        assert should_suppress_auto_update_check(argv=[], environ={}) is False

        class _MockResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.close()
                return False

        def _mock_newer(req, timeout=3.5):
            assert timeout <= 5.0
            payload = {
                "tag_name": "v9.9.0",
                "name": "AutoFancam Studio v9.9.0",
                "body": "- Standard 5-column Menu Bar\n- Better performance",
                "html_url": "https://github.com/maplensakura/AutoFancamStudio/releases/tag/v9.9.0",
                "published_at": "2026-12-26T00:00:00Z",
            }
            return _MockResp(json.dumps(payload).encode("utf-8"))

        def _mock_same(req, timeout=3.5):
            payload = {"tag_name": f"v{APP_VERSION}", "name": f"v{APP_VERSION}", "body": ""}
            return _MockResp(json.dumps(payload).encode("utf-8"))

        def _mock_offline(req, timeout=3.5):
            raise OSError("Network unreachable")

        res_new = check_github_latest_release(current_version="3.3.0", urlopen_fn=_mock_newer)
        assert res_new.status == "update_available" and res_new.has_update is True
        assert res_new.latest_version == "9.9.0" and "Menu Bar" in res_new.release_notes

        res_same = check_github_latest_release(current_version=APP_VERSION, urlopen_fn=_mock_same)
        assert res_same.status == "up_to_date" and res_same.has_update is False

        res_err = check_github_latest_release(current_version=APP_VERSION, urlopen_fn=_mock_offline)
        assert res_err.status == "error" and res_err.has_update is False and "OSError" in res_err.error_message

        # 3) Splash Screen PNG generator & PyInstaller spec integration
        splash_out = td_path / "test_splash.png"
        generate_splash_image(
            output_path=splash_out,
            app_name=APP_NAME,
            version="9.8.7",
            icon_path=Path(__file__).resolve().parent / "assets" / "app_icon.ico",
        )
        assert splash_out.is_file()
        with Image.open(splash_out) as simg:
            assert simg.size == (SPLASH_WIDTH, SPLASH_HEIGHT)
            arr = np.asarray(simg.convert("RGB"))
            # Ensure no #FF00FF Windows transparent magenta key leaks into splash artwork
            mag = (arr[:, :, 0] == 255) & (arr[:, :, 1] == 0) & (arr[:, :, 2] == 255)
            assert not np.any(mag), "Splash image must not contain #FF00FF magenta pixels"
            assert float(arr.std()) > 10.0

        root_dir = Path(__file__).resolve().parent
        assert (root_dir / "assets" / "splash.png").is_file(), "assets/splash.png must exist"
        spec_txt = (root_dir / "AutoFancamStudio.spec").read_text(encoding="utf-8")
        assert "Splash(" not in spec_txt and "splash.binaries" not in spec_txt and "splash.datas" not in spec_txt
        assert "ui.splash_screen" in spec_txt
        for _tk_mod in ("tkinter", "_tkinter", "tcl", "tk"):
            assert f'"{_tk_mod}"' in spec_txt or f"'{_tk_mod}'" in spec_txt
        assert "core.update_checker" in spec_txt
        main_txt = (root_dir / "main.py").read_text(encoding="utf-8")
        assert "pyi_splash" not in main_txt
        from ui.splash_screen import SplashScreen, resolve_splash_icon_path

        assert resolve_splash_icon_path() is not None

        # 4) Single-Instance Guard + bypass rules
        assert should_bypass_single_instance(argv=["--smoke-test"], environ={}) is True
        assert should_bypass_single_instance(argv=["--probe-ort-cuda"], environ={}) is True
        assert should_bypass_single_instance(argv=["--allow-multi-instance"], environ={}) is True
        assert should_bypass_single_instance(argv=["--test-v340"], environ={}) is True
        assert should_bypass_single_instance(argv=[], environ={"QT_QPA_PLATFORM": "offscreen"}) is True
        assert should_bypass_single_instance(argv=[], environ={}) is False

        mutex_name = f"Local\\AutoFancamStudio_TestMutex_{uuid.uuid4().hex}"
        g1 = SingleInstanceGuard(name=mutex_name)
        g2 = SingleInstanceGuard(name=mutex_name)
        try:
            assert g1.acquire() is True and g1.acquired is True
            assert g2.acquire() is False and g2.acquired is False
            g1.release()
            assert g1.acquired is False
            assert g2.acquire() is True and g2.acquired is True
        finally:
            g1.release()
            g2.release()

        # 5) QSettings View Toggle round-trip (isolated temp INI)
        ini_path = str(td_path / "view_settings.ini")
        st = QSettings(ini_path, QSettings.Format.IniFormat)
        assert load_view_setting("view/inspector", settings=st) is True
        assert load_view_setting("view/thirds", settings=st) is False
        save_view_setting("view/inspector", False, settings=st)
        save_view_setting("view/thirds", True, settings=st)
        assert load_view_setting("view/inspector", settings=st) is False
        assert load_view_setting("view/thirds", settings=st) is True

        # 6) Headless MainWindow UI verification: 5-column Menu Bar, De-duplication,
        #    6 View Toggles, Output Folder UX (Adjustment #1: Color tab untouched),
        #    ShortcutsDialog & UpdateAvailableDialog
        for tok in ("QMenuBar", "QMenu::item", "OutputFolderButton", "StatusLinkButton", "VersionBadgeButton"):
            assert tok in DARK_STUDIO_QSS, f"Missing QSS rule {tok} in DARK_STUDIO_QSS"

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        _sp = SplashScreen()
        try:
            assert _sp._version_label.text() == f"v{APP_VERSION}"
            _sp.set_progress(45, "Loading...")
            assert _sp._progress_bar.value() == 45
            assert _sp._percent_label.text() == "45%"
        finally:
            _sp.finish(None, fade_ms=0)
        orig_lang = get_language()
        win = MainWindow(suppress_tutorial=True, suppress_model_setup=True)
        try:
            # Verify exactly 5 top-level menus
            top_menus = [a.menu() for a in win.menuBar().actions() if a.menu() is not None]
            assert len(top_menus) == 5, f"Expected 5 top-level menus, got {len(top_menus)}"
            assert top_menus == [
                win.menu_file,
                win.menu_edit,
                win.menu_view,
                win.menu_tools,
                win.menu_help,
            ]

            # Verify Top Bar & Preview Toolbar de-duplication
            for removed_top in (
                "btn_save_preset",
                "btn_load_preset",
                "btn_about",
                "btn_tutorial",
                "lbl_language",
                "combo_language",
            ):
                assert not hasattr(win, removed_top), f"{removed_top} should have been moved to Menu Bar"
            for removed_prev in ("btn_thirds", "btn_safe", "btn_eyedropper", "combo_wb_patch"):
                assert not hasattr(win.preview, removed_prev), (
                    f"preview.{removed_prev} should have been removed/deduped"
                )
            # Color tab keeps its sole WB Eyedropper & 3x3/5x5 patch selector intact
            assert hasattr(win.inspector, "btn_wb_eyedropper") and hasattr(win.inspector, "combo_wb_patch")

            # Verify all 6 View toggles drive real widget/display state (without polluting user QSettings)
            win.set_inspector_visible(False, persist=False)
            assert win.inspector.isHidden() and not win.act_view_inspector.isChecked()
            win.set_inspector_visible(True, persist=False)
            assert not win.inspector.isHidden() and win.act_view_inspector.isChecked()

            win.set_scope_visible(False, persist=False)
            assert not win.inspector.is_scope_visible() and win.inspector.color_scope.isHidden()
            win.set_scope_visible(True, persist=False)
            assert win.inspector.is_scope_visible() and not win.inspector.color_scope.isHidden()

            win.set_tracking_overlay_visible(False, persist=False)
            assert win.preview.is_tracking_overlay_visible() is False
            win.set_tracking_overlay_visible(True, persist=False)
            assert win.preview.is_tracking_overlay_visible() is True

            win.set_thirds_visible(True, persist=False)
            assert win.preview.is_thirds_visible() is True
            win.set_thirds_visible(False, persist=False)
            assert win.preview.is_thirds_visible() is False

            win.set_safe_zone_visible(True, persist=False)
            assert win.preview.is_safe_zone_visible() is True
            win.set_safe_zone_visible(False, persist=False)
            assert win.preview.is_safe_zone_visible() is False

            win.set_waveform_visible(False, persist=False)
            assert win.timeline.is_waveform_visible() is False
            win.set_waveform_visible(True, persist=False)
            assert win.timeline.is_waveform_visible() is True

            # Verify Output Folder UX (Adjustment #1: Top Bar + Status Bar + Export tab ONLY; Color tab untouched)
            assert win.btn_open_output.isHidden()
            assert win.btn_status_open_output.isHidden()
            assert not win.act_open_output_dir.isEnabled()
            assert win.inspector.gb_last_export.isHidden()

            win._record_last_export(str(fake_mp4), is_dir=False, summary="1440x2560 · hevc_nvenc")
            assert not win.btn_open_output.isHidden()
            assert not win.btn_status_open_output.isHidden()
            assert win.act_open_output_dir.isEnabled()
            assert not win.inspector.gb_last_export.isHidden()
            # Ensure gb_last_export is inside Export tab (index 4), NOT inside Color tab (index 2)
            color_tab_w = win.inspector.tabs.widget(2)
            export_tab_w = win.inspector.tabs.widget(4)
            assert win.inspector.gb_last_export.isAncestorOf(win.inspector.btn_export_open_folder)
            assert export_tab_w.isAncestorOf(win.inspector.gb_last_export)
            assert not color_tab_w.isAncestorOf(win.inspector.gb_last_export)

            # Verify 4-language Menu Bar retranslation
            seen_file_titles: set[str] = set()
            for lc in (LANG_ZH_TW, LANG_EN, LANG_JA, LANG_KO):
                win.set_language_code(lc, persist=False)
                app.processEvents()
                seen_file_titles.add(win.menu_file.title())
                assert win._lang_actions[lc].isChecked() is True
                assert win.act_check_updates.text().strip()
            assert len(seen_file_titles) == 4, f"Expected 4 localized File menu titles, got {seen_file_titles}"

            # Verify ShortcutsDialog & UpdateAvailableDialog instantiate cleanly
            dlg_sc = ShortcutsDialog(parent=win)
            dlg_sc.close()
            dlg_upd = UpdateAvailableDialog(res_new, parent=win)
            assert "models/" in dlg_upd.findChildren(type(win.lbl_hw_mode))[3].text() or any(
                "models/" in lb.text() for lb in dlg_upd.findChildren(type(win.lbl_hw_mode))
            )
            dlg_upd._on_skip()
            assert dlg_upd.skipped_chosen is True
            dlg_upd.close()

            # Verify version badge reacts cleanly to update available & silent offline error
            win._on_update_check_finished(res_err, is_manual=False)
            assert win.btn_version_badge.property("updateAvailable") is False
            win._latest_update_result = res_new
            win._refresh_version_badge_ui()
            assert win.btn_version_badge.property("updateAvailable") is True
            assert "9.9.0" in win.btn_version_badge.text()

            # ------------------------------------------------------------------
            # 7) v3.4.0 Phase 2: Source <-> Output Smart Preview Switching,
            #    Aspect Parity, WB Eyedropper Precision, Overlays & Anti-False-Trigger
            # ------------------------------------------------------------------
            from core.color_grade import ColorGradeParams
            from core.tracker import TrackFrame, TrackResult, TrackerConfig
            from core.transform import TransformParams
            from core.video_io import VideoReader
            from core.watermark import WatermarkConfig
            from ui.preview_canvas import compute_source_crop_quad_norm

            assert "PreviewModeSwitch" in DARK_STUDIO_QSS
            assert win.act_view_source_mode.shortcut().toString() == "F3"
            # Verify segmented switch sits at leftmost position (index 0) of PreviewToolbar
            tb_bar = win.preview.mode_switch_frame.parentWidget()
            assert tb_bar is not None and tb_bar.layout().indexOf(win.preview.mode_switch_frame) == 0

            # 4-language retranslation of Source / Output buttons & View menu action
            seen_src_labels: set[str] = set()
            seen_out_labels: set[str] = set()
            for lc in (LANG_ZH_TW, LANG_EN, LANG_JA, LANG_KO):
                win.set_language_code(lc, persist=False)
                app.processEvents()
                seen_src_labels.add(win.preview.btn_mode_source.text())
                seen_out_labels.add(win.preview.btn_mode_output.text())
                assert win.act_view_source_mode.text().strip()
            assert len(seen_src_labels) == 4 and len(seen_out_labels) == 4
            win.set_language_code(LANG_ZH_TW, persist=False)

            # Synthesize a real 1280x720 (16:9) video with warm left / neutral mid / cool right bands
            wide_mp4 = td_path / "phase2_wide_16x9.mp4"
            ff_bin = find_ffmpeg()
            assert ff_bin is not None
            w_src, h_src, fps_src, n_src = 1280, 720, 30, 30
            frame_rgb = np.zeros((h_src, w_src, 3), dtype=np.uint8)
            frame_rgb[:, :360] = (210, 120, 60)       # Left band: warm orange (R=210, G=120, B=60)
            frame_rgb[:, 360:920] = (128, 128, 128)   # Center band: neutral gray
            frame_rgb[:, 920:] = (60, 120, 210)       # Right band: cool blue (R=60, G=120, B=210)
            enc_cmd = [
                ff_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_src}x{h_src}", "-r", str(fps_src),
                "-i", "pipe:0",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", "-preset", "ultrafast",
                str(wide_mp4),
            ]
            proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            raw_bytes = frame_rgb.tobytes()
            for _ in range(n_src):
                proc.stdin.write(raw_bytes)
            proc.stdin.close()
            assert proc.wait(timeout=30) == 0, f"FFmpeg synth failed: {proc.stderr.read().decode('utf-8', 'ignore')}"

            # Enable Smart Auto Export before load_video() to verify anti-false-trigger guard
            win.inspector.chk_auto_apply_rec.setChecked(True)
            win.set_preview_mode("output", rerender=False)
            win.load_video(str(wide_mp4), auto_open_picker=False)
            app.processEvents()
            assert win.preview_mode == "source", (
                f"load_video() must default to Source mode without Smart Auto Export hijacking (got {win.preview_mode!r})"
            )
            assert win.preview.btn_mode_source.isChecked() is True
            assert win.preview.btn_mode_output.isChecked() is False
            assert win.act_view_source_mode.isChecked() is True
            assert win.preview.last_rendered_bgr is not None
            rh, rw = win.preview.last_rendered_bgr.shape[:2]
            assert rw > rh and abs((rw / float(rh)) - (16.0 / 9.0)) < 0.03, (
                f"Source preview must preserve 16:9 aspect ratio, got {rw}x{rh}"
            )
            assert win.preview.display._crop_quad_norm is None
            assert win.preview.display._target_bbox_norm is None

            # Watermark hidden & drag-locked in Source mode
            win.inspector.set_watermark_config(
                WatermarkConfig(enabled=True, mode="text", text="LOCKED_WM")
            )
            win._render_current_frame(sync_fallback=True)
            assert win.preview.display.watermark_draggable is False
            src_with_wm_cfg = win.preview.last_rendered_bgr.copy()
            win.inspector.set_watermark_config(WatermarkConfig(enabled=False))
            win._render_current_frame(sync_fallback=True)
            src_without_wm_cfg = win.preview.last_rendered_bgr.copy()
            assert float(np.max(np.abs(src_with_wm_cfg.astype(np.int16) - src_without_wm_cfg.astype(np.int16)))) == 0.0, (
                "Watermark must be completely hidden in Source mode"
            )

            # Color grading + B/A compare + Stage 5 master fade work in Source mode without switching away
            base_luma = float(win.preview.last_rendered_bgr.mean())
            win.inspector.sl_exposure.set_value(1.5, emit=True)
            app.processEvents()
            assert win.preview_mode == "source", "Color adjustment must stay in Source mode"
            graded_luma = float(win.preview.last_rendered_bgr.mean())
            assert graded_luma > base_luma + 20.0, f"LUT grading must apply in Source mode ({base_luma:.1f} -> {graded_luma:.1f})"
            win.preview.set_compare_toggle(True)
            app.processEvents()
            assert abs(float(win.preview.last_rendered_bgr.mean()) - base_luma) < 3.0, "B/A compare must bypass LUT in Source mode"
            win.preview.set_compare_toggle(False)
            win.inspector.sl_exposure.set_value(0.0, emit=True)
            app.processEvents()

            # Stage 5 Intro Fade at t=0 -> pure black in Source mode
            win.inspector.chk_intro_fade.setChecked(True)
            win.inspector.spin_intro_fade.setValue(0.5)
            win._render_current_frame(sync_fallback=True)
            assert int(win.preview.last_rendered_bgr.max()) == 0, "Stage 5 Intro fade must fade Source frame to pure black at t=0"
            win.inspector.chk_intro_fade.setChecked(False)
            win._render_current_frame(sync_fallback=True)

            # WB Eyedropper coordinate accuracy on Source full-frame (sampling outer left & right strips outside 9:16 crop)
            picked_results: list[object] = []
            win.preview.white_balance_picked.connect(picked_results.append)
            ungraded_src = win.preview._last_ungraded_bgr
            assert ungraded_src is not None
            uh, uw = ungraded_src.shape[:2]
            win.preview._on_canvas_eyedropper_click(int(uw * 0.12), int(uh * 0.50))  # Warm orange left strip
            win.preview._on_canvas_eyedropper_click(int(uw * 0.88), int(uh * 0.50))  # Cool blue right strip
            assert len(picked_results) == 2
            res_warm, res_cool = picked_results[0], picked_results[1]
            assert res_warm.temperature < -10.0, f"Warm left strip must yield negative temperature, got {res_warm.temperature}"
            assert res_cool.temperature > 10.0, f"Cool right strip must yield positive temperature, got {res_cool.temperature}"
            win.inspector.reset_color()
            app.processEvents()

            # Zoom auto-reset & Skin ROI isolation across Source <-> Output switch
            win.preview.display.set_view_zoom(2.5)
            assert win.preview.display.view_zoom > 2.0
            win.act_view_source_mode.trigger()  # F3 / View menu -> switch to Output
            app.processEvents()
            assert win.preview_mode == "output"
            assert abs(win.preview.display.view_zoom - 1.0) < 1e-4, "Switching mode must auto reset_view()"
            win.inspector.color_scope.set_mode("vectorscope")
            win.preview.set_skin_roi((0.35, 0.25, 0.20, 0.20), emit=True)
            assert win.inspector.color_scope._skin_roi is not None
            assert win.preview.display._skin_roi_visible is True
            win.preview.btn_mode_source.click()  # Toolbar -> switch back to Source
            app.processEvents()
            assert win.preview_mode == "source"
            assert win.act_view_source_mode.isChecked() is True
            assert win.preview.display._skin_roi_visible is False
            assert win.inspector.color_scope._skin_roi is None
            win.toggle_preview_mode()  # Back to Output -> Skin ROI restored
            app.processEvents()
            assert win.preview_mode == "output"
            assert win.inspector.color_scope._skin_roi is not None
            assert win.preview.display._skin_roi_visible is True

            # AI tracking completion (apply_track_result) -> auto-switch Source -> Output
            win.set_preview_mode("source")
            assert win.preview_mode == "source"
            meta_w = VideoReader.probe(wide_mp4)
            tr_frames = [
                TrackFrame(
                    frame_index=fi,
                    pts=fi / float(fps_src),
                    raw_center=(640.0, 360.0),
                    smoothed_center=(640.0, 360.0),
                    bbox=(500.0, 100.0, 780.0, 620.0),
                    confidence=0.95,
                    face_similarity=0.80,
                    body_similarity=0.88,
                    state="locked_face",
                )
                for fi in range(n_src)
            ]
            tr_p2 = TrackResult(video_meta=meta_w, config=TrackerConfig(), frames=tr_frames, warnings=[])
            win.apply_track_result(tr_p2)
            app.processEvents()
            assert win.preview_mode == "output", "apply_track_result() must auto-switch to Output mode"
            assert win.preview.btn_mode_output.isChecked() is True
            assert win.act_view_source_mode.isChecked() is False
            oh, ow = win.preview.last_rendered_bgr.shape[:2]
            assert oh > ow and abs((ow / float(oh)) - (9.0 / 16.0)) < 0.03, (
                f"Output preview must render 9:16 portrait crop, got {ow}x{oh}"
            )

            # Tracked Source-mode overlay: projected crop quad (including rotation) & target bbox
            win.set_preview_mode("source")
            app.processEvents()
            quad = win.preview.display._crop_quad_norm
            bbox_n = win.preview.display._target_bbox_norm
            assert quad is not None and len(quad) == 4
            xs_q = [pt[0] for pt in quad]
            ys_q = [pt[1] for pt in quad]
            assert 0.0 <= min(xs_q) and max(xs_q) <= 1.0 and 0.0 <= min(ys_q) and max(ys_q) <= 1.0
            assert abs((max(xs_q) - min(xs_q)) - ((9.0 / 16.0) / (16.0 / 9.0))) < 0.03
            assert bbox_n is not None
            assert abs(bbox_n[0] - (500.0 / 1280.0)) < 1e-3 and abs(bbox_n[2] - (280.0 / 1280.0)) < 1e-3
            # Verify rotated crop quad stays inside [0, 1] bounds & canvas paints cleanly
            rot_quad = compute_source_crop_quad_norm(
                1280, 720, (640.0, 360.0), TransformParams.from_aspect("9:16", zoom=1.2, rotation_deg=8.0)
            )
            assert all(-0.01 <= px <= 1.01 and -0.01 <= py <= 1.01 for px, py in rot_quad)
            _ = win.preview.display.grab()
            win.set_tracking_overlay_visible(False, persist=False)
            _ = win.preview.display.grab()
            win.set_tracking_overlay_visible(True, persist=False)

            # Manual framing / aspect / stabilization edits in Source mode -> auto-switch to Output
            win.set_preview_mode("source")
            assert win.preview_mode == "source"
            win.inspector.sl_zoom.set_value(1.30, emit=True)
            app.processEvents()
            assert win.preview_mode == "output", "Manual Zoom edit in Source mode must auto-switch to Output"

            win.set_preview_mode("source")
            assert win.preview_mode == "source"
            idx_23 = win.combo_aspect.findData("2:3")
            assert idx_23 >= 0
            win.combo_aspect.setCurrentIndex(idx_23)
            app.processEvents()
            assert win.preview_mode == "output", "Manual Aspect Ratio change in Source mode must auto-switch to Output"

            win.set_preview_mode("source")
            assert win.preview_mode == "source"
            win.inspector.chk_stationary_lock.setChecked(not win.inspector.chk_stationary_lock.isChecked())
            app.processEvents()
            assert win.preview_mode == "output", "Manual Stabilization toggle in Source mode must auto-switch to Output"

            # ------------------------------------------------------------------
            # 8) v3.4.0 Phase 3: .afproj Save / Load, Compact TrackResult,
            #    Base64 float32 IdentityBank & Exclusions (Re-Lock Ready),
            #    Large-Frame Compression Benchmark, Relink + Mismatch Guard,
            #    Recent Projects, Dirty '*' Prompt & Anti-Smart-Auto-Export Override
            # ------------------------------------------------------------------
            import shutil
            from core.exporter import ExportCodec, RateControlMode
            from core.project_io import (
                PROJECT_EXTENSION,
                PROJECT_SCHEMA_VERSION,
                ProjectFormatError,
                SourceVideoRef,
                StudioProject,
                check_source_video_compatibility,
                load_project,
                resolve_source_video_path,
                save_project,
            )
            from core.reid import BodyFeature, _l2_normalize
            from core.sampler import IdentityBank, IdentitySampleRecord
            from core.segments import ExportMode, SegmentPlan, TransitionType
            from core.tracker import ExcludedImpostorEntry, SessionImpostorExclusions, WarningMarker
            from main import resolve_launch_targets
            from ui.main_window import (
                MAX_RECENT_PROJECTS,
                add_recent_project,
                clear_recent_projects,
                load_recent_projects,
                should_suppress_unsaved_prompt,
            )

            # 8a) Spec hiddenimports & zero-Qt / zero-pickle static guards
            assert "core.project_io" in spec_txt, "AutoFancamStudio.spec must include core.project_io"
            proj_io_src = (root_dir / "core" / "project_io.py").read_text(encoding="utf-8")
            assert "PySide6" not in proj_io_src, "core/project_io.py must have zero Qt dependencies"
            assert "import pickle" not in proj_io_src, "core/project_io.py must not use pickle"

            # 8b) CLI --project & positional double-click launch target resolution
            lv, lp, lqt = resolve_launch_targets(None, None, ["C:\\tmp\\demo.afproj", "--style", "Fusion"])
            assert lv is None and lp == "C:\\tmp\\demo.afproj" and lqt == ["--style", "Fusion"]
            lv2, lp2, lqt2 = resolve_launch_targets("a.mp4", "b.afproj", ["--foo"])
            assert lv2 is None and lp2 == "b.afproj" and lqt2 == ["--foo"]
            lv3, lp3, lqt3 = resolve_launch_targets(None, None, ["clip.mp4"])
            assert lv3 == "clip.mp4" and lp3 is None and lqt3 == []

            # 8c) Core StudioProject round-trip: gzip + plaintext + IdentityBank/Exclusions exact f32 + Re-Lock match
            rng = np.random.default_rng(340)
            f_pos = _l2_normalize(rng.standard_normal(512).astype(np.float32))
            f_neg = _l2_normalize(rng.standard_normal(512).astype(np.float32))
            b_pos = _l2_normalize(rng.standard_normal(960).astype(np.float32))
            c_pos = _l2_normalize(rng.standard_normal(176).astype(np.float32))
            b_neg = _l2_normalize(rng.standard_normal(960).astype(np.float32))
            c_neg = _l2_normalize(rng.standard_normal(176).astype(np.float32))

            bank_rt = IdentityBank()
            bank_rt.face_embeddings = [f_pos.copy()]
            bank_rt.negative_face_embeddings = [f_neg.copy()]
            bank_rt.body_embeddings = [b_pos.copy()]
            bank_rt.color_descriptors = [c_pos.copy()]
            bank_rt.negative_body_embeddings = [b_neg.copy()]
            bank_rt.negative_color_descriptors = [c_neg.copy()]
            bank_rt.samples = [
                IdentitySampleRecord(
                    timestamp=0.2,
                    bbox=(500.0, 100.0, 780.0, 620.0),
                    angle_label="front",
                    has_face=True,
                    has_body=True,
                    face_bbox=(580.0, 130.0, 690.0, 240.0),
                )
            ]

            excl_rt = SessionImpostorExclusions()
            excl_rt.add_entry(
                ExcludedImpostorEntry(
                    frame_index=10,
                    pts=10.0 / float(fps_src),
                    bbox=(100.0, 120.0, 280.0, 600.0),
                    face_embedding=f_neg.copy(),
                    body_feature=BodyFeature(deep_embedding=b_neg.copy(), color_descriptor=c_neg.copy()),
                    label="dancer_left",
                )
            )

            # Large-frame benchmark (18,000 frames = 5 min @ 60fps)
            n_bench = 18000
            bench_frames = [
                TrackFrame(
                    frame_index=fi,
                    pts=fi / 60.0,
                    raw_center=(640.0 + 40.0 * np.sin(fi * 0.01), 360.0),
                    smoothed_center=(640.0 + 35.0 * np.sin(fi * 0.01), 360.0),
                    bbox=(500.0, 100.0, 780.0, 620.0) if (fi % 50) != 0 else None,
                    state="locked_face" if (fi % 50) != 0 else "bridged",
                    confidence=0.92 if (fi % 50) != 0 else 0.15,
                    face_similarity=0.81 if (fi % 50) != 0 else 0.0,
                    body_similarity=0.87,
                    face_bbox=(580.0, 130.0, 690.0, 240.0) if (fi % 10) == 0 else None,
                )
                for fi in range(n_bench)
            ]
            bench_track = TrackResult(
                video_meta=meta_w,
                frames=bench_frames,
                warnings=[WarningMarker(50, 52, 50 / 60.0, 52 / 60.0, 2 / 60.0, "occlusion", 0.15, "low")],
                config=TrackerConfig(),
                tracked_ranges=[(0.0, 300.0)],
            )
            bench_proj = StudioProject(
                source=SourceVideoRef.from_video_meta(wide_mp4, meta_w),
                preset=win.get_current_preset().to_dict(),
                segment_plan=SegmentPlan.full_video(meta_w.duration),
                track_result=bench_track,
                identity_bank=bank_rt,
                session_exclusions=excl_rt,
                ui_state={"preview_mode": "source", "current_frame_idx": 120},
            )
            bench_path = td_path / "bench_18k.afproj"
            t_b0 = time.perf_counter()
            save_project(bench_proj, bench_path, compress=True)
            t_bsave = time.perf_counter() - t_b0
            assert bench_path.read_bytes()[:2] == b"\x1f\x8b", "Compressed .afproj must have gzip magic header"
            assert not list(td_path.glob("*.tmp")), "Atomic write must leave zero .tmp files"
            bench_size_kb = bench_path.stat().st_size / 1024.0
            assert bench_size_kb < 1536.0, f"18,000-frame gzipped .afproj too large: {bench_size_kb:.1f} KB"

            t_l0 = time.perf_counter()
            bench_loaded = load_project(bench_path)
            t_bload = time.perf_counter() - t_l0
            assert (t_bsave + t_bload) < 5.0, f"18k-frame round-trip too slow: save={t_bsave:.2f}s load={t_bload:.2f}s"
            assert bench_loaded.schema_version == PROJECT_SCHEMA_VERSION
            assert bench_loaded.track_result is not None and len(bench_loaded.track_result.frames) == n_bench
            assert bench_loaded.track_result.tracked_ranges == [(0.0, 300.0)]
            assert bench_loaded.identity_bank is not None
            assert np.array_equal(bench_loaded.identity_bank.face_embeddings[0], f_pos)
            assert np.array_equal(bench_loaded.identity_bank.negative_face_embeddings[0], f_neg)
            assert np.array_equal(bench_loaded.identity_bank.body_embeddings[0], b_pos)
            assert np.array_equal(bench_loaded.identity_bank.color_descriptors[0], c_pos)
            assert bench_loaded.identity_bank.match_face(f_pos) > 0.999
            assert bench_loaded.identity_bank.match_negative_face(f_neg) > 0.999
            pos_bf = BodyFeature(deep_embedding=b_pos.copy(), color_descriptor=c_pos.copy())
            neg_bf = BodyFeature(deep_embedding=b_neg.copy(), color_descriptor=c_neg.copy())
            assert bench_loaded.identity_bank.match_body(pos_bf) > 0.999
            assert bench_loaded.identity_bank.match_negative_body(neg_bf) > 0.999
            assert bench_loaded.session_exclusions is not None and bench_loaded.session_exclusions.count == 1
            assert np.array_equal(bench_loaded.session_exclusions.entries[0].face_embedding, f_neg)
            assert bench_loaded.session_exclusions.match_face(f_neg) > 0.999
            assert bench_loaded.session_exclusions.match_body(neg_bf) > 0.999

            # Plaintext JSON auto-compatibility + future schema rejection
            plain_path = td_path / "plain_compat.afproj"
            save_project(bench_proj, plain_path, compress=False)
            assert plain_path.read_bytes()[:1] == b"{"
            plain_loaded = load_project(plain_path)
            assert plain_loaded.track_result is not None and len(plain_loaded.track_result.frames) == n_bench

            bad_schema_path = td_path / "future_schema.afproj"
            bad_schema_path.write_text(
                '{"magic":"autofancam_studio_project","schema_version":99,"source":{}}',
                encoding="utf-8",
            )
            try:
                load_project(bad_schema_path)
                raise AssertionError("Future schema_version=99 must raise ProjectFormatError")
            except ProjectFormatError:
                pass

            # 8d) Recent projects QSettings persistence (isolated temp INI, dedup, cap=10, clear)
            recent_ini = QSettings(str(td_path / "recent_projects.ini"), QSettings.Format.IniFormat)
            clear_recent_projects(settings=recent_ini)
            assert load_recent_projects(settings=recent_ini) == []
            for k_r in range(12):
                add_recent_project(td_path / f"proj_{k_r:02d}.afproj", settings=recent_ini)
            rec_list = load_recent_projects(settings=recent_ini)
            assert len(rec_list) == MAX_RECENT_PROJECTS == 10
            assert Path(rec_list[0]).name == "proj_11.afproj"
            add_recent_project(td_path / "proj_05.afproj", settings=recent_ini)
            rec_list2 = load_recent_projects(settings=recent_ini)
            assert len(rec_list2) == 10 and Path(rec_list2[0]).name == "proj_05.afproj"
            clear_recent_projects(settings=recent_ini)
            assert load_recent_projects(settings=recent_ini) == []

            # 8e) Unsaved prompt bypass rules
            assert should_suppress_unsaved_prompt(argv=[], environ={"QT_QPA_PLATFORM": "offscreen"}) is True
            assert should_suppress_unsaved_prompt(argv=["--smoke-test"], environ={}) is True
            assert should_suppress_unsaved_prompt(argv=["--test-v340"], environ={}) is True
            assert should_suppress_unsaved_prompt(argv=[], environ={}) is False

            # 8f) Full MainWindow Save / Dirty '*' / Undo / Prompt / Open / Anti-Smart-Auto-Export / Relink
            assert win.act_open_project.shortcut().toString() == "Ctrl+O"
            assert win.act_save_project.shortcut().toString() == "Ctrl+S"
            assert win.act_save_project_as.shortcut().toString() == "Ctrl+Shift+S"

            # Prepare custom workspace state on win
            win.identity_bank = bank_rt
            win._session_exclusions = excl_rt
            win.segment_plan = SegmentPlan.full_video(meta_w.duration)
            win.segment_plan.split_at(0.45)
            win.segment_plan.set_segment_label(0, "verse1")
            win.segment_plan.set_transition(TransitionType.CROSS_DISSOLVE, 0.30)
            win.segment_plan.set_master_fade(True, 0.40, True, 0.35)
            win.inspector.set_master_fade_settings(True, 0.40, True, 0.35, emit=False)
            win.inspector.sl_zoom.set_value(1.38, emit=True)
            win.inspector.sl_exposure.set_value(0.55, emit=True)
            win.inspector.set_export_settings(
                codec=ExportCodec.HEVC_10BIT,
                rate_control=RateControlMode.CUSTOM_VBR,
                target_bitrate_mbps=77.0,
                cq_value=17,
                hdr_to_sdr=False,
                emit=False,
            )
            win._hdr_to_sdr_enabled = False
            win.set_preview_mode("source", rerender=False)
            win._current_frame_idx = 12
            app.processEvents()

            saved_afproj = td_path / "studio_session.afproj"
            assert win.save_project(saved_afproj, record_recent=False) is True
            assert win.is_dirty is False
            assert saved_afproj.name in win.windowTitle() and "*" not in win.windowTitle()

            # Dirty '*' marker & Undo clean restoration + Cancel/Discard guard
            win.inspector.sl_zoom.set_value(1.60, emit=True)
            win._commit_undo_snapshot("test_zoom")
            assert win.is_dirty is True and "*" in win.windowTitle()
            assert win._confirm_discard_unsaved_changes(prompt_callback=lambda: "cancel") is False
            assert win._confirm_discard_unsaved_changes(prompt_callback=lambda: "discard") is True
            assert win.undo() is True
            assert win.is_dirty is False and "*" not in win.windowTitle()

            # Open saved project in a brand-new MainWindow with Smart Auto Export checked ON
            win2 = MainWindow(suppress_tutorial=True, suppress_model_setup=True)
            try:
                win2.inspector.chk_auto_apply_rec.setChecked(True)
                assert win2.open_project(saved_afproj, record_recent=False) is True
                app.processEvents()
                assert win2.is_dirty is False
                assert saved_afproj.name in win2.windowTitle() and "*" not in win2.windowTitle()
                assert win2.track_result is not None and len(win2.track_result.frames) == n_src
                assert win2.identity_bank is not None and win2.identity_bank.match_face(f_pos) > 0.999
                assert win2._session_exclusions.count == 1
                assert win2.preview_mode == "source"
                assert win2._current_frame_idx == 12
                assert win2.combo_aspect.currentData() == "2:3"
                assert abs(win2.inspector.sl_zoom.value() - 1.38) < 1e-2
                assert abs(win2.inspector.sl_exposure.value() - 0.55) < 1e-2
                assert win2.segment_plan is not None and len(win2.segment_plan.segments) == 2
                assert win2.segment_plan.segments[0].label == "verse1"
                assert win2.segment_plan.transition_type == TransitionType.CROSS_DISSOLVE
                assert win2.segment_plan.intro_fade_enabled is True
                exp_loaded = win2.inspector.get_export_config()
                assert exp_loaded.effective_codec() == ExportCodec.HEVC_10BIT
                assert exp_loaded.rate_control == RateControlMode.CUSTOM_VBR
                assert abs(exp_loaded.target_bitrate_mbps - 77.0) < 0.1
                assert exp_loaded.hdr_to_sdr is False and win2._hdr_to_sdr_enabled is False

                # Background EncoderProbeWorker finishing AFTER project load must NEVER overwrite settings
                win2._on_encoder_probe_done(
                    {"hevc_nvenc": True, "hevc_nvenc_10bit": True, "h264_nvenc": True, "av1_nvenc": False}
                )
                exp_after_probe = win2.inspector.get_export_config()
                assert exp_after_probe.effective_codec() == ExportCodec.HEVC_10BIT
                assert exp_after_probe.rate_control == RateControlMode.CUSTOM_VBR
                assert abs(exp_after_probe.target_bitrate_mbps - 77.0) < 0.1
                assert exp_after_probe.hdr_to_sdr is False
                assert win2.combo_aspect.currentData() == "2:3"

                # Relink flow: move original video, verify mismatch guard rejects wrong clip & accepts moved genuine copy
                moved_dir = td_path / "moved_footage"
                moved_dir.mkdir(exist_ok=True)
                moved_mp4 = moved_dir / "phase2_wide_16x9_moved.mp4"
                shutil.copy2(wide_mp4, moved_mp4)

                # Create a mismatched-resolution (640x360) decoy video
                wrong_mp4 = moved_dir / "wrong_clip_640x360.mp4"
                enc_wrong = [
                    ff_bin, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=gray:s=640x360:r=30:d=1.0",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                    str(wrong_mp4),
                ]
                assert subprocess.run(enc_wrong, capture_output=True, check=False).returncode == 0
                wrong_meta = VideoReader.probe(wrong_mp4)
                rep_bad = check_source_video_compatibility(SourceVideoRef.from_video_meta(wide_mp4, meta_w), wrong_meta)
                assert rep_bad.is_compatible is False and rep_bad.resolution_mismatch is True

                # Build a relink project pointing to a moved/missing source path (zero Windows lock race)
                relink_afproj = td_path / "studio_session_relink.afproj"
                relink_proj_obj = load_project(saved_afproj)
                relink_proj_obj.source.abs_path = str(td_path / "deleted_dir" / "missing_source.mp4")
                relink_proj_obj.source.rel_path = "deleted_dir/missing_source.mp4"
                relink_proj_obj.source.file_name = "missing_source.mp4"
                save_project(relink_proj_obj, relink_afproj, compress=True)
                assert resolve_source_video_path(load_project(relink_afproj).source, relink_afproj) is None

                relink_attempts: list[str] = []
                mismatch_seen: list[bool] = []

                def _mock_relink(_src_ref: SourceVideoRef) -> str:
                    if not relink_attempts:
                        relink_attempts.append("wrong")
                        return str(wrong_mp4)
                    relink_attempts.append("right")
                    return str(moved_mp4)

                def _mock_mismatch(rep, _cand: Path) -> str:
                    mismatch_seen.append(rep.resolution_mismatch)
                    return "reselect"

                assert win2.open_project(
                    relink_afproj,
                    relink_callback=_mock_relink,
                    mismatch_callback=_mock_mismatch,
                    record_recent=False,
                ) is True
                assert relink_attempts == ["wrong", "right"], f"Unexpected relink attempts: {relink_attempts}"
                assert mismatch_seen == [True], "Mismatch guard must catch 640x360 vs 1280x720"
                assert Path(win2.video_path or "").resolve() == moved_mp4.resolve()
                assert win2.is_dirty is True and "*" in win2.windowTitle()

                # Re-save to update relative path & verify sibling/relative auto-resolution + dragEnterEvent(.afproj)
                assert win2.save_project(record_recent=False) is True
                assert win2.is_dirty is False
                reloaded_ref = load_project(relink_afproj).source
                assert reloaded_ref.rel_path is not None
                assert resolve_source_video_path(reloaded_ref, relink_afproj) == moved_mp4.resolve()

                from PySide6.QtCore import QMimeData, QPointF, QUrl, Qt as _Qt
                from PySide6.QtGui import QDragEnterEvent

                mime = QMimeData()
                mime.setUrls([QUrl.fromLocalFile(str(saved_afproj))])
                drag_ev = QDragEnterEvent(
                    QPointF(10.0, 10.0).toPoint(),
                    _Qt.DropAction.CopyAction,
                    mime,
                    _Qt.MouseButton.LeftButton,
                    _Qt.KeyboardModifier.NoModifier,
                )
                win2.dragEnterEvent(drag_ev)
                assert drag_ev.isAccepted(), "dragEnterEvent must accept .afproj files"
            finally:
                if win2._probe_worker is not None:
                    win2._probe_worker.wait(5000)
                win2.close()
                app.processEvents()

            # ------------------------------------------------------------------
            # 12) v3.4.0 Pre-Release Speedup: <100ms PyAV Proxy Play + Scheme 1A Audio,
            #     Vulkan libplacebo HDR Shader Parity, 15s Chunking & Non-Blocking Pause/Resume
            # ------------------------------------------------------------------
            import inspect
            from core.env_check import probe_vulkan_placebo_device
            from core.hdr_tonemap import (
                build_ffmpeg_hdr_libplacebo_vf,
                build_libplacebo_hdr_shader_source,
                write_libplacebo_hdr_shader,
            )
            from core.preview_player import (
                PreparedAudioPipe,
                PreviewAudioPlayer,
                PreviewVideoStream,
                ProxyCoverageMap,
                ProxyProcessController,
                ProxySpan,
                cleanup_preview_proxy,
                clear_proxy_reader_pool,
                generate_preview_proxy,
                generate_segmented_preview_proxy,
                split_proxy_ranges_into_chunks,
            )
            from core.video_io import ColorMetadata

            # 12a) 15s chunk splitting & ProxyCoverageMap contiguous chain / multi-chunk coverage
            assert split_proxy_ranges_into_chunks([(0.0, 18.0)]) == [(0.0, 18.0)]
            ch50 = split_proxy_ranges_into_chunks([(37.5, 87.5)], chunk_sec=15.0, split_threshold_sec=20.0)
            assert len(ch50) == 3 and abs(ch50[0][0] - 37.5) < 1e-3 and abs(ch50[-1][1] - 87.5) < 1e-3
            for i in range(len(ch50) - 1):
                assert abs(ch50[i][1] - ch50[i + 1][0]) < 1e-3

            # 12b) Scheme 1A audio muxing (non-AAC PCM/Opus -> aac 192k, AAC -> copy) + PyAV proxy play
            # Create a 4.0s clip with PCM S16LE audio (non-AAC) to test aac 192k transcode + 2-chunk chain
            pcm_src = td_path / "src_pcm_4s.mkv"
            r_pcm = subprocess.run(
                [
                    ff_bin, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=4.0",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4.0",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "pcm_s16le",
                    str(pcm_src),
                ],
                capture_output=True,
                check=False,
            )
            assert r_pcm.returncode == 0 and pcm_src.is_file()
            pcm_meta = VideoReader.probe(pcm_src)
            assert pcm_meta.has_audio and (pcm_meta.audio_codec or "").startswith("pcm")

            emitted_spans: list[ProxySpan] = []
            pmap_2 = generate_segmented_preview_proxy(
                source_path=pcm_src,
                meta=pcm_meta,
                target_ranges=[(0.0, 2.0), (2.0, 4.0)],
                proxy_max_dim=320,
                prefer_nvenc=False,
                hdr_tonemap=False,
                low_priority=True,
                include_audio=True,
                span_completed_callback=lambda sp: emitted_spans.append(sp),
            )
            try:
                assert len(pmap_2.spans) == 2 and len(emitted_spans) == 2
                assert pmap_2.covers_ranges([(0.0, 4.0)])
                for sp in pmap_2.spans:
                    assert sp.has_audio is True
                    sp_m = VideoReader.probe(sp.proxy_path)
                    assert sp_m.has_audio and (sp_m.audio_codec or "").lower() == "aac"

                chain = pmap_2.contiguous_chain_from(1.2)
                assert len(chain) == 2

                # Persistent PyAV video stream across chunk boundary (1.2s -> >2.2s)
                t_play0 = time.perf_counter()
                pvs_fast = PreviewVideoStream(
                    path=chain[0].proxy_path,
                    meta=pcm_meta,
                    start_time=1.2,
                    proxy_max_dim=320,
                    source_rotation_override=0,
                    source_start_offset=chain[0].src_start,
                    hdr_tonemap=False,
                    is_proxy_stream=True,
                    proxy_spans=chain,
                )
                assert pvs_fast.start() is True
                t_play_ms = (time.perf_counter() - t_play0) * 1000.0
                assert pvs_fast.backend == "pyav_proxy", f"Expected pyav_proxy, got {pvs_fast.backend}"
                assert t_play_ms < 500.0, f"PyAV proxy start unexpectedly slow: {t_play_ms:.1f}ms"
                try:
                    # Verify frames flow seamlessly past the 2.0s chunk boundary into chunk 1
                    max_pts = 0.0
                    deadline = time.perf_counter() + 3.0
                    cur_t = 1.2
                    while time.perf_counter() < deadline and max_pts < 2.4:
                        fr, _ = pvs_fast.pop_for_time(cur_t)
                        if fr is not None:
                            max_pts = max(max_pts, fr.pts)
                            cur_t = max(cur_t, fr.pts + 0.04)
                        else:
                            if pvs_fast.is_eof():
                                break
                            time.sleep(0.005)
                    assert max_pts >= 2.3, f"Chunk chaining stopped prematurely at {max_pts:.2f}s"
                finally:
                    pvs_fast.close()

                # Persistent PyAV audio pipe across chunk boundary
                a_pipe = PreparedAudioPipe.start_pyav(spans=chain, start_time=1.2, prebuffer_timeout=0.5)
                assert a_pipe is not None and a_pipe.backend == "pyav_proxy"
                try:
                    with a_pipe.buf_lock:
                        assert len(a_pipe.buf) >= PreviewAudioPlayer.PREBUFFER_BYTES
                finally:
                    a_pipe.close()

                # Verify FFmpeg non-proxy PreparedAudioPipe default prebuffer_timeout >= 0.15
                sig_start = inspect.signature(PreparedAudioPipe.start)
                assert float(sig_start.parameters["prebuffer_timeout"].default) >= 0.15

                # Verify cleanup_preview_proxy evicts pooled handles cleanly on Windows
                first_chunk_p = Path(pmap_2.spans[0].proxy_path)
                cleanup_preview_proxy(first_chunk_p)
                assert not first_chunk_p.exists(), "cleanup_preview_proxy must evict PyAV handles before unlink"
            finally:
                pmap_2.cleanup()
                clear_proxy_reader_pool()

            # 12c) Vulkan libplacebo HDR GLSL shader generation & PQ/HLG parity
            for hdr_fmt, trc_tag in (("pq", "smpte2084"), ("hlg", "arib-std-b67")):
                cm = ColorMetadata(primaries="bt2020", trc=trc_tag, colorspace="bt2020nc", color_range="tv")
                glsl = build_libplacebo_hdr_shader_source(cm)
                assert "//!HOOK MAIN" in glsl and "HOOKED_texOff" in glsl
                sh_p = write_libplacebo_hdr_shader(cm, output_dir=td_path / "shaders")
                assert sh_p.is_file()
                vf_lp = build_ffmpeg_hdr_libplacebo_vf(cm, 640, 360, shader_path=sh_p)
                assert "libplacebo=" in vf_lp and "peak_detect=false" in vf_lp and "format=nv12" in vf_lp
            vk_dev = probe_vulkan_placebo_device(ff_bin)
            assert vk_dev is None or isinstance(vk_dev, str)

            # 12d) ProxyProcessController non-blocking pause/resume & MainWindow _yield_proxy_for_playback
            ctrl = ProxyProcessController()
            assert ctrl.is_paused is False
            tp0 = time.perf_counter()
            ctrl.pause()
            tp_ms = (time.perf_counter() - tp0) * 1000.0
            assert ctrl.is_paused is True and tp_ms < 20.0
            tr0 = time.perf_counter()
            ctrl.resume()
            tr_ms = (time.perf_counter() - tr0) * 1000.0
            assert ctrl.is_paused is False and tr_ms < 20.0

            # Verify MainWindow._yield_proxy_for_playback freezes active worker without cancelling it
            class _FakeProxyWorker:
                def __init__(self) -> None:
                    self.paused = False
                    self.resumed = False
                    self.cancelled = False

                def isRunning(self) -> bool:
                    return True

                def pause(self) -> bool:
                    self.paused = True
                    return True

                def resume(self) -> bool:
                    self.resumed = True
                    self.paused = False
                    return True

                def request_cancel(self) -> None:
                    self.cancelled = True

                def wait(self, _ms: int = 0) -> bool:
                    return True

            fake_pw = _FakeProxyWorker()
            win._proxy_worker = fake_pw  # type: ignore[assignment]
            win._yield_proxy_for_playback()
            assert fake_pw.paused is True and fake_pw.cancelled is False
            assert win._proxy_worker is fake_pw and win._proxy_paused_for_playback is True
            win._is_playing = False
            win._is_starting_playback = False
            win._on_proxy_resume_timeout()
            assert fake_pw.resumed is True and win._proxy_paused_for_playback is False
            win._proxy_worker = None
        finally:
            set_language(orig_lang, persist=False)
            if win._probe_worker is not None:
                win._probe_worker.wait(5000)
            win.close()
            app.processEvents()

    print(
        f"    OK [v3.4.0 Phase 1+2+3+Speedup]: Menu/View/Output/Update/Splash/Mutex, Source<->Output, "
        f".afproj 18k-frame gzip={bench_size_kb:.1f}KB ({t_bsave:.2f}s/{t_bload:.2f}s), "
        f"IdentityBank+Exclusions f32, Relink+Mismatch, Recent10, Dirty'*', Anti-Override, "
        f"PyAV Proxy Play/Audio(1A) ({t_play_ms:.1f}ms), Vulkan HDR Shader & Pause/Resume passed.",
        flush=True,
    )


def run_v100_upgrades_tests() -> None:
    """Verify v1.0.0 pre-release Phase 1-3 upgrades (segment picking, bidirectional stitch/Re-Lock, Face DB)."""
    print("[v1.0.0 Upgrades] Running Phase 1-3 offline verification suite...", flush=True)
    import os
    import tempfile
    from unittest.mock import patch

    import cv2
    import numpy as np

    from core.face_db import (
        DetectedFaceCandidate,
        FaceLibraryStore,
        FaceSampleEntry,
        validate_and_extract_face_photo,
    )
    from core.project_io import (
        PROJECT_SCHEMA_VERSION,
        SourceVideoRef,
        StudioProject,
        load_project,
        save_project,
    )
    from core.reid import BodyFeature, _l2_normalize
    from core.sampler import IdentityBank, PersonDetection, SampledKeyframe, extract_keyframes
    from core.tracker import (
        DualLockTracker,
        ManualAnchor,
        TrackFrame,
        TrackResult,
        TrackerConfig,
        WarningMarker,
    )
    from core.tracklet_stitcher import (
        FrameCandidateObs,
        OfflineTrackletCollector,
        stitch_tracklets_bidirectional,
    )
    from core.video_io import ColorMetadata, VideoMetadata
    from ui.i18n import LANG_ZH_TW, get_language, set_language, tr

    # ------------------------------------------------------------------
    # 1) Phase 1: Segment-aware target picking (UI labels + strict keep-range sampling)
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="af_v100_p1_") as td:
        vid_p = Path(td) / "seg_pick_10s.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(vid_p), fourcc, 30.0, (640, 360))
        for fi in range(300):
            img = np.full((360, 640, 3), 80, dtype=np.uint8)
            cv2.rectangle(img, (260, 80), (380, 320), (40, 200, 100), -1)
            vw.write(img)
        vw.release()

        class _StubDet:
            def detect(self, frame_bgr, conf=0.35, scale_to=None):
                w_out, h_out = scale_to if scale_to else (frame_bgr.shape[1], frame_bgr.shape[0])
                return [
                    PersonDetection(
                        det_id=0,
                        bbox=(w_out * 0.4, h_out * 0.2, w_out * 0.6, h_out * 0.9),
                        confidence=0.95,
                        area=(w_out * 0.2) * (h_out * 0.7),
                    )
                ]

        _meta_kf, kfs_keep = extract_keyframes(
            vid_p,
            num_samples=6,
            detector=_StubDet(),  # type: ignore[arg-type]
            keep_ranges=[(3.0, 7.0)],
        )
        assert len(kfs_keep) == 6, f"Expected 6 keep-range keyframes, got {len(kfs_keep)}"
        for kf in kfs_keep:
            assert 2.95 <= kf.timestamp <= 7.05, (
                f"Keyframe timestamp {kf.timestamp:.2f}s leaked outside keep range [3.0, 7.0]"
            )

        # Headless Qt verification of dynamic labels & TargetPickerDialog
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.main_window import MainWindow
        from ui.target_picker_dialog import TargetPickerDialog

        app = QApplication.instance() or QApplication([])
        orig_lang = get_language()
        try:
            win = MainWindow()
            win.set_language_code(LANG_ZH_TW, persist=False)
            win.load_video(str(vid_p), auto_open_picker=False, apply_smart_rec=False, _skip_unsaved_check=True)
            assert win.btn_onboard_pick.text() == tr("onboard.btn_direct_pick")
            assert win.btn_pick_target.text() == tr("top.pick_target")
            assert win.btn_face_db.text() == tr("facedb.pill_off")
            assert win._active_face_db_member_id is None

            assert win.segment_plan is not None
            assert win.segment_plan.set_in(3.0)
            assert win.segment_plan.set_out(7.0)
            win._sync_segment_ui()
            assert win.btn_onboard_pick.text() == tr("onboard.btn_pick_segments")
            assert win.btn_pick_target.text() == tr("top.pick_target_segments")
            assert win.act_pick_target.text() == tr("menu.tools.pick_target_segments")

            # TargetPickerDialog shows segment-specific title when keep_ranges is active
            tp_dlg = TargetPickerDialog(
                video_path=str(vid_p),
                video_meta=win.video_meta,
                keyframes=kfs_keep,
                detector=_StubDet(),  # type: ignore[arg-type]
                keep_ranges=[(3.0, 7.0)],
            )
            assert "保留片段" in tp_dlg.lbl_step_title.text()
            assert not tp_dlg.btn_start.isEnabled(), "Start must stay disabled at 0 picks without Face DB"
            tp_dlg.close()

            if win._probe_worker is not None:
                win._probe_worker.wait(5000)
            win.close()
            app.processEvents()
        finally:
            set_language(orig_lang, persist=False)
    print("    OK [Phase 1]: Dynamic segment-pick labels & strict keep-range keyframe sampling passed.", flush=True)

    # ------------------------------------------------------------------
    # 2) Phase 2A: Pure-CPU Offline Bidirectional Tracklet Stitching (< 2s for 3-min scale)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    target_deep = _l2_normalize(rng.standard_normal(960).astype(np.float32))
    target_col = _l2_normalize(rng.standard_normal(176).astype(np.float32))
    target_face = _l2_normalize(rng.standard_normal(512).astype(np.float32))
    teammate_deep = _l2_normalize(rng.standard_normal(960).astype(np.float32))
    teammate_col = _l2_normalize(rng.standard_normal(176).astype(np.float32))
    teammate_face = _l2_normalize(-target_face + 0.1 * rng.standard_normal(512).astype(np.float32))

    # Scenario: 40 detected frames; crossing at frames 10..12; Pass 1 drifts onto teammate (tid=2)
    # for frames 13..24 while true target (tid=1) gets face-verified anchor at frames 25..39.
    collector = OfflineTrackletCollector()
    frames_st: list[TrackFrame] = []
    det_flags_st: list[bool] = []
    occ_reasons_st: list[str] = []
    for pos in range(40):
        pts = pos * (4.0 / 60.0)
        t_box = (200.0 + pos * 4.0, 100.0, 320.0 + pos * 4.0, 500.0)
        m_box = (520.0 - pos * 2.0, 100.0, 640.0 - pos * 2.0, 500.0)
        crowded = 10 <= pos <= 12
        if crowded:
            m_box = (t_box[0] + 15.0, 100.0, t_box[2] + 15.0, 500.0)

        t_face_ok = pos <= 8 or pos >= 25
        m_imp = pos >= 20
        cands = [
            FrameCandidateObs(
                tid=1,
                bbox=t_box,
                det_conf=0.95,
                face_sim=0.72 if t_face_ok else 0.0,
                neg_face_sim=0.05,
                body_sim=0.82,
                face_trust=0.90 if t_face_ok else 0.0,
                face_bbox=(t_box[0] + 30, t_box[1] + 20, t_box[0] + 90, t_box[1] + 90) if t_face_ok else None,
                body_feat=BodyFeature(deep_embedding=target_deep, color_descriptor=target_col),
                face_emb=target_face if t_face_ok else None,
                is_face_locked=t_face_ok,
                is_impostor_vetoed=False,
                is_led_vetoed=False,
                is_user_excluded=False,
                is_crowded=crowded,
            ),
            FrameCandidateObs(
                tid=2,
                bbox=m_box,
                det_conf=0.92,
                face_sim=0.10 if m_imp else 0.0,
                neg_face_sim=0.74 if m_imp else 0.0,
                body_sim=0.58,
                face_trust=0.85 if m_imp else 0.0,
                face_bbox=None,
                body_feat=BodyFeature(deep_embedding=teammate_deep, color_descriptor=teammate_col),
                face_emb=teammate_face if m_imp else None,
                is_face_locked=False,
                is_impostor_vetoed=m_imp,
                is_led_vetoed=False,
                is_user_excluded=False,
                is_crowded=crowded,
            ),
        ]
        # Pass 1 wrongly drifted to teammate tid=2 during frames 13..24
        if 13 <= pos <= 24:
            chosen_tid = 2
            chosen_box = m_box
            st_p1 = "locked_body"
        else:
            chosen_tid = 1
            chosen_box = t_box
            st_p1 = "locked_face" if t_face_ok else "locked_body"
        frames_st.append(
            TrackFrame(
                frame_index=pos,
                pts=pts,
                raw_center=(0.5 * (chosen_box[0] + chosen_box[2]), 0.5 * (chosen_box[1] + chosen_box[3])),
                smoothed_center=(0.5 * (chosen_box[0] + chosen_box[2]), 0.5 * (chosen_box[1] + chosen_box[3])),
                bbox=chosen_box,
                state=st_p1,
                confidence=0.60,
                face_similarity=0.72 if chosen_tid == 1 and t_face_ok else 0.0,
                body_similarity=0.82 if chosen_tid == 1 else 0.58,
            )
        )
        det_flags_st.append(True)
        occ_reasons_st.append("")
        collector.record_frame(frame_pos=pos, pts=pts, candidates=cands, chosen_tid=chosen_tid)

    st_stats = stitch_tracklets_bidirectional(
        collector=collector,
        frames=frames_st,
        is_detect_frame=det_flags_st,
        occ_reasons=occ_reasons_st,
        src_w=1920.0,
    )
    assert st_stats.frames_corrected >= 10, (
        f"Expected bidirectional stitcher to fix >=10 drift frames, got {st_stats.frames_corrected}"
    )
    # Check that drift frame 18 now matches true target box x ~ 200 + 18*4 = 272..392
    assert frames_st[18].bbox is not None and abs(frames_st[18].bbox[0] - (200.0 + 18 * 4.0)) < 5.0

    # 3-minute scale CPU latency benchmark (2,700 detected frames @ 60fps stride=4)
    bench_col = OfflineTrackletCollector()
    bench_frames: list[TrackFrame] = []
    bench_flags: list[bool] = []
    bench_occ: list[str] = []
    for pos in range(2700):
        pts = pos * (4.0 / 60.0)
        crowded = (pos % 90) in (45, 46)
        b1 = (400.0 + (pos % 120) * 2.0, 120.0, 520.0 + (pos % 120) * 2.0, 540.0)
        b2 = (900.0, 120.0, 1020.0, 540.0)
        bench_frames.append(
            TrackFrame(
                frame_index=pos,
                pts=pts,
                raw_center=(0.5 * (b1[0] + b1[2]), 330.0),
                smoothed_center=(0.5 * (b1[0] + b1[2]), 330.0),
                bbox=b1,
                state="locked_face" if pos % 30 == 0 else "locked_body",
                confidence=0.85,
                face_similarity=0.75 if pos % 30 == 0 else 0.0,
                body_similarity=0.85,
            )
        )
        bench_flags.append(True)
        bench_occ.append("")
        bench_col.record_frame(
            pos,
            pts,
            [
                FrameCandidateObs(
                    tid=1,
                    bbox=b1,
                    det_conf=0.95,
                    face_sim=0.75 if pos % 30 == 0 else 0.0,
                    neg_face_sim=0.05,
                    body_sim=0.85,
                    face_trust=0.9 if pos % 30 == 0 else 0.0,
                    face_bbox=None,
                    body_feat=BodyFeature(deep_embedding=target_deep, color_descriptor=target_col),
                    face_emb=target_face if pos % 30 == 0 else None,
                    is_face_locked=(pos % 30 == 0),
                    is_impostor_vetoed=False,
                    is_led_vetoed=False,
                    is_user_excluded=False,
                    is_crowded=crowded,
                ),
                FrameCandidateObs(
                    tid=2,
                    bbox=b2,
                    det_conf=0.90,
                    face_sim=0.05,
                    neg_face_sim=0.65 if pos % 40 == 0 else 0.0,
                    body_sim=0.45,
                    face_trust=0.8 if pos % 40 == 0 else 0.0,
                    face_bbox=None,
                    body_feat=BodyFeature(deep_embedding=teammate_deep, color_descriptor=teammate_col),
                    face_emb=None,
                    is_face_locked=False,
                    is_impostor_vetoed=(pos % 40 == 0),
                    is_led_vetoed=False,
                    is_user_excluded=False,
                    is_crowded=crowded,
                ),
            ],
            chosen_tid=1,
        )
    bench_stats = stitch_tracklets_bidirectional(
        collector=bench_col,
        frames=bench_frames,
        is_detect_frame=bench_flags,
        occ_reasons=bench_occ,
        src_w=1920.0,
    )
    assert bench_stats.elapsed_sec < 2.0, (
        f"3-min bidirectional stitch exceeded 2.0s budget: {bench_stats.elapsed_sec:.3f}s"
    )
    print(
        f"    OK [Phase 2A]: Pure-CPU bidirectional stitch fixed {st_stats.frames_corrected} drift frames; "
        f"3-min benchmark={bench_stats.elapsed_sec * 1000.0:.1f}ms (<2000ms).",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3) Phase 2B: Timeline '?' clickable markers + Bidirectional Local Re-Lock + .afproj anchors
    # ------------------------------------------------------------------
    meta_rl = VideoMetadata(
        path="synthetic_relock.mp4",
        width=1920,
        height=1080,
        coded_width=1920,
        coded_height=1080,
        rotation=0,
        fps=30.0,
        duration=4.0,
        time_base=1.0 / 30000.0,
        frame_count_estimate=120,
        color=ColorMetadata(),
    )
    frames_rl: list[TrackFrame] = []
    for fi in range(120):
        pts = fi / 30.0
        true_box = (400.0 + fi * 2.0, 200.0, 560.0 + fi * 2.0, 760.0)
        wrong_box = (1200.0, 200.0, 1360.0, 760.0)
        if fi < 20:
            frames_rl.append(
                TrackFrame(fi, pts, (480.0, 480.0), (480.0, 480.0), None, "untracked_disabled", 0.0, 0.0, 0.0)
            )
        elif 48 <= fi <= 62:
            frames_rl.append(
                TrackFrame(fi, pts, (1280.0, 435.0), (1280.0, 435.0), wrong_box, "locked_body", 0.55, 0.0, 0.55)
            )
        else:
            cx = 0.5 * (true_box[0] + true_box[2])
            cy = true_box[1] + 0.42 * (true_box[3] - true_box[1])
            frames_rl.append(
                TrackFrame(fi, pts, (cx, cy), (cx, cy), true_box, "locked_face", 0.90, 0.78, 0.88)
            )

    warn_rl = WarningMarker(
        start_frame=48,
        end_frame=62,
        start_pts=48 / 30.0,
        end_pts=62 / 30.0,
        duration=14 / 30.0,
        reason="impostor_veto",
        min_confidence=0.30,
        severity="high",
    )
    tr_rl = TrackResult(
        video_meta=meta_rl,
        frames=frames_rl,
        warnings=[warn_rl],
        config=TrackerConfig(detect_stride=1, verbose=False),
    )

    # Timeline '?' badge hit-test & confidence ribbon smoke
    from ui.timeline_bar import TimelineBar

    tl_bar = TimelineBar()
    tl_bar.resize(800, 90)
    tl_bar.set_track_result(tr_rl, len(frames_rl), 30.0)
    assert len(tl_bar.scrubber.confidence_spans) >= 1
    q_badges = tl_bar.scrubber._compute_question_badges()
    assert len(q_badges) == 1, f"Expected 1 clickable '?' badge, got {len(q_badges)}"
    q_rect, q_warn = q_badges[0]
    hit_w = tl_bar.scrubber.hit_test_question_marker(q_rect.center().x(), q_rect.center().y())
    assert hit_w is q_warn
    tl_bar.close()

    # Bidirectional Re-Lock with mocked proxy stream & detectors
    bank_rl = IdentityBank()
    bank_rl.face_embeddings = [target_face]
    bank_rl.body_embeddings = [target_deep]
    bank_rl.color_descriptors = [target_col]

    class _MockFrame:
        def __init__(self, idx, pts, bgr):
            self.index = idx
            self.pts = pts
            self.bgr = bgr

    class _MockProxyReader:
        def __init__(self, _vp, start_time=0.0, end_time=None, **_kw):
            self.start_time = float(start_time or 0.0)
            self.end_time = float(end_time if end_time is not None else 4.0)
            self.backend = "mock"
            self.proxy_size = (640, 360)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def iter_frames(self, verbose=False):
            s_i = max(0, int(round(self.start_time * 30.0)))
            e_i = min(119, int(round(self.end_time * 30.0)))
            for k in range(s_i, e_i + 1):
                img = np.zeros((360, 640, 3), dtype=np.uint8)
                # Encode frame index k into top-left pixel so mock detector returns exact box at k
                img[0, 0, 0] = k % 256
                yield _MockFrame(k, k / 30.0, img)

    class _MockDetBi:
        device = "cpu"
        use_fp16 = False

        def detect_batch(self, frames_bgr, conf=0.30, scale_to=None):
            out = []
            for fb in frames_bgr:
                k = int(fb[0, 0, 0])
                sx = 640.0 / 1920.0
                sy = 360.0 / 1080.0
                bx1 = (400.0 + k * 2.0) * sx
                by1 = 200.0 * sy
                bx2 = (560.0 + k * 2.0) * sx
                by2 = 760.0 * sy
                out.append([PersonDetection(0, (bx1, by1, bx2, by2), 0.95, (bx2 - bx1) * (by2 - by1))])
            return out

    class _MockReIDBi:
        device = "cpu"
        use_fp16 = False

        def extract_batch(self, frames_bgr, boxes_per_frame):
            return [
                [BodyFeature(deep_embedding=target_deep, color_descriptor=target_col) for _ in boxes]
                for boxes in boxes_per_frame
            ]

        def extract(self, frame_bgr, boxes):
            return [BodyFeature(deep_embedding=target_deep, color_descriptor=target_col) for _ in boxes]

    class _MockFaceBi:
        device_summary = "MockFace"

        def extract_in_person_crop_with_box(self, frame_bgr, box):
            return target_face, (box[0] + 10, box[1] + 5, box[0] + 40, box[1] + 35)

        def extract_in_person_crop(self, frame_bgr, box):
            return target_face

        def extract_in_person_crops_batch(self, frame_bgr, person_bboxes, **_kw):
            return [
                (target_face, (b[0] + 10, b[1] + 5, b[0] + 40, b[1] + 35), True)
                for b in person_bboxes
            ]

    bi_tracker = DualLockTracker(
        config=TrackerConfig(detect_stride=1, verbose=False),
        detector=_MockDetBi(),  # type: ignore[arg-type]
        reid_extractor=_MockReIDBi(),  # type: ignore[arg-type]
        face_extractor=_MockFaceBi(),  # type: ignore[arg-type]
        enable_face=True,
    )
    anchor_box = (400.0 + 62 * 2.0, 200.0, 560.0 + 62 * 2.0, 760.0)
    anchor_c = (0.5 * (anchor_box[0] + anchor_box[2]), anchor_box[1] + 0.42 * (anchor_box[3] - anchor_box[1]))
    with patch("core.tracker.FFmpegProxyReader", _MockProxyReader):
        tr_fixed, bank_fixed = bi_tracker.relock_and_retrack(
            video_path="synthetic_relock.mp4",
            track_result=tr_rl,
            identity_bank=bank_rl,
            frame_index=62,
            frame_bgr=np.zeros((1080, 1920, 3), dtype=np.uint8),
            selected_center=anchor_c,
            selected_bbox=anchor_box,
            mode="smart_converge",
            converge_min_warmup_sec=0.3,
            converge_hold_sec=0.3,
        )

    assert bi_tracker.last_relock_summary.get("backward_retracked_sec", 0.0) > 0.2, (
        f"Expected backward AI re-track to run, got summary={bi_tracker.last_relock_summary}"
    )
    assert all(f.state == "untracked_disabled" for f in tr_fixed.frames[:20]), (
        "Bidirectional Re-Lock crossed untracked_disabled segment boundary!"
    )
    # Frame 55 (previously stuck on wrong_box x=1200) must now be back on true target x ~ 510..670
    assert tr_fixed.frames[55].bbox is not None
    assert abs(tr_fixed.frames[55].bbox[0] - (400.0 + 55 * 2.0)) < 12.0, (
        f"Backward Re-Lock failed to fix frame 55 drift: bbox={tr_fixed.frames[55].bbox}"
    )
    assert len(tr_fixed.manual_anchors) == 1 and tr_fixed.manual_anchors[0].frame_index == 62

    # .afproj round-trip (schema_version=1) must preserve manual_anchors
    with tempfile.TemporaryDirectory(prefix="af_v100_p2_") as td2:
        proj_p = Path(td2) / "anchor_test.afproj"
        proj = StudioProject(
            source=SourceVideoRef(abs_path="synthetic_relock.mp4", file_name="synthetic_relock.mp4", width=1920, height=1080, fps=30.0, duration=4.0),
            track_result=tr_fixed,
            identity_bank=bank_fixed,
        )
        save_project(proj, proj_p)
        loaded = load_project(proj_p)
        assert loaded.schema_version == PROJECT_SCHEMA_VERSION == 1
        assert loaded.track_result is not None
        assert len(loaded.track_result.manual_anchors) == 1
        assert loaded.track_result.manual_anchors[0].frame_index == 62
        assert abs(loaded.track_result.manual_anchors[0].center[0] - anchor_c[0]) < 0.05
    print("    OK [Phase 2B]: Timeline '?' markers, bidirectional Re-Lock & .afproj ManualAnchor persistence passed.", flush=True)

    # ------------------------------------------------------------------
    # 4) Phase 3: Optional Offline Face DB, Quality Gate (<10% bg face ignored),
    #    Two-Tier Isolation, Impostor Margin, 0-pick Start & FaceLibraryDialog UI
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="af_v100_p3_") as td3:
        store = FaceLibraryStore(root_dir=Path(td3) / "face_db")
        grp = store.create_group("LE SSERAFIM")
        mem_sakura = store.create_member(grp.group_id, "Sakura")
        mem_chaewon = store.create_member(grp.group_id, "Chaewon")

        # Sharp synthetic face image vs blurry image
        sharp_img = np.zeros((400, 400, 3), dtype=np.uint8)
        for y in range(0, 400, 8):
            for x in range(0, 400, 8):
                if ((x // 8) + (y // 8)) % 2 == 0:
                    sharp_img[y : y + 8, x : x + 8] = 220
        blurry_img = np.full((400, 400, 3), 120, dtype=np.uint8)

        # 4a) No face rejected
        r_none = validate_and_extract_face_photo(sharp_img, "empty.jpg", lambda _im: [])
        assert (not r_none.accepted) and r_none.reason == "no_face"

        # 4b) Group shot (2 comparable faces) rejected
        r_multi = validate_and_extract_face_photo(
            sharp_img,
            "duo.jpg",
            lambda _im: [
                DetectedFaceCandidate((40, 40, 160, 160), 0.92, target_face),
                DetectedFaceCandidate((200, 40, 320, 160), 0.90, teammate_face),
            ],
        )
        assert (not r_multi.accepted) and r_multi.reason == "multiple_faces"

        # 4c) Solo shot with tiny background face (< 10% primary area) ACCEPTED!
        r_bg_tiny = validate_and_extract_face_photo(
            sharp_img,
            "solo_with_bg.jpg",
            lambda _im: [
                DetectedFaceCandidate((100, 80, 260, 240), 0.95, target_face),  # 160x160 = 25600
                DetectedFaceCandidate((10, 10, 40, 40), 0.80, teammate_face),   # 30x30 = 900 (< 10%)
            ],
        )
        assert r_bg_tiny.accepted and r_bg_tiny.sample is not None
        assert r_bg_tiny.avatar_bgr is not None and r_bg_tiny.avatar_bgr.shape[:2] == (128, 128)

        # 4d) Too small face (< 48px) rejected
        r_small = validate_and_extract_face_photo(
            sharp_img,
            "tiny.jpg",
            lambda _im: [DetectedFaceCandidate((10, 10, 42, 42), 0.90, target_face)],
        )
        assert (not r_small.accepted) and r_small.reason == "too_small"

        # 4e) Blurry face rejected
        r_blur = validate_and_extract_face_photo(
            blurry_img,
            "blur.jpg",
            lambda _im: [DetectedFaceCandidate((100, 80, 260, 240), 0.92, target_face)],
        )
        assert (not r_blur.accepted) and r_blur.reason == "too_blurry"

        # 4f) Identity mismatch against existing member samples rejected
        r_mis = validate_and_extract_face_photo(
            sharp_img,
            "wrong_person.jpg",
            lambda _im: [DetectedFaceCandidate((100, 80, 260, 240), 0.95, teammate_face)],
            existing_embeddings=[target_face],
        )
        assert (not r_mis.accepted) and r_mis.reason == "identity_mismatch"

        # Persist samples for Sakura and Chaewon; reload from disk & verify zero original photos
        store.add_sample_to_member(mem_sakura.member_id, r_bg_tiny.sample, avatar_bgr=r_bg_tiny.avatar_bgr)
        store.add_sample_to_member(
            mem_chaewon.member_id,
            FaceSampleEntry(sample_id="smp_cw1", embedding=teammate_face),
        )
        store_reloaded = FaceLibraryStore(root_dir=Path(td3) / "face_db")
        assert len(store_reloaded.groups) == 1 and len(store_reloaded.members) == 2
        assert store_reloaded.avatar_path(store_reloaded.get_member(mem_sakura.member_id)) is not None

        # Two-Tier Isolation & Impostor Margin
        ctx = store_reloaded.build_match_context(mem_sakura.member_id, exclude_group_teammates=True)
        assert ctx is not None and ctx.is_valid and ctx.impostor_member_count == 1
        bank_db = IdentityBank()
        bank_db.attach_face_db_context(ctx)
        assert bank_db.has_face_db and bank_db.has_any_identity
        assert len(bank_db.body_embeddings) == 0 and len(bank_db.color_descriptors) == 0
        vetoed_cw, _, _ = bank_db.is_db_impostor_veto(teammate_face)
        assert vetoed_cw, "Teammate embedding must trigger Face DB Impostor Margin veto"
        assert bank_db.is_db_high_conf_target(target_face), "Target embedding must pass Face DB high-conf gate"
        assert not bank_db.is_db_high_conf_target(teammate_face)

        # .afproj round-trip preserves Face DB vectors while keeping schema_version=1
        proj_db_p = Path(td3) / "facedb_proj.afproj"
        proj_db = StudioProject(
            source=SourceVideoRef(abs_path="synthetic_relock.mp4", file_name="synthetic_relock.mp4", width=1920, height=1080, fps=30.0, duration=4.0),
            identity_bank=bank_db,
        )
        save_project(proj_db, proj_db_p)
        loaded_db = load_project(proj_db_p)
        assert loaded_db.identity_bank is not None and loaded_db.identity_bank.has_face_db
        assert len(loaded_db.identity_bank.db_impostor_face_embeddings) == 1
        assert loaded_db.identity_bank.body_embeddings == []

        # Headless UI smoke: 0-pick Start enabled with Face DB + FaceLibraryDialog renders cleanly
        from ui.face_library_dialog import FaceLibraryDialog, _PhotoDropZone
        from ui.target_picker_dialog import TargetPickerDialog
        from core.face_db import SUPPORTED_FACE_PHOTO_EXTS
        from core.tracker import _eval_face_neg_signals
        from PySide6.QtCore import QMimeData, QPointF, QUrl, Qt as _Qt
        from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent

        # 4g) .jfif / .JFIF support & FaceLibraryDialog drag-and-drop without child interception
        assert ".jfif" in SUPPORTED_FACE_PHOTO_EXTS
        jfif_path = Path(td3) / "TEST_SAMPLE.JFIF"
        cv2.imwrite(str(Path(td3) / "_tmp_src.jpg"), sharp_img)
        jfif_path.write_bytes((Path(td3) / "_tmp_src.jpg").read_bytes())
        mime_jfif = QMimeData()
        mime_jfif.setUrls([QUrl.fromLocalFile(str(jfif_path))])
        assert _PhotoDropZone._extract_image_paths(mime_jfif) == [str(jfif_path)]

        # 4h) 4-language picker.sel_facedb_zero wording (no misleading 1-3 limit)
        from ui.i18n import STRINGS as _I18N_MAP
        for lang_code in ("en", "zh_TW", "ja", "ko"):
            msg_zero = _I18N_MAP[lang_code]["picker.sel_facedb_zero"]
            assert "0" in msg_zero and all(tok not in msg_zero for tok in ("1–3", "1〜3", "1-3")), (
                f"Unexpected picker.sel_facedb_zero in {lang_code}: {msg_zero}"
            )

        # 4i) Teammate Impostor Margin strict high-trust frontal gating + low-trust '?' warning
        _n_hi, _dbv_hi, _neg_hi, _lt_hi = _eval_face_neg_signals(
            bank_db, teammate_face, face_sim=0.10, is_frontal_reliable=True, face_trust=0.85, lock_threshold=0.40
        )
        assert _dbv_hi and _neg_hi and (not _lt_hi), "High-trust frontal teammate must veto"
        _n_lo, _dbv_lo, _neg_lo, _lt_lo = _eval_face_neg_signals(
            bank_db, teammate_face, face_sim=0.10, is_frontal_reliable=True, face_trust=0.45, lock_threshold=0.40
        )
        assert (not _dbv_lo) and (not _neg_lo) and _lt_lo, "Low-trust distant face must not hard-veto"
        _n_pr, _dbv_pr, _neg_pr, _lt_pr = _eval_face_neg_signals(
            bank_db, teammate_face, face_sim=0.10, is_frontal_reliable=False, face_trust=0.72, lock_threshold=0.40
        )
        assert (not _dbv_pr) and (not _neg_pr) and _lt_pr, "Non-frontal profile must not hard-veto"

        lt_frames = [
            TrackFrame(
                frame_index=k,
                pts=k * 0.1,
                raw_center=(100.0, 100.0),
                smoothed_center=(100.0, 100.0),
                bbox=(80.0, 60.0, 120.0, 160.0),
                state="locked_body",
                confidence=0.60,
                face_similarity=0.20,
                body_similarity=0.70,
            )
            for k in range(8)
        ]
        lt_warns = DualLockTracker._emit_unverified_drift_warnings(
            lt_frames,
            [],
            src_w=1920.0,
            has_face_db=True,
            has_any_face=True,
            low_trust_db_suspect_frames={2, 3},
        )
        assert any(w.severity == "high" and w.reason == "impostor_veto" for w in lt_warns), (
            f"Expected high impostor_veto '?' warning for low-trust DB suspect span, got {lt_warns}"
        )

        tp_db = TargetPickerDialog(
            video_path="synthetic_relock.mp4",
            video_meta=meta_rl,
            keyframes=[SampledKeyframe(0, 0.5, sharp_img, [])],
            face_db_context=ctx,
        )
        assert tp_db.btn_start.isEnabled(), "Start must be enabled with 0 manual picks when Face DB is active"
        assert not tp_db.lbl_facedb_badge.isHidden()
        tp_db.close()

        fl_dlg = FaceLibraryDialog(store=store_reloaded, initial_member_id=mem_sakura.member_id)
        assert fl_dlg.tree.topLevelItemCount() == 1
        assert fl_dlg.btn_use_member.isEnabled()
        assert fl_dlg.drop_zone.acceptDrops()
        assert not fl_dlg.drop_zone.lbl_title.acceptDrops()
        assert not fl_dlg.drop_zone.lbl_sub.acceptDrops()
        assert not fl_dlg.drop_zone.btn_browse.acceptDrops()
        assert fl_dlg.right_card.acceptDrops()
        assert not fl_dlg.list_samples.acceptDrops()
        assert not fl_dlg.list_samples.viewport().acceptDrops()

        # Verify dragEnterEvent / dragMoveEvent / dropEvent trigger import signal cleanly
        captured_drops: list[list[str]] = []
        fl_dlg._start_photo_import = lambda paths: captured_drops.append(list(paths))  # type: ignore[method-assign]
        ev_enter = QDragEnterEvent(
            QPointF(10, 10).toPoint(),
            _Qt.DropAction.CopyAction,
            mime_jfif,
            _Qt.MouseButton.LeftButton,
            _Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(fl_dlg.drop_zone, ev_enter)
        assert ev_enter.isAccepted()
        ev_move = QDragMoveEvent(
            QPointF(10, 10).toPoint(),
            _Qt.DropAction.CopyAction,
            mime_jfif,
            _Qt.MouseButton.LeftButton,
            _Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(fl_dlg.drop_zone, ev_move)
        assert ev_move.isAccepted()
        ev_drop = QDropEvent(
            QPointF(10, 10),
            _Qt.DropAction.CopyAction,
            mime_jfif,
            _Qt.MouseButton.LeftButton,
            _Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(fl_dlg.right_card, ev_drop)
        assert ev_drop.isAccepted() and captured_drops == [[str(jfif_path)]]
        fl_dlg.close()

    print("    OK [Phase 3]: Offline Face DB, <10% bg-face filter, Two-Tier isolation, Impostor Margin & Pro NLE UI passed.", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AutoFancam Studio Phase 1 Pipeline CLI")
    p.add_argument("--self-test", action="store_true", help="Run full automated self-test suite")
    p.add_argument(
        "--skip-subsuites",
        action="store_true",
        help="Skip invoking individual phase sub-suites inside --self-test (used by verify.py --full)",
    )
    p.add_argument(
        "--test-phase1",
        action="store_true",
        help="Run Phase 1 Stationary Lock & Y-Damping unit tests only",
    )
    p.add_argument(
        "--test-phase2",
        action="store_true",
        help="Run Phase 2 Advanced Codec, Bitrate/CQ, Color & Audio tests only",
    )
    p.add_argument(
        "--test-i18n",
        action="store_true",
        help="Run 4-language i18n dictionary, tooltips, and UI key invariance tests only",
    )
    p.add_argument(
        "--test-phase-ab",
        action="store_true",
        help="Run Phase A+B tests (framing defaults, headroom offset, About credit, tile refresh, preview zoom & WB median)",
    )
    p.add_argument(
        "--test-phase-cd",
        action="store_true",
        help="Run Phase C+D tests (3-way 33^3 LUT parity, Color Slices, .cube LUT, Smart Auto Export & UI)",
    )
    p.add_argument(
        "--test-phase-e",
        action="store_true",
        help="Run Phase E tests (2:3, 3:2, Custom mod-2 aspect ratios, Smart Export, FFmpeg exports & UI)",
    )
    p.add_argument(
        "--test-v31",
        action="store_true",
        help="Run v3.1 tests (real-time clock/frame-drop, preview stream, audio fallback, proxy align & Undo/Redo)",
    )
    p.add_argument(
        "--test-v32a",
        action="store_true",
        help="Run v3.2-A tests (720p proxy, GPU LUT cache, watermark fonts/snap, Auto Zoom & UI)",
    )
    p.add_argument(
        "--test-v32b",
        action="store_true",
        help="Run v3.2-B tests (Rec.709 Vectorscope, Skin ROI, Color Profiles & UI)",
    )
    p.add_argument(
        "--test-v33",
        action="store_true",
        help="Run v3.3 tests (SegmentPlan, 4 transitions GPU/CPU, audio sync, Batch Split, cancel cleanup & UI)",
    )
    p.add_argument(
        "--test-v33a",
        action="store_true",
        help="Legacy alias for --test-v33",
    )
    p.add_argument(
        "--test-v34a",
        action="store_true",
        help="Run v3.4-A tests (Re-Lock real forward re-track fix, Smart Cut Advisor & UI)",
    )
    p.add_argument(
        "--test-v30-polish",
        action="store_true",
        help="Run v3.0.0 polish tests (Anti-LED Guard, real-time preview transitions, dark UI & 4-lang)",
    )
    p.add_argument(
        "--test-timeline-pro",
        action="store_true",
        help="Run v3.0.0 Timeline Pro tests (boundary fine-tune, audio waveform, 1x-20x zoom/pan & UI)",
    )
    p.add_argument(
        "--test-v35",
        action="store_true",
        help="Run v3.5 tests (2K default, bit-depth Smart Auto, Social 2K preset & Spotlight Tour)",
    )
    p.add_argument(
        "--test-release-prep",
        action="store_true",
        help="Run v3.0.0 open-source release prep tests (locale detect, written zh_TW, model downloader & GitHub docs)",
    )
    p.add_argument(
        "--test-v301",
        action="store_true",
        help="Run v3.0.1 regression tests (close-up Guard C2, multi-face LED guard, Re-Lock, cp950 UTF-8 & 4:2:2 decode)",
    )
    p.add_argument(
        "--test-fp16-nan",
        action="store_true",
        help="Run GTX 16xx FP16 policy, runtime FP32 NaN fallback, NaN guards, VRAM batch cap & traceback logging tests",
    )
    p.add_argument(
        "--test-gpu-async-export",
        action="store_true",
        help="Run multi-frame async GPU export H2D ring-buffer parity tests (ROI jitter, full-frame & FP32 LUT)",
    )
    p.add_argument(
        "--test-v310",
        action="store_true",
        help="Run v3.1.0 tests (preview A/V sync & instant Pause, anti-arm-sway, rotate 90/270 & Vertical Stabilize Mode)",
    )
    p.add_argument(
        "--test-v311",
        action="store_true",
        help="Run v3.1.1 regression tests (arm-wave + face-dropout + kinematic clamp, wide-stage 1280p proxy, crossing immunity & post-crossing swap)",
    )
    p.add_argument(
        "--test-v320",
        action="store_true",
        help="Run v3.2.0 tests (NVENC short-GOP proxy, async coalescing scrub + RAM LRU, Smart Converge Re-Lock, yellow/red warnings & Not Target Exclude)",
    )
    p.add_argument(
        "--test-v330",
        action="store_true",
        help="Run v3.3.0 tests (HDR->SDR 4-path PQ/HLG parity, Intro/Outro master fade, background warmup, async playback <50ms & Auto Proxy)",
    )
    p.add_argument(
        "--test-v340",
        action="store_true",
        help="Run v3.4.0 tests (Phase 1 Menu/View/Output/Update/Splash/Mutex + Phase 2 Source<->Output + Phase 3 .afproj/Relink/Recent/Dirty)",
    )
    p.add_argument(
        "--test-v100-upgrades",
        action="store_true",
        help="Run v1.0.0 pre-release Phase 1-3 upgrades (segment picking, bidirectional stitch/Re-Lock, '?' markers & optional Face DB)",
    )
    p.add_argument("--video", type=str, help="Input video path")
    p.add_argument("--output", type=str, help="Output video path")
    p.add_argument("--samples", type=int, default=12, help="Number of keyframes (5-20, default 12)")
    p.add_argument("--select", type=str, help="Comma-separated sample:det pairs, e.g. '0:0,4:1'")
    p.add_argument("--aspect", type=str, default="9:16", choices=list(ASPECT_PRESETS.keys()))
    p.add_argument("--zoom", type=float, default=1.0)
    p.add_argument("--rotate", type=float, default=0.0, help="Rotation in degrees")
    p.add_argument("--headroom-x", type=float, default=0.0)
    p.add_argument("--headroom-y", type=float, default=0.08)
    p.add_argument("--wb-pick", type=str, help="Eyedropper 'x,y' on sample #0 ungraded frame")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--tint", type=float, default=0.0)
    p.add_argument("--exposure", type=float, default=0.0)
    p.add_argument("--contrast", type=float, default=0.0)
    p.add_argument("--highlights", type=float, default=0.0)
    p.add_argument("--shadows", type=float, default=0.0)
    p.add_argument("--saturation", type=float, default=0.0)
    p.add_argument("--vibrance", type=float, default=0.0)
    p.add_argument("--watermark-image", type=str, default=None)
    p.add_argument("--watermark-text", type=str, default=None)
    p.add_argument("--watermark-pos", type=str, default="bottom-right")
    p.add_argument("--watermark-opacity", type=float, default=0.85)
    p.add_argument(
        "--preset",
        type=str,
        default=ExportPreset.HEVC_NEAR_LOSSLESS.value,
        choices=[e.value for e in ExportPreset],
    )
    p.add_argument("--yolo-model", type=str, default="yolo11n.pt")
    p.add_argument("--yolo-conf", type=float, default=0.35)
    p.add_argument("--proxy-max-dim", type=int, default=720)
    p.add_argument(
        "--detect-stride",
        type=int,
        default=None,
        help="Run AI detection every N frames and interpolate in between (default: auto 4 for >=50fps, 2 for >=25fps, 1 otherwise)",
    )
    p.add_argument(
        "--face-device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device for InsightFace (auto safely probes CUDA and falls back to CPU)",
    )
    p.add_argument("--no-face", action="store_true", help="Disable InsightFace ArcFace matching")
    p.add_argument("--save-track", type=str, help="Optional JSON path to save TrackResult")
    return p


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.test_phase1:
        run_phase1_stabilization_tests()
        print("\nPHASE 1 STABILIZATION TESTS PASSED.")
        return 0
    if args.test_phase2:
        run_phase2_export_tests()
        print("\nPHASE 2 EXPORT TESTS PASSED.")
        return 0
    if args.test_i18n:
        run_i18n_tests()
        print("\nI18N TESTS PASSED.")
        return 0
    if args.test_phase_ab:
        run_phase_ab_tests()
        print("\nPHASE A+B TESTS PASSED.")
        return 0
    if args.test_phase_cd:
        run_phase_cd_tests()
        print("\nPHASE C+D TESTS PASSED.")
        return 0
    if args.test_phase_e:
        run_phase_e_tests()
        print("\nPHASE E TESTS PASSED.")
        return 0
    if args.test_v31:
        run_v31_tests()
        print("\nV3.1 TESTS PASSED.")
        return 0
    if args.test_v32a:
        run_v32a_tests()
        print("\nV3.2-A TESTS PASSED.")
        return 0
    if args.test_v32b:
        run_v32b_tests()
        print("\nV3.2-B TESTS PASSED.")
        return 0
    if args.test_v33 or args.test_v33a:
        run_v33_tests()
        print("\nV3.3 TESTS PASSED.")
        return 0
    if args.test_v34a:
        run_v34a_tests()
        print("\nV3.4-A TESTS PASSED.")
        return 0
    if args.test_v30_polish:
        run_v30_polish_tests()
        print("\nV3.0.0 POLISH TESTS PASSED.")
        return 0
    if args.test_timeline_pro:
        run_timeline_pro_tests()
        print("\nTIMELINE PRO TESTS PASSED.")
        return 0
    if args.test_v35:
        run_v35_tests()
        print("\nV3.5 TESTS PASSED.")
        return 0
    if args.test_release_prep:
        run_release_prep_tests()
        print("\nRELEASE PREP TESTS PASSED.")
        return 0
    if args.test_v301:
        run_v301_tests()
        print("\nV3.0.1 REGRESSION TESTS PASSED.")
        return 0
    if args.test_fp16_nan:
        run_fp16_nan_tests()
        print("\nFP16 / NAN SAFETY TESTS PASSED.")
        return 0
    if args.test_gpu_async_export:
        run_gpu_async_export_tests()
        print("\nGPU ASYNC EXPORT PARITY TESTS PASSED.")
        return 0
    if args.test_v310:
        run_v310_tests()
        print("\nV3.1.0 TESTS PASSED.")
        return 0
    if args.test_v311:
        run_v311_tests()
        print("\nV3.1.1 TRACKING & ANTI-SWAY REGRESSION TESTS PASSED.")
        return 0
    if args.test_v320:
        run_v320_tests()
        print("\nV3.2.0 SMOOTH EDITING, SMART-CONVERGE & EXCLUDE TESTS PASSED.")
        return 0
    if args.test_v330:
        run_v330_tests()
        print("\nV3.3.0 HDR->SDR, MASTER FADE, ZERO-FREEZE & AUTO PROXY TESTS PASSED.")
        return 0
    if args.test_v340:
        run_v340_tests()
        print("\nV3.4.0 PHASE 1+2+3 TESTS PASSED.")
        return 0
    if args.test_v100_upgrades:
        run_v100_upgrades_tests()
        print("\nV1.0.0 PRE-RELEASE UPGRADES (PHASE 1-3) TESTS PASSED.")
        return 0
    if args.self_test:
        return run_self_test(skip_subsuites=bool(args.skip_subsuites))
    if args.video:
        return run_video_pipeline(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
