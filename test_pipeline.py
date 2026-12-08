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

    print(
        f"    OK [Phase 1]: v1_off_diff={max_off_diff:.1f}, lock_std={lock1_xs.std():.4f}, "
        f"smart_core_err={sc_max_dev:.2f}px (vs {bc_max_dev:.1f}px), "
        f"y_std={raw_y_std:.1f}->{damped_y_std:.2f}px, head_top={mean_head_ratio * 100:.1f}%."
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
                for widget in (
                    win.lbl_language,
                    win.combo_language,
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


def run_self_test() -> int:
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
    run_phase2_export_tests()
    run_i18n_tests()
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


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AutoFancam Studio Phase 1 Pipeline CLI")
    p.add_argument("--self-test", action="store_true", help="Run full automated self-test suite")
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
    if args.self_test:
        return run_self_test()
    if args.video:
        return run_video_pipeline(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
