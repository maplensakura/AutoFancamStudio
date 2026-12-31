"""Pure-CPU Offline Bidirectional Tracklet Stitching for Dual-Lock Tracking.

Runs strictly in RAM after Pass 1 AI inference with zero extra GPU calls and zero
extra VRAM. Splits raw tracklets into high-purity segments at crossing/scale/identity
boundaries, propagates verified session appearance bidirectionally across the clip,
and solves a global DAG/Viterbi path to recover post-crossing drift and occluded gaps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Sequence

import numpy as np

from .reid import AppearanceReIDExtractor, BodyFeature, _l2_normalize


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-8 else 0.0


def _box_center(box: Sequence[float]) -> tuple[float, float]:
    return (0.5 * (float(box[0]) + float(box[2])), 0.5 * (float(box[1]) + float(box[3])))


def _box_size(box: Sequence[float]) -> tuple[float, float]:
    return (max(1.0, float(box[2]) - float(box[0])), max(1.0, float(box[3]) - float(box[1])))


def _track_anchor(
    bbox: Sequence[float],
    face_bbox: Sequence[float] | None = None,
) -> tuple[float, float]:
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = y1 + 0.42 * bh
    if face_bbox is not None and len(face_bbox) >= 4:
        fcx = 0.5 * (float(face_bbox[0]) + float(face_bbox[2]))
        fcy = 0.5 * (float(face_bbox[1]) + float(face_bbox[3]))
        if (x1 - 0.1 * bw) <= fcx <= (x2 + 0.1 * bw) and (y1 - 0.1 * bh) <= fcy <= (y1 + 0.55 * bh):
            cx = 0.55 * cx + 0.45 * fcx
            cy = 0.72 * cy + 0.28 * (fcy + 0.25 * bh)
    return (cx, cy)


@dataclass
class FrameCandidateObs:
    """Lightweight per-detection observation captured during Pass 1 (zero extra inference)."""

    tid: int
    bbox: tuple[float, float, float, float]
    det_conf: float
    face_sim: float
    neg_face_sim: float
    body_sim: float
    face_trust: float
    face_bbox: tuple[float, float, float, float] | None
    body_feat: BodyFeature | None
    face_emb: np.ndarray | None
    is_face_locked: bool
    is_impostor_vetoed: bool
    is_led_vetoed: bool
    is_user_excluded: bool
    is_crowded: bool
    is_face_rejected: bool = False


@dataclass
class TrackletObs:
    """Single detection frame inside a high-purity offline tracklet."""

    frame_pos: int
    pts: float
    bbox: tuple[float, float, float, float]
    anchor: tuple[float, float]
    det_conf: float
    face_sim: float
    neg_face_sim: float
    body_sim: float
    face_trust: float
    face_bbox: tuple[float, float, float, float] | None
    is_face_locked: bool
    is_impostor_vetoed: bool
    is_led_vetoed: bool
    is_user_excluded: bool
    is_crowded: bool
    chosen_in_pass1: bool = False
    is_face_rejected: bool = False


@dataclass
class PureTracklet:
    """High-purity tracklet segment split at crossings, scale jumps, and identity flips."""

    seg_id: int
    raw_tid: int
    obs: list[TrackletObs] = field(default_factory=list)
    _deep_sum: np.ndarray | None = field(default=None, repr=False)
    _color_sum: np.ndarray | None = field(default=None, repr=False)
    _body_cnt: int = 0
    _face_sum: np.ndarray | None = field(default=None, repr=False)
    _face_cnt: int = 0

    # Finalized summaries
    mean_deep: np.ndarray | None = None
    mean_color: np.ndarray | None = None
    mean_face: np.ndarray | None = None
    start_pos: int = 0
    end_pos: int = 0
    start_pts: float = 0.0
    end_pts: float = 0.0
    start_bbox: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    end_bbox: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    start_vel: tuple[float, float] = (0.0, 0.0)
    end_vel: tuple[float, float] = (0.0, 0.0)
    max_face_sim: float = 0.0
    max_neg_face_sim: float = 0.0
    mean_body_sim: float = 0.0
    session_body_sim: float = 0.0
    effective_body_sim: float = 0.0
    face_confirmed_hits: int = 0
    impostor_hits: int = 0
    face_reject_hits: int = 0
    direct_neg_hits: int = 0
    face_sample_count: int = 0
    led_veto_hits: int = 0
    user_excluded_hits: int = 0
    crowded_ratio: float = 0.0
    pass1_chosen_ratio: float = 0.0
    is_anchor: bool = False
    is_forbidden: bool = False
    unary_score: float = 0.0

    def add_obs(
        self,
        obs_item: TrackletObs,
        body_feat: BodyFeature | None,
        face_emb: np.ndarray | None,
    ) -> None:
        self.obs.append(obs_item)
        if body_feat is not None and (not obs_item.is_crowded or self._body_cnt == 0):
            d = body_feat.deep_embedding
            c = body_feat.color_descriptor
            if d.size > 0 and np.all(np.isfinite(d)):
                if self._deep_sum is None:
                    self._deep_sum = np.array(d, dtype=np.float32, copy=True)
                    self._color_sum = np.array(c, dtype=np.float32, copy=True)
                elif self._deep_sum.shape == d.shape and self._color_sum is not None and self._color_sum.shape == c.shape:
                    self._deep_sum += d
                    self._color_sum += c
                self._body_cnt += 1
        if (
            face_emb is not None
            and not obs_item.is_crowded
            and not obs_item.is_led_vetoed
            and obs_item.face_trust >= 0.75
            and face_emb.size > 0
            and np.all(np.isfinite(face_emb))
        ):
            if self._face_sum is None:
                self._face_sum = np.array(face_emb, dtype=np.float32, copy=True)
            elif self._face_sum.shape == face_emb.shape:
                self._face_sum += face_emb
            self._face_cnt += 1

    def finalize(self, src_w: float, face_lock_threshold: float = 0.40) -> None:
        if not self.obs:
            return
        self.start_pos = self.obs[0].frame_pos
        self.end_pos = self.obs[-1].frame_pos
        self.start_pts = self.obs[0].pts
        self.end_pts = self.obs[-1].pts
        self.start_bbox = self.obs[0].bbox
        self.end_bbox = self.obs[-1].bbox

        max_v = 1.6 * max(1.0, float(src_w))

        def _est_vel(slice_obs: Sequence[TrackletObs]) -> tuple[float, float]:
            if len(slice_obs) < 2:
                return (0.0, 0.0)
            dt = slice_obs[-1].pts - slice_obs[0].pts
            if dt <= 1e-4:
                return (0.0, 0.0)
            c0 = _box_center(slice_obs[0].bbox)
            c1 = _box_center(slice_obs[-1].bbox)
            vx = max(-max_v, min(max_v, (c1[0] - c0[0]) / dt))
            vy = max(-max_v, min(max_v, (c1[1] - c0[1]) / dt))
            return (float(vx), float(vy))

        self.start_vel = _est_vel(self.obs[: min(4, len(self.obs))])
        self.end_vel = _est_vel(self.obs[max(0, len(self.obs) - 4) :])

        if self._deep_sum is not None and self._body_cnt > 0:
            self.mean_deep = _l2_normalize(self._deep_sum)
        if self._color_sum is not None and self._body_cnt > 0:
            self.mean_color = _l2_normalize(self._color_sum)
        if self._face_sum is not None and self._face_cnt > 0:
            self.mean_face = _l2_normalize(self._face_sum)
            self.face_sample_count = int(self._face_cnt)

        n = len(self.obs)
        self.max_face_sim = max(o.face_sim for o in self.obs)
        self.max_neg_face_sim = max(o.neg_face_sim for o in self.obs)
        clean_bodies = [o.body_sim for o in self.obs if not o.is_crowded]
        self.mean_body_sim = (
            float(sum(clean_bodies) / len(clean_bodies))
            if clean_bodies
            else float(sum(o.body_sim for o in self.obs) / n)
        )
        self.face_confirmed_hits = sum(
            1 for o in self.obs if o.is_face_locked and o.face_sim >= face_lock_threshold
        )
        self.impostor_hits = sum(1 for o in self.obs if o.is_impostor_vetoed and not o.is_crowded)
        self.face_reject_hits = sum(
            1
            for o in self.obs
            if o.is_face_rejected
            and (not o.is_crowded or (o.face_trust >= 0.75 and o.face_sim < 0.18))
        )
        self.direct_neg_hits = sum(
            1
            for o in self.obs
            if o.is_face_rejected
            or (
                o.is_impostor_vetoed
                and not o.is_crowded
                and o.face_trust >= 0.45
                and (o.neg_face_sim >= 0.42 or o.face_sim < 0.25)
            )
        )
        self.led_veto_hits = sum(1 for o in self.obs if o.is_led_vetoed)
        self.user_excluded_hits = sum(1 for o in self.obs if o.is_user_excluded)
        self.crowded_ratio = float(sum(1 for o in self.obs if o.is_crowded)) / float(n)
        self.pass1_chosen_ratio = float(sum(1 for o in self.obs if o.chosen_in_pass1)) / float(n)

        neg_frame_hits = sum(
            1
            for o in self.obs
            if (o.is_impostor_vetoed and not o.is_crowded)
            or (
                o.is_face_rejected
                and (not o.is_crowded or (o.face_trust >= 0.75 and o.face_sim < 0.18))
            )
        )
        # Forbidden if explicitly excluded, LED-vetoed, or clearly contradicted by impostor/active-face evidence
        strong_neg_dominates = (
            neg_frame_hits >= 2
            and neg_frame_hits >= max(2, 2 * self.face_confirmed_hits)
        ) or (
            self.face_reject_hits >= 1
            and n <= 3
            and self.face_confirmed_hits == 0
        ) or (
            self.impostor_hits >= 1
            and self.max_neg_face_sim >= 0.55
            and self.max_neg_face_sim > (self.max_face_sim + 0.14)
            and self.face_confirmed_hits == 0
        )
        self.is_forbidden = bool(
            self.user_excluded_hits > 0
            or self.led_veto_hits >= 2
            or (self.led_veto_hits >= 1 and self.face_confirmed_hits == 0 and n <= 4)
            or strong_neg_dominates
        )
        self.is_anchor = bool(
            (not self.is_forbidden)
            and self.face_confirmed_hits >= 1
            and self.impostor_hits == 0
            and self.face_reject_hits == 0
            and self.led_veto_hits == 0
            and (
                self.max_face_sim >= (face_lock_threshold + 0.04)
                or self.face_confirmed_hits >= 2
            )
        )
        self.effective_body_sim = self.mean_body_sim

        # Release temporary accumulation buffers to keep memory tiny
        self._deep_sum = None
        self._color_sum = None
        self._face_sum = None

    @property
    def body_feature(self) -> BodyFeature | None:
        if self.mean_deep is None or self.mean_color is None:
            return None
        return BodyFeature(deep_embedding=self.mean_deep, color_descriptor=self.mean_color)


@dataclass
class StitchStats:
    """Telemetry returned by pure-CPU bidirectional tracklet stitching."""

    num_pure_tracklets: int = 0
    num_anchors: int = 0
    frames_recovered: int = 0
    frames_corrected: int = 0
    frames_pruned: int = 0
    elapsed_sec: float = 0.0


class OfflineTrackletCollector:
    """Collects per-frame candidate observations during Pass 1 and splits them into high-purity tracklets."""

    def __init__(
        self,
        max_dt_sec: float = 0.45,
        max_scale_jump: float = 1.38,
    ) -> None:
        self.max_dt_sec = float(max_dt_sec)
        self.max_scale_jump = float(max_scale_jump)
        self._next_seg_id: int = 1
        self._active_by_tid: dict[int, PureTracklet] = {}
        self.tracklets: list[PureTracklet] = []

    def _start_new(self, raw_tid: int) -> PureTracklet:
        tr = PureTracklet(seg_id=self._next_seg_id, raw_tid=raw_tid)
        self._next_seg_id += 1
        self.tracklets.append(tr)
        self._active_by_tid[raw_tid] = tr
        return tr

    def record_frame(
        self,
        frame_pos: int,
        pts: float,
        candidates: Sequence[FrameCandidateObs],
        chosen_tid: int | None,
    ) -> None:
        """Ingest one detection frame's candidates, splitting on crossings, gaps, or identity flips."""
        if not candidates:
            return

        seen_tids: set[int] = set()
        for cand in candidates:
            seen_tids.add(cand.tid)
            tr = self._active_by_tid.get(cand.tid)
            need_split = tr is None or not tr.obs
            if tr is not None and tr.obs:
                prev = tr.obs[-1]
                dt = float(pts) - prev.pts
                if dt < 0.0 or dt > self.max_dt_sec:
                    need_split = True
                elif prev.is_crowded != cand.is_crowded:
                    # Isolate crossing entry/exit so pure tracklets never bridge across ambiguous overlaps
                    need_split = True
                elif prev.is_user_excluded != cand.is_user_excluded:
                    need_split = True
                elif prev.is_impostor_vetoed != cand.is_impostor_vetoed:
                    # Isolate veto transitions so tail vetoes never retroactively poison clean segments
                    need_split = True
                elif prev.is_face_rejected != cand.is_face_rejected:
                    need_split = True
                else:
                    _, ph = _box_size(prev.bbox)
                    _, ch = _box_size(cand.bbox)
                    ratio = ch / max(1.0, ph)
                    if ratio > self.max_scale_jump or ratio < (1.0 / self.max_scale_jump):
                        need_split = True
                    else:
                        had_pos_face = any(o.is_face_locked for o in tr.obs[-4:])
                        had_imp = any(
                            (o.is_impostor_vetoed or o.is_face_rejected) and not o.is_crowded
                            for o in tr.obs[-4:]
                        )
                        if (
                            had_pos_face
                            and (cand.is_impostor_vetoed or cand.is_face_rejected)
                            and not cand.is_crowded
                        ) or (had_imp and cand.is_face_locked):
                            need_split = True

            if need_split:
                tr = self._start_new(cand.tid)

            assert tr is not None
            obs_item = TrackletObs(
                frame_pos=int(frame_pos),
                pts=float(pts),
                bbox=cand.bbox,
                anchor=_track_anchor(cand.bbox, cand.face_bbox),
                det_conf=float(cand.det_conf),
                face_sim=float(cand.face_sim),
                neg_face_sim=float(cand.neg_face_sim),
                body_sim=float(cand.body_sim),
                face_trust=float(cand.face_trust),
                face_bbox=cand.face_bbox,
                is_face_locked=bool(cand.is_face_locked),
                is_impostor_vetoed=bool(cand.is_impostor_vetoed),
                is_led_vetoed=bool(cand.is_led_vetoed),
                is_user_excluded=bool(cand.is_user_excluded),
                is_crowded=bool(cand.is_crowded),
                chosen_in_pass1=(chosen_tid is not None and cand.tid == chosen_tid),
                is_face_rejected=bool(cand.is_face_rejected),
            )
            tr.add_obs(obs_item, cand.body_feat, cand.face_emb)

        # Close stale open tracklets that haven't been seen recently
        stale = [
            tid
            for tid, tr in self._active_by_tid.items()
            if tid not in seen_tids and tr.obs and (float(pts) - tr.obs[-1].pts) > self.max_dt_sec
        ]
        for tid in stale:
            del self._active_by_tid[tid]


def _pairwise_edge_score(
    tr_a: PureTracklet,
    tr_b: PureTracklet,
    src_w: float,
    reid_weights: tuple[float, float],
    max_gap_sec: float,
) -> float | None:
    """Compute bidirectional kinematic + scale + appearance linking score from tr_a -> tr_b."""
    if tr_a.end_pos >= tr_b.start_pos:
        return None
    dt = tr_b.start_pts - tr_a.end_pts
    if dt <= 1e-4 or dt > max_gap_sec:
        return None

    ax, ay = _box_center(tr_a.end_bbox)
    bx, by = _box_center(tr_b.start_bbox)
    aw, ah = _box_size(tr_a.end_bbox)
    bw, bh = _box_size(tr_b.start_bbox)

    # Scale gate
    h_ratio = bh / max(1.0, ah)
    if h_ratio < 0.55 or h_ratio > 1.82:
        return None

    # Bidirectional damped constant-velocity motion prediction
    damp = math.exp(-dt / 0.65)
    fwd_px = ax + tr_a.end_vel[0] * dt * damp
    fwd_py = ay + tr_a.end_vel[1] * dt * damp
    bwd_px = bx - tr_b.start_vel[0] * dt * damp
    bwd_py = by - tr_b.start_vel[1] * dt * damp

    err_fwd = math.hypot(bx - fwd_px, by - fwd_py)
    err_bwd = math.hypot(ax - bwd_px, ay - bwd_py)
    kin_err = 0.5 * (err_fwd + err_bwd)

    max_jump = min(
        0.45 * max(1.0, src_w),
        max(1.45 * max(aw, bw), 0.16 * max(1.0, src_w)) * min(2.2, 1.0 + 0.65 * dt),
    )
    if kin_err > max_jump:
        return None

    kin_score = max(0.0, 1.0 - kin_err / max(1.0, max_jump))
    scale_score = max(0.0, 1.0 - 0.80 * abs(math.log(max(0.25, min(4.0, h_ratio)))))

    # Appearance similarity (Session Body Re-ID + Face when both available)
    deep_w, color_w = float(reid_weights[0]), float(reid_weights[1])
    bf_a = tr_a.body_feature
    bf_b = tr_b.body_feature
    if bf_a is not None and bf_b is not None and bf_a.deep_embedding.shape == bf_b.deep_embedding.shape:
        body_pair_sim = AppearanceReIDExtractor.compute_similarity(
            bf_a, bf_b, deep_weight=deep_w, color_weight=color_w
        )
    else:
        body_pair_sim = 0.55

    face_pair_bonus = 0.0
    if (
        tr_a.mean_face is not None
        and tr_b.mean_face is not None
        and tr_a.mean_face.shape == tr_b.mean_face.shape
    ):
        f_pair = float(np.dot(tr_a.mean_face, tr_b.mean_face))
        if math.isfinite(f_pair):
            if f_pair < 0.22:
                # Distinct faces -> forbid linking two different performers
                return None
            face_pair_bonus = 0.45 * max(0.0, min(1.0, f_pair))

    # Reject weak appearance jumps across non-trivial gaps unless motion is nearly contiguous
    if dt > 0.35 and body_pair_sim < 0.42 and face_pair_bonus <= 0.0:
        return None

    return float(
        0.55 * kin_score
        + 0.20 * scale_score
        + 0.72 * body_pair_sim
        + face_pair_bonus
        - 0.10 * dt
    )


def stitch_tracklets_bidirectional(
    collector: OfflineTrackletCollector,
    frames: list,
    is_detect_frame: Sequence[bool],
    occ_reasons: list[str],
    src_w: float,
    reid_weights: tuple[float, float] = (0.65, 0.35),
    face_lock_threshold: float = 0.40,
    body_lock_threshold: float = 0.68,
    max_gap_sec: float = 3.5,
    stitch_margin: float = 0.14,
) -> StitchStats:
    """Run pure-CPU bidirectional tracklet stitching and write improvements onto frames in-place."""
    t0 = time.perf_counter()
    stats = StitchStats()
    if not collector.tracklets or not frames:
        stats.elapsed_sec = time.perf_counter() - t0
        return stats

    for tr in collector.tracklets:
        tr.finalize(src_w=float(src_w), face_lock_threshold=float(face_lock_threshold))

    all_tracklets = [tr for tr in collector.tracklets if tr.obs]
    stats.num_pure_tracklets = len(all_tracklets)
    if len(all_tracklets) < 2:
        stats.elapsed_sec = time.perf_counter() - t0
        return stats

    # Build lookup of which pure tracklet Pass 1 chose at each detected frame
    pass1_tr_at_pos: dict[int, PureTracklet] = {}
    for tr in all_tracklets:
        for o in tr.obs:
            if o.chosen_in_pass1:
                pass1_tr_at_pos[o.frame_pos] = tr

    # 1) Bidirectional Verified Session Body & Face Prototype Pool from ALL clean anchor tracklets
    anchors = [tr for tr in all_tracklets if tr.is_anchor]
    stats.num_anchors = len(anchors)
    anchor_bodies: list[BodyFeature] = [
        bf for tr in anchors if tr.crowded_ratio < 0.5 and (bf := tr.body_feature) is not None
    ]
    anchor_faces: list[np.ndarray] = [
        tr.mean_face for tr in anchors if tr.mean_face is not None and tr.mean_face.size > 0
    ]
    deep_w, color_w = float(reid_weights[0]), float(reid_weights[1])

    # Cross-check unconfirmed tracklets with >=2 high-trust frontal faces against verified anchors:
    # if clearly distinct from ALL verified target anchors (< 0.20), forbid it from winning DP
    # (never retroactively inflate direct_neg_hits to prune Pass 1's valid body locks!).
    if anchor_faces:
        for tr in all_tracklets:
            if tr.is_forbidden or tr.face_confirmed_hits > 0:
                continue
            if (
                tr.mean_face is not None
                and tr.mean_face.size > 0
                and tr.face_sample_count >= 2
            ):
                f_sims = [
                    float(np.dot(tr.mean_face, af))
                    for af in anchor_faces
                    if af.shape == tr.mean_face.shape
                ]
                if f_sims and max(f_sims) < 0.20:
                    tr.is_forbidden = True

    # Estimate stage outfit ambiguity: how closely forbidden teammate bodies resemble target anchors
    impostor_body_ceiling = 0.0
    if anchor_bodies:
        imp_sims: list[float] = []
        for tr in all_tracklets:
            if not tr.is_forbidden or tr.crowded_ratio >= 0.5:
                continue
            bf_imp = tr.body_feature
            if bf_imp is None:
                continue
            s_list = sorted(
                (
                    AppearanceReIDExtractor.compute_similarity(
                        bf_imp, ref, deep_weight=deep_w, color_weight=color_w
                    )
                    for ref in anchor_bodies
                    if ref.deep_embedding.shape == bf_imp.deep_embedding.shape
                ),
                reverse=True,
            )
            if s_list:
                k_top = min(3, len(s_list))
                imp_sims.append(float(sum(s_list[:k_top]) / float(k_top)))
        if imp_sims:
            impostor_body_ceiling = float(np.percentile(imp_sims, 75))

    eligible: list[PureTracklet] = []
    for tr in all_tracklets:
        if tr.is_forbidden:
            continue
        bf = tr.body_feature
        if anchor_bodies and bf is not None:
            sims = sorted(
                (
                    AppearanceReIDExtractor.compute_similarity(
                        bf, ref, deep_weight=deep_w, color_weight=color_w
                    )
                    for ref in anchor_bodies
                    if ref.deep_embedding.shape == bf.deep_embedding.shape
                ),
                reverse=True,
            )
            if sims:
                k_top = min(3, len(sims))
                tr.session_body_sim = float(sum(sims[:k_top]) / float(k_top))
                tr.effective_body_sim = max(
                    tr.mean_body_sim,
                    0.82 * tr.session_body_sim + 0.18 * tr.mean_body_sim,
                )

        # Unary score combining face anchor evidence, bidirectional session body match, and stability
        face_term = 0.0
        if tr.face_confirmed_hits > 0:
            face_term = (
                1.40
                + 0.65 * tr.max_face_sim
                - 0.50 * max(0.0, tr.max_neg_face_sim - 0.35)
                + (0.35 if tr.is_anchor else 0.0)
            )
        elif tr.face_reject_hits > 0:
            face_term = -0.85 * float(tr.face_reject_hits)
        elif tr.max_neg_face_sim >= 0.42 and tr.max_neg_face_sim > (tr.max_face_sim + 0.06):
            face_term = -0.65 * (tr.max_neg_face_sim - tr.max_face_sim)

        body_term = 0.90 * tr.effective_body_sim
        if tr.face_confirmed_hits == 0 and tr.effective_body_sim < max(0.45, body_lock_threshold - 0.18):
            body_term -= 0.45

        len_bonus = min(0.22, 0.025 * len(tr.obs))
        crowd_pen = 0.15 * tr.crowded_ratio if tr.face_confirmed_hits == 0 else 0.0
        p1_prior = 0.08 * tr.pass1_chosen_ratio

        tr.unary_score = float(face_term + body_term + len_bonus + p1_prior - crowd_pen)
        eligible.append(tr)

    def _can_prune_tracklet(p1_tr: PureTracklet | None) -> bool:
        if p1_tr is None or not p1_tr.is_forbidden:
            return False
        if p1_tr.user_excluded_hits > 0:
            return True
        # Only prune Pass 1 locked_body on overwhelming negative-DB confirmation or strict majority
        # of clear frontal face rejections (never prune valid Sakura segments on stale LED flags or 1-2 noisy frames!)
        if p1_tr.impostor_hits >= 2 and p1_tr.max_neg_face_sim >= 0.50:
            return True
        n_obs = max(1, len(p1_tr.obs))
        return bool(p1_tr.face_reject_hits >= 3 and p1_tr.face_reject_hits * 2 >= n_obs)

    if not eligible:
        # Still prune explicitly forbidden Pass 1 segments if any
        for pos, p1_tr in pass1_tr_at_pos.items():
            if (
                _can_prune_tracklet(p1_tr)
                and 0 <= pos < len(frames)
                and is_detect_frame[pos]
                and frames[pos].state not in ("locked_manual", "locked_face", "untracked_disabled", "occluded")
            ):
                frames[pos].state = "occluded"
                frames[pos].bbox = None
                occ_reasons[pos] = "impostor_veto"
                stats.frames_pruned += 1
        stats.elapsed_sec = time.perf_counter() - t0
        return stats

    # 2) Global Bidirectional DAG / Viterbi DP (O(N * K), K <= 48)
    eligible.sort(key=lambda t: (t.start_pos, t.end_pos))
    n_el = len(eligible)
    dp_score = [0.0] * n_el
    dp_prev = [-1] * n_el
    dp_has_anchor = [False] * n_el

    # Track best completed anchor prefix for long-occlusion re-acquire jumps
    for j in range(n_el):
        tr_j = eligible[j]
        best_s = tr_j.unary_score
        best_p = -1
        best_anc = tr_j.is_anchor

        # Check recent preceding non-overlapping tracklets within max_gap_sec
        checked = 0
        for i in range(j - 1, -1, -1):
            tr_i = eligible[i]
            if tr_i.end_pos >= tr_j.start_pos:
                continue
            dt = tr_j.start_pts - tr_i.end_pts
            if dt > max_gap_sec:
                if tr_j.start_pts - tr_i.start_pts > max_gap_sec + 15.0 and checked >= 12:
                    break
                # Allow long-gap jump ONLY between strongly credible/anchor nodes
                if tr_i.is_anchor or dp_has_anchor[i]:
                    if tr_j.is_anchor or tr_j.effective_body_sim >= (body_lock_threshold - 0.04):
                        cand_s = dp_score[i] + tr_j.unary_score - 0.40
                        if cand_s > best_s:
                            best_s = cand_s
                            best_p = i
                            best_anc = True
                continue

            checked += 1
            if checked > 48:
                break
            e_score = _pairwise_edge_score(
                tr_i, tr_j, src_w=src_w, reid_weights=reid_weights, max_gap_sec=max_gap_sec
            )
            if e_score is None:
                continue
            cand_s = dp_score[i] + e_score + tr_j.unary_score
            if cand_s > best_s:
                best_s = cand_s
                best_p = i
                best_anc = bool(dp_has_anchor[i] or tr_j.is_anchor)

        dp_score[j] = best_s
        dp_prev[j] = best_p
        dp_has_anchor[j] = best_anc

    best_end = max(range(n_el), key=lambda idx: dp_score[idx])
    winning_indices: list[int] = []
    cur = best_end
    while cur >= 0:
        winning_indices.append(cur)
        cur = dp_prev[cur]
    winning_indices.reverse()
    winning_path = [eligible[idx] for idx in winning_indices]

    # Mark which winning tracklets are directly (1-hop, <=1.5s) supported by a real face anchor
    # Avoid unbounded transitive propagation across the entire clip!
    path_has_anchor = any(tr.is_anchor for tr in winning_path)
    anchor_supported_ids: set[int] = set()
    local_support_gap = min(1.5, float(max_gap_sec))
    if path_has_anchor:
        n_wp = len(winning_path)
        for k, tr in enumerate(winning_path):
            if tr.is_anchor:
                anchor_supported_ids.add(tr.seg_id)
                continue
            prev_anc = (
                k > 0
                and winning_path[k - 1].is_anchor
                and (tr.start_pts - winning_path[k - 1].end_pts) <= local_support_gap
            )
            next_anc = (
                k + 1 < n_wp
                and winning_path[k + 1].is_anchor
                and (winning_path[k + 1].start_pts - tr.end_pts) <= local_support_gap
            )
            if prev_anc or next_anc:
                anchor_supported_ids.add(tr.seg_id)

    # 3) Conservative High-Purity Write-Back onto Pass 1 frames
    winner_pos_set: set[int] = set()
    # Raise body recovery bar above observed teammate ceiling on uniform/same-palette stages
    base_recover_body = max(0.62, float(body_lock_threshold) - 0.06)
    adaptive_recover_body = (
        max(base_recover_body, min(0.92, impostor_body_ceiling + 0.04))
        if impostor_body_ceiling >= 0.62
        else base_recover_body
    )
    for win_tr in winning_path:
        is_supported = win_tr.is_anchor or (win_tr.seg_id in anchor_supported_ids)
        win_len = len(win_tr.obs)
        win_low_face_only = bool(
            win_tr.face_confirmed_hits == 0
            and 0.0 < win_tr.max_face_sim < 0.20
        )
        win_clean_face = (
            win_tr.face_reject_hits == 0
            and win_tr.impostor_hits == 0
            and not win_low_face_only
        )
        for o in win_tr.obs:
            pos = o.frame_pos
            if pos < 0 or pos >= len(frames) or not is_detect_frame[pos]:
                continue
            tf = frames[pos]
            if tf.state in ("locked_manual", "untracked_disabled"):
                continue

            winner_pos_set.add(pos)

            # Case 1: Recover occluded / dropped frame (forbid 1-2 frame body specks that fragment warnings)
            if tf.state == "occluded":
                can_recover = (
                    win_tr.is_anchor
                    or (o.is_face_locked and o.face_sim >= face_lock_threshold and win_clean_face)
                    or (
                        is_supported
                        and win_clean_face
                        and win_len >= 3
                        and win_tr.effective_body_sim >= adaptive_recover_body
                    )
                )
                if can_recover:
                    tf.bbox = o.bbox
                    tf.raw_center = o.anchor
                    tf.state = "locked_face" if o.is_face_locked else "locked_body"
                    tf.confidence = float(
                        min(1.0, max(o.face_sim, win_tr.effective_body_sim, o.body_sim))
                    )
                    tf.face_similarity = float(o.face_sim)
                    tf.body_similarity = float(max(o.body_sim, win_tr.effective_body_sim))
                    tf.face_bbox = o.face_bbox if o.is_face_locked else None
                    occ_reasons[pos] = ""
                    stats.frames_recovered += 1
                continue

            # Case 2: Correct drift when Pass 1 chose a different person box
            if tf.bbox is not None and _box_iou(tf.bbox, o.bbox) < 0.35:
                p1_tr = pass1_tr_at_pos.get(pos)
                p1_forbidden = bool(p1_tr is not None and p1_tr.is_forbidden)
                p1_unary = p1_tr.unary_score if p1_tr is not None else 0.0
                # Never overwrite Pass 1's locked_face with an unanchored body-only tracklet
                if tf.state == "locked_face" and not (win_tr.is_anchor and p1_forbidden):
                    continue
                # Require either a real face-verified anchor OR explicit Pass 1 forbidden tracklet
                stronger = bool(
                    win_clean_face
                    and (win_tr.is_anchor or (p1_forbidden and is_supported and win_len >= 3))
                    and (win_tr.unary_score >= p1_unary + float(stitch_margin) or p1_forbidden)
                    and (p1_tr is None or not p1_tr.is_anchor)
                )
                if stronger:
                    tf.bbox = o.bbox
                    tf.raw_center = o.anchor
                    tf.state = "locked_face" if o.is_face_locked else "locked_body"
                    tf.confidence = float(
                        min(1.0, max(o.face_sim, win_tr.effective_body_sim, o.body_sim))
                    )
                    tf.face_similarity = float(o.face_sim)
                    tf.body_similarity = float(max(o.body_sim, win_tr.effective_body_sim))
                    tf.face_bbox = o.face_bbox if o.is_face_locked else None
                    occ_reasons[pos] = ""
                    stats.frames_corrected += 1

    # Case 3: Prune residual explicitly-forbidden Pass 1 drift frames (never prune locked_face or clean Sakura)
    for pos, p1_tr in pass1_tr_at_pos.items():
        if pos in winner_pos_set:
            continue
        if (
            _can_prune_tracklet(p1_tr)
            and 0 <= pos < len(frames)
            and is_detect_frame[pos]
            and frames[pos].state not in ("locked_manual", "locked_face", "untracked_disabled", "occluded")
        ):
            frames[pos].state = "occluded"
            frames[pos].bbox = None
            occ_reasons[pos] = "impostor_veto"
            stats.frames_pruned += 1

    stats.elapsed_sec = time.perf_counter() - t0
    return stats
