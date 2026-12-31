"""Offline Two-Tier Face Identity Database (Face DB) for AutoFancam Studio.

Strict architectural boundaries:
  - Completely optional: default workflow works 100% without any Face DB entries.
  - Zero pickle, zero Qt, atomic JSON persistence + tiny 128x128 JPEG avatar thumbnails.
  - Never stores original full-resolution photos; stores ONLY InsightFace 512-d float32
    embeddings and quality metadata.
  - Strictly isolated from session Body/Clothing Re-ID: Face DB acts ONLY as a face
    identity referee (plus optional same-group teammate Impostor Margin negatives).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Sequence
import uuid

import cv2
import numpy as np

from .paths import get_face_db_dir
from .reid import _l2_normalize

FACE_DB_SCHEMA_VERSION: int = 1
DEFAULT_MIN_FACE_PX: float = 48.0
DEFAULT_MIN_BLUR_SCORE: float = 35.0
DEFAULT_TINY_BG_FACE_AREA_RATIO: float = 0.10
DEFAULT_MEMBER_CONSISTENCY_MIN_SIM: float = 0.25
AVATAR_SIZE_PX: int = 128
SUPPORTED_FACE_PHOTO_EXTS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp"}
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _encode_vec(arr: np.ndarray) -> dict[str, Any]:
    a = np.ascontiguousarray(arr, dtype="<f4").ravel()
    return {
        "shape": [int(a.shape[0])],
        "dtype": "float32",
        "b64": base64.b64encode(a.tobytes()).decode("ascii"),
    }


def _decode_vec(obj: Any) -> np.ndarray | None:
    if obj is None:
        return None
    if isinstance(obj, dict) and "b64" in obj:
        shape_raw = obj.get("shape")
        if not isinstance(shape_raw, list) or not all(isinstance(d, int) and d >= 0 for d in shape_raw):
            return None
        try:
            raw = base64.b64decode(str(obj["b64"]).encode("ascii"))
        except Exception:
            return None
        n_el = 1
        for d in shape_raw:
            n_el *= d
        if len(raw) != n_el * 4:
            return None
        return _l2_normalize(
            np.frombuffer(raw, dtype="<f4").reshape(tuple(shape_raw)).astype(np.float32, copy=True)
        )
    if isinstance(obj, (list, tuple)):
        return _l2_normalize(np.asarray(obj, dtype=np.float32))
    return None


@dataclass
class DetectedFaceCandidate:
    """Normalized face detection output used by Face DB photo ingestion."""

    bbox: tuple[float, float, float, float]
    det_score: float
    embedding: np.ndarray

    @property
    def width(self) -> float:
        return max(0.0, float(self.bbox[2]) - float(self.bbox[0]))

    @property
    def height(self) -> float:
        return max(0.0, float(self.bbox[3]) - float(self.bbox[1]))

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class FaceSampleEntry:
    """Single stored InsightFace embedding sample for a Face DB member (no source photo saved)."""

    sample_id: str
    embedding: np.ndarray  # L2-normalized float32 (512-d)
    det_score: float = 1.0
    blur_score: float = 100.0
    face_size: tuple[int, int] = (112, 112)
    added_utc: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": str(self.sample_id),
            "det_score": round(float(self.det_score), 4),
            "blur_score": round(float(self.blur_score), 2),
            "face_size": [int(self.face_size[0]), int(self.face_size[1])],
            "added_utc": str(self.added_utc),
            "embedding": _encode_vec(self.embedding),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FaceSampleEntry | None:
        if not isinstance(data, dict):
            return None
        emb = _decode_vec(data.get("embedding"))
        if emb is None or float(np.linalg.norm(emb)) <= 0.0:
            return None
        fs_raw = data.get("face_size")
        fs = (
            (int(fs_raw[0]), int(fs_raw[1]))
            if isinstance(fs_raw, (list, tuple)) and len(fs_raw) >= 2
            else (112, 112)
        )
        return cls(
            sample_id=str(data.get("sample_id") or f"smp_{uuid.uuid4().hex[:8]}"),
            embedding=emb,
            det_score=float(data.get("det_score", 1.0) or 1.0),
            blur_score=float(data.get("blur_score", 100.0) or 100.0),
            face_size=fs,
            added_utc=str(data.get("added_utc") or _utc_now_iso()),
        )


@dataclass
class FaceGroup:
    """Top-level group / category (e.g., idol group name) in local Face DB."""

    group_id: str
    name: str
    created_utc: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": str(self.group_id),
            "name": str(self.name),
            "created_utc": str(self.created_utc),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FaceGroup | None:
        if not isinstance(data, dict):
            return None
        gid = str(data.get("group_id") or "").strip()
        name = str(data.get("name") or "").strip()
        if not gid or not name:
            return None
        return cls(
            group_id=gid,
            name=name,
            created_utc=str(data.get("created_utc") or _utc_now_iso()),
        )


@dataclass
class FaceMember:
    """Single member profile inside a FaceGroup storing ONLY face embeddings + tiny avatar."""

    member_id: str
    group_id: str
    name: str
    samples: list[FaceSampleEntry] = field(default_factory=list)
    avatar_file: str = ""  # relative filename inside avatars/
    created_utc: str = field(default_factory=_utc_now_iso)

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    @property
    def embeddings(self) -> list[np.ndarray]:
        return [s.embedding for s in self.samples]

    def to_dict(self) -> dict[str, Any]:
        return {
            "member_id": str(self.member_id),
            "group_id": str(self.group_id),
            "name": str(self.name),
            "avatar_file": str(self.avatar_file or ""),
            "created_utc": str(self.created_utc),
            "samples": [s.to_dict() for s in self.samples],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FaceMember | None:
        if not isinstance(data, dict):
            return None
        mid = str(data.get("member_id") or "").strip()
        gid = str(data.get("group_id") or "").strip()
        name = str(data.get("name") or "").strip()
        if not mid or not gid or not name:
            return None
        samples: list[FaceSampleEntry] = []
        for s_raw in data.get("samples") or []:
            entry = FaceSampleEntry.from_dict(s_raw)
            if entry is not None:
                samples.append(entry)
        return cls(
            member_id=mid,
            group_id=gid,
            name=name,
            samples=samples,
            avatar_file=str(data.get("avatar_file") or ""),
            created_utc=str(data.get("created_utc") or _utc_now_iso()),
        )


@dataclass
class PhotoIngestResult:
    """Outcome of validating and extracting a face embedding from one photo."""

    source_name: str
    accepted: bool
    reason: str  # "ok" | "read_error" | "no_face" | "multiple_faces" | "too_small" | "too_blurry" | "identity_mismatch"
    detail: str = ""
    sample: FaceSampleEntry | None = None
    avatar_bgr: np.ndarray | None = None


@dataclass
class FaceDBMatchContext:
    """Immutable session face-referee payload passed to IdentityBank / DualLockTracker."""

    member_id: str
    member_name: str
    group_id: str
    group_name: str
    target_embeddings: list[np.ndarray] = field(default_factory=list)
    impostor_embeddings: list[np.ndarray] = field(default_factory=list)
    exclude_teammates: bool = True
    impostor_member_count: int = 0

    @property
    def is_valid(self) -> bool:
        return len(self.target_embeddings) > 0

    @property
    def display_label(self) -> str:
        if self.group_name:
            return f"{self.member_name} ({self.group_name})"
        return self.member_name

    def match_target(self, face_emb: np.ndarray, top_k: int = 3) -> float:
        if not self.target_embeddings:
            return 0.0
        q = _l2_normalize(face_emb)
        sims = [
            s
            for ref in self.target_embeddings
            if ref.shape == q.shape and math.isfinite(s := float(np.dot(q, ref)))
        ]
        if not sims:
            return 0.0
        sims.sort(reverse=True)
        k = min(max(1, int(top_k)), len(sims))
        return max(0.0, min(1.0, float(sum(sims[:k]) / float(k))))

    def match_impostor(self, face_emb: np.ndarray, top_k: int = 2) -> float:
        if not self.impostor_embeddings:
            return 0.0
        q = _l2_normalize(face_emb)
        sims = [
            s
            for ref in self.impostor_embeddings
            if ref.shape == q.shape and math.isfinite(s := float(np.dot(q, ref)))
        ]
        if not sims:
            return 0.0
        sims.sort(reverse=True)
        k = min(max(1, int(top_k)), len(sims))
        return max(0.0, min(1.0, float(sum(sims[:k]) / float(k))))

    def evaluate_face(
        self,
        face_emb: np.ndarray,
        lock_threshold: float = 0.40,
        body_update_threshold: float = 0.45,
        impostor_floor: float = 0.38,
        impostor_margin: float = 0.08,
    ) -> tuple[float, float, bool, bool]:
        """Evaluate face against target & teammate impostors.

        Returns (target_sim, impostor_sim, is_impostor_veto, is_high_conf_body_update_ok).
        """
        t_sim = self.match_target(face_emb)
        i_sim = self.match_impostor(face_emb) if self.exclude_teammates else 0.0
        has_imp = bool(self.exclude_teammates and self.impostor_embeddings)
        # Impostor margin veto: reject when a teammate matches strongly AND beats or nearly ties target
        is_impostor_veto = bool(
            has_imp
            and i_sim >= float(impostor_floor)
            and (t_sim - i_sim) < float(impostor_margin)
            and i_sim >= (t_sim - float(impostor_margin))
            and (i_sim > t_sim + 0.04 or t_sim < float(lock_threshold) + 0.08)
        )
        high_conf_ok = bool(
            (not is_impostor_veto)
            and t_sim >= float(body_update_threshold)
            and ((not has_imp) or (t_sim - i_sim) >= float(impostor_margin))
        )
        return (t_sim, i_sim, is_impostor_veto, high_conf_ok)


def read_image_utf8(path: str | Path) -> np.ndarray | None:
    """Decode an image file safely on Windows paths containing CJK/Unicode characters."""
    try:
        p = Path(path)
        if not p.is_file():
            return None
        buf = np.fromfile(str(p), dtype=np.uint8)
        if buf.size == 0:
            return None
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def compute_face_blur_score(img_bgr: np.ndarray, bbox: Sequence[float]) -> float:
    """Compute Laplacian variance sharpness score on a 112x112 grayscale crop of the face."""
    h, w = img_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(math.floor(float(bbox[0])))))
    y1 = max(0, min(h - 1, int(math.floor(float(bbox[1])))))
    x2 = max(x1 + 1, min(w, int(math.ceil(float(bbox[2])))))
    y2 = max(y1 + 1, min(h, int(math.ceil(float(bbox[3])))))
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray_norm = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())


def make_avatar_thumbnail(
    img_bgr: np.ndarray,
    bbox: Sequence[float],
    size_px: int = AVATAR_SIZE_PX,
) -> np.ndarray:
    """Generate a square padded 128x128 BGR avatar thumbnail centered around the detected face."""
    h, w = img_bgr.shape[:2]
    fx1, fy1, fx2, fy2 = [float(v) for v in bbox[:4]]
    fw = max(1.0, fx2 - fx1)
    fh = max(1.0, fy2 - fy1)
    cx = 0.5 * (fx1 + fx2)
    cy = 0.5 * (fy1 + fy2)
    side = max(fw, fh) * 1.65
    x1 = max(0, int(round(cx - 0.5 * side)))
    y1 = max(0, int(round(cy - 0.5 * side)))
    x2 = min(w, int(round(cx + 0.5 * side)))
    y2 = min(h, int(round(cy + 0.5 * side)))
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        crop = img_bgr
    return cv2.resize(crop, (int(size_px), int(size_px)), interpolation=cv2.INTER_AREA)


def detect_faces_with_extractor(
    img_bgr: np.ndarray,
    face_extractor: Any,
) -> list[DetectedFaceCandidate]:
    """Run full-image face detection & ArcFace recognition via FaceEmbeddingExtractor."""
    if img_bgr is None or img_bgr.size == 0 or face_extractor is None:
        return []
    app = getattr(face_extractor, "_app", None)
    if app is None:
        return []
    # Downscale giant photos (> 1600px) for fast reliable RetinaFace detection while preserving boxes
    h, w = img_bgr.shape[:2]
    scale = 1.0
    work = img_bgr
    if max(h, w) > 1600:
        scale = 1600.0 / float(max(h, w))
        work = cv2.resize(
            img_bgr,
            (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    try:
        faces = app.get(work)
    except Exception:
        return []
    out: list[DetectedFaceCandidate] = []
    inv_s = 1.0 / max(1e-6, scale)
    for f in faces or []:
        emb = getattr(f, "normed_embedding", None)
        if emb is None:
            emb = getattr(f, "embedding", None)
        if emb is None:
            continue
        arr = _l2_normalize(np.asarray(emb, dtype=np.float32))
        if float(np.linalg.norm(arr)) <= 0.0:
            continue
        bx = getattr(f, "bbox", None)
        if bx is None or len(bx) < 4 or not all(math.isfinite(float(v)) for v in bx[:4]):
            continue
        det_score = float(getattr(f, "det_score", 1.0) or 1.0)
        if not math.isfinite(det_score) or det_score < 0.45:
            continue
        out.append(
            DetectedFaceCandidate(
                bbox=(
                    float(bx[0]) * inv_s,
                    float(bx[1]) * inv_s,
                    float(bx[2]) * inv_s,
                    float(bx[3]) * inv_s,
                ),
                det_score=det_score,
                embedding=arr,
            )
        )
    return out


def validate_and_extract_face_photo(
    img_bgr: np.ndarray | None,
    source_name: str,
    detector_fn: Callable[[np.ndarray], list[DetectedFaceCandidate]],
    existing_embeddings: Sequence[np.ndarray] = (),
    min_face_px: float = DEFAULT_MIN_FACE_PX,
    min_blur_score: float = DEFAULT_MIN_BLUR_SCORE,
    tiny_bg_area_ratio: float = DEFAULT_TINY_BG_FACE_AREA_RATIO,
    consistency_min_sim: float = DEFAULT_MEMBER_CONSISTENCY_MIN_SIM,
) -> PhotoIngestResult:
    """Validate one photo against no-face, multi-face (<10% bg ignored), blur, size, and consistency gates."""
    if img_bgr is None or img_bgr.size == 0:
        return PhotoIngestResult(source_name=source_name, accepted=False, reason="read_error")

    faces = [f for f in (detector_fn(img_bgr) or []) if f.area > 0.0]
    if not faces:
        return PhotoIngestResult(source_name=source_name, accepted=False, reason="no_face")

    # Multi-face gate: ignore tiny background faces (<10% of primary face area); reject all remaining >=2 faces
    max_area = max(f.area for f in faces)
    significant = [f for f in faces if f.area >= float(tiny_bg_area_ratio) * max_area]
    if len(significant) >= 2:
        return PhotoIngestResult(
            source_name=source_name,
            accepted=False,
            reason="multiple_faces",
            detail=f"{len(significant)} faces",
        )

    primary = max(significant, key=lambda f: f.area)
    if min(primary.width, primary.height) < float(min_face_px):
        return PhotoIngestResult(
            source_name=source_name,
            accepted=False,
            reason="too_small",
            detail=f"{int(round(primary.width))}x{int(round(primary.height))}px",
        )

    blur_val = compute_face_blur_score(img_bgr, primary.bbox)
    if blur_val < float(min_blur_score):
        return PhotoIngestResult(
            source_name=source_name,
            accepted=False,
            reason="too_blurry",
            detail=f"blur={blur_val:.1f}",
        )

    emb = _l2_normalize(primary.embedding)
    if float(np.linalg.norm(emb)) <= 0.0:
        return PhotoIngestResult(source_name=source_name, accepted=False, reason="no_face")

    if existing_embeddings:
        max_sim = max(
            (
                float(np.dot(emb, _l2_normalize(ref)))
                for ref in existing_embeddings
                if ref.shape == emb.shape
            ),
            default=1.0,
        )
        if max_sim < float(consistency_min_sim):
            return PhotoIngestResult(
                source_name=source_name,
                accepted=False,
                reason="identity_mismatch",
                detail=f"sim={max_sim:.2f}",
            )

    sample = FaceSampleEntry(
        sample_id=f"smp_{uuid.uuid4().hex[:8]}",
        embedding=emb,
        det_score=float(primary.det_score),
        blur_score=float(blur_val),
        face_size=(int(round(primary.width)), int(round(primary.height))),
    )
    avatar = make_avatar_thumbnail(img_bgr, primary.bbox)
    return PhotoIngestResult(
        source_name=source_name,
        accepted=True,
        reason="ok",
        sample=sample,
        avatar_bgr=avatar,
    )


class FaceLibraryStore:
    """Portable local offline Face DB store (atomic JSON + 128x128 JPEG avatars, zero pickle)."""

    def __init__(self, root_dir: str | Path | None = None) -> None:
        if root_dir is not None:
            self.root_dir: Path = Path(root_dir).resolve()
        else:
            from .paths import get_app_dir

            self.root_dir = (get_app_dir() / "face_db").resolve()
        self.avatars_dir: Path = self.root_dir / "avatars"
        self.library_path: Path = self.root_dir / "library.json"
        self.groups: list[FaceGroup] = []
        self.members: list[FaceMember] = []
        self.load()

    def load(self) -> None:
        self.groups = []
        self.members = []
        if not self.library_path.is_file():
            return
        try:
            payload = json.loads(self.library_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(payload, dict):
            return
        for g_raw in payload.get("groups") or []:
            grp = FaceGroup.from_dict(g_raw)
            if grp is not None:
                self.groups.append(grp)
        valid_gids = {g.group_id for g in self.groups}
        for m_raw in payload.get("members") or []:
            mem = FaceMember.from_dict(m_raw)
            if mem is not None and mem.group_id in valid_gids:
                self.members.append(mem)

    def save(self) -> Path:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.avatars_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": FACE_DB_SCHEMA_VERSION,
            "updated_utc": _utc_now_iso(),
            "groups": [g.to_dict() for g in self.groups],
            "members": [m.to_dict() for m in self.members],
        }
        data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        tmp = self.library_path.with_name(
            f".{self.library_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        )
        try:
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            os.replace(tmp, self.library_path)
        except Exception:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            raise
        return self.library_path

    # ------------------------------------------------------------------
    # Group & Member CRUD
    # ------------------------------------------------------------------

    def get_group(self, group_id: str) -> FaceGroup | None:
        for g in self.groups:
            if g.group_id == group_id:
                return g
        return None

    def get_member(self, member_id: str) -> FaceMember | None:
        for m in self.members:
            if m.member_id == member_id:
                return m
        return None

    def members_in_group(self, group_id: str) -> list[FaceMember]:
        return [m for m in self.members if m.group_id == group_id]

    def create_group(self, name: str) -> FaceGroup:
        clean = str(name or "").strip()
        if not clean:
            raise ValueError("Group name cannot be empty.")
        grp = FaceGroup(group_id=f"grp_{uuid.uuid4().hex[:8]}", name=clean)
        self.groups.append(grp)
        self.save()
        return grp

    def rename_group(self, group_id: str, new_name: str) -> bool:
        clean = str(new_name or "").strip()
        grp = self.get_group(group_id)
        if grp is None or not clean:
            return False
        grp.name = clean
        self.save()
        return True

    def delete_group(self, group_id: str) -> bool:
        grp = self.get_group(group_id)
        if grp is None:
            return False
        for m in list(self.members_in_group(group_id)):
            self._remove_avatar_file(m)
        self.members = [m for m in self.members if m.group_id != group_id]
        self.groups = [g for g in self.groups if g.group_id != group_id]
        self.save()
        return True

    def create_member(self, group_id: str, name: str) -> FaceMember:
        clean = str(name or "").strip()
        if not clean:
            raise ValueError("Member name cannot be empty.")
        if self.get_group(group_id) is None:
            raise ValueError(f"Group not found: {group_id}")
        mem = FaceMember(
            member_id=f"mem_{uuid.uuid4().hex[:8]}",
            group_id=group_id,
            name=clean,
        )
        self.members.append(mem)
        self.save()
        return mem

    def rename_member(self, member_id: str, new_name: str) -> bool:
        clean = str(new_name or "").strip()
        mem = self.get_member(member_id)
        if mem is None or not clean:
            return False
        mem.name = clean
        self.save()
        return True

    def delete_member(self, member_id: str) -> bool:
        mem = self.get_member(member_id)
        if mem is None:
            return False
        self._remove_avatar_file(mem)
        self.members = [m for m in self.members if m.member_id != member_id]
        self.save()
        return True

    def avatar_path(self, member: FaceMember) -> Path | None:
        if not member.avatar_file:
            return None
        p = self.avatars_dir / member.avatar_file
        return p if p.is_file() else None

    def _save_avatar(self, member: FaceMember, avatar_bgr: np.ndarray) -> None:
        fname = f"{member.member_id}.jpg"
        out_path = self.avatars_dir / fname
        ok, enc = cv2.imencode(".jpg", avatar_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            enc.tofile(str(out_path))
            member.avatar_file = fname

    def _remove_avatar_file(self, member: FaceMember) -> None:
        if member.avatar_file:
            try:
                p = self.avatars_dir / member.avatar_file
                if p.is_file():
                    p.unlink()
            except OSError:
                pass
            member.avatar_file = ""

    def add_sample_to_member(
        self,
        member_id: str,
        sample: FaceSampleEntry,
        avatar_bgr: np.ndarray | None = None,
        replace_avatar: bool = False,
    ) -> bool:
        mem = self.get_member(member_id)
        if mem is None:
            return False
        mem.samples.append(sample)
        if avatar_bgr is not None and (replace_avatar or not mem.avatar_file):
            self._save_avatar(mem, avatar_bgr)
        self.save()
        return True

    def remove_sample_from_member(self, member_id: str, sample_id: str) -> bool:
        mem = self.get_member(member_id)
        if mem is None:
            return False
        before = len(mem.samples)
        mem.samples = [s for s in mem.samples if s.sample_id != sample_id]
        if len(mem.samples) == before:
            return False
        if not mem.samples:
            self._remove_avatar_file(mem)
        self.save()
        return True

    def clear_member_samples(self, member_id: str) -> int:
        mem = self.get_member(member_id)
        if mem is None:
            return 0
        n = len(mem.samples)
        mem.samples.clear()
        self._remove_avatar_file(mem)
        self.save()
        return n

    def ingest_photo_files(
        self,
        member_id: str,
        image_paths: Sequence[str | Path],
        face_extractor: Any = None,
        detector_fn: Callable[[np.ndarray], list[DetectedFaceCandidate]] | None = None,
        min_face_px: float = DEFAULT_MIN_FACE_PX,
        min_blur_score: float = DEFAULT_MIN_BLUR_SCORE,
        tiny_bg_area_ratio: float = DEFAULT_TINY_BG_FACE_AREA_RATIO,
        consistency_min_sim: float = DEFAULT_MEMBER_CONSISTENCY_MIN_SIM,
    ) -> list[PhotoIngestResult]:
        """Batch-ingest photos for a member, filtering invalid ones and persisting accepted embeddings."""
        mem = self.get_member(member_id)
        if mem is None:
            raise ValueError(f"Member not found: {member_id}")
        det_fn = detector_fn or (lambda img: detect_faces_with_extractor(img, face_extractor))
        results: list[PhotoIngestResult] = []
        changed = False
        for raw_p in image_paths:
            p = Path(raw_p)
            img = read_image_utf8(p)
            res = validate_and_extract_face_photo(
                img_bgr=img,
                source_name=p.name,
                detector_fn=det_fn,
                existing_embeddings=mem.embeddings,
                min_face_px=min_face_px,
                min_blur_score=min_blur_score,
                tiny_bg_area_ratio=tiny_bg_area_ratio,
                consistency_min_sim=consistency_min_sim,
            )
            if res.accepted and res.sample is not None:
                mem.samples.append(res.sample)
                if res.avatar_bgr is not None and not mem.avatar_file:
                    self._save_avatar(mem, res.avatar_bgr)
                changed = True
            results.append(res)
        if changed:
            self.save()
        return results

    def build_match_context(
        self,
        member_id: str,
        exclude_group_teammates: bool = True,
    ) -> FaceDBMatchContext | None:
        """Build an isolated Two-Tier FaceDBMatchContext for the selected member."""
        mem = self.get_member(member_id)
        if mem is None or not mem.samples:
            return None
        grp = self.get_group(mem.group_id)
        impostors: list[np.ndarray] = []
        imp_members = 0
        if exclude_group_teammates:
            for other in self.members_in_group(mem.group_id):
                if other.member_id == mem.member_id or not other.samples:
                    continue
                imp_members += 1
                impostors.extend(other.embeddings)
        return FaceDBMatchContext(
            member_id=mem.member_id,
            member_name=mem.name,
            group_id=mem.group_id,
            group_name=grp.name if grp is not None else "",
            target_embeddings=[np.array(e, dtype=np.float32, copy=True) for e in mem.embeddings],
            impostor_embeddings=[np.array(e, dtype=np.float32, copy=True) for e in impostors],
            exclude_teammates=bool(exclude_group_teammates),
            impostor_member_count=imp_members,
        )
