"""First-launch AI model checker and official upstream downloader (zero Qt dependency)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import ssl
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request
import zipfile

from core.paths import APP_VERSION, get_app_dir, is_frozen

CHUNK_SIZE = 64 * 1024  # 64 KB streaming chunks


def _create_ssl_context_with_source(prefer_certifi: bool = True) -> tuple[ssl.SSLContext, bool]:
    """Build an SSLContext preferring certifi's Mozilla CA bundle, falling back to OS defaults."""
    if prefer_certifi:
        try:
            import certifi

            cafile = certifi.where()
            if cafile and Path(cafile).is_file():
                return ssl.create_default_context(cafile=cafile), True
        except Exception:
            pass
    return ssl.create_default_context(), False


def create_ssl_context(prefer_certifi: bool = True) -> ssl.SSLContext:
    """Return an SSLContext preferring certifi's latest CA bundle with system fallback."""
    ctx, _ = _create_ssl_context_with_source(prefer_certifi=prefer_certifi)
    return ctx


def _is_ssl_cert_error(exc: BaseException) -> bool:
    """Return True if exc represents an SSL/TLS error directly or inside URLError.reason."""
    if isinstance(exc, ssl.SSLError):
        return True
    reason = getattr(exc, "reason", None)
    return isinstance(reason, ssl.SSLError)


def open_url_with_ssl(
    req: urllib.request.Request,
    timeout: float,
    urlopen_fn: Callable[..., Any] | None = None,
) -> Any:
    """Open URL with certifi CA bundle, retrying once with OS default store on SSL errors."""
    if urlopen_fn is not None:
        return urlopen_fn(req, timeout=timeout)

    ssl_ctx, used_certifi = _create_ssl_context_with_source(prefer_certifi=True)
    try:
        return urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx)
    except (urllib.error.URLError, ssl.SSLError) as exc:
        if not used_certifi or not _is_ssl_cert_error(exc):
            raise
        # Retry with OS default CA store for corporate/proxy root certificates.
        sys_ctx = ssl.create_default_context()
        return urllib.request.urlopen(req, timeout=timeout, context=sys_ctx)


class DownloadCancelledError(Exception):
    """Raised when a model download is cancelled by the user."""


@dataclass(frozen=True)
class ModelSpec:
    """Descriptor for an external AI model weight downloaded from its official upstream."""

    key: str
    display_name: str
    url: str
    target_relpath: str
    approx_size_mb: float
    license_name: str
    source_host: str
    is_zip: bool = False
    zip_members: tuple[str, ...] = ()
    required_files: tuple[str, ...] = ()
    non_commercial_notice: bool = False


_REQUIRED_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="yolo11n",
        display_name="Ultralytics YOLO11n (Person Detection)",
        url="https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        target_relpath="yolo11n.pt",
        approx_size_mb=5.4,
        license_name="GNU AGPL-3.0",
        source_host="github.com/ultralytics/assets",
        is_zip=False,
        required_files=("yolo11n.pt",),
        non_commercial_notice=False,
    ),
    ModelSpec(
        key="reid_mobilenet",
        display_name="TorchVision MobileNetV3-Large (Appearance Re-ID)",
        url="https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth",
        target_relpath="reid/mobilenet_v3_large-5c1a4163.pth",
        approx_size_mb=21.1,
        license_name="BSD-3-Clause",
        source_host="download.pytorch.org",
        is_zip=False,
        required_files=("reid/mobilenet_v3_large-5c1a4163.pth",),
        non_commercial_notice=False,
    ),
    ModelSpec(
        key="insightface_buffalo_l",
        display_name="InsightFace buffalo_l (ArcFace Face Recognition)",
        url="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
        target_relpath="insightface/models/buffalo_l",
        approx_size_mb=282.0,
        license_name="Non-Commercial Research Only (InsightFace)",
        source_host="github.com/deepinsight/insightface",
        is_zip=True,
        zip_members=("det_10g.onnx", "w600k_r50.onnx"),
        required_files=(
            "insightface/models/buffalo_l/det_10g.onnx",
            "insightface/models/buffalo_l/w600k_r50.onnx",
        ),
        non_commercial_notice=True,
    ),
)


def get_required_model_specs() -> tuple[ModelSpec, ...]:
    """Return the immutable tuple of required AI model specifications."""
    return _REQUIRED_MODEL_SPECS


def get_models_dir(app_dir: Path | None = None) -> Path:
    """Return the local models/ directory path under app_dir."""
    root = Path(app_dir).resolve() if app_dir is not None else get_app_dir()
    return root / "models"


def _is_nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def is_model_installed(
    spec: ModelSpec,
    app_dir: Path | None = None,
    check_global_cache: bool = True,
) -> bool:
    """Return True if all required files for `spec` are already available locally."""
    root = Path(app_dir).resolve() if app_dir is not None else get_app_dir()
    models_dir = root / "models"

    if spec.required_files and all(_is_nonempty_file(models_dir / rel) for rel in spec.required_files):
        return True

    # Compatibility with existing local layout / caches
    if spec.key == "yolo11n":
        if _is_nonempty_file(root / "yolo11n.pt"):
            return True
    elif spec.key == "reid_mobilenet":
        reid_dir = models_dir / "reid"
        if reid_dir.is_dir() and any(_is_nonempty_file(p) for p in reid_dir.glob("mobilenet_v3_large*.pth")):
            return True
        if app_dir is None and check_global_cache and not is_frozen():
            cache_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
            if cache_dir.is_dir() and any(_is_nonempty_file(p) for p in cache_dir.glob("mobilenet_v3_large*.pth")):
                return True
    elif spec.key == "insightface_buffalo_l":
        alt_dirs = [
            models_dir / "insightface" / "buffalo_l",
            models_dir / "buffalo_l",
        ]
        if app_dir is None and check_global_cache and not is_frozen():
            alt_dirs.append(Path.home() / ".insightface" / "models" / "buffalo_l")
        for d in alt_dirs:
            if d.is_dir() and all(_is_nonempty_file(d / m) for m in spec.zip_members):
                return True

    return False


def check_missing_models(
    app_dir: Path | None = None,
    check_global_cache: bool = True,
) -> list[ModelSpec]:
    """Return list of required AI models that are not installed yet."""
    return [
        spec
        for spec in _REQUIRED_MODEL_SPECS
        if not is_model_installed(spec, app_dir=app_dir, check_global_cache=check_global_cache)
    ]


def should_suppress_model_setup(
    argv: Sequence[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Return True in headless/offscreen or automated test CLI modes to skip UI popups."""
    env = os.environ if environ is None else environ
    if env.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return True
    if env.get("AUTOFANCAM_SKIP_MODEL_SETUP", "").strip().lower() in {"1", "true", "yes"}:
        return True

    args = list(sys.argv[1:] if argv is None else argv)
    for a in args:
        if a in {"--smoke-test", "--verify-frozen-e2e", "--self-test"} or a.startswith("--test-"):
            return True
    return False


def _validate_zip_entry_name(name: str) -> None:
    """Reject Zip-Slip traversal or absolute paths inside untrusted zip archives."""
    norm = name.replace("\\", "/")
    if norm.startswith("/") or os.path.splitdrive(name)[0]:
        raise ValueError(f"Unsafe absolute zip member path: {name}")
    parts = [p for p in norm.split("/") if p]
    if any(p == ".." for p in parts):
        raise ValueError(f"Unsafe zip member traversal path: {name}")


def extract_zip_members_safe(
    zip_path: Path,
    target_dir: Path,
    members: Sequence[str],
    cancel_check: Callable[[], bool] | None = None,
) -> list[Path]:
    """Safely extract only requested filenames from a zip archive into target_dir."""
    wanted = {m: False for m in members}
    target_dir.mkdir(parents=True, exist_ok=True)
    target_root = target_dir.resolve()
    extracted: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if cancel_check is not None and cancel_check():
                raise DownloadCancelledError("Model extraction cancelled by user.")
            _validate_zip_entry_name(info.filename)
            if info.is_dir():
                continue
            base = Path(info.filename.replace("\\", "/")).name
            if base not in wanted or wanted[base]:
                continue

            dest = (target_root / base).resolve()
            if dest.parent != target_root:
                raise ValueError(f"Extracted destination escaped target directory: {dest}")

            part_path = target_root / f".{base}.part"
            try:
                with zf.open(info, "r") as src, open(part_path, "wb") as dst:
                    while True:
                        if cancel_check is not None and cancel_check():
                            raise DownloadCancelledError("Model extraction cancelled by user.")
                        buf = src.read(CHUNK_SIZE)
                        if not buf:
                            break
                        dst.write(buf)
                os.replace(part_path, dest)
                wanted[base] = True
                extracted.append(dest)
            except Exception:
                part_path.unlink(missing_ok=True)
                raise

    missing = [name for name, found in wanted.items() if not found]
    if missing:
        raise FileNotFoundError(
            f"Archive {zip_path.name} is missing required model file(s): {', '.join(missing)}"
        )
    return extracted


def download_model_spec(
    spec: ModelSpec,
    models_dir: Path,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    urlopen_fn: Callable[..., object] | None = None,
    timeout: float = 30.0,
) -> list[Path]:
    """Download a single ModelSpec atomically from its official upstream URL into models_dir."""
    if cancel_check is not None and cancel_check():
        raise DownloadCancelledError("Model download cancelled before start.")

    models_dir = Path(models_dir).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(
        spec.url,
        headers={"User-Agent": f"AutoFancamStudio/{APP_VERSION}"},
    )

    if spec.is_zip:
        target_dir = models_dir / spec.target_relpath
        target_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{spec.key}_", suffix=".zip.part", dir=str(models_dir))
        os.close(fd)
        part_path = Path(tmp_name)
    else:
        final_path = models_dir / spec.target_relpath
        final_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = final_path.with_name(f".{final_path.name}.part")

    downloaded = 0
    total_bytes = 0
    try:
        with open_url_with_ssl(req, timeout=timeout, urlopen_fn=urlopen_fn) as resp:
            headers = getattr(resp, "headers", None)
            if headers is not None:
                raw_len = headers.get("Content-Length")
                if raw_len and str(raw_len).strip().isdigit():
                    total_bytes = int(str(raw_len).strip())
            if progress_cb is not None:
                progress_cb(0, total_bytes)

            with open(part_path, "wb") as out_f:
                while True:
                    if cancel_check is not None and cancel_check():
                        raise DownloadCancelledError("Model download cancelled by user.")
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(downloaded, total_bytes)

        if downloaded <= 0:
            raise IOError(f"Empty download payload received from {spec.url}")

        if spec.is_zip:
            extracted = extract_zip_members_safe(
                zip_path=part_path,
                target_dir=models_dir / spec.target_relpath,
                members=spec.zip_members,
                cancel_check=cancel_check,
            )
            return extracted

        final_path = models_dir / spec.target_relpath
        os.replace(part_path, final_path)
        return [final_path]
    except Exception:
        part_path.unlink(missing_ok=True)
        raise
    finally:
        if spec.is_zip:
            part_path.unlink(missing_ok=True)


def total_missing_size_mb(specs: Sequence[ModelSpec]) -> float:
    """Return total approximate download size in MB for the given specs."""
    return sum(s.approx_size_mb for s in specs)
