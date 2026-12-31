"""Portable path resolution, hardware mode fallback, logging, and crash reporting."""

from __future__ import annotations

import ctypes
import io
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
from pathlib import Path
from typing import Any

APP_NAME = "AutoFancam Studio"
APP_VERSION = "1.0.0"

_CUDA_PROBE_RESULT: tuple[bool, str] | None = None
_FP16_PROBE_RESULT: tuple[bool, str] | None = None
_CUDA_VRAM_GB: float | None = None
_GPU_DRIVER_SIG: str | None = None
_HW_CACHE_LOCK = threading.Lock()
_LOG_INITIALIZED = False
_HOOKS_INSTALLED = False


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False))


def get_app_dir() -> Path:
    """Executable directory when frozen, or repository root when running from source."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_bundle_dir() -> Path:
    """PyInstaller _MEIPASS internal bundle directory when frozen, or app_dir otherwise."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
    return get_app_dir()


def _search_roots() -> list[Path]:
    app_dir = get_app_dir()
    bundle_dir = get_bundle_dir()
    if bundle_dir == app_dir:
        return [app_dir]
    return [app_dir, bundle_dir]


def get_logs_dir() -> Path:
    d = get_app_dir() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_log_file() -> Path:
    return get_logs_dir() / "autofancam.log"


def get_presets_dir() -> Path:
    d = get_app_dir() / "presets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_color_profiles_dir() -> Path:
    d = get_presets_dir() / "color"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_fonts_dir() -> Path:
    d = get_app_dir() / "fonts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_face_db_dir() -> Path:
    d = get_app_dir() / "face_db"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_cache_dir() -> Path:
    return get_app_dir() / ".input_cache"


def get_preview_proxy_dir() -> Path:
    d = get_cache_dir() / "preview_proxies"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cleanup_input_cache() -> None:
    """Safely remove temporary .input_cache directory on exit."""
    cache_dir = get_cache_dir()
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)


def get_hw_probe_cache_file() -> Path:
    """Persistent hardware/encoder probe cache surviving across restarts."""
    if is_frozen():
        return get_logs_dir() / "hw_probe_cache.json"
    base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
    d = Path(base) / "AutoFancamStudio"
    d.mkdir(parents=True, exist_ok=True)
    return d / "hw_probe_cache.json"


def get_gpu_driver_signature() -> str:
    """Fast cached GPU name + driver version fingerprint without importing torch."""
    global _GPU_DRIVER_SIG
    if _GPU_DRIVER_SIG is not None:
        return _GPU_DRIVER_SIG
    sig = "none"
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
            check=False,
            **subprocess_no_window_kwargs(),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            sig = " | ".join(line.strip() for line in proc.stdout.strip().splitlines() if line.strip())
    except Exception:
        sig = "none"
    _GPU_DRIVER_SIG = sig
    return sig


def read_hw_probe_cache(section: str, key: str) -> Any:
    """Read a cached hardware probe value from disk; returns None on miss or error."""
    with _HW_CACHE_LOCK:
        try:
            cache_path = get_hw_probe_cache_file()
            if not cache_path.is_file():
                return None
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            sec = data.get(section)
            if isinstance(sec, dict) and key in sec:
                return sec[key]
        except Exception:
            return None
    return None


def write_hw_probe_cache(section: str, key: str, value: Any) -> None:
    """Atomically persist a hardware probe entry to disk (best-effort)."""
    with _HW_CACHE_LOCK:
        try:
            cache_path = get_hw_probe_cache_file()
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            data: dict[str, Any] = {}
            if cache_path.is_file():
                try:
                    loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        data = loaded
                except Exception:
                    data = {}
            sec = data.get(section)
            if not isinstance(sec, dict):
                sec = {}
                data[section] = sec
            sec[key] = value
            # Cap entries per section so cache file stays tiny
            if len(sec) > 32:
                for old_k in list(sec.keys())[:-32]:
                    sec.pop(old_k, None)
            tmp_path = cache_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(tmp_path, cache_path)
        except Exception:
            pass


def release_cuda_cache() -> None:
    """Release cached PyTorch CUDA allocator blocks if torch is already loaded."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except Exception:
        pass


def resolve_asset(filename: str) -> Path | None:
    """Locate an asset file under app_dir/assets or bundle_dir/assets."""
    for root in _search_roots():
        cand = root / "assets" / filename
        if cand.is_file():
            return cand.resolve()
    return None


def resolve_bundled_binary(exe_name: str) -> Path | None:
    """Locate a bundled executable under bin/ or root of app_dir / bundle_dir."""
    for root in _search_roots():
        for cand in (root / "bin" / exe_name, root / exe_name):
            if cand.is_file():
                return cand.resolve()
    return None


def resolve_yolo_model_path(model_name: str = "yolo11n.pt") -> str:
    """Resolve YOLO weights path relative to app_dir/models or app_dir."""
    p = Path(model_name)
    if p.is_file():
        return str(p.resolve())
    for root in _search_roots():
        for cand in (root / "models" / p.name, root / p.name):
            if cand.is_file():
                return str(cand.resolve())
    return model_name


def resolve_insightface_model_dir(model_name: str = "buffalo_l") -> Path | None:
    """Locate a pre-bundled InsightFace model directory containing *.onnx files."""
    p = Path(model_name)
    if p.is_dir() and any(p.glob("*.onnx")):
        return p.resolve()
    for root in _search_roots():
        candidates = (
            root / "models" / "insightface" / "models" / model_name,
            root / "models" / "insightface" / model_name,
            root / "models" / model_name,
        )
        for cand in candidates:
            if cand.is_dir() and any(cand.glob("*.onnx")):
                return cand.resolve()
    return None


def resolve_reid_mobilenet_weights() -> Path | None:
    """Locate pre-bundled MobileNetV3-Large Re-ID weights under models/reid."""
    for root in _search_roots():
        reid_dir = root / "models" / "reid"
        if reid_dir.is_dir():
            for cand in sorted(reid_dir.glob("mobilenet_v3_large*.pth")):
                if cand.is_file():
                    return cand.resolve()
    return None


def subprocess_no_window_kwargs() -> dict[str, Any]:
    """Return subprocess kwargs suppressing console windows on Windows."""
    if os.name == "nt":
        flag = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        return {"creationflags": flag}
    return {}


def build_reveal_in_explorer_cmd(target_path: str | Path) -> list[str]:
    """Build an OS file-manager command that reveals/selects `target_path`."""
    p = Path(target_path).expanduser().resolve()
    norm = os.path.normpath(str(p))
    if os.name == "nt":
        if p.is_file():
            return ["explorer.exe", f"/select,{norm}"]
        target_dir = p if p.is_dir() else p.parent
        return ["explorer.exe", os.path.normpath(str(target_dir))]
    if sys.platform == "darwin":
        if p.is_file():
            return ["open", "-R", norm]
        target_dir = p if p.is_dir() else p.parent
        return ["open", str(target_dir)]
    target_dir = p if p.is_dir() else p.parent
    return ["xdg-open", str(target_dir)]


def reveal_in_explorer(target_path: str | Path) -> bool:
    """Open the OS file manager and highlight `target_path` (or open its directory)."""
    try:
        p = Path(target_path).expanduser().resolve()
        if not p.exists():
            if not p.parent.is_dir():
                return False
            return open_directory_in_explorer(p.parent)
        if os.name == "nt":
            norm = os.path.normpath(str(p))
            if p.is_file():
                # Windows explorer.exe expects `/select,"C:\path with spaces\file.mp4"` without outer quotes around /select,
                subprocess.Popen(f'explorer.exe /select,"{norm}"')
            else:
                os.startfile(norm)  # type: ignore[attr-defined]
            return True
        cmd = build_reveal_in_explorer_cmd(p)
        subprocess.Popen(cmd)
        return True
    except Exception:
        return False


def open_directory_in_explorer(dir_path: str | Path) -> bool:
    """Open `dir_path` in the system file manager (creates nothing; returns False if missing)."""
    try:
        p = Path(dir_path).expanduser().resolve()
        if not p.is_dir():
            return False
        if os.name == "nt":
            os.startfile(os.path.normpath(str(p)))  # type: ignore[attr-defined]
            return True
        cmd = build_reveal_in_explorer_cmd(p)
        subprocess.Popen(cmd)
        return True
    except Exception:
        return False


def should_bypass_single_instance(
    argv: list[str] | tuple[str, ...] | None = None,
    environ: dict[str, str] | os._Environ[str] | None = None,
) -> bool:
    """Bypass single-instance mutex for smoke tests, probes, offscreen/test runs, or explicit opt-out."""
    args = list(sys.argv[1:] if argv is None else argv)
    env = os.environ if environ is None else environ
    if str(env.get("QT_QPA_PLATFORM", "")).strip().lower() == "offscreen":
        return True
    if str(env.get("AUTOFANCAM_ALLOW_MULTI_INSTANCE", "")).strip().lower() in {"1", "true", "yes"}:
        return True
    for tok in args:
        s = str(tok).strip().lower()
        if (
            s in ("--smoke-test", "--verify-frozen-e2e", "--probe-ort-cuda", "--allow-multi-instance", "--self-test")
            or s.startswith("--test-")
        ):
            return True
    return False


class SingleInstanceGuard:
    """Lightweight cross-process single-instance lock using a Windows Named Mutex."""

    DEFAULT_MUTEX_NAME = "Local\\AutoFancamStudio_SingleInstance_v1"

    def __init__(self, name: str | None = None) -> None:
        self.name = str(name or self.DEFAULT_MUTEX_NAME)
        self._handle: int | None = None
        self._lock_fp: Any = None
        self._acquired: bool = False

    @property
    def acquired(self) -> bool:
        return self._acquired

    def acquire(self) -> bool:
        """Attempt to acquire the single-instance lock. Returns False if another instance holds it."""
        if self._acquired:
            return True
        if os.name == "nt":
            try:
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
                kernel32.CreateMutexW.restype = ctypes.c_void_p
                handle = kernel32.CreateMutexW(None, False, self.name)
                err = ctypes.get_last_error()
                if not handle:
                    return True  # Fail-open if OS mutex creation unexpectedly fails
                if err == 183:  # ERROR_ALREADY_EXISTS
                    kernel32.CloseHandle(ctypes.c_void_p(handle))
                    self._handle = None
                    self._acquired = False
                    return False
                self._handle = int(handle)
                self._acquired = True
                return True
            except Exception:
                return True
        # POSIX fallback (best-effort)
        try:
            import fcntl  # type: ignore[import-not-found]

            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.name)
            lock_path = Path(tempfile.gettempdir()) / f"{safe_name}.lock"
            fp = open(lock_path, "w", encoding="utf-8")
            try:
                fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                fp.close()
                return False
            self._lock_fp = fp
            self._acquired = True
            return True
        except Exception:
            return True

    def release(self) -> None:
        """Release the acquired mutex/lock safely."""
        if os.name == "nt":
            if self._handle:
                try:
                    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                    kernel32.CloseHandle(ctypes.c_void_p(self._handle))
                except Exception:
                    pass
                self._handle = None
        elif self._lock_fp is not None:
            try:
                self._lock_fp.close()
            except Exception:
                pass
            self._lock_fp = None
        self._acquired = False

    @staticmethod
    def focus_existing_window(title_prefix: str = APP_NAME) -> bool:
        """Best-effort attempt to restore and focus an already running AutoFancam Studio window."""
        if os.name != "nt":
            return False
        try:
            user32 = ctypes.windll.user32
            found_hwnd: list[int] = []
            WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

            def _cb(hwnd, _lparam) -> bool:
                if not user32.IsWindowVisible(hwnd):
                    return True
                length = user32.GetWindowTextLengthW(hwnd)
                if length <= 0:
                    return True
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                if buf.value.startswith(title_prefix):
                    found_hwnd.append(int(hwnd))
                    return False
                return True

            user32.EnumWindows(WNDENUMPROC(_cb), 0)
            if not found_hwnd:
                return False
            hwnd = found_hwnd[0]
            SW_RESTORE = 9
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, SW_RESTORE)
            user32.SetForegroundWindow(hwnd)
            return True
        except Exception:
            return False

    def __enter__(self) -> "SingleInstanceGuard":
        self.acquire()
        return self

    def __exit__(self, *_exc) -> None:
        self.release()


def is_force_cpu() -> bool:
    """Return True if CPU-only fallback mode is forced via AUTOFANCAM_FORCE_CPU."""
    return os.environ.get("AUTOFANCAM_FORCE_CPU", "").strip().lower() in {"1", "true", "yes"}


def set_force_cpu(enabled: bool) -> None:
    """Toggle forced CPU mode and clear cached CUDA probe result."""
    global _CUDA_PROBE_RESULT, _FP16_PROBE_RESULT, _CUDA_VRAM_GB
    if enabled:
        os.environ["AUTOFANCAM_FORCE_CPU"] = "1"
    else:
        os.environ.pop("AUTOFANCAM_FORCE_CPU", None)
    _CUDA_PROBE_RESULT = None
    _FP16_PROBE_RESULT = None
    _CUDA_VRAM_GB = None


def safe_cuda_available(min_vram_gb: float = 1.5) -> tuple[bool, str]:
    """Safely verify CUDA GPU availability, kernel execution, and minimum VRAM."""
    global _CUDA_PROBE_RESULT, _CUDA_VRAM_GB
    if is_force_cpu():
        return False, "CPU Fallback (--force-cpu)"

    if _CUDA_PROBE_RESULT is not None:
        return _CUDA_PROBE_RESULT

    try:
        import torch

        if not torch.cuda.is_available():
            _CUDA_PROBE_RESULT = (False, "CPU Fallback (No CUDA GPU)")
            return _CUDA_PROBE_RESULT

        props = torch.cuda.get_device_properties(0)
        vram_gb = float(props.total_memory) / float(1024**3)
        _CUDA_VRAM_GB = vram_gb
        if vram_gb < min_vram_gb:
            _CUDA_PROBE_RESULT = (
                False,
                f"CPU Fallback (Low VRAM: {vram_gb:.1f} GB < {min_vram_gb:.1f} GB)",
            )
            return _CUDA_PROBE_RESULT

        # Verify CUDA runtime / driver can actually execute a small kernel
        a = torch.ones((16, 16), device="cuda:0", dtype=torch.float32)
        _ = (a @ a).sum().item()
        torch.cuda.synchronize()
        gpu_name = torch.cuda.get_device_name(0)
        _CUDA_PROBE_RESULT = (True, f"GPU ({gpu_name}, {vram_gb:.1f} GB)")
    except Exception as exc:
        _CUDA_PROBE_RESULT = (False, f"CPU Fallback ({type(exc).__name__})")

    return _CUDA_PROBE_RESULT


def get_cuda_vram_gb() -> float | None:
    """Return total VRAM in GiB for CUDA device 0, or None when CUDA is unavailable."""
    global _CUDA_VRAM_GB
    cuda_ok, _ = safe_cuda_available()
    if not cuda_ok:
        return None
    if _CUDA_VRAM_GB is not None:
        return _CUDA_VRAM_GB
    try:
        import torch

        props = torch.cuda.get_device_properties(0)
        _CUDA_VRAM_GB = float(props.total_memory) / float(1024**3)
        return _CUDA_VRAM_GB
    except Exception:
        return None


def check_gpu_fp16_policy(gpu_name: str, major: int, minor: int) -> tuple[bool, str]:
    """Static architecture policy for CUDA FP16 numerical safety."""
    name_str = str(gpu_name or "").strip() or "Unknown GPU"
    maj = int(major)
    min_ = int(minor)
    if maj < 7:
        return (
            False,
            f"{name_str} (sm_{maj}{min_}) lacks native FP16 Tensor Cores",
        )
    if maj == 7 and min_ == 5 and (
        "gtx 16" in name_str.lower()
        or re.search(r"\bgtx\s*16\d{2}\b", name_str, re.IGNORECASE) is not None
    ):
        return (
            False,
            f"{name_str} (TU116/TU117 sm_75, no Tensor Cores) has known PyTorch/cuDNN FP16 NaN issues",
        )
    return True, f"{name_str} (sm_{maj}{min_})"


def safe_fp16_available() -> tuple[bool, str]:
    """Verify whether CUDA FP16 inference is safe on the active GPU (policy + kernel check)."""
    global _FP16_PROBE_RESULT
    if is_force_cpu():
        return False, "CPU Fallback (--force-cpu)"

    if _FP16_PROBE_RESULT is not None:
        return _FP16_PROBE_RESULT

    cuda_ok, cuda_label = safe_cuda_available()
    if not cuda_ok:
        _FP16_PROBE_RESULT = (False, cuda_label)
        return _FP16_PROBE_RESULT

    try:
        import torch
        import torch.nn.functional as F

        props = torch.cuda.get_device_properties(0)
        gpu_name = str(getattr(props, "name", "") or torch.cuda.get_device_name(0))
        major = int(props.major)
        minor = int(props.minor)

        policy_ok, policy_reason = check_gpu_fp16_policy(gpu_name, major, minor)
        if not policy_ok:
            _FP16_PROBE_RESULT = (False, policy_reason)
            return _FP16_PROBE_RESULT

        with torch.inference_mode():
            x = torch.linspace(
                -2.0, 2.0, 2 * 3 * 16 * 16, device="cuda:0", dtype=torch.float16
            ).view(2, 3, 16, 16)
            w = torch.full((16, 3, 3, 3), 0.1, device="cuda:0", dtype=torch.float16)
            y = F.silu(F.conv2d(x, w, padding=1))
            finite_ok = bool(torch.isfinite(y).all().item())
            torch.cuda.synchronize()

        if not finite_ok:
            _FP16_PROBE_RESULT = (
                False,
                f"{gpu_name} (sm_{major}{minor}) produced non-finite FP16 conv output",
            )
            return _FP16_PROBE_RESULT

        _FP16_PROBE_RESULT = (True, f"FP16 ({gpu_name}, sm_{major}{minor})")
    except Exception as exc:
        _FP16_PROBE_RESULT = (False, f"FP16 probe failed ({type(exc).__name__})")

    return _FP16_PROBE_RESULT


def _get_total_ram_gb() -> float | None:
    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return float(stat.ullTotalPhys) / float(1024**3)
        except Exception:
            pass
    return None


def collect_system_info() -> str:
    """Gather concise OS, GPU, RAM, Python, and bundled binary diagnostics for logs."""
    cuda_ok, mode_label = safe_cuda_available()
    fp16_ok, fp16_reason = safe_fp16_available() if cuda_ok else (False, "CUDA unavailable")
    ram_gb = _get_total_ram_gb()
    ram_str = f"{ram_gb:.1f} GB" if ram_gb is not None else "unknown"

    try:
        import onnxruntime as ort

        ort_provs = ", ".join(ort.get_available_providers())
    except Exception as exc:
        ort_provs = f"unavailable ({exc})"

    ff_bin = resolve_bundled_binary("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    fp_bin = resolve_bundled_binary("ffprobe.exe" if os.name == "nt" else "ffprobe")

    lines = [
        f"App        : {APP_NAME} v{APP_VERSION} (frozen={is_frozen()})",
        f"AppDir     : {get_app_dir()}",
        f"OS         : {platform.system()} {platform.release()} ({platform.machine()})",
        f"Python     : {platform.python_version()}",
        f"CPU/RAM    : {os.cpu_count()} cores | {ram_str} RAM",
        f"Mode       : {mode_label} (cuda_ok={cuda_ok})",
        f"FP16       : {'enabled' if fp16_ok else 'disabled'} ({fp16_reason})",
        f"ORT        : {ort_provs}",
        f"FFmpeg     : {ff_bin or 'not bundled'}",
        f"FFprobe    : {fp_bin or 'not bundled'}",
    ]
    return "\n".join(lines)


class _LoggerStream(io.TextIOBase):
    """Stream wrapper routing stdout/stderr writes in windowed builds into logging."""

    def __init__(self, logger: logging.Logger, level: int) -> None:
        super().__init__()
        self._logger = logger
        self._level = level
        self._buf = ""

    def write(self, s: str) -> int:
        if not s:
            return 0
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.rstrip("\r")
            if line:
                self._logger.log(self._level, line)
        return len(s)

    def flush(self) -> None:
        rem = self._buf.strip()
        if rem:
            self._logger.log(self._level, rem)
        self._buf = ""


def setup_logging() -> logging.Logger:
    """Configure UTF-8 file logging to logs/autofancam.log and guard None stdio."""
    global _LOG_INITIALIZED
    logger = logging.getLogger("autofancam")
    if not _LOG_INITIALIZED:
        logger.setLevel(logging.INFO)
        logger.propagate = False
        log_path = get_log_file()
        fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(fh)
        _LOG_INITIALIZED = True

    if sys.stdout is None:
        sys.stdout = _LoggerStream(logger, logging.INFO)  # type: ignore[assignment]
    if sys.stderr is None:
        sys.stderr = _LoggerStream(logger, logging.ERROR)  # type: ignore[assignment]
    return logger


def flush_app_logs() -> None:
    """Flush all handlers attached to the primary 'autofancam' logger."""
    logger = logging.getLogger("autofancam")
    for handler in logger.handlers:
        try:
            handler.flush()
        except Exception:
            pass


def _show_crash_dialog(exc_summary: str, log_path: Path) -> None:
    try:
        from PySide6.QtCore import QCoreApplication, QMetaObject, QObject, Qt, Slot
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance()
        if app is None:
            return

        msg = (
            f"{APP_NAME} v{APP_VERSION} encountered an unexpected error.\n\n"
            f"{exc_summary}\n\n"
            f"Please send the diagnostic log file below for support:\n{log_path}"
        )

        if threading.current_thread() is threading.main_thread():
            QMessageBox.critical(None, f"{APP_NAME} - Unexpected Error", msg)
            return

        class _DialogInvoker(QObject):
            @Slot()
            def show(self) -> None:
                QMessageBox.critical(None, f"{APP_NAME} - Unexpected Error", msg)

        inv = _DialogInvoker()
        inv.moveToThread(QCoreApplication.instance().thread())  # type: ignore[union-attr]
        QMetaObject.invokeMethod(inv, "show", Qt.ConnectionType.BlockingQueuedConnection)
    except Exception:
        pass


def install_exception_hooks() -> None:
    """Install sys & threading exception hooks to log crash tracebacks and alert the user."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    _HOOKS_INSTALLED = True

    logger = setup_logging()

    def _log_and_notify(prefix: str, exc_type, exc_value, exc_tb) -> None:
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        sys_info = collect_system_info()
        logger.critical("%s\n--- System Info ---\n%s\n--- Traceback ---\n%s", prefix, sys_info, tb_text)
        for h in logger.handlers:
            try:
                h.flush()
            except Exception:
                pass
        summary = f"{exc_type.__name__}: {exc_value}"
        if "--smoke-test" not in sys.argv and "--verify-frozen-e2e" not in sys.argv:
            _show_crash_dialog(summary, get_log_file())

    def _sys_hook(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        _log_and_notify("Unhandled Python exception", exc_type, exc_value, exc_tb)

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        _log_and_notify(
            f"Unhandled thread exception ({args.thread.name if args.thread else 'unknown'})",
            args.exc_type,
            args.exc_value,
            args.exc_traceback,
        )

    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook
