"""Environment discovery and capability checks for AutoFancam Studio."""

from __future__ import annotations

import glob
import os
import platform
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

from .paths import is_force_cpu, resolve_bundled_binary, subprocess_no_window_kwargs


def _existing_file(path_str: str | os.PathLike[str] | None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if p.is_file():
        return str(p.resolve())
    return None


def find_ffmpeg(explicit_path: str | None = None) -> str | None:
    """Locate ffmpeg executable via explicit arg, bundled bin, env var, PATH, WinGet, or imageio-ffmpeg."""
    if found := _existing_file(explicit_path):
        return found

    if bundled := resolve_bundled_binary("ffmpeg.exe" if os.name == "nt" else "ffmpeg"):
        return str(bundled)

    if found := _existing_file(os.environ.get("AUTOFANCAM_FFMPEG")):
        return found

    if which_path := shutil.which("ffmpeg"):
        return str(Path(which_path).resolve())

    local_app_data = os.environ.get("LOCALAPPDATA", "")
    candidates: list[str] = []
    if local_app_data:
        candidates.append(
            str(Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe")
        )
        winget_pattern = str(
            Path(local_app_data)
            / "Microsoft"
            / "WinGet"
            / "Packages"
            / "Gyan.FFmpeg*"
            / "**"
            / "bin"
            / "ffmpeg.exe"
        )
        candidates.extend(sorted(glob.glob(winget_pattern, recursive=True), reverse=True))

    candidates.extend(
        [
            r"C:\ffmpeg\bin\ffmpeg.exe",
            r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        ]
    )

    for candidate in candidates:
        if found := _existing_file(candidate):
            return found

    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if found := _existing_file(exe):
            return found
    except Exception:
        pass

    return None


def find_ffprobe(ffmpeg_path: str | None = None) -> str | None:
    """Locate ffprobe executable alongside ffmpeg, in bundled bin, or in PATH."""
    if bundled := resolve_bundled_binary("ffprobe.exe" if os.name == "nt" else "ffprobe"):
        return str(bundled)

    resolved_ffmpeg = ffmpeg_path or find_ffmpeg()
    if resolved_ffmpeg:
        sibling = Path(resolved_ffmpeg).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if sibling.is_file():
            return str(sibling.resolve())

    if which_path := shutil.which("ffprobe"):
        return str(Path(which_path).resolve())

    return None


@lru_cache(maxsize=8)
def _list_ffmpeg_encoders(ffmpeg_path: str) -> str:
    try:
        proc = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            **subprocess_no_window_kwargs(),
        )
        return proc.stdout + "\n" + proc.stderr
    except Exception:
        return ""


@lru_cache(maxsize=16)
def _probe_nvenc_encoder_runtime(ffmpeg_path: str, encoder_name: str) -> bool:
    """Run a tiny 1-frame lavfi encode to confirm an NVENC encoder initializes on this GPU."""
    try:
        proc = subprocess.run(
            [
                ffmpeg_path,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:d=0.04",
                "-frames:v",
                "1",
                "-c:v",
                encoder_name,
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            **subprocess_no_window_kwargs(),
        )
        return proc.returncode == 0
    except Exception:
        return False


def _probe_nvenc_runtime(ffmpeg_path: str) -> bool:
    return _probe_nvenc_encoder_runtime(ffmpeg_path, "hevc_nvenc")


def _probe_h264_nvenc_runtime(ffmpeg_path: str) -> bool:
    return _probe_nvenc_encoder_runtime(ffmpeg_path, "h264_nvenc")


def ffmpeg_supports_encoder(
    ffmpeg_path: str | None, encoder_name: str, probe_hw: bool = False
) -> bool:
    """Check whether FFmpeg supports the named encoder (and optionally probe NVENC)."""
    if is_force_cpu() and encoder_name in ("hevc_nvenc", "h264_nvenc"):
        return False

    exe = ffmpeg_path or find_ffmpeg()
    if not exe:
        return False

    encoders_text = _list_ffmpeg_encoders(exe)
    listed = any(
        encoder_name in line.split() for line in encoders_text.splitlines() if line.strip()
    )
    if not listed:
        return False

    if probe_hw and encoder_name == "hevc_nvenc":
        return _probe_nvenc_runtime(exe)
    if probe_hw and encoder_name == "h264_nvenc":
        return _probe_h264_nvenc_runtime(exe)

    return True


def _get_ffmpeg_version(ffmpeg_path: str | None) -> str | None:
    if not ffmpeg_path:
        return None
    try:
        proc = subprocess.run(
            [ffmpeg_path, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            **subprocess_no_window_kwargs(),
        )
        first_line = proc.stdout.splitlines()[0] if proc.stdout else ""
        return first_line.strip() or None
    except Exception:
        return None


def get_environment_report(probe_hw: bool = True) -> dict[str, Any]:
    """Collect Python, PyTorch/CUDA, ONNXRuntime, PyAV, OpenCV, and FFmpeg diagnostics."""
    ffmpeg_path = find_ffmpeg()
    ffprobe_path = find_ffprobe(ffmpeg_path)

    report: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "ffmpeg_path": ffmpeg_path,
        "ffprobe_path": ffprobe_path,
        "ffmpeg_version": _get_ffmpeg_version(ffmpeg_path),
        "encoders": {
            "hevc_nvenc_listed": ffmpeg_supports_encoder(ffmpeg_path, "hevc_nvenc", probe_hw=False),
            "hevc_nvenc_usable": (
                ffmpeg_supports_encoder(ffmpeg_path, "hevc_nvenc", probe_hw=True)
                if probe_hw
                else None
            ),
            "h264_nvenc_listed": ffmpeg_supports_encoder(ffmpeg_path, "h264_nvenc", probe_hw=False),
            "h264_nvenc_usable": (
                ffmpeg_supports_encoder(ffmpeg_path, "h264_nvenc", probe_hw=True)
                if probe_hw
                else None
            ),
            "libx265": ffmpeg_supports_encoder(ffmpeg_path, "libx265", probe_hw=False),
            "libx264": ffmpeg_supports_encoder(ffmpeg_path, "libx264", probe_hw=False),
            "prores_ks": ffmpeg_supports_encoder(ffmpeg_path, "prores_ks", probe_hw=False),
        },
        "torch": {"available": False, "version": None, "cuda_available": False, "gpu_name": None},
        "onnxruntime": {"available": False, "version": None, "providers": []},
        "packages": {},
    }

    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        report["torch"] = {
            "available": True,
            "version": torch.__version__,
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
        }
    except Exception as exc:
        report["torch"]["error"] = str(exc)

    try:
        import onnxruntime as ort

        report["onnxruntime"] = {
            "available": True,
            "version": getattr(ort, "__version__", "unknown"),
            "providers": ort.get_available_providers(),
        }
    except Exception as exc:
        report["onnxruntime"]["error"] = str(exc)

    for pkg_name in ("av", "cv2", "numpy", "scipy", "PIL", "ultralytics", "insightface"):
        try:
            mod = __import__(pkg_name)
            report["packages"][pkg_name] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            report["packages"][pkg_name] = f"MISSING ({exc})"

    return report


def print_environment_report(report: dict[str, Any] | None = None) -> dict[str, Any]:
    """Print a concise human-readable environment report."""
    rep = report or get_environment_report(probe_hw=True)
    print("=== AutoFancam Studio Environment ===")
    print(f"OS           : {rep['os']}")
    print(f"Python       : {rep['python_version']}")
    print(f"FFmpeg       : {rep['ffmpeg_path'] or 'NOT FOUND'}")
    if rep["ffmpeg_version"]:
        print(f"FFmpeg Ver   : {rep['ffmpeg_version']}")
    print(f"FFprobe      : {rep['ffprobe_path'] or 'NOT FOUND'}")
    enc = rep["encoders"]
    print(
        "Encoders     : "
        f"hevc_nvenc={enc['hevc_nvenc_usable']} (listed={enc['hevc_nvenc_listed']}), "
        f"libx265={enc['libx265']}, prores_ks={enc['prores_ks']}"
    )
    t = rep["torch"]
    print(
        f"PyTorch      : {t.get('version')} | CUDA={t.get('cuda_available')} "
        f"| GPU={t.get('gpu_name')}"
    )
    ort = rep["onnxruntime"]
    print(f"ONNXRuntime  : {ort.get('version')} | Providers={ort.get('providers')}")
    pkg_str = ", ".join(f"{k}={v}" for k, v in rep["packages"].items())
    print(f"Packages     : {pkg_str}")
    return rep
