"""Environment discovery and capability checks for AutoFancam Studio."""

from __future__ import annotations

import glob
import json
import os
import platform
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

from .paths import (
    get_gpu_driver_signature,
    is_force_cpu,
    is_frozen,
    read_hw_probe_cache,
    resolve_bundled_binary,
    subprocess_no_window_kwargs,
    write_hw_probe_cache,
)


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

    if not is_frozen():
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
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
            **subprocess_no_window_kwargs(),
        )
        return proc.stdout + "\n" + proc.stderr
    except Exception:
        return ""


@lru_cache(maxsize=32)
def _probe_nvenc_encoder_runtime(
    ffmpeg_path: str,
    encoder_name: str,
    extra_args: tuple[str, ...] = (),
) -> bool:
    """Run a tiny 1-frame lavfi encode to confirm an encoder initializes at runtime."""
    try:
        cmd = [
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
            *extra_args,
            "-f",
            "null",
            "-",
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
            **subprocess_no_window_kwargs(),
        )
        return proc.returncode == 0
    except Exception:
        return False


def ffmpeg_supports_encoder(
    ffmpeg_path: str | None,
    encoder_name: str,
    probe_hw: bool = False,
    extra_args: tuple[str, ...] = (),
) -> bool:
    """Check whether FFmpeg supports the named encoder (and optionally runtime-probe it)."""
    if is_force_cpu() and encoder_name.endswith("_nvenc"):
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

    if probe_hw and (encoder_name.endswith("_nvenc") or extra_args):
        return _probe_nvenc_encoder_runtime(exe, encoder_name, tuple(extra_args))

    return True


_CAPABILITY_KEYS: tuple[str, ...] = (
    "h264_nvenc",
    "libx264",
    "hevc_nvenc",
    "hevc_nvenc_10bit",
    "libx265",
    "libx265_10bit",
    "prores_ks",
    "dnxhd",
    "av1_nvenc",
    "libsvtav1",
)
_EXPORT_CAPS_MEM_CACHE: dict[str, dict[str, bool]] = {}
_OPENCL_TONEMAP_MEM_CACHE: dict[str, str] = {}
_VULKAN_PLACEBO_MEM_CACHE: dict[str, str] = {}


@lru_cache(maxsize=8)
def _list_ffmpeg_filters(ffmpeg_path: str) -> str:
    try:
        proc = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
            **subprocess_no_window_kwargs(),
        )
        return proc.stdout + "\n" + proc.stderr
    except Exception:
        return ""


def ffmpeg_supports_filter(ffmpeg_path: str | None, filter_name: str) -> bool:
    """Return True if FFmpeg lists the requested video/audio filter."""
    exe = ffmpeg_path or find_ffmpeg()
    if not exe:
        return False
    text = _list_ffmpeg_filters(exe)
    return any(filter_name in line.split() for line in text.splitlines() if line.strip())


def probe_opencl_tonemap_device(ffmpeg_path: str | None = None) -> str | None:
    """Probe and persistently cache the best OpenCL device ID (e.g. '0.0') for tonemap_opencl.

    On multi-GPU Windows systems (e.g. RTX + Intel iGPU), omitting the device index fails with -19.
    Prefers NVIDIA devices and persists the resolved ID into hw_probe_cache.json.
    """
    if is_force_cpu():
        return None
    exe = ffmpeg_path or find_ffmpeg()
    if not exe:
        return None

    cache_key = _export_caps_cache_key(exe, probe_hw=True)
    if cache_key in _OPENCL_TONEMAP_MEM_CACHE:
        val = _OPENCL_TONEMAP_MEM_CACHE[cache_key]
        return val or None

    disk_hit = read_hw_probe_cache("opencl_tonemap_device", cache_key)
    if isinstance(disk_hit, str):
        _OPENCL_TONEMAP_MEM_CACHE[cache_key] = disk_hit
        return disk_hit or None

    if not ffmpeg_supports_filter(exe, "tonemap_opencl"):
        _OPENCL_TONEMAP_MEM_CACHE[cache_key] = ""
        write_hw_probe_cache("opencl_tonemap_device", cache_key, "")
        return None

    resolved = ""
    fallback_dev = ""
    for cand in ("0.0", "1.0", "0.1", "2.0"):
        try:
            cmd = [
                exe,
                "-hide_banner",
                "-v",
                "verbose",
                "-init_hw_device",
                f"opencl=ocl:{cand}",
                "-filter_hw_device",
                "ocl",
                "-f",
                "lavfi",
                "-i",
                "color=c=gray:s=64x64:d=0.04",
                "-frames:v",
                "1",
                "-vf",
                (
                    "format=p010le,"
                    "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=tv,"
                    "hwupload,"
                    "tonemap_opencl=tonemap=hable:desat=0:peak=10:t=bt709:p=bt709:m=bt709:r=tv:format=nv12,"
                    "hwdownload,format=nv12"
                ),
                "-f",
                "null",
                "-",
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=12,
                check=False,
                **subprocess_no_window_kwargs(),
            )
            if proc.returncode == 0:
                if "nvidia" in (proc.stderr or "").lower():
                    resolved = cand
                    break
                if not fallback_dev:
                    fallback_dev = cand
        except Exception:
            continue

    final_dev = resolved or fallback_dev
    _OPENCL_TONEMAP_MEM_CACHE[cache_key] = final_dev
    write_hw_probe_cache("opencl_tonemap_device", cache_key, final_dev)
    return final_dev or None


def probe_vulkan_placebo_device(ffmpeg_path: str | None = None) -> str | None:
    """Probe and persistently cache the best Vulkan device index (e.g. '0') for libplacebo.

    Prefers discrete NVIDIA GPUs and caches the resolved device ID into hw_probe_cache.json
    so subsequent proxy builds incur zero probe latency.
    """
    if is_force_cpu():
        return None
    exe = ffmpeg_path or find_ffmpeg()
    if not exe:
        return None

    cache_key = _export_caps_cache_key(exe, probe_hw=True)
    if cache_key in _VULKAN_PLACEBO_MEM_CACHE:
        val = _VULKAN_PLACEBO_MEM_CACHE[cache_key]
        return val or None

    disk_hit = read_hw_probe_cache("vulkan_placebo_device", cache_key)
    if isinstance(disk_hit, str):
        _VULKAN_PLACEBO_MEM_CACHE[cache_key] = disk_hit
        return disk_hit or None

    if not ffmpeg_supports_filter(exe, "libplacebo"):
        _VULKAN_PLACEBO_MEM_CACHE[cache_key] = ""
        write_hw_probe_cache("vulkan_placebo_device", cache_key, "")
        return None

    resolved = ""
    fallback_dev = ""
    for cand in ("0", "1", "2"):
        try:
            cmd = [
                exe,
                "-hide_banner",
                "-v",
                "verbose",
                "-init_hw_device",
                f"vulkan=vk:{cand}",
                "-filter_hw_device",
                "vk",
                "-f",
                "lavfi",
                "-i",
                "color=c=gray:s=64x64:d=0.04",
                "-frames:v",
                "1",
                "-vf",
                (
                    "format=p010le,"
                    "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt2020nc:range=tv,"
                    "libplacebo=w=64:h=64:format=nv12:colorspace=bt709:color_primaries=bt709:"
                    "color_trc=bt709:range=tv:downscaler=bilinear:upscaler=bilinear:"
                    "peak_detect=false:dithering=none:deband=false:apply_filmgrain=false"
                ),
                "-f",
                "null",
                "-",
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=12,
                check=False,
                **subprocess_no_window_kwargs(),
            )
            if proc.returncode == 0:
                low_err = (proc.stderr or "").lower()
                if any(tok in low_err for tok in ("nvidia", "geforce", "rtx", "gtx", "quadro")):
                    resolved = cand
                    break
                if not fallback_dev:
                    fallback_dev = cand
        except Exception:
            continue

    final_dev = resolved or fallback_dev
    _VULKAN_PLACEBO_MEM_CACHE[cache_key] = final_dev
    write_hw_probe_cache("vulkan_placebo_device", cache_key, final_dev)
    return final_dev or None


def _export_caps_cache_key(exe: str, probe_hw: bool) -> str:
    try:
        st = Path(exe).stat()
        exe_sig = f"{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        exe_sig = "unknown"
    payload = {
        "v": 1,
        "ffmpeg": str(Path(exe).resolve()),
        "exe_sig": exe_sig,
        "gpu_sig": get_gpu_driver_signature() if probe_hw else "no_hw",
        "force_cpu": is_force_cpu(),
        "probe_hw": bool(probe_hw),
    }
    return json.dumps(payload, sort_keys=True)


def probe_export_capabilities(
    ffmpeg_path: str | None = None, probe_hw: bool = True
) -> dict[str, bool]:
    """Return cached runtime availability map for all Phase 2 export encoders."""
    exe = ffmpeg_path or find_ffmpeg()
    if not exe:
        return {k: False for k in _CAPABILITY_KEYS}

    cache_key = _export_caps_cache_key(exe, probe_hw=probe_hw)
    mem_hit = _EXPORT_CAPS_MEM_CACHE.get(cache_key)
    if mem_hit is not None:
        return dict(mem_hit)

    if probe_hw:
        disk_hit = read_hw_probe_cache("export_capabilities", cache_key)
        if isinstance(disk_hit, dict) and all(
            isinstance(disk_hit.get(k), bool) for k in _CAPABILITY_KEYS
        ):
            caps_cached = {k: bool(disk_hit[k]) for k in _CAPABILITY_KEYS}
            _EXPORT_CAPS_MEM_CACHE[cache_key] = caps_cached
            return dict(caps_cached)

    hevc_nvenc_ok = ffmpeg_supports_encoder(exe, "hevc_nvenc", probe_hw=probe_hw)
    hevc_nvenc_10bit_ok = (
        ffmpeg_supports_encoder(
            exe,
            "hevc_nvenc",
            probe_hw=probe_hw,
            extra_args=("-profile:v", "main10", "-pix_fmt", "p010le"),
        )
        if hevc_nvenc_ok
        else False
    )
    libx265_ok = ffmpeg_supports_encoder(exe, "libx265", probe_hw=False)
    libx265_10bit_ok = (
        ffmpeg_supports_encoder(
            exe,
            "libx265",
            probe_hw=probe_hw,
            extra_args=("-profile:v", "main10", "-pix_fmt", "yuv420p10le"),
        )
        if libx265_ok
        else False
    )

    caps = {
        "h264_nvenc": ffmpeg_supports_encoder(exe, "h264_nvenc", probe_hw=probe_hw),
        "libx264": ffmpeg_supports_encoder(exe, "libx264", probe_hw=False),
        "hevc_nvenc": hevc_nvenc_ok,
        "hevc_nvenc_10bit": hevc_nvenc_10bit_ok,
        "libx265": libx265_ok,
        "libx265_10bit": libx265_10bit_ok,
        "prores_ks": ffmpeg_supports_encoder(exe, "prores_ks", probe_hw=False),
        "dnxhd": ffmpeg_supports_encoder(exe, "dnxhd", probe_hw=False),
        "av1_nvenc": ffmpeg_supports_encoder(exe, "av1_nvenc", probe_hw=probe_hw),
        "libsvtav1": ffmpeg_supports_encoder(exe, "libsvtav1", probe_hw=False),
    }
    _EXPORT_CAPS_MEM_CACHE[cache_key] = caps
    if probe_hw:
        write_hw_probe_cache("export_capabilities", cache_key, caps)
    return dict(caps)


def _get_ffmpeg_version(ffmpeg_path: str | None) -> str | None:
    if not ffmpeg_path:
        return None
    try:
        proc = subprocess.run(
            [ffmpeg_path, "-version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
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
            "hevc_nvenc_10bit_usable": (
                ffmpeg_supports_encoder(
                    ffmpeg_path,
                    "hevc_nvenc",
                    probe_hw=True,
                    extra_args=("-profile:v", "main10", "-pix_fmt", "p010le"),
                )
                if probe_hw
                else None
            ),
            "h264_nvenc_listed": ffmpeg_supports_encoder(ffmpeg_path, "h264_nvenc", probe_hw=False),
            "h264_nvenc_usable": (
                ffmpeg_supports_encoder(ffmpeg_path, "h264_nvenc", probe_hw=True)
                if probe_hw
                else None
            ),
            "av1_nvenc_listed": ffmpeg_supports_encoder(ffmpeg_path, "av1_nvenc", probe_hw=False),
            "av1_nvenc_usable": (
                ffmpeg_supports_encoder(ffmpeg_path, "av1_nvenc", probe_hw=True)
                if probe_hw
                else None
            ),
            "libx265": ffmpeg_supports_encoder(ffmpeg_path, "libx265", probe_hw=False),
            "libx264": ffmpeg_supports_encoder(ffmpeg_path, "libx264", probe_hw=False),
            "libsvtav1": ffmpeg_supports_encoder(ffmpeg_path, "libsvtav1", probe_hw=False),
            "prores_ks": ffmpeg_supports_encoder(ffmpeg_path, "prores_ks", probe_hw=False),
            "dnxhd": ffmpeg_supports_encoder(ffmpeg_path, "dnxhd", probe_hw=False),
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
        f"hevc_nvenc={enc['hevc_nvenc_usable']} (10bit={enc.get('hevc_nvenc_10bit_usable')}), "
        f"h264_nvenc={enc['h264_nvenc_usable']}, "
        f"av1_nvenc={enc.get('av1_nvenc_usable')}, "
        f"libx265={enc['libx265']}, libx264={enc['libx264']}, "
        f"libsvtav1={enc.get('libsvtav1')}, prores_ks={enc['prores_ks']}, dnxhd={enc.get('dnxhd')}"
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
