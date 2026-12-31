"""Lightweight offline verification entrypoint for AutoFancam Studio."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_suite(label: str, flags: list[str]) -> int:
    print(f"\n=== Running {label} ===", flush=True)
    cmd = [sys.executable, str(ROOT / "test_pipeline.py"), *flags]
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        print(f"[FAIL] {label} exited with code {proc.returncode}", flush=True)
    else:
        print(f"[PASS] {label}", flush=True)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AutoFancam Studio offline verification suites.")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also run full end-to-end test_pipeline.py --self-test.",
    )
    args = parser.parse_args()

    suites = [
        ("Phase 1 Stabilization", ["--test-phase1"]),
        ("Phase 2 Export & Codecs", ["--test-phase2"]),
        ("4-Language i18n", ["--test-i18n"]),
        ("Phase A+B UX Upgrades", ["--test-phase-ab"]),
        ("Phase C+D Color & Smart Export", ["--test-phase-cd"]),
        ("Phase E Aspect Ratios & Custom", ["--test-phase-e"]),
        ("v3.1 Real-Time Preview & Undo/Redo", ["--test-v31"]),
        ("v3.2-A Proxy, Watermark & Auto Zoom", ["--test-v32a"]),
        ("v3.2-B Vectorscope, Skin ROI & Color Profiles", ["--test-v32b"]),
        ("v3.3 Multi-Segment Trim, Transitions & Batch Export", ["--test-v33"]),
        ("v3.4-A Re-Lock Fix & Smart Cut Advisor", ["--test-v34a"]),
        ("v3.0.0 Pre-Release Polish", ["--test-v30-polish"]),
        ("v3.0.0 Timeline Pro (Waveform, Zoom & Fine-Tune)", ["--test-timeline-pro"]),
        ("v3.5 2K Default, Smart Auto & Spotlight Tour", ["--test-v35"]),
        ("v3.0.0 Open-Source Release Prep", ["--test-release-prep"]),
        ("v3.0.1 Tracking, Re-Lock, UTF-8 & 4:2:2 Decode Fixes", ["--test-v301"]),
        ("FP16 Compatibility, NaN Guards, VRAM Cap & Traceback Logging", ["--test-fp16-nan"]),
        ("GPU Async Export H2D Ring-Buffer Parity", ["--test-gpu-async-export"]),
        ("v3.1.0 Preview A/V Sync, Anti-Arm-Sway & Vertical Stabilize", ["--test-v310"]),
        ("v3.1.1 Wide-Stage Crossing, Post-Crossing Verify & Kinematic Anti-Sway", ["--test-v311"]),
        ("v3.2.0 Short-GOP Proxy, Async Scrub, Smart-Converge Re-Lock & Exclude", ["--test-v320"]),
        ("v3.3.0 HDR->SDR, Intro/Outro Fade, Zero-Freeze Warmup & Auto Proxy", ["--test-v330"]),
        ("v3.4.0 Phase 1 Menu Bar, View Toggles, Output Folder, Update Checker & Splash", ["--test-v340"]),
        ("v1.0.0 Pre-Release Upgrades (Segment Pick, Bidirectional Stitch/Re-Lock & Face DB)", ["--test-v100-upgrades"]),
    ]
    if args.full:
        suites.append(("Full End-to-End Self-Test", ["--self-test", "--skip-subsuites"]))

    for label, flags in suites:
        rc = _run_suite(label, flags)
        if rc != 0:
            return rc

    print("\nALL VERIFICATION SUITES PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
