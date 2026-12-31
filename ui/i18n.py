"""Embedded 4-language i18n dictionary (zh_TW, en, ja, ko) & rich-text tooltips.

All strings and tooltips are compiled directly into Python dicts so PyInstaller
builds never miss external translation assets.
"""

from __future__ import annotations

import html
from typing import Any

from PySide6.QtCore import QLocale, QSettings

LANG_ZH_TW = "zh_TW"
LANG_EN = "en"
LANG_JA = "ja"
LANG_KO = "ko"

DEFAULT_LANGUAGE = LANG_ZH_TW

SUPPORTED_LANGUAGES: tuple[tuple[str, str], ...] = (
    (LANG_ZH_TW, "繁體中文"),
    (LANG_EN, "English"),
    (LANG_JA, "日本語"),
    (LANG_KO, "한국어"),
)

_VALID_LANG_CODES = frozenset(code for code, _ in SUPPORTED_LANGUAGES)
_SETTINGS_ORG = "AutoFancamStudio"
_SETTINGS_APP = "AutoFancamStudio"
_SETTINGS_KEY = "ui/language"

_current_language: str = DEFAULT_LANGUAGE


def _get_settings() -> QSettings:
    return QSettings(_SETTINGS_ORG, _SETTINGS_APP)


def get_language() -> str:
    """Return the active language code."""
    return _current_language


def detect_system_language(locale_name: str | None = None) -> str:
    """Map OS locale name to a supported UI language (zh->zh_TW, ja->ja, ko->ko, else en)."""
    try:
        raw = QLocale.system().name() if locale_name is None else str(locale_name)
    except Exception:
        raw = ""
    norm = raw.strip().lower().replace("-", "_")
    if norm == "zh" or norm.startswith("zh_"):
        return LANG_ZH_TW
    if norm == "ja" or norm.startswith("ja_"):
        return LANG_JA
    if norm == "ko" or norm.startswith("ko_"):
        return LANG_KO
    return LANG_EN


def load_saved_language(
    settings: QSettings | None = None,
    system_locale: str | None = None,
) -> str:
    """Restore persisted language from QSettings, or auto-detect OS locale on first launch."""
    global _current_language
    chosen: str | None = None
    try:
        st = _get_settings() if settings is None else settings
        if st.contains(_SETTINGS_KEY):
            raw_saved = str(st.value(_SETTINGS_KEY, "") or "").strip()
            if raw_saved in _VALID_LANG_CODES:
                chosen = raw_saved
    except Exception:
        chosen = None
    if chosen is None:
        chosen = detect_system_language(system_locale)
    _current_language = chosen
    return _current_language


def set_language(lang: str, persist: bool = True) -> str:
    """Switch active language and optionally persist it via QSettings."""
    global _current_language
    code = lang if lang in _VALID_LANG_CODES else DEFAULT_LANGUAGE
    _current_language = code
    if persist:
        try:
            settings = _get_settings()
            settings.setValue(_SETTINGS_KEY, code)
            settings.sync()
        except Exception:
            pass
    return _current_language


def format_rich_tooltip(text: str, footnote: str | None = None) -> str:
    """Wrap plain text in Qt rich-text HTML so QToolTip auto-wraps cleanly on HiDPI."""
    escaped = html.escape(text).replace("\n", "<br>")
    if footnote:
        esc_note = html.escape(footnote).replace("\n", "<br>")
        return (
            f"<qt><div style='line-height: 1.4;'>{escaped}"
            f"<br><span style='color:#A1A1AA; font-size:11px;'>{esc_note}</span></div></qt>"
        )
    return f"<qt><div style='line-height: 1.4;'>{escaped}</div></qt>"


# =============================================================================
# UI Translation Dictionaries (zh_TW, en, ja, ko)
# =============================================================================

STRINGS: dict[str, dict[str, str]] = {
    LANG_EN: {
        # Main window & Top bar
        "app.title_with_video": "{app_name} — {filename} ({w}x{h} @ {fps:.2f}fps)",
        "top.open_video": "Open Video",
        "top.pick_target": "Pick Target",
        "top.aspect": "Aspect:",
        "top.res": "Res:",
        "top.custom": "Custom",
        "top.save_preset": "Save Preset",
        "top.load_preset": "Load Preset",
        "top.undo": "Undo",
        "top.redo": "Redo",
        "preview.audio_mute": "Mute",
        "preview.audio_unmute": "Unmute",
        "preview.audio_none": "No Audio Track",
        "top.about": "About",
        "top.tutorial": "Tour",
        "top.language": "Lang:",
        "top.cancel": "Cancel",
        "top.export": "Export",
        "status.mode": "Mode: {mode}",
        "status.ready": "Ready — Open or drop a video file to begin.",
        "status.starting_export": "Starting export...",
        "status.cancelling": "Cancelling...",
        "status.export_progress": "{pct}% | {fps:.1f} fps | ETA {m:02d}:{s:02d}",
        "dialog.open_video_title": "Open Source Video",
        "dialog.video_filter": "Video Files (*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;All Files (*.*)",
        "dialog.file_not_found_title": "File Not Found",
        "dialog.file_not_found_body": "Video does not exist:\n{path}",
        "dialog.video_open_error_title": "Video Open Error",
        "dialog.video_open_error_body": "Failed to probe video:\n{err}",
        "dialog.frame_read_error_title": "Frame Read Error",
        "dialog.frame_read_error_body": "Could not read full-res frame for re-lock.",
        "dialog.save_preset_title": "Save Studio Preset",
        "dialog.load_preset_title": "Load Studio Preset",
        "dialog.preset_filter": "JSON Presets (*.json)",
        "dialog.preset_load_error_title": "Preset Load Error",
        "dialog.about_title": "About {app_name}",
        "dialog.about_body": (
            "<b>{app_name} v{version}</b><br><br>"
            "AI Dual-Lock Fancam Reframing, Color Grading &amp; Export Studio.<br><br>"
            "<b>Creator:</b> X (Twitter) <a href=\"https://x.com/maplensakura\" style=\"color:#60A5FA;\">@maplensakura</a><br>"
            "<b>GitHub:</b> <a href=\"https://github.com/maplensakura/AutoFancamStudio\" style=\"color:#60A5FA;\">github.com/maplensakura/AutoFancamStudio</a><br>"
            "<b>Support:</b> <a href=\"https://buymeacoffee.com/maplensakura\" style=\"color:#FBBF24;\">Buy Me a Coffee</a> &nbsp;·&nbsp; <b>License:</b> GNU AGPL-3.0<br><br>"
            "<b>Hardware Mode:</b> {mode}<br>"
            "<b>FFmpeg:</b> {ffmpeg}<br>"
            "<b>FFprobe:</b> {ffprobe}<br>"
            "<b>Presets Folder:</b> {presets}<br>"
            "<b>Diagnostic Log:</b> {log}"
        ),
        "dialog.not_found": "Not found",
        "dialog.export_title": "Export Fancam",
        "dialog.mov_filter": "MOV Video (*.mov)",
        "dialog.mp4_filter": "MP4 Video (*.mp4)",
        "dialog.export_complete_title": "Export Complete",
        "dialog.export_complete_body": (
            "Saved: {path}\n"
            "Encoder: {encoder}  |  {w}x{h} @ {fps:.2f}fps\n"
            "Frames: {frames}  |  Audio: {audio}  |  Time: {elapsed:.1f}s"
        ),
        "dialog.export_error_title": "Export Error",
        "toast.preset_saved": "Preset saved: {name}",
        "toast.export_cancelled": "Export cancelled.",
        # Inspector tabs
        "tab.trim": "Trim",
        "tab.framing": "Framing",
        # Onboarding & multi-segment trim (v3.3-A)
        "onboard.title": "Video loaded! Choose how to start:",
        "onboard.btn_trim": "✂️ Trim Segments First",
        "onboard.btn_direct_pick": "🎯 Pick Target (Full Video)",
        "timeline.set_in": "In [I]",
        "timeline.zoom_out": "-",
        "timeline.zoom_in": "+",
        "timeline.zoom_reset": "{pct}%",
        "timeline.set_out": "Out [O]",
        "timeline.split": "Split [S]",
        "timeline.disable_seg": "Disable Seg",
        "timeline.enable_seg": "Enable Seg",
        "trim.group_summary": "Keep Segments Summary",
        "trim.no_video": "Open a video to start trimming segments.",
        "trim.summary_text": "Keeping {en} / {tot} segment(s) · Output {eff} / Source {full}",
        "trim.shortcut_hint": "Shortcuts: [I] Set In · [O] Set Out · [S] Split · [Del] Disable/Enable (disabled while typing text).",
        "trim.untracked_warn": "Note: An enabled segment is outside tracked ranges. Re-track for full AI framing on it.",
        "trim.group_segments": "Segments List & Labels",
        "trim.label_placeholder": "Label (e.g. intro, chorus, ending_fairy)",
        "trim.seg_start_short": "In",
        "trim.seg_end_short": "Out",
        "trim.preview_head_short": "▶ In",
        "trim.preview_tail_short": "▶ Out",
        "trim.group_transition": "Transition Between Segments",
        "trim.trans_hard_cut": "Hard Cut (+20ms audio micro-fade)",
        "trim.trans_cross_dissolve": "Cross Dissolve (smooth alpha + acrossfade)",
        "trim.trans_dip_black": "Dip to Black (fade out/in)",
        "trim.trans_dip_white": "Dip to White / Flash",
        "trim.trans_duration": "Transition Duration",
        "trim.group_master_fade": "Intro / Outro Fade",
        "trim.intro_fade": "Intro Fade-In",
        "trim.outro_fade": "Outro Fade-Out",
        "trim.master_fade_hint": "Fades video, watermark, and audio together to/from pure black (independent of clip transitions).",
        "trim.trans_single_hint": "Add or keep 2+ enabled segments to apply transitions in Merge mode.",
        "trim.trans_multi_hint": "Applies live in Preview and between enabled segments in Merge mode (color first, watermark stays steady).",
        "trim.reset_full": "Reset to Full Video",
        "trim.next_track": "Next: Pick Target & Track →",
        "trim.smart_cut_group": "Smart Cut Advisor",
        "trim.smart_cut_min_gap": "Min Missing Gap",
        "trim.smart_cut_min_clip": "Min Clip Duration",
        "trim.smart_cut_padding": "Cut Padding (±)",
        "trim.smart_cut_apply": "Apply Suggestions to Timeline",
        "trim.smart_cut_summary": "Detected {gaps} long absence(s) ({missing} total). Suggested split: {keep} clip(s).",
        "trim.smart_cut_none": "No long target absences found under current thresholds.",
        "toast.smart_cut_detected": "Smart Cut: {gaps} long absence(s) ({missing}) found — review in [Trim] tab ({keep} clips).",
        "toast.smart_cut_applied": "Applied Smart Cut suggestions ({n} kept clip(s)). Press Ctrl+Z to undo.",
        "toast.relock_done": "Re-Lock complete and trajectory re-tracked ({warnings} warning(s) remaining).",
        "toast.relock_cancelled": "Re-Lock cancelled.",
        "status.relocking": "Re-locking & re-tracking...",
        "status.relock_progress": "Re-Lock {pct}%  {fps:.0f}fps  ETA {m:02d}:{s:02d}",
        "dialog.relock_error_title": "Re-Lock Failed",
        "trim.retrack": "Re-pick Target & Track",
        "picker.keep_ranges_only": "Sample & track enabled segments only ({n} segs, {dur:.1f}s)",
        "toast.trim_mode_ready": "Trim mode active: use I / O / S / Del on timeline, then click Next to track.",
        "toast.trim_keep_one": "At least one segment must remain enabled.",
        "toast.trim_delete_keep_one": "Cannot delete: at least one enabled segment must remain.",
        "toast.trim_too_short": "Playhead is too close to a segment boundary (min 0.10s).",
        "tab.color": "Color",
        "tab.watermark": "Watermark",
        "tab.export": "Export",
        "slider.double_click_reset": "Double-click label to reset to default",
        # Framing tab
        "framing.group_reframe": "Reframe & Composition",
        "framing.group_custom_res": "Custom Aspect Ratio / Resolution (Mod-2)",
        "framing.custom_width": "W:",
        "framing.custom_height": "H:",
        "framing.custom_ratio_label": "Effective Ratio: {ratio}  (auto-snapped even px)",
        "framing.custom_ratio_calc": "Ratio:",
        "framing.custom_apply_ratio": "Fit to Source",
        "framing.custom_swap_wh": "Swap W / H ⇄",
        "framing.custom_match_source": "Match Source",
        "framing.zoom": "Zoom",
        "framing.rotation": "Rotation",
        "framing.headroom_y": "Vertical Offset / Head Pos",
        "framing.vertical_dir_hint": "▼ More headroom (-%)  |  ▲ Raise head (+%)",
        "framing.vertical_clamp_zoom1": "At 1.0x zoom there is no vertical room; increase Zoom slightly to raise the head.",
        "framing.vertical_clamp_bottom": "Bottom source edge reached; increase Zoom slightly to raise the head further.",
        "framing.vertical_clamp_top": "Top source edge reached; increase Zoom slightly to lower the head further.",
        "framing.headroom_x": "Horizontal Offset",
        "framing.group_smoothing": "Camera Smoothing (One-Euro + Micro-Deadzone)",
        "framing.smooth_cutoff": "Smoothness (Cutoff Hz)",
        "framing.micro_deadzone": "One-Euro Micro-Deadzone (%)",
        "framing.group_lock": "Stationary Lock & Y-Damping",
        "framing.stationary_lock": "Stationary Lock (Anti-Sway / Tripod Mode)",
        "framing.lock_deadzone": "Lock Deadzone Width (% Crop)",
        "framing.zone_tight": "Tight",
        "framing.zone_normal": "Normal",
        "framing.zone_tripod": "Tripod",
        "framing.deadzone_tag": "Mode: {zone} ({pct:.1f}%)  [{tight} 4–8% · {normal} 9–13% · {tripod} 14–20%]",
        "framing.anchor_mode": "Anchor Mode:",
        "framing.anchor_smart_core": "Smart Core (Anti-Arm-Sway)",
        "framing.anchor_bbox_center": "Standard BBox Center",
        "framing.vertical_lock": "Vertical Lock / Heavy Y-Damping",
        "framing.vlock_hint": "Vertical height uses 'Vertical Offset / Head Pos' above (0% ≈ 10% top headroom).",
        "framing.vertical_stabilize": "Vertical Stabilize Mode (9:16 Handheld)",
        "framing.vstab_hint_active": "Dual-axis face/torso shake reduction active (Zoom {zoom:.2f}×; 1.15×–1.20× recommended, zero black borders).",
        "framing.vstab_hint_low_zoom": "Zoom {zoom:.2f}× leaves minimal stabilization margin — increase Zoom to 1.15×–1.20× for best results.",
        "framing.vstab_hint_detected": "Portrait source detected — enable Vertical Stabilize Mode above to smooth handheld shake.",
        "framing.reset": "Reset Framing",
        # Color tab
        "color.wb_eyedropper": "White Balance Eyedropper (Click Neutral)",
        "color.group_wb": "White Balance",
        "color.temp": "Temperature",
        "color.tint": "Tint",
        "color.group_tone": "Tone & Color",
        "color.exposure": "Exposure (EV)",
        "color.contrast": "Contrast",
        "color.highlights": "Highlights",
        "color.shadows": "Shadows",
        "color.saturation": "Saturation",
        "color.vibrance": "Vibrance",
        "color.reset": "Reset Color",
        "color.histogram_empty": "Histogram (RGB / Luma)",
        "color.wb_short": "WB",
        "color.compare_short": "B/A",
        "color.reset_short": "Reset",
        "color.sub_basic": "Basic",
        "color.sub_slice": "Color Slice",
        "color.sub_lut": "3D LUT",
        "color.whites": "Whites",
        "color.blacks": "Blacks",
        "color.group_slices": "7-Vector Color Slice",
        "color.slice_red": "Red",
        "color.slice_yellow": "Yellow",
        "color.slice_green": "Green",
        "color.slice_cyan": "Cyan",
        "color.slice_blue": "Blue",
        "color.slice_magenta": "Magenta",
        "color.slice_skin": "Skin Tone",
        "color.slice_editing": "Editing: {name}",
        "color.slice_hue": "Hue Shift",
        "color.slice_sat": "Saturation",
        "color.slice_lum": "Density / Luma",
        "color.reset_slice": "Reset This Color",
        "color.reset_all_slices": "Reset All Slices",
        "color.group_lut": "3D LUT (.cube)",
        "color.lut_load": "Load .cube LUT...",
        "color.lut_clear": "Clear",
        "color.lut_none": "No .cube LUT loaded",
        "color.lut_loaded": "{name} ({size}×{size}×{size})",
        "color.lut_missing": "Missing LUT: {name}",
        "color.lut_intensity": "LUT Intensity",
        "color.lut_hint": "Supports standard 17³/33³/65³ Adobe .cube LUTs with DOMAIN_MIN/MAX.",
        "color.dialog_lut_title": "Load 3D .cube LUT",
        "color.dialog_lut_filter": "Cube 3D LUT (*.cube);;All Files (*.*)",
        "color.lut_error_title": "LUT Load Error",
        "color.lut_error_body": "Failed to parse .cube LUT:\n{err}",
        "color.scope_histogram": "Histogram",
        "color.scope_vectorscope": "Vectorscope",
        "color.vectorscope_empty": "Vectorscope (Rec.709)",
        "color.skin_roi_btn": "🎯 Skin ROI",
        "color.skin_roi_clear": "×",
        "color.skin_roi_badge": "ROI",
        "color.profile_placeholder": "Color Profile...",
        "color.profile_save": "Save",
        "color.profile_delete": "Delete",
        "color.profile_save_title": "Save Color Profile",
        "color.profile_save_prompt": "Profile name (saved to presets/color/*.json):",
        "color.profile_overwrite_title": "Overwrite Color Profile",
        "color.profile_overwrite_body": "Color profile '{name}' already exists. Overwrite it?",
        "color.profile_delete_title": "Delete Color Profile",
        "color.profile_delete_body": "Delete color profile '{name}'?",
        "color.profile_error_title": "Color Profile Error",
        "color.profile_saved_toast": "Color profile saved: {name}",
        "color.profile_applied_toast": "Color profile applied: {name}",
        "color.profile_deleted_toast": "Color profile deleted: {name}",
        # Watermark tab
        "wm.enable": "Enable Watermark Overlay",
        "wm.group_logo": "PNG Logo (Alpha Supported)",
        "wm.load_png": "Load PNG Logo...",
        "wm.clear": "Clear",
        "wm.no_png": "No PNG loaded",
        "wm.logo_scale": "Logo Scale",
        "wm.group_text": "Custom Text",
        "wm.text_placeholder": "e.g. @SakuraFancam",
        "wm.text_color": "Text Color",
        "wm.drop_shadow": "Drop Shadow",
        "wm.text_size": "Text Size",
        "wm.group_pos": "Opacity & Quick Position",
        "wm.opacity": "Opacity",
        "wm.pos_top_left": "Top-Left",
        "wm.pos_top_right": "Top-Right",
        "wm.pos_bottom_left": "Bottom-Left",
        "wm.pos_bottom_right": "Bottom-Right",
        "wm.pos_label_corner": "Position: {pos} (drag on preview for custom)",
        "wm.pos_label_custom": "Position: Custom ({x:.2f}, {y:.2f})",
        "wm.dialog_png_title": "Select Watermark PNG",
        "wm.dialog_png_filter": "PNG Images (*.png);;All Images (*.png *.webp)",
        "wm.dialog_color_title": "Select Watermark Text Color",
        # Export tab
        "export.group_smart_rec": "Source Analysis & Smart Recommendation",
        "export.rec_no_video": "Load a video to analyze resolution, bit depth, and bitrate.",
        "export.rec_source_line": "Source: {w}×{h} @ {fps:.2f}fps · {bits} · {codec} · {br} (crop {crop_w}×{crop_h})",
        "export.rec_summary_line": "Recommended: {out_w}×{out_h} · {codec} · {rc}\nReason: {res_reason}; {codec_reason}; {rc_reason}",
        "export.rec_status_active": "● Smart Recommendation Active",
        "export.rec_status_custom": "● Custom Settings Active (auto-apply paused)",
        "export.rec_auto_apply": "Auto-apply recommendation when loading video",
        "export.rec_reapply": "Re-apply Recommended Profile",
        "export.rec_reason_res_4k_vertical": "Native 4K vertical source",
        "export.rec_reason_res_4k_crop": "2K QHD (1440×2560) prevents YouTube/Shorts 1080p downgrade while keeping IG 2K sharpness",
        "export.rec_reason_res_1080p": "Best fit for 1080p/1440p effective crop",
        "export.rec_reason_res_720p": "Matches ≤720p source without inflating file size",
        "export.rec_reason_res_matched": "Matched to effective aspect crop",
        "export.rec_reason_res_custom": "Respects custom mod-2 width × height",
        "export.rec_reason_codec_h264_nvenc": "8-bit source -> H.264 NVENC for 100% X / IG / TikTok / YouTube upload compatibility",
        "export.rec_reason_codec_h264_cpu": "8-bit source -> H.264 CPU for 100% X / IG / TikTok / YouTube upload compatibility",
        "export.rec_reason_codec_hevc10_nvenc": "10-bit source -> H.265 10-bit NVENC to preserve color gradients without banding",
        "export.rec_reason_codec_hevc10_cpu": "10-bit source -> H.265 10-bit CPU to preserve color gradients without banding",
        "export.rec_reason_rc_auto_match_cap": "Capped at ≤1.25× source bitrate to avoid bloat",
        "export.rec_reason_rc_cq_master": "High source headroom supports near-master CQ",
        "export.rec_reason_rc_cq_high": "Balanced high-quality CQ for source bitrate",
        "export.group_quick": "One-Click Export Presets",
        "export.preset_social_2k": "Social 2K Universal (X / IG / YouTube · H.264 1440p)",
        "export.preset_youtube_4k60_master": "YouTube 4K60 Master (H.265 10-bit · CQ 16)",
        "export.preset_social_media": "Short-Form Lite 1080p (H.264 1080p · 25M)",
        "export.preset_editing_mezzanine": "Editing Mezzanine (ProRes 422 LT · MOV)",
        "export.group_codec": "Codec & Container",
        "export.probing_hw": "Probing hardware encoders...",
        "export.group_rc": "Bitrate / Quality Control",
        "export.mezzanine_note": "Bitrate is determined automatically by the selected ProRes / DNxHR profile, resolution, and FPS.",
        "export.rc_auto_match": "Auto-Match Source",
        "export.rc_custom_vbr": "Custom Target Bitrate (VBR)",
        "export.rc_constant_quality": "Constant Quality (CQ / CRF)",
        "export.am_smart_crop": "Smart Crop-Scaled (Area + Floor)",
        "export.am_match_source": "Match Source (100%)",
        "export.am_load_video": "Load a video to inspect source bitrate.",
        "export.target_bitrate": "Target Bitrate",
        "export.vbr_detail": "VBR: Target {target:.0f}M · Maxrate {maxr:.1f}M · Bufsize {buf:.0f}M",
        "export.cq_near_lossless": "Near-Lossless (15)",
        "export.cq_high": "High (18)",
        "export.cq_balanced": "Balanced (22)",
        "export.cq_custom": "Custom",
        "export.cq_value_label": "CQ / CRF Value:",
        "export.cq_note": "NVENC uses -rc vbr -cq Q -b:v 0 (unthrottled peak). Lower = higher quality.",
        "export.group_fidelity": "Color Metadata & Audio",
        "export.preserve_color": "Preserve Source Color Metadata",
        "export.color_meta_default": "Color: Rec.709 default (load video to inspect)",
        "export.color_meta_detected": "Detected: {cs} / {trc} / {prim} / {rng}",
        "export.copy_audio": "Audio Passthrough (-c:a copy when compatible)",
        "export.audio_none_loaded": "Audio: No video loaded",
        "export.audio_no_stream": "Audio: Source has no audio stream",
        "export.audio_disabled": "Audio: Disabled (video only)",
        "export.audio_copy_ok": "Audio: {codec} -> Stream Copy (-c:a copy) into {ext}",
        "export.audio_fallback": "Audio: {codec} incompatible with {ext} -> Fallback AAC 320k",
        "export.audio_edited_aac": "Audio: Trim/transition smoothing active -> Re-encode AAC 320k (.mp4)",
        "export.audio_edited_pcm": "Audio: Trim/transition smoothing active -> Re-encode PCM 24-bit (.mov)",
        "export.group_mode": "Multi-Segment Export Mode",
        "export.mode_merge": "Merge into Single Video",
        "export.mode_batch": "Batch Split (Individual Files)",
        "export.mode_merge_summary": "{n} segments · {trans} ({dur:.2f}s) · Est. total {eff:.1f}s",
        "export.mode_merge_single_summary": "1 trimmed segment · Est. output {eff:.1f}s",
        "export.mode_batch_summary": "{n} individual files · Total duration {eff:.1f}s",
        "export.filename_preview_label": "Output Filename Preview:",
        "export.filename_preview_more": "... (+{n} more)",
        "status.batch_export_progress": "Seg {idx}/{tot} · {pct}% | {fps:.1f} fps | ETA {m:02d}:{s:02d}",
        "dialog.batch_export_dir_title": "Select Folder for Batch Segment Export",
        "dialog.batch_export_complete_title": "Batch Export Complete",
        "dialog.batch_export_complete_body": (
            "Exported {count} segments to:\n{dir}\n\n"
            "Encoder: {encoder} | Audio: {audio}\n"
            "Elapsed: {elapsed:.1f}s\n\nFiles:\n{files}"
        ),
        "export.group_est": "Estimated Output",
        "export.est_output": "Output: {fmt} · {w}×{h} @ {fps:.2f}fps",
        "export.est_bitrate": "Est. Bitrate: {prefix}{mbps:.1f} Mbps (video)",
        "export.est_filesize_dur": "Est. File Size: {prefix}{size} ({dur:.1f}s)",
        "export.est_filesize_none": "Est. File Size: -- (load video to calculate)",
        "export.hw_av1_nvenc": "Hardware AV1 NVENC confirmed by runtime probe.",
        "export.hw_av1_cpu": "AV1 defaults to CPU libsvtav1 (AV1 NVENC unavailable on this GPU).",
        "export.hw_hevc10_probe": "10-bit main10: prefers hevc_nvenc (p010le) with libx265 fallback.",
        "export.hw_hevc10_nvenc": "Active encoder: hevc_nvenc (-profile:v main10 -pix_fmt p010le).",
        "export.hw_hevc10_cpu": "Active encoder: CPU libx265 (-profile:v main10 -pix_fmt yuv420p10le).",
        "export.hw_hevc8_probe": "8-bit HEVC: prefers hevc_nvenc with libx265 fallback.",
        "export.hw_hevc8_nvenc": "Active encoder: hevc_nvenc (GPU hardware accelerated).",
        "export.hw_hevc8_cpu": "Active encoder: CPU libx265.",
        "export.hw_h264_probe": "8-bit H.264: prefers h264_nvenc with libx264 fallback.",
        "export.hw_h264_nvenc": "Active encoder: h264_nvenc (GPU hardware accelerated).",
        "export.hw_h264_cpu": "Active encoder: CPU libx264.",
        "export.hw_prores": "Active encoder: prores_ks (CPU, 10-bit 4:2:2 MOV).",
        "export.hw_dnxhr": "Active encoder: dnxhd / DNxHR (CPU, {pix} MOV).",
        # Timeline bar
        "timeline.prev_frame": "< Frame",
        "timeline.play": "Play",
        "timeline.pause": "Pause",
        "timeline.next_frame": "Frame >",
        "timeline.timecode": "{cur} / {tot}  |  Frame {f_cur} / {f_tot}",
        "timeline.issues_zero": "Red: 0",
        "timeline.red_markers": "Red: {n}",
        "timeline.issues_split": "Red: {red} · Minor: {yellow}",
        "timeline.prev_issue": "Prev ?",
        "timeline.next_issue": "Next ?",
        "timeline.relock": "Re-Lock Target Here",
        "timeline.warn_guidance": "Tip: Click any '?' badge (or Alt+Left/Right) to inspect uncertain spans and Re-Lock with bidirectional local re-bridge — green ribbon shows confident lock.",
        # Target Picker dialog
        "picker.window_title": "Multi-Frame Target Picker & Auto-Tracker",
        "picker.step_title": "Step 1: Select Target Subject Across Multiple Angles",
        "picker.step_sub": (
            "Click the target person on 4-8 frames (front, side, back). "
            "Other non-overlapping people in selected frames are automatically added as negative faces."
        ),
        "picker.keyframes": "Keyframes:",
        "picker.resample": "Re-Sample",
        "picker.stride": "Stride:",
        "picker.stride_auto": "Auto",
        "picker.stride_1": "1 (Every Frame)",
        "picker.stride_n": "{n} ({n}x Faster)",
        "picker.face": "Face:",
        "picker.face_auto": "Auto (CUDA->CPU)",
        "picker.face_cuda": "CUDA",
        "picker.face_cpu": "CPU",
        "picker.face_off": "Off (Body Re-ID Only)",
        "picker.selected_badge": "SELECTED",
        "picker.sel_zero": "Selected: 0 samples (click 4-8 frames)",
        "picker.sel_few": "Selected: {n} samples (pick {need}+ more angles)",
        "picker.sel_ready": "Selected: {n} samples (ready to track)",
        "picker.clear": "Clear Selection",
        "picker.ready": "Ready",
        "picker.cancel": "Cancel",
        "picker.start": "Start Auto-Tracking",
        "picker.extracting": "Extracting keyframes...",
        "picker.extracted": "Extracted {n} keyframes ({w}x{h} @ {fps:.1f}fps)",
        "picker.extract_failed": "Extraction failed",
        "picker.extract_error_title": "Keyframe Extraction Error",
        "picker.init_trackers": "Initializing AI trackers...",
        "picker.track_progress": "{done}/{total} ({pct}%) | {fps:.1f} fps | ETA {m:02d}:{s:02d}",
        "picker.track_done": "Done ({frames} frames, {warnings} warnings)",
        "picker.track_cancelled": "Tracking cancelled",
        "picker.track_failed": "Tracking failed",
        "picker.track_error_title": "Tracking Error",
        "picker.cancelling": "Cancelling tracking...",
        "picker.tile_refreshing": "Refreshing sample #{idx} near {ts:.2f}s...",
        "picker.tile_refreshed": "Updated sample #{idx} -> {ts:.2f}s ({delta:+.1f}s)",
        "picker.tile_refresh_failed": "Failed to refresh sample #{idx}: {err}",
        # Preview canvas
        "preview.placeholder": "Drop a video here or click 'Open Video' to start",
        "preview.thirds": "Rule of Thirds",
        "preview.safe_zone": "Safe Zone",
        "preview.eyedropper": "WB Eyedropper",
        "preview.wb_patch_3": "3×3",
        "preview.wb_patch_5": "5×5",
        "preview.compare": "Before / After (Hold)",
        "preview.original_badge": "ORIGINAL",
        "preview.status_locked": "LOCKED",
        "preview.status_following": "FOLLOWING",
        "preview.status_lost": "LOST",
        "preview.no_video": "No video loaded",
        "preview.zoom_reset": "{pct}%",
        "preview.wb_hover_hud": "WB {sz}×{sz}  R:{r:.0f} G:{g:.0f} B:{b:.0f}",
        "preview.proxy_build": "⚡ Smooth Proxy",
        "preview.proxy_building": "⏳ Proxy {pct}% (Cancel)",
        "preview.proxy_ready": "⚡ Proxy ON",
        "preview.proxy_ready_segments": "⚡ Proxy (Kept)",
        "preview.proxy_rebuild_segments": "Rebuild Proxy for Kept Segments",
        "preview.audio_scrub": "🎧",
        "preview.proxy_off": "Proxy OFF",
        "preview.hdr_sdr_on": "HDR → SDR",
        "preview.hdr_sdr_off": "HDR Raw",
        "preview.auto_proxy_action": "Auto-generate proxy for heavy 4K / HDR footage",
        "preview.mode_source": "Source",
        "preview.mode_output": "Output",
        "timeline.play_loading": "Loading...",
        "toast.proxy_ready": "720p short-GOP proxy ready — playback & scrubbing use proxy; settled zoom, WB & export use original.",
        "toast.proxy_cancelled": "Preview proxy generation cancelled.",
        "toast.proxy_failed": "Preview proxy generation failed: {err}",
        "toast.auto_proxy_enabled": "Auto Background Proxy enabled for heavy 4K / HDR footage.",
        "toast.proxy_ready_segments": "720p preview proxy for kept segments is ready.",
        "toast.audio_scrub_enabled": "Audio scrubbing preview enabled.",
        "toast.audio_scrub_disabled": "Audio scrubbing preview disabled.",
        "toast.auto_proxy_disabled": "Auto Background Proxy disabled (click Smooth Proxy to build manually).",
        "toast.hdr_sdr_toggled_on": "HDR → SDR (BT.709) tone-mapping enabled for preview and export.",
        "toast.hdr_sdr_toggled_off": "HDR → SDR tone-mapping bypassed (showing raw HDR values).",
        "wm.font_label": "Font:",
        "wm.font_default": "(Default System Font)",
        "wm.import_font": "Import Font...",
        "wm.dialog_font_title": "Import Custom Font",
        "wm.dialog_font_filter": "Font Files (*.ttf *.otf *.ttc);;All Files (*.*)",
        "wm.font_error_title": "Font Import Error",
        "wm.font_error_body": "Could not load the selected font file:\n{err}",
        "wm.align_center_x": "Center H",
        "wm.align_bottom_center": "Bottom Center",
        "wm.pos_x": "X:",
        "wm.pos_y": "Y:",
        "framing.group_auto_zoom": "Dynamic Auto Zoom",
        "framing.auto_zoom": "Enable Auto Zoom (Anti-Breathing)",
        "framing.auto_zoom_target": "Target Subject Height",
        "framing.auto_zoom_max": "Max Auto Zoom",
        "framing.auto_zoom_deadzone": "Anti-Breathing Deadzone",
        "framing.auto_zoom_damping": "Zoom Damping Smoothness",
        # Re-Lock dialog
        "relock.window_title": "Quick Re-Lock Target — Frame #{frame} ({pts:.2f}s)",
        "relock.info": (
            "Click the correct target person on Frame #{frame} ({pts:.2f}s), "
            "or click anywhere for an exact manual anchor. Surrounding frames will smoothly re-bridge."
        ),
        "relock.detecting": "Detecting people on source frame...",
        "relock.yolo_unavailable": "YOLO unavailable (manual click still works): {err}",
        "relock.detected": "Detected {n} people — click a box or any point.",
        "relock.click_first": "Click on the frame first to pick the target position.",
        "relock.cancel": "Cancel",
        "relock.mode_forward": "Force re-track to segment end",
        "relock.ctx_exclude_person": "Exclude Person [{id}] (Not Target)",
        "relock.clear_exclusions": "Clear Exclusions ({n})",
        "relock.apply": "Apply Re-Lock",
        "status.excluding": "Excluding wrong person & re-acquiring...",
        "toast.relock_converged": "Re-Lock converged automatically ({tracked:.1f}s tracked, saved {saved:.1f}s; {warnings} red remaining).",
        "toast.exclude_done": "Excluded wrong person ({count} active exclusion(s)) and re-tracked segment.",
        "toast.exclude_done_converged": "Excluded wrong person ({count} active) and converged in {tracked:.1f}s.",
        "toast.exclude_cleared": "Cleared {n} session exclusion(s).",
        # Spotlight Guided Tour
        "tutorial.step_counter": "{cur} / {total}",
        "tutorial.btn_prev": "Back",
        "tutorial.btn_next": "Next",
        "tutorial.btn_done": "Done",
        "tutorial.btn_skip": "Skip",
        "tutorial.step1_title": "1. Open Source Video",
        "tutorial.step1_body": (
            "Click 'Open Video' or drag & drop a concert recording here to begin. "
            "For heavy 4K/10-bit footage, click '⚡ Smooth Proxy' on the preview toolbar for silky 720p playback."
        ),
        "tutorial.step2_title": "2. Timeline & Waveform Trimming",
        "tutorial.step2_body": (
            "Use the audio waveform and shortcuts [I] / [O] / [S] to trim or split segments non-destructively. "
            "Hold Ctrl + Wheel to zoom up to 20x, or drag segment edges directly to fine-tune cuts."
        ),
        "tutorial.step3_title": "3. Pick Target & AI Tracking",
        "tutorial.step3_body": (
            "Click 'Pick Target' to select your performer across 12 sampled angles with built-in Anti-LED guard. "
            "If an occlusion occurs later, jump to red markers and use 'Re-Lock Target Here' to repair smoothly."
        ),
        "tutorial.step4_title": "4. Framing & Stabilization",
        "tutorial.step4_body": (
            "Fine-tune tripod-style Stationary Lock, Vertical Lock, and Dynamic Auto Zoom in the Framing tab. "
            "Vertical 9:16 starts at 2K (1440×2560) by default for sharp YouTube Shorts and Instagram playback."
        ),
        "tutorial.step5_title": "5. Color Grading & Watermark",
        "tutorial.step5_body": (
            "Balance stage lighting with 7-Vector Color Slices, Rec.709 Skin Vectorscope, and .cube 3D LUTs. "
            "Switch to the Watermark tab to add PNG logos or custom imported fonts with drag placement."
        ),
        "tutorial.step6_title": "6. Smart Auto Export",
        "tutorial.step6_body": (
            "Smart Auto picks 2K H.264 for 8-bit videos (100% X/IG/YouTube compatible) and H.265 10-bit for 10-bit footage. "
            "Use one-click Social 2K presets and export either a merged video with transitions or split clips."
        ),
        # First-launch AI Model Downloader
        "model_setup.window_title": "First-Launch AI Model Setup",
        "model_setup.heading": "Download Required AI Models",
        "model_setup.desc": (
            "To keep the open-source release compliant and lightweight, {count} required AI model(s) "
            "(~{size_mb:.0f} MB total) are downloaded directly from their official upstream releases into:\n{target}"
        ),
        "model_setup.license_title": "InsightFace Model License Notice (Non-Commercial Research Only)",
        "model_setup.license_body": (
            "The InsightFace buffalo_l face recognition models (det_10g.onnx, w600k_r50.onnx) are provided by "
            "InsightFace strictly for non-commercial research purposes. They are not bundled with this app and are "
            "downloaded directly from the official InsightFace release upon your confirmation."
        ),
        "model_setup.license_accept": "I understand and agree to use the InsightFace models strictly for non-commercial research/personal purposes.",
        "model_setup.status_pending": "Pending",
        "model_setup.status_downloading": "Downloading...",
        "model_setup.status_done": "Installed",
        "model_setup.status_failed": "Failed",
        "model_setup.ready": "Ready to download from official upstream sources.",
        "model_setup.downloading": "Downloading model {idx}/{total}: {name}...",
        "model_setup.progress_mb": "Downloading {idx}/{total} · {dl_mb:.1f} / {tot_mb:.1f} MB ({pct}%)",
        "model_setup.progress_unknown": "Downloading {idx}/{total} · {dl_mb:.1f} MB...",
        "model_setup.cancelling": "Cancelling download...",
        "model_setup.cancelled": "Download cancelled. Temporary files were cleaned up.",
        "model_setup.failed": "Download failed. Check your connection and click Retry.",
        "model_setup.done": "All required AI models are ready!",
        "model_setup.btn_download": "Download Models",
        "model_setup.btn_retry": "Retry Download",
        "model_setup.btn_cancel": "Cancel",
        "model_setup.btn_skip": "Skip for Now",
        "model_setup.btn_close": "Continue",
        # v3.4.0 Menu Bar, Output Folder, Shortcuts & Update Checker
        "menu.file": "File",
        "menu.file.open_video": "Open Video...",
        "menu.file.save_preset": "Save Preset (.json)...",
        "menu.file.load_preset": "Load Preset (.json)...",
        "menu.file.export": "Export Video...",
        "menu.file.open_output_dir": "Open Last Output Folder",
        "menu.file.exit": "Exit",
        "menu.edit": "Edit",
        "menu.edit.undo": "Undo",
        "menu.edit.redo": "Redo",
        "menu.edit.trim_in": "Set Intro In Point",
        "menu.edit.trim_out": "Set Outro Out Point",
        "menu.edit.trim_split": "Split at Playhead",
        "menu.edit.trim_toggle": "Disable / Enable Current Segment",
        "menu.edit.trim_reset": "Reset to Full Video",
        "menu.edit.reset_color": "Reset Color Grading",
        "menu.view": "View",
        "menu.view.source_preview": "Source Full-Frame Preview",
        "menu.view.inspector": "Right Inspector Panel",
        "menu.view.scope": "Color Scopes (Histogram / Vectorscope)",
        "menu.view.tracking_overlay": "Tracking Status & Crop Overlay",
        "menu.view.thirds": "Rule of Thirds Grid",
        "menu.view.safe_zone": "Social Safe-Zone Guides",
        "menu.view.waveform": "Timeline Audio Waveform",
        "menu.view.zoom_reset": "Reset Preview Zoom (100%)",
        "menu.view.timeline_fit": "Fit Timeline to Full Video",
        "menu.view.language": "Language",
        "menu.tools": "Tools",
        "menu.tools.pick_target": "Pick Tracking Target...",
        "menu.tools.relock_here": "Re-Lock Target at Current Frame",
        "menu.tools.clear_exclusions": "Clear Session Exclusions ({n})",
        "menu.tools.auto_proxy": "Auto Background Proxy for Heavy Footage",
        "menu.tools.rebuild_seg_proxy": "Rebuild Proxy for Kept Segments",
        "menu.tools.audio_scrub": "Audio Scrubbing",
        "menu.tools.hdr_tonemap": "Auto HDR → SDR Tone-Mapping",
        "menu.tools.model_manager": "AI Model Setup & Download...",
        "menu.tools.model_manager_title": "AI Model Manager",
        "menu.tools.models_all_ready": "All required AI models are already installed and ready to use.",
        "menu.tools.open_presets_dir": "Open Presets Folder",
        "menu.help": "Help",
        "menu.help.tutorial": "Interactive Quick Tour",
        "menu.help.shortcuts": "Keyboard Shortcuts...",
        "menu.help.check_updates": "Check for Updates...",
        "menu.help.open_logs_dir": "Open Logs Folder",
        "menu.help.about": "About {app_name}",
        "top.open_output_folder": "Open Folder",
        "status.open_output_link": "Open Output Folder",
        "status.export_done_bar": "Export complete: {name}",
        "dialog.open_output_folder": "Open Output Folder",
        "toast.output_folder_missing": "Output location not found: {path}",
        "export.group_last_export": "Recent Export Completed",
        "export.open_output_folder_btn": "Reveal Exported File in Explorer",
        "shortcuts.title": "Keyboard Shortcuts",
        "shortcuts.subtitle": "Quick reference for playback, multi-segment trimming, view toggles, and workflow shortcuts. Single-key shortcuts pause automatically while typing in text fields.",
        "shortcuts.cat_playback": "Playback & Timeline Navigation",
        "shortcuts.cat_trim": "Multi-Segment Trimming",
        "shortcuts.cat_view": "Preview & View Toggles",
        "shortcuts.cat_workflow": "File, Tracking & Edit Workflow",
        "shortcuts.key_space": "Play / Pause preview",
        "shortcuts.key_step": "Step backward / forward 1 frame",
        "shortcuts.key_tl_zoom_in": "Zoom in timeline",
        "shortcuts.key_tl_zoom_out": "Zoom out timeline",
        "shortcuts.key_tl_reset": "Fit full video in timeline (100%)",
        "shortcuts.key_tl_wheel": "Zoom timeline toward cursor (1x–20x)",
        "shortcuts.key_tl_pan": "Pan zoomed timeline horizontally",
        "shortcuts.key_set_in": "Set kept start point at playhead",
        "shortcuts.key_set_out": "Set kept end point at playhead",
        "shortcuts.key_split": "Split segment at playhead",
        "shortcuts.key_toggle_seg": "Disable or enable current segment",
        "shortcuts.key_toggle_preview_mode": "Switch preview between Source and Output",
        "shortcuts.key_toggle_inspector": "Show / hide right inspector panel",
        "shortcuts.key_toggle_thirds": "Toggle Rule of Thirds composition grid",
        "shortcuts.key_preview_zoom_reset": "Reset preview zoom and pan to 100%",
        "shortcuts.key_shortcuts": "Open this keyboard shortcuts list",
        "shortcuts.key_open_video": "Open source video",
        "shortcuts.key_pick_target": "Open Pick Target dialog",
        "shortcuts.key_relock": "Re-Lock target at current frame",
        "shortcuts.key_undo": "Undo last edit (60-step history)",
        "shortcuts.key_redo": "Redo undone edit",
        "shortcuts.key_export": "Export fancam video",
        "shortcuts.key_exit": "Exit application",
        "update.dialog_title": "Software Update",
        "update.available_header": "New version v{latest} is available (current: v{current})",
        "update.notes_label": "Release Summary:",
        "update.notes_empty": "Visit GitHub Releases to read the full changelog.",
        "update.keep_models_note": "Update Tip: Download and extract the new portable package into a fresh folder, then copy your existing local models/ folder (and presets/ if customized) into the new folder so you do not need to re-download AI models.",
        "update.btn_skip": "Skip This Version",
        "update.btn_later": "Later",
        "update.btn_open_releases": "Open GitHub Releases",
        "update.status_checking": "Checking GitHub Releases for updates...",
        "update.badge_new": "⬆ v{ver}",
        "update.up_to_date_body": "You are already running the latest version (v{version}).",
        "update.check_failed_body": "Unable to check for updates right now.\n\nDetails: {err}",
        # v3.4.0 Phase 3: Project Save / Load (.afproj), Relink, Recent Projects & Dirty Guard
        "app.title_with_project": "{app_name} — {project} ({filename}, {w}x{h} @ {fps:.2f}fps)",
        "menu.file.open_project": "Open Project (.afproj)...",
        "menu.file.recent_projects": "Recent Projects",
        "menu.file.recent_empty": "(No Recent Projects)",
        "menu.file.recent_clear": "Clear Recent Projects",
        "menu.file.save_project": "Save Project",
        "menu.file.save_project_as": "Save Project As...",
        "shortcuts.key_open_project": "Open saved project (.afproj)",
        "shortcuts.key_save_project": "Save current project (.afproj)",
        "shortcuts.key_save_project_as": "Save current project to a new file",
        "dialog.open_project_title": "Open AutoFancam Project",
        "dialog.save_project_title": "Save AutoFancam Project",
        "dialog.project_filter": "AutoFancam Project (*.afproj);;All Files (*.*)",
        "dialog.project_save_error_title": "Project Save Failed",
        "dialog.project_save_error_body": "Could not save project file:\n{err}",
        "dialog.project_load_error_title": "Project Load Failed",
        "dialog.project_load_error_body": "Could not load project file:\n{err}",
        "dialog.project_missing_title": "Project File Not Found",
        "dialog.project_missing_body": "The project file no longer exists and will be removed from Recent Projects:\n{path}",
        "dialog.unsaved_title": "Unsaved Project Changes",
        "dialog.unsaved_body": "'{name}' has unsaved changes.\nWould you like to save your project before continuing?",
        "dialog.unsaved_save": "Save Project",
        "dialog.unsaved_discard": "Discard Changes",
        "dialog.unsaved_cancel": "Cancel",
        "dialog.relink_title": "Relink Source Video",
        "dialog.relink_body": "The original source video could not be found:\n{path}\n\nExpected: {w}x{h}, {dur:.1f}s.\nPlease locate the moved source video to continue.",
        "dialog.relink_locate": "Locate Video...",
        "dialog.relink_cancel": "Cancel",
        "dialog.relink_browse_title": "Select Source Video to Relink",
        "dialog.relink_mismatch_title": "Source Video Mismatch Warning",
        "dialog.relink_mismatch_body": "The selected video '{filename}' does not match this project's original video fingerprint.\n\nExpected: {exp_w}x{exp_h}, {exp_dur:.1f}s\nSelected: {act_w}x{act_h}, {act_dur:.1f}s\n\nLinking a different clip may misalign tracking coordinates and segments.",
        "dialog.relink_reselect": "Choose Another File",
        "dialog.relink_continue": "Continue Anyway",
        "toast.project_saved": "Project saved: {name}",
        "toast.project_loaded": "Project loaded: {name}",
        "toast.project_loaded_relinked": "Project loaded with relinked video: {name} (press Ctrl+S to save updated path)",
        "status.project_saved": "Saved project: {name}",
        "status.project_loaded": "Loaded project: {name}",
        # Phase 1–3 upgrades: segment-aware picking, '?' bidirectional Re-Lock, optional Face DB
        "top.pick_target_segments": "Pick Segment Target",
        "top.pick_target_segments_tip": "Sample and track strictly inside the {n} kept segment(s) ({dur:.1f}s total).",
        "menu.tools.pick_target_segments": "Pick Target in Kept Segments...",
        "menu.tools.face_library": "Face Library (Optional)...",
        "onboard.title_trimmed": "Trimmed to {n} kept segment(s) ({dur:.1f}s) — ready to pick your target:",
        "onboard.btn_pick_segments": "🎯 Pick Target in Kept Segments",
        "picker.step_title_segments": "Step 1: Select Target Inside Kept Segments ({n} segs · {dur:.1f}s)",
        "picker.step_sub_segments": "Keyframes below are sampled strictly within your trimmed keep ranges. Click 3–8 boxes across different angles, then click Start Auto-Tracking.",
        "picker.facedb_active": "Face DB Active: {name}",
        "picker.facedb_active_excl": "Face DB Active: {name} · {n} teammate(s) excluded",
        "picker.sel_facedb_zero": "Face DB ready ({name}) — start directly with 0 picks; picking more front/side/back keyframes improves back-view & occlusion stability",
        "picker.sel_facedb_boosted": "Face DB + {n} outfit sample(s) selected (ready to track)",
        "shortcuts.key_jump_question": "Jump to previous / next '?' uncertain marker",
        "toast.relock_bidirectional": "Bidirectional Re-Lock complete (back {bwd:.1f}s + forward {fwd:.1f}s, {warnings} '?' remaining).",
        "facedb.pill_off": "Face DB: Off ▾",
        "facedb.pill_active": "Face DB: {name} ▾",
        "facedb.pill_active_tip": "Active Face DB Referee: {label} ({n} same-group teammate(s) excluded via Impostor Margin).",
        "facedb.menu_off": "Off (Default Session Only)",
        "facedb.menu_empty_group": "(No members yet)",
        "facedb.menu_exclude_teammates": "Exclude same-group teammates (Impostor Margin)",
        "facedb.menu_manage": "Manage Face Library...",
        "facedb.dialog_title": "Offline Face Library (Optional)",
        "facedb.groups_members": "Groups & Members",
        "facedb.add_group": "+ Group",
        "facedb.add_member": "+ Member",
        "facedb.rename": "Rename",
        "facedb.delete": "Delete",
        "facedb.add_group_title": "New Group / Category",
        "facedb.add_group_prompt": "Enter group or category name:",
        "facedb.add_member_title": "New Member",
        "facedb.add_member_prompt": "Enter member name:",
        "facedb.rename_title": "Rename",
        "facedb.rename_prompt": "Enter new name:",
        "facedb.delete_title": "Confirm Delete",
        "facedb.delete_group_confirm": "Delete group '{name}' and all its members?",
        "facedb.delete_member_confirm": "Delete member '{name}' and all stored face embeddings?",
        "facedb.member_tree_row": "{name} ({n})",
        "facedb.no_member_selected": "No Member Selected",
        "facedb.select_or_create_hint": "Create a group & member on the left, then drop 3–10 clear solo photos here.",
        "facedb.member_sub": "{group}  ·  {n} face sample(s) registered",
        "facedb.drop_title": "Drop 3–10 Solo Reference Photos Here",
        "facedb.drop_sub": "Automatically extracts face embeddings & filters out no-face, multi-face group shots, or blurry photos.",
        "facedb.browse_photos": "Add Photos...",
        "facedb.browse_dialog_title": "Select Solo Reference Photos",
        "facedb.samples_header": "Registered Face Embeddings (No Original Photos Stored)",
        "facedb.sample_row": "Sample #{idx}  ·  Face {w}×{h}px  ·  det {det:.2f}  ·  sharpness {blur:.0f}",
        "facedb.remove_sample": "Remove",
        "facedb.clear_samples": "Clear All",
        "facedb.privacy_note": "Offline & isolated: stores only 512-D InsightFace embeddings + a tiny 128px avatar. Never mixes with session outfit/body Re-ID.",
        "facedb.use_member": "Use for Tracking",
        "facedb.close": "Close",
        "facedb.importing": "Extracting face embeddings from {n} photo(s)...",
        "facedb.importing_file": "Processing ({done}/{total}): {name}",
        "facedb.import_summary_ok": "Added {ok} face sample(s) cleanly.",
        "facedb.import_summary_skipped": "Added {ok} sample(s); filtered out {skip} ({details}).",
        "facedb.import_failed": "Photo import failed: {err}",
        "facedb.reason_no_face": "No face",
        "facedb.reason_multi_face": "Multiple faces",
        "facedb.reason_too_small": "Too small",
        "facedb.reason_too_blurry": "Too blurry",
        "facedb.reason_mismatch": "Different person",
        "facedb.reason_read_error": "Unreadable file",
    },
    LANG_ZH_TW: {
        # Main window & Top bar
        "app.title_with_video": "{app_name} — {filename} ({w}x{h} @ {fps:.2f}fps)",
        "top.open_video": "開啟影片",
        "top.pick_target": "選取目標",
        "top.aspect": "比例:",
        "top.res": "解析度:",
        "top.custom": "自訂",
        "top.save_preset": "儲存預設",
        "top.load_preset": "載入預設",
        "top.undo": "復原",
        "top.redo": "重做",
        "preview.audio_mute": "靜音",
        "preview.audio_unmute": "解除靜音",
        "preview.audio_none": "原片無音軌",
        "top.about": "關於",
        "top.tutorial": "教學",
        "top.language": "語言:",
        "top.cancel": "取消",
        "top.export": "匯出影片",
        "status.mode": "運算模式: {mode}",
        "status.ready": "就緒 — 點擊「開啟影片」或拖放影片檔開始製作直拍。",
        "status.starting_export": "正在啟動匯出...",
        "status.cancelling": "正在取消...",
        "status.export_progress": "{pct}% | {fps:.1f} fps | 剩餘 {m:02d}:{s:02d}",
        "dialog.open_video_title": "開啟原始影片",
        "dialog.video_filter": "影片檔案 (*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;所有檔案 (*.*)",
        "dialog.file_not_found_title": "找不到檔案",
        "dialog.file_not_found_body": "影片檔案不存在：\n{path}",
        "dialog.video_open_error_title": "影片開啟失敗",
        "dialog.video_open_error_body": "無法讀取影片資訊：\n{err}",
        "dialog.frame_read_error_title": "影格讀取失敗",
        "dialog.frame_read_error_body": "無法讀取該時間點的原始解析度影格以進行重鎖。",
        "dialog.save_preset_title": "儲存 Studio 預設檔",
        "dialog.load_preset_title": "載入 Studio 預設檔",
        "dialog.preset_filter": "JSON 預設檔 (*.json)",
        "dialog.preset_load_error_title": "預設檔載入失敗",
        "dialog.about_title": "關於 {app_name}",
        "dialog.about_body": (
            "<b>{app_name} v{version}</b><br><br>"
            "AI 雙鎖定直拍構圖、專業調色與高畫質匯出工作站。<br><br>"
            "<b>創作人：</b> X（Twitter）<a href=\"https://x.com/maplensakura\" style=\"color:#60A5FA;\">@maplensakura</a><br>"
            "<b>GitHub：</b> <a href=\"https://github.com/maplensakura/AutoFancamStudio\" style=\"color:#60A5FA;\">github.com/maplensakura/AutoFancamStudio</a><br>"
            "<b>贊助支持：</b> <a href=\"https://buymeacoffee.com/maplensakura\" style=\"color:#FBBF24;\">Buy Me a Coffee</a> &nbsp;·&nbsp; <b>授權：</b> GNU AGPL-3.0<br><br>"
            "<b>硬體加速模式：</b> {mode}<br>"
            "<b>FFmpeg：</b> {ffmpeg}<br>"
            "<b>FFprobe：</b> {ffprobe}<br>"
            "<b>預設檔資料夾：</b> {presets}<br>"
            "<b>診斷日誌：</b> {log}"
        ),
        "dialog.not_found": "未偵測到",
        "dialog.export_title": "匯出直拍影片",
        "dialog.mov_filter": "MOV 影片 (*.mov)",
        "dialog.mp4_filter": "MP4 影片 (*.mp4)",
        "dialog.export_complete_title": "匯出完成",
        "dialog.export_complete_body": (
            "已儲存：{path}\n"
            "編碼器：{encoder}  |  {w}x{h} @ {fps:.2f}fps\n"
            "總影格：{frames}  |  音訊：{audio}  |  耗時：{elapsed:.1f}秒"
        ),
        "dialog.export_error_title": "匯出錯誤",
        "toast.preset_saved": "已儲存預設：{name}",
        "toast.export_cancelled": "已取消匯出。",
        # Inspector tabs
        "tab.trim": "剪輯",
        "tab.framing": "構圖與穩定",
        # Onboarding & multi-segment trim (v3.3-A)
        "onboard.title": "已載入影片！請選擇開始方式：",
        "onboard.btn_trim": "✂️ 先剪輯片段",
        "onboard.btn_direct_pick": "🎯 直接全片選取目標",
        "timeline.set_in": "起點 [I]",
        "timeline.zoom_out": "-",
        "timeline.zoom_in": "+",
        "timeline.zoom_reset": "{pct}%",
        "timeline.set_out": "終點 [O]",
        "timeline.split": "切開 [S]",
        "timeline.disable_seg": "停用此段",
        "timeline.enable_seg": "啟用此段",
        "trim.group_summary": "保留區段摘要",
        "trim.no_video": "請先載入影片以開始剪輯片段。",
        "trim.summary_text": "保留 {en} / {tot} 段 · 有效時長 {eff} / 原片 {full}",
        "trim.shortcut_hint": "快捷鍵：[I] 起點 · [O] 終點 · [S] 切開 · [Del] 停用／啟用段（輸入文字時自動停用防誤觸）。",
        "trim.untracked_warn": "提示：有已啟用區段未經追蹤，如需自動構圖請按下方重新選取目標並追蹤。",
        "trim.group_segments": "段落列表與標籤命名",
        "trim.label_placeholder": "短標籤（例如 intro、chorus、ending_fairy）",
        "trim.seg_start_short": "起",
        "trim.seg_end_short": "止",
        "trim.preview_head_short": "▶ 頭",
        "trim.preview_tail_short": "▶ 尾",
        "trim.group_transition": "段落過渡效果",
        "trim.trans_hard_cut": "硬切（Hard Cut，含 20ms 防爆音）",
        "trim.trans_cross_dissolve": "疊化（Cross Dissolve）",
        "trim.trans_dip_black": "黑場淡入淡出（Dip to Black）",
        "trim.trans_dip_white": "閃白轉場（Dip to White / Flash）",
        "trim.trans_duration": "過渡時長",
        "trim.group_master_fade": "片頭淡入與片尾淡出",
        "trim.intro_fade": "片頭淡入",
        "trim.outro_fade": "片尾淡出",
        "trim.master_fade_hint": "將畫面、浮水印與音訊一併從純黑淡入或淡出（獨立於段落間轉場）。",
        "trim.trans_single_hint": "保留 2 段以上時可設定「合併輸出」段落過渡效果。",
        "trim.trans_multi_hint": "於預覽播放與合併輸出即時套用於相鄰啟用段之間（先調色後轉場，浮水印常駐不閃爍）。",
        "trim.reset_full": "重設為完整影片",
        "trim.next_track": "下一步：選取目標並追蹤 →",
        "trim.smart_cut_group": "智能剪輯建議（Smart Cut）",
        "trim.smart_cut_min_gap": "長離場門檻",
        "trim.smart_cut_min_clip": "最短有效片段",
        "trim.smart_cut_padding": "前後自然緩衝 (±)",
        "trim.smart_cut_apply": "套用建議至時間軸",
        "trim.smart_cut_summary": "偵測到 {gaps} 段長離場共 {missing}，建議拆分為 {keep} 段。",
        "trim.smart_cut_none": "目前門檻下未發現長時間離場段落。",
        "toast.smart_cut_detected": "偵測到 {gaps} 段長離場共 {missing}，可到「剪輯」分頁套用建議（{keep} 段）。",
        "toast.smart_cut_applied": "已套用智能剪輯建議（共 {n} 段），可按 Ctrl+Z 還原。",
        "toast.relock_done": "已完成目標重鎖並重跑追蹤（剩餘 {warnings} 處警示）。",
        "toast.relock_cancelled": "已取消重鎖追蹤。",
        "status.relocking": "正在重鎖並重新追蹤...",
        "status.relock_progress": "重鎖追蹤 {pct}%  {fps:.0f}fps  ETA {m:02d}:{s:02d}",
        "dialog.relock_error_title": "重鎖追蹤失敗",
        "trim.retrack": "重新選取目標並追蹤",
        "picker.keep_ranges_only": "僅針對已啟用區段抽樣與追蹤（{n} 段，共 {dur:.1f}s）",
        "toast.trim_mode_ready": "已進入剪輯模式：使用 I / O / S / Del 設定保留區段後，再按「下一步」追蹤。",
        "toast.trim_keep_one": "至少需保留 1 個啟用區段。",
        "toast.trim_delete_keep_one": "無法刪除：至少須保留 1 個啟用段落。",
        "toast.trim_too_short": "播放頭距離段界線太近（最短需 0.10s）。",
        "tab.color": "調色",
        "tab.watermark": "浮水印",
        "tab.export": "匯出設定",
        "slider.double_click_reset": "雙擊參數名稱可重設為預設值",
        # Framing tab
        "framing.group_reframe": "構圖與裁切",
        "framing.group_custom_res": "自訂輸出比例 / 解析度（自動偶數 Mod-2）",
        "framing.custom_width": "寬:",
        "framing.custom_height": "高:",
        "framing.custom_ratio_label": "目前比例：{ratio}（單數自動進位偶數）",
        "framing.custom_ratio_calc": "比例:",
        "framing.custom_apply_ratio": "按比例套用",
        "framing.custom_swap_wh": "橫直互換 ⇄",
        "framing.custom_match_source": "對齊原片解析度",
        "framing.zoom": "縮放倍率 (Zoom)",
        "framing.rotation": "畫面旋轉 (Rotation)",
        "framing.headroom_y": "垂直偏移 / 頭部位置",
        "framing.vertical_dir_hint": "▼ 更多留白 (-%)  ｜  ▲ 拉高頭部 (+%)",
        "framing.vertical_clamp_zoom1": "1.0x 時無垂直移動空間，請略為加大 Zoom 以再拉高頭部。",
        "framing.vertical_clamp_bottom": "已達原片底部邊界，請略為加大 Zoom 以再拉高頭部。",
        "framing.vertical_clamp_top": "已達原片頂部邊界，請略為加大 Zoom 以再壓低頭部。",
        "framing.headroom_x": "水平偏移",
        "framing.group_smoothing": "運鏡平滑 (One-Euro + 微死區)",
        "framing.smooth_cutoff": "平滑度 (截止頻率 Hz)",
        "framing.micro_deadzone": "One-Euro 微死區 (%)",
        "framing.group_lock": "定點鎖定與 Y 軸阻尼",
        "framing.stationary_lock": "定點鎖定 (Stationary Lock / 腳架防晃模式)",
        "framing.lock_deadzone": "鎖定死區寬度 (% 裁切寬度)",
        "framing.zone_tight": "緊密 Tight",
        "framing.zone_normal": "標準 Normal",
        "framing.zone_tripod": "腳架 Tripod",
        "framing.deadzone_tag": "目前區間：{zone} ({pct:.1f}%)  [{tight} 4–8% · {normal} 9–13% · {tripod} 14–20%]",
        "framing.anchor_mode": "鎖定錨點模式:",
        "framing.anchor_smart_core": "智慧軀幹核心 (Smart Core 抗揮手晃動)",
        "framing.anchor_bbox_center": "標準人物框中心 (Standard BBox)",
        "framing.vertical_lock": "垂直鎖定 / 重度 Y 軸阻尼 (防跳動上下震盪)",
        "framing.vlock_hint": "垂直高度沿用上方「垂直偏移 / 頭部位置」（預設 0% ≈ 頭頂留白 10%）。",
        "framing.vertical_stabilize": "直片防手震模式（9:16 手持消震）",
        "framing.vstab_hint_active": "雙軸臉部／軀幹核心防手震啟用中（目前縮放 {zoom:.2f}×；建議 1.15×–1.20×，保證零黑邊）。",
        "framing.vstab_hint_low_zoom": "目前縮放 {zoom:.2f}× 防震餘量偏低，建議調高至 1.15×–1.20× 以獲得最佳消震效果。",
        "framing.vstab_hint_detected": "偵測到直式影片，可勾選上方「直片防手震模式」消除手持高倍微震。",
        "framing.reset": "重設構圖與穩定",
        # Color tab
        "color.wb_eyedropper": "白平衡滴管（點選畫面中白色／中性灰）",
        "color.group_wb": "白平衡 (White Balance)",
        "color.temp": "色溫 (Temperature)",
        "color.tint": "色調 (Tint)",
        "color.group_tone": "影調與色彩",
        "color.exposure": "曝光 (EV)",
        "color.contrast": "對比度 (Contrast)",
        "color.highlights": "亮部 (Highlights)",
        "color.shadows": "陰影 (Shadows)",
        "color.saturation": "飽和度 (Saturation)",
        "color.vibrance": "自然飽和度 (Vibrance)",
        "color.reset": "重設調色",
        "color.histogram_empty": "直方圖 (RGB / 亮度)",
        "color.wb_short": "白平衡",
        "color.compare_short": "前後對比",
        "color.reset_short": "重設",
        "color.sub_basic": "Basic 基礎",
        "color.sub_slice": "Color Slice",
        "color.sub_lut": "3D LUT",
        "color.whites": "白色 (Whites)",
        "color.blacks": "黑色 (Blacks)",
        "color.group_slices": "7 向量分色微調 (Color Slice)",
        "color.slice_red": "紅",
        "color.slice_yellow": "黃",
        "color.slice_green": "綠",
        "color.slice_cyan": "青",
        "color.slice_blue": "藍",
        "color.slice_magenta": "洋紅",
        "color.slice_skin": "膚色 Skin",
        "color.slice_editing": "正在微調：{name}",
        "color.slice_hue": "色相偏移 (Hue)",
        "color.slice_sat": "飽和度 (Sat)",
        "color.slice_lum": "密度 / 亮度 (Density)",
        "color.reset_slice": "重設此色",
        "color.reset_all_slices": "重設全部分色",
        "color.group_lut": "3D LUT (.cube)",
        "color.lut_load": "載入 .cube LUT...",
        "color.lut_clear": "清除",
        "color.lut_none": "尚未載入 .cube LUT",
        "color.lut_loaded": "{name}（{size}×{size}×{size}）",
        "color.lut_missing": "找不到 LUT 檔案：{name}",
        "color.lut_intensity": "LUT 強度 (Intensity)",
        "color.lut_hint": "支援標準 17³/33³/65³ Adobe .cube 3D LUT（含 DOMAIN_MIN/MAX）。",
        "color.dialog_lut_title": "載入 3D .cube LUT",
        "color.dialog_lut_filter": "Cube 3D LUT (*.cube);;所有檔案 (*.*)",
        "color.lut_error_title": "LUT 載入失敗",
        "color.lut_error_body": "無法解析 .cube LUT 檔案：\n{err}",
        "color.scope_histogram": "直方圖",
        "color.scope_vectorscope": "矢量示波器",
        "color.vectorscope_empty": "矢量示波器 (Rec.709)",
        "color.skin_roi_btn": "🎯 膚色局部",
        "color.skin_roi_clear": "×",
        "color.skin_roi_badge": "局部 ROI",
        "color.profile_placeholder": "調色預設集...",
        "color.profile_save": "儲存",
        "color.profile_delete": "刪除",
        "color.profile_save_title": "儲存調色預設集",
        "color.profile_save_prompt": "輸入預設集名稱（將儲存至 presets/color/*.json）：",
        "color.profile_overwrite_title": "覆蓋調色預設集",
        "color.profile_overwrite_body": "調色預設集「{name}」已存在，是否確定覆蓋？",
        "color.profile_delete_title": "刪除調色預設集",
        "color.profile_delete_body": "確定要刪除調色預設集「{name}」嗎？",
        "color.profile_error_title": "調色預設集錯誤",
        "color.profile_saved_toast": "已儲存調色預設集：{name}",
        "color.profile_applied_toast": "已套用調色預設集：{name}",
        "color.profile_deleted_toast": "已刪除調色預設集：{name}",
        # Watermark tab
        "wm.enable": "啟用浮水印疊加",
        "wm.group_logo": "PNG Logo（支援透明底）",
        "wm.load_png": "載入 PNG Logo...",
        "wm.clear": "清除",
        "wm.no_png": "尚未載入 PNG",
        "wm.logo_scale": "Logo 縮放大小",
        "wm.group_text": "自訂文字浮水印",
        "wm.text_placeholder": "例如：@SakuraFancam",
        "wm.text_color": "文字顏色",
        "wm.drop_shadow": "文字陰影",
        "wm.text_size": "文字大小",
        "wm.group_pos": "透明度與快速定位",
        "wm.opacity": "不透明度",
        "wm.pos_top_left": "左上",
        "wm.pos_top_right": "右上",
        "wm.pos_bottom_left": "左下",
        "wm.pos_bottom_right": "右下",
        "wm.pos_label_corner": "位置：{pos}（可於預覽畫面自由拖曳）",
        "wm.pos_label_custom": "位置：自訂 ({x:.2f}, {y:.2f})",
        "wm.dialog_png_title": "選擇浮水印 PNG 圖檔",
        "wm.dialog_png_filter": "PNG 圖片 (*.png);;所有圖片 (*.png *.webp)",
        "wm.dialog_color_title": "選擇浮水印文字顏色",
        # Export tab
        "export.group_smart_rec": "原片分析與智慧推薦",
        "export.rec_no_video": "載入影片後將自動分析解析度、位元深度與碼率。",
        "export.rec_source_line": "原片：{w}×{h} @ {fps:.2f}fps · {bits} · {codec} · {br}（有效裁切 {crop_w}×{crop_h}）",
        "export.rec_summary_line": "推薦：{out_w}×{out_h} · {codec} · {rc}\n原因：{res_reason}；{codec_reason}；{rc_reason}",
        "export.rec_status_active": "● 套用智慧推薦中",
        "export.rec_status_custom": "● 自訂設定中（不會自動覆寫）",
        "export.rec_auto_apply": "載入影片時自動套用推薦方案",
        "export.rec_reapply": "重新套用推薦方案",
        "export.rec_reason_res_4k_vertical": "原生 4K 直片輸出最高畫質",
        "export.rec_reason_res_4k_crop": "2K QHD（1440×2560）避免 YouTube / Shorts 降檔 1080p，同時兼顧 IG 2K 清晰度",
        "export.rec_reason_res_1080p": "最適合 1080p/1440p 有效裁切區域",
        "export.rec_reason_res_720p": "配合 ≤720p 原片避免無意義放大及檔案膨脹",
        "export.rec_reason_res_matched": "按目標長寬比有效裁切匹配",
        "export.rec_reason_res_custom": "保留自訂偶數寬高（按像素量推薦碼率）",
        "export.rec_reason_codec_h264_nvenc": "8-bit 原片採用 H.264 NVENC，確保 X / IG / TikTok / YouTube 100% 順利上載",
        "export.rec_reason_codec_h264_cpu": "8-bit 原片採用 H.264 CPU，確保 X / IG / TikTok / YouTube 100% 順利上載",
        "export.rec_reason_codec_hevc10_nvenc": "10-bit 原片採用 H.265 10-bit NVENC，保留燈光漸層不現色帶",
        "export.rec_reason_codec_hevc10_cpu": "10-bit 原片採用 H.265 10-bit CPU，保留燈光漸層不現色帶",
        "export.rec_reason_rc_auto_match_cap": "碼率上限為原片 1.25×，避免檔案膨脹",
        "export.rec_reason_rc_cq_master": "原片碼率充裕，採用近母帶級 CQ",
        "export.rec_reason_rc_cq_high": "配合原片碼率採用均衡高畫質 CQ",
        "export.group_quick": "一鍵匯出預設 (Export Presets)",
        "export.preset_social_2k": "社群通用 2K (X / IG / YouTube · H.264 1440p)",
        "export.preset_youtube_4k60_master": "YouTube 4K60 母帶級 (H.265 10-bit · CQ 16)",
        "export.preset_social_media": "短影音輕量 1080p (H.264 1080p · 25M)",
        "export.preset_editing_mezzanine": "剪輯後期中間檔 (ProRes 422 LT · MOV)",
        "export.group_codec": "編碼器與封裝格式 (Codec)",
        "export.probing_hw": "正在探測硬體編碼器能力...",
        "export.group_rc": "碼率與畫質控制",
        "export.mezzanine_note": "ProRes / DNxHR 屬於專業剪輯中間格式，碼率會依所選檔位、解析度與幀率自動決定。",
        "export.rc_auto_match": "自動對齊原始影片 (Auto-Match Source)",
        "export.rc_custom_vbr": "自訂目標碼率 (Custom VBR)",
        "export.rc_constant_quality": "恆定畫質模式 (CQ / CRF)",
        "export.am_smart_crop": "智慧裁切比例縮放 (Smart Crop-Scaled)",
        "export.am_match_source": "完全比照原始碼率 (100%)",
        "export.am_load_video": "載入影片後即可檢視來源碼率。",
        "export.target_bitrate": "目標碼率",
        "export.vbr_detail": "VBR：目標 {target:.0f}M · 峰值上限 {maxr:.1f}M · 緩衝 {buf:.0f}M",
        "export.cq_near_lossless": "近乎無損 (15)",
        "export.cq_high": "高畫質 (18)",
        "export.cq_balanced": "均衡體積 (22)",
        "export.cq_custom": "自訂數值",
        "export.cq_value_label": "CQ / CRF 數值:",
        "export.cq_note": "NVENC 採用 -rc vbr -cq Q -b:v 0（不限峰值）。數值越小畫質越高、檔案越大。",
        "export.group_fidelity": "色彩中繼資料與音訊",
        "export.preserve_color": "保留原始色彩中繼資料 (Color Metadata)",
        "export.color_meta_default": "色彩：預設 Rec.709（載入影片以自動偵測）",
        "export.color_meta_detected": "已偵測：{cs} / {trc} / {prim} / {rng}",
        "export.copy_audio": "無損音訊直通 (Audio Passthrough, -c:a copy)",
        "export.audio_none_loaded": "音訊：尚未載入影片",
        "export.audio_no_stream": "音訊：來源影片不含音軌",
        "export.audio_disabled": "音訊：已停用（僅匯出畫面）",
        "export.audio_copy_ok": "音訊：{codec} -> 無損串流複製 (-c:a copy) 至 {ext}",
        "export.audio_fallback": "音訊：{codec} 與 {ext} 不相容 -> 自動轉碼 AAC 320k",
        "export.audio_edited_aac": "音訊：已啟用剪輯／轉場平滑 -> 重編碼 AAC 320k（.mp4）",
        "export.audio_edited_pcm": "音訊：已啟用剪輯／轉場平滑 -> 重編碼 PCM 24-bit（.mov）",
        "export.group_mode": "多段匯出模式",
        "export.mode_merge": "合併為單一影片 (Merge)",
        "export.mode_batch": "逐段獨立批次輸出 (Batch Split)",
        "export.mode_merge_summary": "保留 {n} 段 · {trans}（{dur:.2f}s）· 預計總長 {eff:.1f}s",
        "export.mode_merge_single_summary": "已裁剪 1 段 · 預計輸出 {eff:.1f}s",
        "export.mode_batch_summary": "逐段獨立輸出 {n} 個檔案 · 合計 {eff:.1f}s",
        "export.filename_preview_label": "輸出檔名預覽：",
        "export.filename_preview_more": "...（另有 {n} 個檔案）",
        "status.batch_export_progress": "段 {idx}/{tot} · {pct}% | {fps:.1f} fps | 剩餘 {m:02d}:{s:02d}",
        "dialog.batch_export_dir_title": "選擇批次分段匯出資料夾",
        "dialog.batch_export_complete_title": "批次匯出完成",
        "dialog.batch_export_complete_body": (
            "已成功匯出 {count} 段獨立影片至：\n{dir}\n\n"
            "編碼器：{encoder} | 音訊：{audio}\n"
            "總耗時：{elapsed:.1f} 秒\n\n輸出檔案：\n{files}"
        ),
        "export.group_est": "預估輸出資訊",
        "export.est_output": "輸出格式：{fmt} · {w}×{h} @ {fps:.2f}fps",
        "export.est_bitrate": "預估碼率：{prefix}{mbps:.1f} Mbps（視訊）",
        "export.est_filesize_dur": "預估檔案大小：{prefix}{size}（{dur:.1f} 秒）",
        "export.est_filesize_none": "預估檔案大小：--（載入影片後計算）",
        "export.hw_av1_nvenc": "已確認本機支援硬體 AV1 NVENC 加速。",
        "export.hw_av1_cpu": "AV1 預設使用 CPU libsvtav1（此顯示卡不支援硬體 AV1 NVENC）。",
        "export.hw_hevc10_probe": "10-bit main10：優先使用 hevc_nvenc (p010le)，不支援時自動回退 libx265。",
        "export.hw_hevc10_nvenc": "使用中編碼器：hevc_nvenc（GPU 10-bit 硬體加速，main10 / p010le）。",
        "export.hw_hevc10_cpu": "使用中編碼器：CPU libx265（10-bit main10 / yuv420p10le）。",
        "export.hw_hevc8_probe": "8-bit HEVC：優先使用 hevc_nvenc，不支援時回退 libx265。",
        "export.hw_hevc8_nvenc": "使用中編碼器：hevc_nvenc（GPU 硬體加速）。",
        "export.hw_hevc8_cpu": "使用中編碼器：CPU libx265。",
        "export.hw_h264_probe": "8-bit H.264：優先使用 h264_nvenc，不支援時回退 libx264。",
        "export.hw_h264_nvenc": "使用中編碼器：h264_nvenc（GPU 硬體加速）。",
        "export.hw_h264_cpu": "使用中編碼器：CPU libx264。",
        "export.hw_prores": "使用中編碼器：prores_ks（CPU，10-bit 4:2:2 MOV）。",
        "export.hw_dnxhr": "使用中編碼器：dnxhd / DNxHR（CPU，{pix} MOV）。",
        # Timeline bar
        "timeline.prev_frame": "< 上一格",
        "timeline.play": "播放",
        "timeline.pause": "暫停",
        "timeline.next_frame": "下一格 >",
        "timeline.timecode": "{cur} / {tot}  |  第 {f_cur} / {f_tot} 格",
        "timeline.issues_zero": "紅位待檢: 0",
        "timeline.red_markers": "紅位待檢: {n}",
        "timeline.issues_split": "紅位待檢: {red} · 短暫提示: {yellow}",
        "timeline.prev_issue": "上一個 ?",
        "timeline.next_issue": "下一個 ?",
        "timeline.relock": "在此格重鎖目標",
        "timeline.warn_guidance": "提示：點擊時間軸「?」標記（或 Alt+左/右）可快速定位低信心段並執行雙向局部重連；綠條代表高信心鎖定。",
        # Target Picker dialog
        "picker.window_title": "多影格目標選取與 AI 自動追蹤",
        "picker.step_title": "步驟 1：跨多角度點選目標人物",
        "picker.step_sub": (
            "請在 4～8 張不同角度（正面、側面、背面）的關鍵影格中點選目標人物。"
            "同張畫面中其他未重疊的人物會自動納入負樣本，防止追蹤跳錯人。"
        ),
        "picker.keyframes": "抽樣張數:",
        "picker.resample": "重新抽樣",
        "picker.stride": "偵測間隔:",
        "picker.stride_auto": "自動 (Auto)",
        "picker.stride_1": "1 (逐格偵測)",
        "picker.stride_n": "{n} ({n} 倍速)",
        "picker.face": "人臉辨識:",
        "picker.face_auto": "自動 (CUDA->CPU)",
        "picker.face_cuda": "僅 CUDA",
        "picker.face_cpu": "僅 CPU",
        "picker.face_off": "關閉 (僅用人體 Re-ID)",
        "picker.selected_badge": "已選取",
        "picker.sel_zero": "已選取：0 張樣本（建議點選 4～8 張）",
        "picker.sel_few": "已選取：{n} 張樣本（建議再多選 {need}+ 個角度）",
        "picker.sel_ready": "已選取：{n} 張樣本（可開始追蹤）",
        "picker.clear": "清除選取",
        "picker.ready": "就緒",
        "picker.cancel": "取消",
        "picker.start": "開始 AI 自動追蹤",
        "picker.extracting": "正在抽取關鍵影格...",
        "picker.extracted": "已抽取 {n} 張關鍵影格（{w}x{h} @ {fps:.1f}fps）",
        "picker.extract_failed": "抽樣失敗",
        "picker.extract_error_title": "關鍵影格抽取錯誤",
        "picker.init_trackers": "正在初始化 AI 追蹤模型...",
        "picker.track_progress": "{done}/{total} ({pct}%) | {fps:.1f} fps | 剩餘 {m:02d}:{s:02d}",
        "picker.track_done": "追蹤完成（共 {frames} 格，{warnings} 處警示）",
        "picker.track_cancelled": "已取消追蹤",
        "picker.track_failed": "追蹤失敗",
        "picker.track_error_title": "AI 追蹤錯誤",
        "picker.cancelling": "正在取消追蹤...",
        "picker.tile_refreshing": "正在重新抽取第 #{idx} 格（約 {ts:.2f}s）...",
        "picker.tile_refreshed": "已更新第 #{idx} 格 → {ts:.2f}s（{delta:+.1f}s）",
        "picker.tile_refresh_failed": "第 #{idx} 格重新抽幀失敗：{err}",
        # Preview canvas
        "preview.placeholder": "拖放影片至此，或點擊「開啟影片」開始",
        "preview.thirds": "三分線",
        "preview.safe_zone": "安全框",
        "preview.eyedropper": "白平衡滴管",
        "preview.wb_patch_3": "3×3",
        "preview.wb_patch_5": "5×5",
        "preview.compare": "前後對比（按住）",
        "preview.original_badge": "原圖",
        "preview.status_locked": "LOCKED",
        "preview.status_following": "FOLLOWING",
        "preview.status_lost": "LOST",
        "preview.no_video": "未載入影片",
        "preview.zoom_reset": "{pct}%",
        "preview.wb_hover_hud": "WB {sz}×{sz}  R:{r:.0f} G:{g:.0f} B:{b:.0f}",
        "preview.proxy_build": "⚡ 建立流暢預覽",
        "preview.proxy_building": "⏳ 代理 {pct}% (取消)",
        "preview.proxy_ready": "⚡ 代理預覽中",
        "preview.proxy_ready_segments": "⚡ 代理（保留段）",
        "preview.proxy_rebuild_segments": "僅為保留段落重建代理",
        "preview.audio_scrub": "🎧",
        "preview.proxy_off": "代理已停用",
        "preview.hdr_sdr_on": "HDR → SDR",
        "preview.hdr_sdr_off": "HDR 原始",
        "preview.auto_proxy_action": "重型 4K / HDR 影片自動於背景建立代理",
        "preview.mode_source": "原片",
        "preview.mode_output": "成片",
        "timeline.play_loading": "載入中...",
        "toast.proxy_ready": "720p 短 GOP 預覽代理檔已就緒！播放與拖曳時間軸自動使用代理檔，停定放大、吸色與最終匯出依然 100% 使用原片。",
        "toast.proxy_cancelled": "已取消建立預覽代理檔。",
        "toast.proxy_failed": "建立預覽代理檔失敗：{err}",
        "toast.auto_proxy_enabled": "已開啟重型 4K / HDR 影片背景自動建立代理。",
        "toast.proxy_ready_segments": "保留段落 720p 流暢代理已就緒。",
        "toast.audio_scrub_enabled": "已開啟拖軸聽聲預覽。",
        "toast.audio_scrub_disabled": "已關閉拖軸聽聲預覽。",
        "toast.auto_proxy_disabled": "已關閉背景自動建立代理（可隨時手動點按建立流暢預覽）。",
        "toast.hdr_sdr_toggled_on": "已開啟 HDR → SDR（BT.709）色調映射（同步套用於預覽與匯出）。",
        "toast.hdr_sdr_toggled_off": "已停用 HDR → SDR 色調映射（顯示原始 HDR 數值）。",
        "wm.font_label": "字型:",
        "wm.font_default": "(系統預設字型)",
        "wm.import_font": "匯入字型...",
        "wm.dialog_font_title": "匯入自訂字型",
        "wm.dialog_font_filter": "字型檔案 (*.ttf *.otf *.ttc);;所有檔案 (*.*)",
        "wm.font_error_title": "字型匯入錯誤",
        "wm.font_error_body": "無法讀取所選字型檔案：\n{err}",
        "wm.align_center_x": "水平置中",
        "wm.align_bottom_center": "底部置中",
        "wm.pos_x": "X:",
        "wm.pos_y": "Y:",
        "framing.group_auto_zoom": "動態自動縮放 (Auto Zoom)",
        "framing.auto_zoom": "啟用 Auto Zoom（防拉風箱）",
        "framing.auto_zoom_target": "目標人物高度佔比",
        "framing.auto_zoom_max": "最大自動縮放上限",
        "framing.auto_zoom_deadzone": "防呼吸高度死區",
        "framing.auto_zoom_damping": "縮放阻尼平滑度",
        # Re-Lock dialog
        "relock.window_title": "快速重鎖目標 — 第 #{frame} 格 ({pts:.2f}s)",
        "relock.info": (
            "請在第 #{frame} 格 ({pts:.2f}s) 上點選正確的目標人物框，"
            "或直接點擊任意位置手動指定中心點；前後影格將自動平滑銜接修復。"
        ),
        "relock.detecting": "正在偵測原始影格中的人物...",
        "relock.yolo_unavailable": "YOLO 偵測暫不可用（仍可直接手動點擊畫面）：{err}",
        "relock.detected": "已偵測到 {n} 位人物 — 請點擊人物框或任意位置。",
        "relock.click_first": "請先在畫面上點擊目標位置。",
        "relock.cancel": "取消",
        "relock.mode_forward": "強制重追蹤至段落結尾",
        "relock.ctx_exclude_person": "排除人物 [{id}]（這不是目標）",
        "relock.clear_exclusions": "清除排斥 ({n})",
        "relock.apply": "套用重鎖修復",
        "status.excluding": "正在排斥錯鎖人物並重新尋回目標...",
        "toast.relock_converged": "重鎖已自動匯合（僅重跑 {tracked:.1f}s，節省 {saved:.1f}s；剩餘 {warnings} 處紅位）。",
        "toast.exclude_done": "已排斥錯鎖人物（本次會話共 {count} 筆排斥）並完成局部重追蹤。",
        "toast.exclude_done_converged": "已排斥錯鎖人物（共 {count} 筆排斥），於 {tracked:.1f}s 自動匯合。",
        "toast.exclude_cleared": "已清除 {n} 筆本次會話排斥記錄。",
        # Spotlight Guided Tour
        "tutorial.step_counter": "{cur} / {total}",
        "tutorial.btn_prev": "上一步",
        "tutorial.btn_next": "下一步",
        "tutorial.btn_done": "完成",
        "tutorial.btn_skip": "跳過",
        "tutorial.step1_title": "1. 開啟影片",
        "tutorial.step1_body": (
            "點擊「開啟影片」或直接拖放現場直拍檔案即可開始。"
            "處理高碼率 4K／10-bit 素材時，可於預覽列開啟「⚡ 流暢代理」生成 720p 絲滑預覽。"
        ),
        "tutorial.step2_title": "2. 時間軸與聲浪剪輯",
        "tutorial.step2_body": (
            "對照背景音訊聲浪圖，用快捷鍵 I / O / S 無損剪出保留段落。"
            "按住 Ctrl + 滾輪可放大至 20 倍，亦可直接拉動段落邊界微調出入點。"
        ),
        "tutorial.step3_title": "3. 選取主角與 AI 追蹤",
        "tutorial.step3_body": (
            "點擊「選取目標」於 12 格畫面點選主角，內建自動防 LED 大屏誤鎖保護。"
            "如遇到長遮擋，跳至紅色警示點按「重鎖目標」即可平滑修復軌跡。"
        ),
        "tutorial.step4_title": "4. 構圖與防震",
        "tutorial.step4_body": (
            "於「構圖與穩定」分頁微調定點防晃鎖定、垂直防震與動態自動縮放。"
            "9:16 預設採用 2K（1440×2560），確保 YouTube Shorts 與 IG 呈現高畫質。"
        ),
        "tutorial.step5_title": "5. 調色與浮水印",
        "tutorial.step5_body": (
            "透過 7 色區分色、Rec.709 膚色矢量示波器與 .cube 3D LUT 快速校正舞台偏色。"
            "切至「浮水印」分頁可疊加去背 PNG Logo 或匯入自訂字型自由拖曳擺位。"
        ),
        "tutorial.step6_title": "6. 智能匯出",
        "tutorial.step6_body": (
            "智慧推薦會按原片位深自動選擇 2K H.264（8-bit 社群通用）或 H.265 10-bit。"
            "亦可一鍵套用「社群通用 2K」預設，並自由選擇合併轉場或分段獨立匯出。"
        ),
        # First-launch AI Model Downloader
        "model_setup.window_title": "首次啟動 AI 模型下載設定",
        "model_setup.heading": "下載必要 AI 模型權重",
        "model_setup.desc": (
            "為符合開源授權規範並減輕安裝套件體積，程式將由各官方上游來源直接下載 {count} 組必要 AI 模型"
            "（合計約 {size_mb:.0f} MB）並儲存至：\n{target}"
        ),
        "model_setup.license_title": "InsightFace 模型授權聲明（僅限非商業研究用途）",
        "model_setup.license_body": (
            "InsightFace buffalo_l 人臉辨識模型（det_10g.onnx、w600k_r50.onnx）由 InsightFace 官方提供，"
            "僅限非商業研究用途。本發佈套件並不內含該模型權重，需經您確認後方會由官方發佈頁面直接下載。"
        ),
        "model_setup.license_accept": "我已了解並同意僅於非商業研究／個人學習用途下使用 InsightFace 模型。",
        "model_setup.status_pending": "待下載",
        "model_setup.status_downloading": "下載中...",
        "model_setup.status_done": "已就緒",
        "model_setup.status_failed": "下載失敗",
        "model_setup.ready": "已準備就緒，將由官方上游來源安全下載。",
        "model_setup.downloading": "正在下載第 {idx}/{total} 組模型：{name}...",
        "model_setup.progress_mb": "下載進度 {idx}/{total} · {dl_mb:.1f} / {tot_mb:.1f} MB ({pct}%)",
        "model_setup.progress_unknown": "下載進度 {idx}/{total} · 已接收 {dl_mb:.1f} MB...",
        "model_setup.cancelling": "正在取消下載...",
        "model_setup.cancelled": "已取消下載並清理暫存檔案。",
        "model_setup.failed": "下載失敗，請檢查網路連線後點擊「重試下載」。",
        "model_setup.done": "全部必要 AI 模型已下載並安裝完成！",
        "model_setup.btn_download": "立即下載模型",
        "model_setup.btn_retry": "重試下載",
        "model_setup.btn_cancel": "取消",
        "model_setup.btn_skip": "稍後再說",
        "model_setup.btn_close": "開始使用",
        # v3.4.0 Menu Bar, Output Folder, Shortcuts & Update Checker
        "menu.file": "檔案 (File)",
        "menu.file.open_video": "開啟影片...",
        "menu.file.save_preset": "儲存參數預設 (.json)...",
        "menu.file.load_preset": "載入參數預設 (.json)...",
        "menu.file.export": "匯出影片...",
        "menu.file.open_output_dir": "開啟上次輸出資料夾",
        "menu.file.exit": "結束",
        "menu.edit": "編輯 (Edit)",
        "menu.edit.undo": "復原",
        "menu.edit.redo": "重做",
        "menu.edit.trim_in": "設為片頭入點",
        "menu.edit.trim_out": "設為片尾出點",
        "menu.edit.trim_split": "於目前位置分割",
        "menu.edit.trim_toggle": "切換停用／啟用目前段落",
        "menu.edit.trim_reset": "重設為完整影片",
        "menu.edit.reset_color": "重設調色設定",
        "menu.view": "檢視 (View)",
        "menu.view.source_preview": "原片全畫面預覽",
        "menu.view.inspector": "右側屬性面板",
        "menu.view.scope": "調色示波器（直方圖／矢量示波器）",
        "menu.view.tracking_overlay": "追蹤狀態與裁切框",
        "menu.view.thirds": "構圖輔助線（九宮格）",
        "menu.view.safe_zone": "社群安全區參考框",
        "menu.view.waveform": "時間軸音訊聲浪圖",
        "menu.view.zoom_reset": "重設預覽縮放 100%",
        "menu.view.timeline_fit": "時間軸檢視全片",
        "menu.view.language": "語言 (Language)",
        "menu.tools": "工具 (Tools)",
        "menu.tools.pick_target": "選取追蹤目標...",
        "menu.tools.relock_here": "於目前幀重新鎖定目標",
        "menu.tools.clear_exclusions": "清除會話排除名單 ({n})",
        "menu.tools.auto_proxy": "重型片源自動背景代理",
        "menu.tools.rebuild_seg_proxy": "依保留段落重建預覽代理",
        "menu.tools.audio_scrub": "拖軸聽聲 (Audio Scrubbing)",
        "menu.tools.hdr_tonemap": "自動 HDR → SDR 色調映射",
        "menu.tools.model_manager": "AI 模型管理與下載...",
        "menu.tools.model_manager_title": "AI 模型管理",
        "menu.tools.models_all_ready": "所有必要 AI 模型皆已安裝完成，可直接使用。",
        "menu.tools.open_presets_dir": "開啟預設集資料夾",
        "menu.help": "說明 (Help)",
        "menu.help.tutorial": "互動快速教學",
        "menu.help.shortcuts": "快捷鍵一覽表...",
        "menu.help.check_updates": "檢查更新...",
        "menu.help.open_logs_dir": "開啟日誌資料夾",
        "menu.help.about": "關於 {app_name}",
        "top.open_output_folder": "開啟資料夾",
        "status.open_output_link": "開啟輸出資料夾",
        "status.export_done_bar": "匯出完成：{name}",
        "dialog.open_output_folder": "開啟輸出資料夾",
        "toast.output_folder_missing": "找不到輸出路徑：{path}",
        "export.group_last_export": "最近匯出完成",
        "export.open_output_folder_btn": "於檔案總管顯示並反白成品",
        "shortcuts.title": "快捷鍵一覽表",
        "shortcuts.subtitle": "涵蓋播放、多段剪輯、檢視開關與常用工作流程之快捷鍵。於文字或數值輸入框中打字時，單鍵快捷鍵會自動暫停以防誤觸。",
        "shortcuts.cat_playback": "播放與時間軸導覽",
        "shortcuts.cat_trim": "多段剪輯操作",
        "shortcuts.cat_view": "預覽與檢視開關",
        "shortcuts.cat_workflow": "檔案、追蹤與編輯流程",
        "shortcuts.key_space": "播放／暫停預覽",
        "shortcuts.key_step": "後退／前進 1 影格",
        "shortcuts.key_tl_zoom_in": "放大時間軸檢視",
        "shortcuts.key_tl_zoom_out": "縮小時間軸檢視",
        "shortcuts.key_tl_reset": "時間軸一鍵還原全片檢視 (100%)",
        "shortcuts.key_tl_wheel": "以游標為中心縮放時間軸（1x–20x）",
        "shortcuts.key_tl_pan": "水平平移已縮放的時間軸",
        "shortcuts.key_set_in": "將目前位置設為片頭保留入點",
        "shortcuts.key_set_out": "將目前位置設為片尾保留出點",
        "shortcuts.key_split": "於播放頭位置分割段落",
        "shortcuts.key_toggle_seg": "停用或重新啟用目前段落",
        "shortcuts.key_toggle_preview_mode": "切換原片／成片預覽畫面",
        "shortcuts.key_toggle_inspector": "顯示／隱藏右側屬性面板",
        "shortcuts.key_toggle_thirds": "切換構圖九宮格輔助線",
        "shortcuts.key_preview_zoom_reset": "重設預覽畫面縮放與平移至 100%",
        "shortcuts.key_shortcuts": "開啟本快捷鍵一覽表",
        "shortcuts.key_open_video": "開啟來源影片",
        "shortcuts.key_pick_target": "開啟選取追蹤目標視窗",
        "shortcuts.key_relock": "於目前幀重新鎖定追蹤目標",
        "shortcuts.key_undo": "復原上一步操作（支援 60 步歷程）",
        "shortcuts.key_redo": "重做已復原的操作",
        "shortcuts.key_export": "匯出直拍影片",
        "shortcuts.key_exit": "結束程式",
        "update.dialog_title": "檢查更新",
        "update.available_header": "發現新版本 v{latest}（目前版本：v{current}）",
        "update.notes_label": "更新內容摘要：",
        "update.notes_empty": "請前往 GitHub Releases 頁面檢視完整更新說明。",
        "update.keep_models_note": "升級提醒：請將新版免安裝壓縮檔解壓縮至新資料夾，並將原本的 models/ 資料夾（以及自訂 presets/）直接複製過去即可，無須重新下載 AI 模型，亦不建議直接覆蓋舊程式目錄。",
        "update.btn_skip": "略過此版本",
        "update.btn_later": "稍後再說",
        "update.btn_open_releases": "前往 GitHub 下載頁",
        "update.status_checking": "正在連線至 GitHub 檢查最新版本...",
        "update.badge_new": "⬆ v{ver}",
        "update.up_to_date_body": "您目前已是最新版本（v{version}）。",
        "update.check_failed_body": "目前無法連線至 GitHub 檢查更新，請稍後再試。\n\n詳細資訊：{err}",
        # v3.4.0 Phase 3: Project Save / Load (.afproj), Relink, Recent Projects & Dirty Guard
        "app.title_with_project": "{app_name} — {project}（{filename}，{w}x{h} @ {fps:.2f}fps）",
        "menu.file.open_project": "開啟專案 (.afproj)...",
        "menu.file.recent_projects": "最近開啟的專案",
        "menu.file.recent_empty": "（無最近專案）",
        "menu.file.recent_clear": "清除最近專案清單",
        "menu.file.save_project": "儲存專案",
        "menu.file.save_project_as": "另存專案為...",
        "shortcuts.key_open_project": "開啟專案檔 (.afproj)",
        "shortcuts.key_save_project": "儲存目前專案 (.afproj)",
        "shortcuts.key_save_project_as": "另存專案為新檔案",
        "dialog.open_project_title": "開啟 AutoFancam 專案",
        "dialog.save_project_title": "儲存 AutoFancam 專案",
        "dialog.project_filter": "AutoFancam 專案 (*.afproj);;所有檔案 (*.*)",
        "dialog.project_save_error_title": "儲存專案失敗",
        "dialog.project_save_error_body": "無法儲存專案檔案：\n{err}",
        "dialog.project_load_error_title": "開啟專案失敗",
        "dialog.project_load_error_body": "無法讀取專案檔案：\n{err}",
        "dialog.project_missing_title": "找不到專案檔案",
        "dialog.project_missing_body": "找不到此專案檔案，系統將從最近專案清單中移除：\n{path}",
        "dialog.unsaved_title": "尚有未儲存的變更",
        "dialog.unsaved_body": "「{name}」有尚未儲存的編輯變更。\n是否在繼續前先儲存專案？",
        "dialog.unsaved_save": "儲存專案",
        "dialog.unsaved_discard": "放棄變更",
        "dialog.unsaved_cancel": "取消",
        "dialog.relink_title": "重新連結來源影片",
        "dialog.relink_body": "找不到此專案原本連結的來源影片：\n{path}\n\n原片規格：{w}x{h}，時長 {dur:.1f} 秒。\n請選擇移動後的來源影片以繼續開啟專案。",
        "dialog.relink_locate": "重新選擇來源影片...",
        "dialog.relink_cancel": "取消",
        "dialog.relink_browse_title": "選擇要重新連結的來源影片",
        "dialog.relink_mismatch_title": "來源影片規格不符警告",
        "dialog.relink_mismatch_body": "所選影片「{filename}」與專案原本記錄的影片規格不一致。\n\n專案原片：{exp_w}x{exp_h}，{exp_dur:.1f} 秒\n目前所選：{act_w}x{act_h}，{act_dur:.1f} 秒\n\n若連結錯誤影片，追蹤座標與剪輯段落將會偏移。",
        "dialog.relink_reselect": "重新選擇檔案",
        "dialog.relink_continue": "仍要繼續",
        "toast.project_saved": "已儲存專案：{name}",
        "toast.project_loaded": "已載入專案：{name}",
        "toast.project_loaded_relinked": "已載入專案並重新連結原片：{name}（按 Ctrl+S 可儲存新路徑）",
        "status.project_saved": "已儲存專案：{name}",
        "status.project_loaded": "已載入專案：{name}",
        # Phase 1–3 upgrades: segment-aware picking, '?' bidirectional Re-Lock, optional Face DB
        "top.pick_target_segments": "選取指定片段目標",
        "top.pick_target_segments_tip": "僅於已保留的 {n} 個片段（共 {dur:.1f} 秒）內抽樣選取並追蹤目標。",
        "menu.tools.pick_target_segments": "選取指定片段目標...",
        "menu.tools.face_library": "人物臉部資料庫（可選）...",
        "onboard.title_trimmed": "已設定 {n} 個保留片段（共 {dur:.1f} 秒），請選取追蹤目標：",
        "onboard.btn_pick_segments": "🎯 選取指定片段目標",
        "picker.step_title_segments": "步驟 1：於指定保留片段內點選目標人物（{n} 段 · 共 {dur:.1f} 秒）",
        "picker.step_sub_segments": "以下關鍵影格已嚴格鎖定在保留片段區間內抽樣。請跨不同角度點選 3–8 張目標框後按「開始 AI 自動追蹤」。",
        "picker.facedb_active": "人物庫已啟用：{name}",
        "picker.facedb_active_excl": "人物庫已啟用：{name} · 已排除 {n} 位同組隊友",
        "picker.sel_facedb_zero": "人物庫已就緒（{name}）— 可 0 張直接開追；點選愈多正／側／背面關鍵幀，背身與遮擋越穩",
        "picker.sel_facedb_boosted": "人物庫 ＋ 已選 {n} 張服裝樣本（可開始追蹤）",
        "shortcuts.key_jump_question": "跳至上一個 / 下一個「?」低信心標記",
        "toast.relock_bidirectional": "已完成雙向局部重連（向後 {bwd:.1f}s ＋ 向前 {fwd:.1f}s，剩餘 {warnings} 處「?」）。",
        "facedb.pill_off": "人物庫：未啟用 ▾",
        "facedb.pill_active": "人物庫：{name} ▾",
        "facedb.pill_active_tip": "人物臉部裁判已啟用：{label}（透過 Impostor Margin 排除 {n} 位同組隊友）。",
        "facedb.menu_off": "未啟用（預設當場模式）",
        "facedb.menu_empty_group": "（尚未建立成員）",
        "facedb.menu_exclude_teammates": "將同組合其他已建檔成員作為排除對象",
        "facedb.menu_manage": "管理人物庫...",
        "facedb.dialog_title": "離線人物臉部資料庫（可選）",
        "facedb.groups_members": "組合與成員清單",
        "facedb.add_group": "+ 新增組合",
        "facedb.add_member": "+ 新增成員",
        "facedb.rename": "重新命名",
        "facedb.delete": "刪除",
        "facedb.add_group_title": "新增組合／分類",
        "facedb.add_group_prompt": "請輸入組合或分類名稱：",
        "facedb.add_member_title": "新增成員",
        "facedb.add_member_prompt": "請輸入成員名稱：",
        "facedb.rename_title": "重新命名",
        "facedb.rename_prompt": "請輸入新名稱：",
        "facedb.delete_title": "確認刪除",
        "facedb.delete_group_confirm": "確定要刪除組合「{name}」及其下所有成員嗎？",
        "facedb.delete_member_confirm": "確定要刪除成員「{name}」及其所有已儲存的臉部特徵嗎？",
        "facedb.member_tree_row": "{name}（{n} 張）",
        "facedb.no_member_selected": "尚未選取成員",
        "facedb.select_or_create_hint": "請先於左側建立或點選成員，再拖放 3–10 張清晰單人相片自動建檔。",
        "facedb.member_sub": "{group}  ·  已登錄 {n} 組人臉特徵樣本",
        "facedb.drop_title": "拖放 3–10 張清晰單人參考相片到此處",
        "facedb.drop_sub": "自動擷取 InsightFace 人臉特徵並過濾無人臉、多人合照或過度模糊相片。",
        "facedb.browse_photos": "選取相片...",
        "facedb.browse_dialog_title": "選取成員單人參考相片",
        "facedb.samples_header": "已登錄臉部特徵樣本（不保存原圖）",
        "facedb.sample_row": "樣本 #{idx}  ·  人臉 {w}×{h}px  ·  信心 {det:.2f}  ·  清晰度 {blur:.0f}",
        "facedb.remove_sample": "移除選取",
        "facedb.clear_samples": "全部清除",
        "facedb.privacy_note": "純本機離線雙軌隔離：僅保存 512 維人臉向量與 128px 縮圖，絕不與當場服裝／身體 Re-ID 混用。",
        "facedb.use_member": "套用此成員追蹤",
        "facedb.close": "關閉",
        "facedb.importing": "正在從 {n} 張相片擷取人臉特徵...",
        "facedb.importing_file": "處理中（{done}/{total}）：{name}",
        "facedb.import_summary_ok": "已成功加入 {ok} 組人臉樣本。",
        "facedb.import_summary_skipped": "成功加入 {ok} 組；已自動過濾 {skip} 張（{details}）。",
        "facedb.import_failed": "相片擷取失敗：{err}",
        "facedb.reason_no_face": "無人臉",
        "facedb.reason_multi_face": "多人合照",
        "facedb.reason_too_small": "人臉過小",
        "facedb.reason_too_blurry": "過度模糊",
        "facedb.reason_mismatch": "與現有樣本不符",
        "facedb.reason_read_error": "無法讀取檔案",
    },
    LANG_JA: {
        # Main window & Top bar
        "app.title_with_video": "{app_name} — {filename} ({w}x{h} @ {fps:.2f}fps)",
        "top.open_video": "動画を開く",
        "top.pick_target": "対象を選択",
        "top.aspect": "比率:",
        "top.res": "解像度:",
        "top.custom": "カスタム",
        "top.save_preset": "プリセット保存",
        "top.load_preset": "プリセット読込",
        "top.undo": "元に戻す",
        "top.redo": "やり直し",
        "preview.audio_mute": "ミュート",
        "preview.audio_unmute": "ミュート解除",
        "preview.audio_none": "音声なし",
        "top.about": "情報",
        "top.tutorial": "ガイド",
        "top.language": "言語:",
        "top.cancel": "キャンセル",
        "top.export": "書き出し",
        "status.mode": "モード: {mode}",
        "status.ready": "準備完了 — 動画を開くかドラッグ＆ドロップして開始してください。",
        "status.starting_export": "書き出しを開始中...",
        "status.cancelling": "キャンセル中...",
        "status.export_progress": "{pct}% | {fps:.1f} fps | 残り {m:02d}:{s:02d}",
        "dialog.open_video_title": "ソース動画を開く",
        "dialog.video_filter": "動画ファイル (*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;すべてのファイル (*.*)",
        "dialog.file_not_found_title": "ファイルが見つかりません",
        "dialog.file_not_found_body": "動画ファイルが存在しません：\n{path}",
        "dialog.video_open_error_title": "動画読み込みエラー",
        "dialog.video_open_error_body": "動画の解析に失敗しました：\n{err}",
        "dialog.frame_read_error_title": "フレーム読込エラー",
        "dialog.frame_read_error_body": "再ロック用の原寸フレームを読み込めませんでした。",
        "dialog.save_preset_title": "Studio プリセットを保存",
        "dialog.load_preset_title": "Studio プリセットを読み込む",
        "dialog.preset_filter": "JSON プリセット (*.json)",
        "dialog.preset_load_error_title": "プリセット読込エラー",
        "dialog.about_title": "{app_name} について",
        "dialog.about_body": (
            "<b>{app_name} v{version}</b><br><br>"
            "AI デュアルロック・チッケム構図追尾／カラーグレーディング／高画質書き出しスタジオ。<br><br>"
            "<b>制作者：</b> X（Twitter）<a href=\"https://x.com/maplensakura\" style=\"color:#60A5FA;\">@maplensakura</a><br>"
            "<b>GitHub：</b> <a href=\"https://github.com/maplensakura/AutoFancamStudio\" style=\"color:#60A5FA;\">github.com/maplensakura/AutoFancamStudio</a><br>"
            "<b>応援する：</b> <a href=\"https://buymeacoffee.com/maplensakura\" style=\"color:#FBBF24;\">Buy Me a Coffee</a> &nbsp;·&nbsp; <b>ライセンス：</b> GNU AGPL-3.0<br><br>"
            "<b>ハードウェアモード：</b> {mode}<br>"
            "<b>FFmpeg：</b> {ffmpeg}<br>"
            "<b>FFprobe：</b> {ffprobe}<br>"
            "<b>プリセットフォルダ：</b> {presets}<br>"
            "<b>診断ログ：</b> {log}"
        ),
        "dialog.not_found": "未検出",
        "dialog.export_title": "チッケム動画を書き出し",
        "dialog.mov_filter": "MOV 動画 (*.mov)",
        "dialog.mp4_filter": "MP4 動画 (*.mp4)",
        "dialog.export_complete_title": "書き出し完了",
        "dialog.export_complete_body": (
            "保存先：{path}\n"
            "エンコーダ：{encoder}  |  {w}x{h} @ {fps:.2f}fps\n"
            "フレーム数：{frames}  |  音声：{audio}  |  所要時間：{elapsed:.1f}秒"
        ),
        "dialog.export_error_title": "書き出しエラー",
        "toast.preset_saved": "プリセットを保存しました：{name}",
        "toast.export_cancelled": "書き出しをキャンセルしました。",
        # Inspector tabs
        "tab.trim": "カット",
        "tab.framing": "構図・安定化",
        # Onboarding & multi-segment trim (v3.3-A)
        "onboard.title": "動画を読み込みました！開始方法を選択：",
        "onboard.btn_trim": "✂️ 先に区間をカット",
        "onboard.btn_direct_pick": "🎯 全編から対象を選択",
        "timeline.set_in": "開始 [I]",
        "timeline.zoom_out": "-",
        "timeline.zoom_in": "+",
        "timeline.zoom_reset": "{pct}%",
        "timeline.set_out": "終了 [O]",
        "timeline.split": "分割 [S]",
        "timeline.disable_seg": "区間を無効化",
        "timeline.enable_seg": "区間を有効化",
        "trim.group_summary": "保持区間の概要",
        "trim.no_video": "動画を開くと区間カットを始められます。",
        "trim.summary_text": "保持 {en} / {tot} 区間 · 有効時間 {eff} / 元動画 {full}",
        "trim.shortcut_hint": "ショートカット：[I] 開始 · [O] 終了 · [S] 分割 · [Del] 無効/有効（文字入力中は誤操作防止で停止）。",
        "trim.untracked_warn": "注意：有効な区間の一部が未追跡です。自動構図には再追跡を推奨します。",
        "trim.group_segments": "区間リストとラベル",
        "trim.label_placeholder": "ラベル（例: intro, chorus, ending_fairy）",
        "trim.seg_start_short": "開始",
        "trim.seg_end_short": "終了",
        "trim.preview_head_short": "▶ 頭",
        "trim.preview_tail_short": "▶ 尾",
        "trim.group_transition": "区間トランジション",
        "trim.trans_hard_cut": "ハードカット（20ms 音クリック防止）",
        "trim.trans_cross_dissolve": "クロスディゾルブ",
        "trim.trans_dip_black": "ディップ・トゥ・ブラック",
        "trim.trans_dip_white": "フラッシュホワイト",
        "trim.trans_duration": "トランジション時間",
        "trim.group_master_fade": "イントロ／アウトロ フェード",
        "trim.intro_fade": "イントロ フェードイン",
        "trim.outro_fade": "アウトロ フェードアウト",
        "trim.master_fade_hint": "映像・透かし・音声を一括で純黒からフェードイン／フェードアウトします（区間トランジションとは独立）。",
        "trim.trans_single_hint": "2 つ以上の区間を有効にすると結合時のトランジションを設定できます。",
        "trim.trans_multi_hint": "プレビュー再生と結合出力の区間間へ即時適用（色補正→トランジション→透かしの順）。",
        "trim.reset_full": "全編にリセット",
        "trim.next_track": "次へ：対象を選んで追跡 →",
        "trim.smart_cut_group": "スマートカット提案",
        "trim.smart_cut_min_gap": "長期不在のしきい値",
        "trim.smart_cut_min_clip": "最短クリップ長",
        "trim.smart_cut_padding": "前後パディング (±)",
        "trim.smart_cut_apply": "提案をタイムラインに適用",
        "trim.smart_cut_summary": "{gaps} 件の長期不在（計 {missing}）を検出。{keep} 区間への分割を提案します。",
        "trim.smart_cut_none": "現在のしきい値では長期不在は見つかりませんでした。",
        "toast.smart_cut_detected": "{gaps} 件の長期不在（{missing}）を検出。「カット」タブで提案（{keep} 区間）を確認できます。",
        "toast.smart_cut_applied": "スマートカット提案を適用しました（{n} 区間）。Ctrl+Z で元に戻せます。",
        "toast.relock_done": "再ロックと再追跡が完了しました（残り警告 {warnings} 件）。",
        "toast.relock_cancelled": "再ロックをキャンセルしました。",
        "status.relocking": "再ロック・再追跡中...",
        "status.relock_progress": "再ロック {pct}%  {fps:.0f}fps  ETA {m:02d}:{s:02d}",
        "dialog.relock_error_title": "再ロック失敗",
        "trim.retrack": "対象を再選択して追跡",
        "picker.keep_ranges_only": "有効区間のみ抽出・追跡（{n} 区間、計 {dur:.1f}s）",
        "toast.trim_mode_ready": "カットモード：I / O / S / Del で調整してから「次へ」を押してください。",
        "toast.trim_keep_one": "少なくとも 1 つの区間を有効のままにしてください。",
        "toast.trim_delete_keep_one": "削除できません：有効な区間を少なくとも 1 つ残す必要があります。",
        "toast.trim_too_short": "再生ヘッドが境界に近すぎます（最小 0.10s）。",
        "tab.color": "カラー",
        "tab.watermark": "透かし",
        "tab.export": "書き出し",
        "slider.double_click_reset": "ラベルをダブルクリックで初期値にリセット",
        # Framing tab
        "framing.group_reframe": "構図・トリミング",
        "framing.group_custom_res": "カスタム比率 / 解像度（自動偶数 Mod-2）",
        "framing.custom_width": "幅:",
        "framing.custom_height": "高さ:",
        "framing.custom_ratio_label": "実効比率: {ratio}（奇数は自動で偶数へ補正）",
        "framing.custom_ratio_calc": "比率:",
        "framing.custom_apply_ratio": "比率を適用",
        "framing.custom_swap_wh": "縦横入替 ⇄",
        "framing.custom_match_source": "元解像度に一致",
        "framing.zoom": "ズーム (Zoom)",
        "framing.rotation": "回転 (Rotation)",
        "framing.headroom_y": "縦オフセット / 頭の位置",
        "framing.vertical_dir_hint": "▼ 余白を増やす (-%)  ｜  ▲ 頭を上げる (+%)",
        "framing.vertical_clamp_zoom1": "1.0x では縦方向の余地がありません。少しズームすると頭を上げられます。",
        "framing.vertical_clamp_bottom": "元映像の下端に到達しました。さらに頭を上げるには少しズームしてください。",
        "framing.vertical_clamp_top": "元映像の上端に到達しました。さらに頭を下げるには少しズームしてください。",
        "framing.headroom_x": "横オフセット",
        "framing.group_smoothing": "カメラ平滑化 (One-Euro + 微小デッドゾーン)",
        "framing.smooth_cutoff": "滑らかさ (Cutoff Hz)",
        "framing.micro_deadzone": "One-Euro 微小デッドゾーン (%)",
        "framing.group_lock": "定点ロック・Y軸ダンピング",
        "framing.stationary_lock": "定点ロック (Stationary Lock / 三脚モード)",
        "framing.lock_deadzone": "ロック・デッドゾーン幅 (% クロップ幅)",
        "framing.zone_tight": "タイト Tight",
        "framing.zone_normal": "標準 Normal",
        "framing.zone_tripod": "三脚 Tripod",
        "framing.deadzone_tag": "モード：{zone} ({pct:.1f}%)  [{tight} 4–8% · {normal} 9–13% · {tripod} 14–20%]",
        "framing.anchor_mode": "アンカー基準:",
        "framing.anchor_smart_core": "スマート体幹コア (腕振り揺れ防止)",
        "framing.anchor_bbox_center": "標準バウンディングボックス中心",
        "framing.vertical_lock": "縦ロック / 強Y軸ダンピング (上下揺れ抑制)",
        "framing.vlock_hint": "頭上の余白は上の「縦オフセット / 頭の位置」を使用します（初期値 0% ≈ 上端10%）。",
        "framing.vertical_stabilize": "縦動画手ブレ補正モード（9:16 手持ち）",
        "framing.vstab_hint_active": "2軸顔・体幹コア手ブレ補正が有効です（現在ズーム {zoom:.2f}×／推奨 1.15×–1.20×、黒縁なし）。",
        "framing.vstab_hint_low_zoom": "ズーム {zoom:.2f}× では補正余白が不足します。最適な効果には 1.15×–1.20× への拡大を推奨します。",
        "framing.vstab_hint_detected": "縦長動画を検出しました。上の「縦動画手ブレ補正モード」で手持ち微ブレを滑らかにできます。",
        "framing.reset": "構図設定をリセット",
        # Color tab
        "color.wb_eyedropper": "ホワイトバランス スポイト（白/グレーをクリック）",
        "color.group_wb": "ホワイトバランス",
        "color.temp": "色温度 (Temperature)",
        "color.tint": "色合い (Tint)",
        "color.group_tone": "トーン・色彩",
        "color.exposure": "露光量 (EV)",
        "color.contrast": "コントラスト",
        "color.highlights": "ハイライト",
        "color.shadows": "シャドウ",
        "color.saturation": "彩度 (Saturation)",
        "color.vibrance": "自然な彩度 (Vibrance)",
        "color.reset": "カラーをリセット",
        "color.histogram_empty": "ヒストグラム (RGB / 輝度)",
        "color.wb_short": "WB",
        "color.compare_short": "比較",
        "color.reset_short": "リセット",
        "color.sub_basic": "Basic",
        "color.sub_slice": "Color Slice",
        "color.sub_lut": "3D LUT",
        "color.whites": "白レベル (Whites)",
        "color.blacks": "黒レベル (Blacks)",
        "color.group_slices": "7ベクター Color Slice",
        "color.slice_red": "赤",
        "color.slice_yellow": "黄",
        "color.slice_green": "緑",
        "color.slice_cyan": "シアン",
        "color.slice_blue": "青",
        "color.slice_magenta": "マゼンタ",
        "color.slice_skin": "肌色 Skin",
        "color.slice_editing": "調整中: {name}",
        "color.slice_hue": "色相シフト (Hue)",
        "color.slice_sat": "彩度 (Sat)",
        "color.slice_lum": "濃度 / 輝度 (Density)",
        "color.reset_slice": "この色をリセット",
        "color.reset_all_slices": "全スライスをリセット",
        "color.group_lut": "3D LUT (.cube)",
        "color.lut_load": ".cube LUT を読み込む...",
        "color.lut_clear": "クリア",
        "color.lut_none": ".cube LUT 未読み込み",
        "color.lut_loaded": "{name} ({size}×{size}×{size})",
        "color.lut_missing": "LUTが見つかりません: {name}",
        "color.lut_intensity": "LUT 適用量 (Intensity)",
        "color.lut_hint": "標準 17³/33³/65³ Adobe .cube LUT（DOMAIN_MIN/MAX対応）。",
        "color.dialog_lut_title": "3D .cube LUT を開く",
        "color.dialog_lut_filter": "Cube 3D LUT (*.cube);;すべてのファイル (*.*)",
        "color.lut_error_title": "LUT 読み込みエラー",
        "color.lut_error_body": ".cube LUT の解析に失敗しました:\n{err}",
        "color.scope_histogram": "ヒストグラム",
        "color.scope_vectorscope": "ベクトルスコープ",
        "color.vectorscope_empty": "ベクトルスコープ (Rec.709)",
        "color.skin_roi_btn": "🎯 肌ROI",
        "color.skin_roi_clear": "×",
        "color.skin_roi_badge": "ROI",
        "color.profile_placeholder": "カラープロファイル...",
        "color.profile_save": "保存",
        "color.profile_delete": "削除",
        "color.profile_save_title": "カラープロファイルを保存",
        "color.profile_save_prompt": "プロファイル名（presets/color/*.json に保存）:",
        "color.profile_overwrite_title": "プロファイルを上書き",
        "color.profile_overwrite_body": "カラープロファイル「{name}」は既に存在します。上書きしますか？",
        "color.profile_delete_title": "プロファイルを削除",
        "color.profile_delete_body": "カラープロファイル「{name}」を削除しますか？",
        "color.profile_error_title": "カラープロファイルエラー",
        "color.profile_saved_toast": "カラープロファイルを保存しました: {name}",
        "color.profile_applied_toast": "カラープロファイルを適用しました: {name}",
        "color.profile_deleted_toast": "カラープロファイルを削除しました: {name}",
        # Watermark tab
        "wm.enable": "透かし（ウォーターマーク）を有効化",
        "wm.group_logo": "PNG ロゴ（透過対応）",
        "wm.load_png": "PNG ロゴを読込...",
        "wm.clear": "クリア",
        "wm.no_png": "PNG 未読み込み",
        "wm.logo_scale": "ロゴサイズ",
        "wm.group_text": "カスタムテキスト",
        "wm.text_placeholder": "例: @SakuraFancam",
        "wm.text_color": "文字色",
        "wm.drop_shadow": "ドロップシャドウ",
        "wm.text_size": "文字サイズ",
        "wm.group_pos": "不透明度・位置",
        "wm.opacity": "不透明度",
        "wm.pos_top_left": "左上",
        "wm.pos_top_right": "右上",
        "wm.pos_bottom_left": "左下",
        "wm.pos_bottom_right": "右下",
        "wm.pos_label_corner": "位置：{pos}（プレビュー上でドラッグ配置可）",
        "wm.pos_label_custom": "位置：カスタム ({x:.2f}, {y:.2f})",
        "wm.dialog_png_title": "透かし用 PNG 画像を選択",
        "wm.dialog_png_filter": "PNG 画像 (*.png);;すべての画像 (*.png *.webp)",
        "wm.dialog_color_title": "透かし文字の色を選択",
        # Export tab
        "export.group_smart_rec": "元動画の解析とスマート推奨",
        "export.rec_no_video": "動画を読み込むと解像度・ビット深度・ビットレートを自動解析します。",
        "export.rec_source_line": "元動画: {w}×{h} @ {fps:.2f}fps · {bits} · {codec} · {br}（有効クロップ {crop_w}×{crop_h}）",
        "export.rec_summary_line": "推奨: {out_w}×{out_h} · {codec} · {rc}\n理由: {res_reason}・{codec_reason}・{rc_reason}",
        "export.rec_status_active": "● スマート推奨を適用中",
        "export.rec_status_custom": "● カスタム設定中（自動上書き停止）",
        "export.rec_auto_apply": "読み込み時に推奨設定を自動適用",
        "export.rec_reapply": "推奨設定を再適用",
        "export.rec_reason_res_4k_vertical": "ネイティブ4K縦動画を維持",
        "export.rec_reason_res_4k_crop": "2K QHD (1440×2560) で YouTube/Shorts の1080p降格を防ぎ IG でも高精細",
        "export.rec_reason_res_1080p": "1080p/1440p 有効クロップに最適",
        "export.rec_reason_res_720p": "720p以下に合わせファイル肥大化を防止",
        "export.rec_reason_res_matched": "アスペクト比の有効クロップに一致",
        "export.rec_reason_res_custom": "カスタム偶数解像度を維持",
        "export.rec_reason_codec_h264_nvenc": "8-bit元動画のため X / IG / TikTok / YouTube で確実投稿できる H.264 NVENC を推奨",
        "export.rec_reason_codec_h264_cpu": "8-bit元動画のため X / IG / TikTok / YouTube で確実投稿できる H.264 CPU を推奨",
        "export.rec_reason_codec_hevc10_nvenc": "10-bit元動画のため階調を保つ H.265 10-bit NVENC を推奨",
        "export.rec_reason_codec_hevc10_cpu": "10-bit元動画のため階調を保つ H.265 10-bit CPU を推奨",
        "export.rec_reason_rc_auto_match_cap": "元ビットレートの1.25倍以内に制限",
        "export.rec_reason_rc_cq_master": "十分な元ビットレートのため高画質CQ",
        "export.rec_reason_rc_cq_high": "元ビットレートに合うバランスCQ",
        "export.group_quick": "ワンクリック書き出しプリセット",
        "export.preset_social_2k": "SNS 汎用 2K (X / IG / YouTube · H.264 1440p)",
        "export.preset_youtube_4k60_master": "YouTube 4K60 マスター (H.265 10-bit · CQ 16)",
        "export.preset_social_media": "ショート動画軽量 1080p (H.264 1080p · 25M)",
        "export.preset_editing_mezzanine": "編集用中間ファイル (ProRes 422 LT · MOV)",
        "export.group_codec": "コーデック・コンテナ",
        "export.probing_hw": "ハードウェアエンコーダを確認中...",
        "export.group_rc": "ビットレート・品質制御",
        "export.mezzanine_note": "ProRes / DNxHR は選択したプロファイル・解像度・FPS に応じてビットレートが自動決定されます。",
        "export.rc_auto_match": "ソースに自動一致 (Auto-Match Source)",
        "export.rc_custom_vbr": "カスタム目標ビットレート (VBR)",
        "export.rc_constant_quality": "固定品質モード (CQ / CRF)",
        "export.am_smart_crop": "スマートクロップ比率調整 (面積+下限)",
        "export.am_match_source": "ソースそのまま (100%)",
        "export.am_load_video": "動画を読み込むとソースビットレートが表示されます。",
        "export.target_bitrate": "目標ビットレート",
        "export.vbr_detail": "VBR：目標 {target:.0f}M · 最大 {maxr:.1f}M · バッファ {buf:.0f}M",
        "export.cq_near_lossless": "ニアロスレス (15)",
        "export.cq_high": "高画質 (18)",
        "export.cq_balanced": "バランス (22)",
        "export.cq_custom": "カスタム",
        "export.cq_value_label": "CQ / CRF 値:",
        "export.cq_note": "NVENC は -rc vbr -cq Q -b:v 0（ピーク無制限）を使用。値が小さいほど高画質です。",
        "export.group_fidelity": "カラーメタデータ・音声",
        "export.preserve_color": "ソースのカラーメタデータを保持",
        "export.color_meta_default": "カラー：標準 Rec.709（動画読込で自動検出）",
        "export.color_meta_detected": "検出結果：{cs} / {trc} / {prim} / {rng}",
        "export.copy_audio": "音声パススルー (互換時 -c:a copy で無劣化コピー)",
        "export.audio_none_loaded": "音声：動画未読み込み",
        "export.audio_no_stream": "音声：ソースに音声トラックなし",
        "export.audio_disabled": "音声：無効（映像のみ）",
        "export.audio_copy_ok": "音声：{codec} -> 無劣化コピー (-c:a copy) → {ext}",
        "export.audio_fallback": "音声：{codec} は {ext} 非互換 -> AAC 320k へ自動変換",
        "export.audio_edited_aac": "音声：トリミング／トランジション補正有効 -> AAC 320k 再エンコード（.mp4）",
        "export.audio_edited_pcm": "音声：トリミング／トランジション補正有効 -> PCM 24-bit 再エンコード（.mov）",
        "export.group_mode": "複数区間の書き出しモード",
        "export.mode_merge": "1本の動画に結合 (Merge)",
        "export.mode_batch": "区間ごとに個別書き出し (Batch Split)",
        "export.mode_merge_summary": "保持 {n} 区間 · {trans}（{dur:.2f}s）· 合計約 {eff:.1f}s",
        "export.mode_merge_single_summary": "トリム済み 1 区間 · 出力約 {eff:.1f}s",
        "export.mode_batch_summary": "{n} 個の個別ファイル · 合計 {eff:.1f}s",
        "export.filename_preview_label": "出力ファイル名プレビュー：",
        "export.filename_preview_more": "...（他 {n} 件）",
        "status.batch_export_progress": "区間 {idx}/{tot} · {pct}% | {fps:.1f} fps | 残り {m:02d}:{s:02d}",
        "dialog.batch_export_dir_title": "一括書き出し先フォルダを選択",
        "dialog.batch_export_complete_title": "一括書き出し完了",
        "dialog.batch_export_complete_body": (
            "{count} 個の区間動画を書き出しました：\n{dir}\n\n"
            "エンコーダー：{encoder} | 音声：{audio}\n"
            "所要時間：{elapsed:.1f}秒\n\nファイル：\n{files}"
        ),
        "export.group_est": "出力プレビュー見積り",
        "export.est_output": "出力形式：{fmt} · {w}×{h} @ {fps:.2f}fps",
        "export.est_bitrate": "推定ビットレート：{prefix}{mbps:.1f} Mbps（映像）",
        "export.est_filesize_dur": "推定ファイルサイズ：{prefix}{size}（{dur:.1f}秒）",
        "export.est_filesize_none": "推定ファイルサイズ：--（動画読込後に算出）",
        "export.hw_av1_nvenc": "ハードウェア AV1 NVENC の動作を確認済みです。",
        "export.hw_av1_cpu": "AV1 は標準で CPU libsvtav1 を使用します（この GPU は AV1 NVENC 非対応）。",
        "export.hw_hevc10_probe": "10-bit main10：hevc_nvenc (p010le) を優先し、非対応時は libx265 にフォールバック。",
        "export.hw_hevc10_nvenc": "使用エンコーダ：hevc_nvenc（GPU 10-bit 加速、main10 / p010le）。",
        "export.hw_hevc10_cpu": "使用エンコーダ：CPU libx265（10-bit main10 / yuv420p10le）。",
        "export.hw_hevc8_probe": "8-bit HEVC：hevc_nvenc を優先し、非対応時は libx265 にフォールバック。",
        "export.hw_hevc8_nvenc": "使用エンコーダ：hevc_nvenc（GPU ハードウェア加速）。",
        "export.hw_hevc8_cpu": "使用エンコーダ：CPU libx265。",
        "export.hw_h264_probe": "8-bit H.264：h264_nvenc を優先し、非対応時は libx264 にフォールバック。",
        "export.hw_h264_nvenc": "使用エンコーダ：h264_nvenc（GPU ハードウェア加速）。",
        "export.hw_h264_cpu": "使用エンコーダ：CPU libx264。",
        "export.hw_prores": "使用エンコーダ：prores_ks（CPU、10-bit 4:2:2 MOV）。",
        "export.hw_dnxhr": "使用エンコーダ：dnxhd / DNxHR（CPU、{pix} MOV）。",
        # Timeline bar
        "timeline.prev_frame": "< 前フレーム",
        "timeline.play": "再生",
        "timeline.pause": "一時停止",
        "timeline.next_frame": "次フレーム >",
        "timeline.timecode": "{cur} / {tot}  |  フレーム {f_cur} / {f_tot}",
        "timeline.issues_zero": "赤警告: 0",
        "timeline.red_markers": "赤警告: {n}",
        "timeline.issues_split": "赤警告: {red} · 軽微: {yellow}",
        "timeline.prev_issue": "前の ?",
        "timeline.next_issue": "次の ?",
        "timeline.relock": "ここで対象を再ロック",
        "timeline.warn_guidance": "ヒント：「?」マークをクリック（または Alt+左右）で低信頼区間へ移動し双方向ブリッジ再ロックできます。緑帯は高信頼ロックを示します。",
        # Target Picker dialog
        "picker.window_title": "マルチフレーム対象選択＆AI自動追尾",
        "picker.step_title": "ステップ 1：複数アングルから追尾対象を選択",
        "picker.step_sub": (
            "正面・横向き・後ろ姿など 4〜8 枚のキーフレームで対象人物をクリックしてください。"
            "選択フレーム内の重ならない他人物は自動でネガティブサンプルに登録されます。"
        ),
        "picker.keyframes": "抽出枚数:",
        "picker.resample": "再抽出",
        "picker.stride": "検出間隔:",
        "picker.stride_auto": "自動 (Auto)",
        "picker.stride_1": "1 (全フレーム)",
        "picker.stride_n": "{n} ({n}倍速)",
        "picker.face": "顔認識:",
        "picker.face_auto": "自動 (CUDA->CPU)",
        "picker.face_cuda": "CUDA",
        "picker.face_cpu": "CPU",
        "picker.face_off": "オフ (体型Re-IDのみ)",
        "picker.selected_badge": "選択中",
        "picker.sel_zero": "選択済み：0 枚（4〜8 枚クリック推奨）",
        "picker.sel_few": "選択済み：{n} 枚（あと {need}+ アングル推奨）",
        "picker.sel_ready": "選択済み：{n} 枚（追尾開始可能）",
        "picker.clear": "選択をクリア",
        "picker.ready": "準備完了",
        "picker.cancel": "キャンセル",
        "picker.start": "AI 自動追尾を開始",
        "picker.extracting": "キーフレームを抽出中...",
        "picker.extracted": "{n} 枚のキーフレームを抽出（{w}x{h} @ {fps:.1f}fps）",
        "picker.extract_failed": "抽出に失敗しました",
        "picker.extract_error_title": "キーフレーム抽出エラー",
        "picker.init_trackers": "AI 追尾モデルを初期化中...",
        "picker.track_progress": "{done}/{total} ({pct}%) | {fps:.1f} fps | 残り {m:02d}:{s:02d}",
        "picker.track_done": "完了（{frames} フレーム、警告 {warnings} 件）",
        "picker.track_cancelled": "追尾をキャンセルしました",
        "picker.track_failed": "追尾に失敗しました",
        "picker.track_error_title": "追尾エラー",
        "picker.cancelling": "追尾をキャンセル中...",
        "picker.tile_refreshing": "サンプル #{idx} を再抽出中（{ts:.2f}s 付近）...",
        "picker.tile_refreshed": "サンプル #{idx} を更新 → {ts:.2f}s（{delta:+.1f}s）",
        "picker.tile_refresh_failed": "サンプル #{idx} の再抽出に失敗：{err}",
        # Preview canvas
        "preview.placeholder": "動画をここにドロップ、または「動画を開く」をクリック",
        "preview.thirds": "三分割線",
        "preview.safe_zone": "セーフゾーン",
        "preview.eyedropper": "WB スポイト",
        "preview.wb_patch_3": "3×3",
        "preview.wb_patch_5": "5×5",
        "preview.compare": "前後比較（長押し）",
        "preview.original_badge": "元画像",
        "preview.status_locked": "LOCKED",
        "preview.status_following": "FOLLOWING",
        "preview.status_lost": "LOST",
        "preview.no_video": "動画未読み込み",
        "preview.zoom_reset": "{pct}%",
        "preview.wb_hover_hud": "WB {sz}×{sz}  R:{r:.0f} G:{g:.0f} B:{b:.0f}",
        "preview.proxy_build": "⚡ 軽量プレビュー",
        "preview.proxy_building": "⏳ 生成中 {pct}% (中止)",
        "preview.proxy_ready": "⚡ 代理再生 ON",
        "preview.proxy_ready_segments": "⚡ 代理(区間)",
        "preview.proxy_rebuild_segments": "保持区間のみプロキシ再生成",
        "preview.audio_scrub": "🎧",
        "preview.proxy_off": "代理再生 OFF",
        "preview.hdr_sdr_on": "HDR → SDR",
        "preview.hdr_sdr_off": "HDR 原画",
        "preview.auto_proxy_action": "重い 4K / HDR 動画で代理を自動生成",
        "preview.mode_source": "元動画",
        "preview.mode_output": "出力",
        "timeline.play_loading": "読込中...",
        "toast.proxy_ready": "720p 短GOPプレビュー代理が完成しました。再生とスクラブは代理を使用、停止拡大・WB・書き出しは原画を使用します。",
        "toast.proxy_cancelled": "プレビュー代理の生成をキャンセルしました。",
        "toast.proxy_failed": "プレビュー代理の生成に失敗しました：{err}",
        "toast.auto_proxy_enabled": "重い 4K / HDR 動画の自動バックグラウンド代理生成を有効にしました。",
        "toast.proxy_ready_segments": "保持区間の 720p プレビュープロキシの準備が完了しました。",
        "toast.audio_scrub_enabled": "スクラブ音声プレビューを有効にしました。",
        "toast.audio_scrub_disabled": "スクラブ音声プレビューを無効にしました。",
        "toast.auto_proxy_disabled": "自動バックグラウンド代理生成をオフにしました（手動で生成できます）。",
        "toast.hdr_sdr_toggled_on": "HDR → SDR（BT.709）トーンマッピングを有効にしました（プレビューと書き出しに適用）。",
        "toast.hdr_sdr_toggled_off": "HDR → SDR トーンマッピングをオフにしました（原画 HDR 値を表示）。",
        "wm.font_label": "フォント:",
        "wm.font_default": "(標準システムフォント)",
        "wm.import_font": "読込...",
        "wm.dialog_font_title": "カスタムフォントを読み込む",
        "wm.dialog_font_filter": "フォントファイル (*.ttf *.otf *.ttc);;すべてのファイル (*.*)",
        "wm.font_error_title": "フォント読込エラー",
        "wm.font_error_body": "選択したフォントを読み込めません：\n{err}",
        "wm.align_center_x": "水平中央",
        "wm.align_bottom_center": "下部中央",
        "wm.pos_x": "X:",
        "wm.pos_y": "Y:",
        "framing.group_auto_zoom": "ダイナミック Auto Zoom",
        "framing.auto_zoom": "Auto Zoom を有効化（ポンピング防止）",
        "framing.auto_zoom_target": "目標人物高さ比率",
        "framing.auto_zoom_max": "最大自動ズーム上限",
        "framing.auto_zoom_deadzone": "ブリージング防止デッドゾーン",
        "framing.auto_zoom_damping": "ズーム減衰スムージング",
        # Re-Lock dialog
        "relock.window_title": "クイック対象再ロック — フレーム #{frame} ({pts:.2f}s)",
        "relock.info": (
            "フレーム #{frame} ({pts:.2f}s) で正しい対象人物の枠をクリックするか、"
            "任意の位置を手動クリックして中心を指定してください。前後フレームは自動で滑らかに補間されます。"
        ),
        "relock.detecting": "ソースフレーム上の人物を検出中...",
        "relock.yolo_unavailable": "YOLO 検出不可（手動クリックは利用可能）：{err}",
        "relock.detected": "{n} 人の人物を検出 — 枠または任意の位置をクリックしてください。",
        "relock.click_first": "先にフレーム上をクリックして対象位置を指定してください。",
        "relock.cancel": "キャンセル",
        "relock.mode_forward": "区間末尾まで強制再追跡",
        "relock.ctx_exclude_person": "人物 [{id}] を除外（対象ではない）",
        "relock.clear_exclusions": "除外をクリア ({n})",
        "relock.apply": "再ロックを適用",
        "status.excluding": "誤追尾人物を除外して対象を再検出中...",
        "toast.relock_converged": "再ロックが自動合流しました（{tracked:.1f}s 追跡、{saved:.1f}s 短縮、残り赤警告 {warnings} 件）。",
        "toast.exclude_done": "誤追尾人物を除外し局所再追跡を完了しました（有効除外 {count} 件）。",
        "toast.exclude_done_converged": "誤追尾人物を除外し {tracked:.1f}s で自動合流しました（有効除外 {count} 件）。",
        "toast.exclude_cleared": "セッション除外 {n} 件をクリアしました。",
        # Spotlight Guided Tour
        "tutorial.step_counter": "{cur} / {total}",
        "tutorial.btn_prev": "前へ",
        "tutorial.btn_next": "次へ",
        "tutorial.btn_done": "完了",
        "tutorial.btn_skip": "スキップ",
        "tutorial.step1_title": "1. 動画を開く",
        "tutorial.step1_body": (
            "「動画を開く」またはドラッグ＆ドロップでライブ映像を読み込みます。"
            "4K/10-bit 素材はプレビューの「⚡ 滑らか代理」で 720p 快適再生が可能です。"
        ),
        "tutorial.step2_title": "2. タイムライン＆波形トリム",
        "tutorial.step2_body": (
            "音声波形を見ながら I / O / S キーで非破壊トリムや分割を行えます。"
            "Ctrl + ホイールで最大 20 倍ズームし、区間端をドラッグして微調整できます。"
        ),
        "tutorial.step3_title": "3. 対象選択＆AI 追尾",
        "tutorial.step3_body": (
            "「対象を選択」で 12 枚の候補から推しを指定（LED 背景誤ロック防止付き）。"
            "遮蔽でズレた区間は赤マーカーへ移動し「再ロック」で滑らかに修復できます。"
        ),
        "tutorial.step4_title": "4. 構図＆手ブレ補正",
        "tutorial.step4_body": (
            "「構図・安定化」タブで三脚風ロック、縦揺れ抑制、ダイナミック自動ズームを設定。"
            "9:16 は初期値 2K（1440×2560）で YouTube Shorts や IG でも高精細に仕上がります。"
        ),
        "tutorial.step5_title": "5. カラー補正＆透かし",
        "tutorial.step5_body": (
            "7 色カラースライス、Rec.709 肌色ベクトルスコープ、.cube 3D LUT で舞台照明を補正。"
            "「透かし」タブで透過 PNG ロゴやカスタムフォントを自由配置できます。"
        ),
        "tutorial.step6_title": "6. スマート書き出し",
        "tutorial.step6_body": (
            "8-bit 動画は SNS 互換性抜群の 2K H.264、10-bit 動画は H.265 10-bit を自動推奨。"
            "「SNS 汎用 2K」プリセットや結合／個別区間書き出しをワンクリックで選べます。"
        ),
        # First-launch AI Model Downloader
        "model_setup.window_title": "初回起動 AI モデルセットアップ",
        "model_setup.heading": "必要な AI モデルをダウンロード",
        "model_setup.desc": (
            "オープンソース配布のライセンス遵守と軽量化のため、不足している {count} 個の AI モデル"
            "（合計約 {size_mb:.0f} MB）を各公式リリースから直接ダウンロードします：\n{target}"
        ),
        "model_setup.license_title": "InsightFace モデル利用規約（非商用・研究目的限定）",
        "model_setup.license_body": (
            "InsightFace buffalo_l 顔認識モデル（det_10g.onnx、w600k_r50.onnx）は非商用研究目的限定で提供されています。"
            "本配布物には同梱されず、ご同意いただいた後に公式リリースから直接ダウンロードされます。"
        ),
        "model_setup.license_accept": "InsightFace モデルを非商用・研究／個人利用の範囲でのみ使用することに同意します。",
        "model_setup.status_pending": "待機中",
        "model_setup.status_downloading": "ダウンロード中...",
        "model_setup.status_done": "完了",
        "model_setup.status_failed": "失敗",
        "model_setup.ready": "公式ソースからダウンロードする準備が整いました。",
        "model_setup.downloading": "モデル {idx}/{total} をダウンロード中：{name}...",
        "model_setup.progress_mb": "ダウンロード中 {idx}/{total} · {dl_mb:.1f} / {tot_mb:.1f} MB ({pct}%)",
        "model_setup.progress_unknown": "ダウンロード中 {idx}/{total} · {dl_mb:.1f} MB...",
        "model_setup.cancelling": "キャンセル中...",
        "model_setup.cancelled": "ダウンロードをキャンセルし、一時ファイルを削除しました。",
        "model_setup.failed": "ダウンロードに失敗しました。通信環境を確認し「再試行」を押してください。",
        "model_setup.done": "必要な AI モデルのセットアップが完了しました！",
        "model_setup.btn_download": "モデルをダウンロード",
        "model_setup.btn_retry": "再試行",
        "model_setup.btn_cancel": "キャンセル",
        "model_setup.btn_skip": "あとで",
        "model_setup.btn_close": "続行",
        # v3.4.0 Menu Bar, Output Folder, Shortcuts & Update Checker
        "menu.file": "ファイル (File)",
        "menu.file.open_video": "動画を開く...",
        "menu.file.save_preset": "プリセットを保存 (.json)...",
        "menu.file.load_preset": "プリセットを読込 (.json)...",
        "menu.file.export": "動画を書き出し...",
        "menu.file.open_output_dir": "前回の出力フォルダを開く",
        "menu.file.exit": "終了",
        "menu.edit": "編集 (Edit)",
        "menu.edit.undo": "元に戻す",
        "menu.edit.redo": "やり直す",
        "menu.edit.trim_in": "開始イン点を設定",
        "menu.edit.trim_out": "終了アウト点を設定",
        "menu.edit.trim_split": "現在位置で分割",
        "menu.edit.trim_toggle": "現在の区間を無効／有効切替",
        "menu.edit.trim_reset": "全編にリセット",
        "menu.edit.reset_color": "カラー補正をリセット",
        "menu.view": "表示 (View)",
        "menu.view.source_preview": "元動画フルフレーム表示",
        "menu.view.inspector": "右インスペクタパネル",
        "menu.view.scope": "カラースコープ（ヒストグラム／ベクトル）",
        "menu.view.tracking_overlay": "追跡ステータスとクロップ枠",
        "menu.view.thirds": "三分割法グリッド",
        "menu.view.safe_zone": "SNS セーフゾーンガイド",
        "menu.view.waveform": "タイムライン音声波形",
        "menu.view.zoom_reset": "プレビュー拡大を 100% に戻す",
        "menu.view.timeline_fit": "タイムライン全体を表示",
        "menu.view.language": "言語 (Language)",
        "menu.tools": "ツール (Tools)",
        "menu.tools.pick_target": "追跡対象を選択...",
        "menu.tools.relock_here": "現在フレームで対象を再ロック",
        "menu.tools.clear_exclusions": "セッション除外リストをクリア ({n})",
        "menu.tools.auto_proxy": "高負荷動画の自動バックグラウンドプロキシ",
        "menu.tools.rebuild_seg_proxy": "保持区間のみでプロキシを再生成",
        "menu.tools.audio_scrub": "音声スクラブ再生",
        "menu.tools.hdr_tonemap": "自動 HDR → SDR トーンマッピング",
        "menu.tools.model_manager": "AI モデル管理・ダウンロード...",
        "menu.tools.model_manager_title": "AI モデル管理",
        "menu.tools.models_all_ready": "必要な AI モデルはすべてインストール済みです。",
        "menu.tools.open_presets_dir": "プリセットフォルダを開く",
        "menu.help": "ヘルプ (Help)",
        "menu.help.tutorial": "インタラクティブツアー",
        "menu.help.shortcuts": "ショートカット一覧...",
        "menu.help.check_updates": "アップデートを確認...",
        "menu.help.open_logs_dir": "ログフォルダを開く",
        "menu.help.about": "{app_name} について",
        "top.open_output_folder": "フォルダを開く",
        "status.open_output_link": "出力フォルダを開く",
        "status.export_done_bar": "書き出し完了：{name}",
        "dialog.open_output_folder": "出力フォルダを開く",
        "toast.output_folder_missing": "出力先が見つかりません：{path}",
        "export.group_last_export": "直近の書き出し完了",
        "export.open_output_folder_btn": "エクスプローラーで出力ファイルを表示",
        "shortcuts.title": "キーボードショートカット一覧",
        "shortcuts.subtitle": "再生、マルチ区間カット、表示切替、基本操作のショートカット一覧です。文字入力欄にフォーカスがある間は単一キーショートカットは自動的に無効化されます。",
        "shortcuts.cat_playback": "再生・タイムライン操作",
        "shortcuts.cat_trim": "マルチ区間トリミング",
        "shortcuts.cat_view": "プレビュー・表示切替",
        "shortcuts.cat_workflow": "ファイル・追跡・編集ワークフロー",
        "shortcuts.key_space": "プレビューの再生／一時停止",
        "shortcuts.key_step": "1 フレーム戻る／進む",
        "shortcuts.key_tl_zoom_in": "タイムラインを拡大",
        "shortcuts.key_tl_zoom_out": "タイムラインを縮小",
        "shortcuts.key_tl_reset": "タイムライン全体表示に戻す (100%)",
        "shortcuts.key_tl_wheel": "カーソル位置を中心にタイムライン拡大縮小 (1x–20x)",
        "shortcuts.key_tl_pan": "拡大中のタイムラインを横スクロール",
        "shortcuts.key_set_in": "現在位置を開始イン点に設定",
        "shortcuts.key_set_out": "現在位置を終了アウト点に設定",
        "shortcuts.key_split": "現在位置で区間を分割",
        "shortcuts.key_toggle_seg": "現在の区間を無効／有効切替",
        "shortcuts.key_toggle_preview_mode": "プレビューの元動画／出力表示を切り替え",
        "shortcuts.key_toggle_inspector": "右インスペクタパネルの表示／非表示",
        "shortcuts.key_toggle_thirds": "三分割法グリッドの表示切替",
        "shortcuts.key_preview_zoom_reset": "プレビュー拡大・パンを 100% にリセット",
        "shortcuts.key_shortcuts": "このショートカット一覧を開く",
        "shortcuts.key_open_video": "動画ファイルを開く",
        "shortcuts.key_pick_target": "追跡対象の選択ダイアログを開く",
        "shortcuts.key_relock": "現在フレームで対象を再ロック",
        "shortcuts.key_undo": "直前の操作を元に戻す（最大 60 段階）",
        "shortcuts.key_redo": "元に戻した操作をやり直す",
        "shortcuts.key_export": "動画を書き出す",
        "shortcuts.key_exit": "アプリを終了",
        "update.dialog_title": "アップデート確認",
        "update.available_header": "新しいバージョン v{latest} が利用可能です（現在：v{current}）",
        "update.notes_label": "更新内容の概要：",
        "update.notes_empty": "完全な変更履歴は GitHub Releases ページをご確認ください。",
        "update.keep_models_note": "更新のヒント：新しいポータブル版を別フォルダに展開した後、既存の models/ フォルダ（およびカスタム presets/）をコピーしてください。AI モデルの再ダウンロードを防ぎ、安全に移行できます。",
        "update.btn_skip": "このバージョンをスキップ",
        "update.btn_later": "あとで",
        "update.btn_open_releases": "GitHub Releases を開く",
        "update.status_checking": "GitHub で最新バージョンを確認中...",
        "update.badge_new": "⬆ v{ver}",
        "update.up_to_date_body": "すでに最新バージョン（v{version}）をご利用中です。",
        "update.check_failed_body": "現在アップデートを確認できません。\n\n詳細：{err}",
        # v3.4.0 Phase 3: Project Save / Load (.afproj), Relink, Recent Projects & Dirty Guard
        "app.title_with_project": "{app_name} — {project}（{filename}、{w}x{h} @ {fps:.2f}fps）",
        "menu.file.open_project": "プロジェクトを開く (.afproj)...",
        "menu.file.recent_projects": "最近開いたプロジェクト",
        "menu.file.recent_empty": "（最近のプロジェクトはありません）",
        "menu.file.recent_clear": "最近のプロジェクト履歴をクリア",
        "menu.file.save_project": "プロジェクトを保存",
        "menu.file.save_project_as": "名前を付けてプロジェクトを保存...",
        "shortcuts.key_open_project": "プロジェクトファイルを開く (.afproj)",
        "shortcuts.key_save_project": "現在のプロジェクトを保存 (.afproj)",
        "shortcuts.key_save_project_as": "別名でプロジェクトを保存",
        "dialog.open_project_title": "AutoFancam プロジェクトを開く",
        "dialog.save_project_title": "AutoFancam プロジェクトを保存",
        "dialog.project_filter": "AutoFancam プロジェクト (*.afproj);;すべてのファイル (*.*)",
        "dialog.project_save_error_title": "プロジェクト保存エラー",
        "dialog.project_save_error_body": "プロジェクトファイルを保存できませんでした：\n{err}",
        "dialog.project_load_error_title": "プロジェクト読込エラー",
        "dialog.project_load_error_body": "プロジェクトファイルを読み込めませんでした：\n{err}",
        "dialog.project_missing_title": "プロジェクトが見つかりません",
        "dialog.project_missing_body": "ファイルが見つからないため、最近のプロジェクト履歴から削除します：\n{path}",
        "dialog.unsaved_title": "未保存の変更があります",
        "dialog.unsaved_body": "「{name}」には未保存の変更があります。\n続行する前にプロジェクトを保存しますか？",
        "dialog.unsaved_save": "プロジェクトを保存",
        "dialog.unsaved_discard": "変更を破棄",
        "dialog.unsaved_cancel": "キャンセル",
        "dialog.relink_title": "元動画の再リンク",
        "dialog.relink_body": "元の動画ファイルが見つかりません：\n{path}\n\n元の仕様：{w}x{h}、長さ {dur:.1f} 秒。\n移動先の動画ファイルを選択して再リンクしてください。",
        "dialog.relink_locate": "元動画を選択...",
        "dialog.relink_cancel": "キャンセル",
        "dialog.relink_browse_title": "再リンクする元動画を選択",
        "dialog.relink_mismatch_title": "元動画の仕様不一致警告",
        "dialog.relink_mismatch_body": "選択した動画「{filename}」はプロジェクトの元動画情報と一致しません。\n\n元の動画：{exp_w}x{exp_h}、{exp_dur:.1f} 秒\n選択した動画：{act_w}x{act_h}、{act_dur:.1f} 秒\n\n別の動画をリンクすると追跡座標やカット区間がずれる可能性があります。",
        "dialog.relink_reselect": "別のファイルを選択",
        "dialog.relink_continue": "このまま続行",
        "toast.project_saved": "プロジェクトを保存しました：{name}",
        "toast.project_loaded": "プロジェクトを読み込みました：{name}",
        "toast.project_loaded_relinked": "再リンクして読み込みました：{name}（Ctrl+S で新しいパスを保存できます）",
        "status.project_saved": "プロジェクト保存完了：{name}",
        "status.project_loaded": "プロジェクト読込完了：{name}",
        # Phase 1–3 upgrades: segment-aware picking, '?' bidirectional Re-Lock, optional Face DB
        "top.pick_target_segments": "指定区間から対象選択",
        "top.pick_target_segments_tip": "有効な {n} 個のカット区間（計 {dur:.1f} 秒）内のみでキーフレーム抽出・追尾を行います。",
        "menu.tools.pick_target_segments": "指定区間から追尾対象を選択...",
        "menu.tools.face_library": "顔ライブラリ（任意）...",
        "onboard.title_trimmed": "{n} 個の有効区間（計 {dur:.1f} 秒）を設定済み — 追尾対象を選択してください：",
        "onboard.btn_pick_segments": "🎯 指定区間から対象を選択",
        "picker.step_title_segments": "ステップ 1：指定区間内で追尾対象を選択（{n} 区間・計 {dur:.1f} 秒）",
        "picker.step_sub_segments": "以下のキーフレームは保持区間内のみから抽出されています。複数角度で 3〜8 枚選択して自動追尾を開始してください。",
        "picker.facedb_active": "顔DB 有効：{name}",
        "picker.facedb_active_excl": "顔DB 有効：{name}・同グループ {n} 名を除外",
        "picker.sel_facedb_zero": "顔DB 準備完了（{name}）— 0 枚でもそのまま開始可。正面・横・後ろ姿のキーフレームを多く選ぶほど、後ろ姿や遮蔽に強くなります",
        "picker.sel_facedb_boosted": "顔DB ＋ 衣装サンプル {n} 枚選択済み（追尾開始可能）",
        "shortcuts.key_jump_question": "前／次の「?」低信頼マーカーへ移動",
        "toast.relock_bidirectional": "双方向ローカル再ロック完了（前方 {bwd:.1f}s ＋ 後方 {fwd:.1f}s、残り「?」{warnings} 件）。",
        "facedb.pill_off": "顔DB：未設定 ▾",
        "facedb.pill_active": "顔DB：{name} ▾",
        "facedb.pill_active_tip": "オフライン顔DB 判定が有効：{label}（同グループ {n} 名を Impostor Margin で除外）。",
        "facedb.menu_off": "オフ（既定のセッションのみ）",
        "facedb.menu_empty_group": "（メンバー未登録）",
        "facedb.menu_exclude_teammates": "同グループの他メンバーを除外対象にする",
        "facedb.menu_manage": "顔ライブラリを管理...",
        "facedb.dialog_title": "オフライン顔ライブラリ（任意）",
        "facedb.groups_members": "グループ＆メンバー",
        "facedb.add_group": "+ グループ",
        "facedb.add_member": "+ メンバー",
        "facedb.rename": "名前変更",
        "facedb.delete": "削除",
        "facedb.add_group_title": "新規グループ／カテゴリ",
        "facedb.add_group_prompt": "グループまたはカテゴリ名を入力：",
        "facedb.add_member_title": "新規メンバー",
        "facedb.add_member_prompt": "メンバー名を入力：",
        "facedb.rename_title": "名前を変更",
        "facedb.rename_prompt": "新しい名前を入力：",
        "facedb.delete_title": "削除の確認",
        "facedb.delete_group_confirm": "グループ「{name}」と所属メンバーをすべて削除しますか？",
        "facedb.delete_member_confirm": "メンバー「{name}」と登録済みの顔特徴量を削除しますか？",
        "facedb.member_tree_row": "{name}（{n} 件）",
        "facedb.no_member_selected": "メンバー未選択",
        "facedb.select_or_create_hint": "左側でグループとメンバーを作成し、鮮明なソロ写真を 3〜10 枚ドロップしてください。",
        "facedb.member_sub": "{group}  ·  顔特徴サンプル {n} 件登録済み",
        "facedb.drop_title": "鮮明なソロ写真を 3〜10 枚ここにドロップ",
        "facedb.drop_sub": "顔特徴量を自動抽出し、顔なし・複数人・ピンボケ写真を自動除外します。",
        "facedb.browse_photos": "写真を追加...",
        "facedb.browse_dialog_title": "メンバーのソロ参照写真を選択",
        "facedb.samples_header": "登録済みの顔特徴量（元画像は保存されません）",
        "facedb.sample_row": "サンプル #{idx}  ·  顔 {w}×{h}px  ·  信頼 {det:.2f}  ·  鮮明度 {blur:.0f}",
        "facedb.remove_sample": "削除",
        "facedb.clear_samples": "すべて消去",
        "facedb.privacy_note": "完全オフライン分離：512次元顔ベクトルと128pxサムネイルのみ保存し、衣装・全身 Re-ID とは混在させません。",
        "facedb.use_member": "このメンバーで追尾",
        "facedb.close": "閉じる",
        "facedb.importing": "{n} 枚の写真から顔特徴を抽出中...",
        "facedb.importing_file": "処理中（{done}/{total}）：{name}",
        "facedb.import_summary_ok": "{ok} 件の顔サンプルを登録しました。",
        "facedb.import_summary_skipped": "{ok} 件登録・{skip} 枚を自動除外（{details}）。",
        "facedb.import_failed": "写真の取り込みに失敗：{err}",
        "facedb.reason_no_face": "顔未検出",
        "facedb.reason_multi_face": "複数人",
        "facedb.reason_too_small": "顔が小さすぎる",
        "facedb.reason_too_blurry": "ブレ・ぼけ",
        "facedb.reason_mismatch": "別人の可能性",
        "facedb.reason_read_error": "読込エラー",
    },
    LANG_KO: {
        # Main window & Top bar
        "app.title_with_video": "{app_name} — {filename} ({w}x{h} @ {fps:.2f}fps)",
        "top.open_video": "영상 열기",
        "top.pick_target": "대상 선택",
        "top.aspect": "비율:",
        "top.res": "해상도:",
        "top.custom": "사용자 지정",
        "top.save_preset": "프리셋 저장",
        "top.load_preset": "프리셋 불러오기",
        "top.undo": "실행 취소",
        "top.redo": "다시 실행",
        "preview.audio_mute": "음소거",
        "preview.audio_unmute": "음소거 해제",
        "preview.audio_none": "오디오 없음",
        "top.about": "정보",
        "top.tutorial": "가이드",
        "top.language": "언어:",
        "top.cancel": "취소",
        "top.export": "내보내기",
        "status.mode": "모드: {mode}",
        "status.ready": "준비됨 — 영상을 열거나 드래그 앤 드롭하여 직캠 제작을 시작하세요.",
        "status.starting_export": "내보내기 시작 중...",
        "status.cancelling": "취소 중...",
        "status.export_progress": "{pct}% | {fps:.1f} fps | 남은 시간 {m:02d}:{s:02d}",
        "dialog.open_video_title": "원본 영상 열기",
        "dialog.video_filter": "영상 파일 (*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;모든 파일 (*.*)",
        "dialog.file_not_found_title": "파일을 찾을 수 없음",
        "dialog.file_not_found_body": "영상 파일이 존재하지 않습니다:\n{path}",
        "dialog.video_open_error_title": "영상 열기 오류",
        "dialog.video_open_error_body": "영상 정보를 읽지 못했습니다:\n{err}",
        "dialog.frame_read_error_title": "프레임 읽기 오류",
        "dialog.frame_read_error_body": "재잠금용 원본 해상도 프레임을 읽을 수 없습니다.",
        "dialog.save_preset_title": "Studio 프리셋 저장",
        "dialog.load_preset_title": "Studio 프리셋 불러오기",
        "dialog.preset_filter": "JSON 프리셋 (*.json)",
        "dialog.preset_load_error_title": "프리셋 불러오기 오류",
        "dialog.about_title": "{app_name} 정보",
        "dialog.about_body": (
            "<b>{app_name} v{version}</b><br><br>"
            "AI 듀얼 락 직캠 리프레이밍 · 색보정 · 고화질 내보내기 스튜디오.<br><br>"
            "<b>제작자:</b> X(Twitter) <a href=\"https://x.com/maplensakura\" style=\"color:#60A5FA;\">@maplensakura</a><br>"
            "<b>GitHub:</b> <a href=\"https://github.com/maplensakura/AutoFancamStudio\" style=\"color:#60A5FA;\">github.com/maplensakura/AutoFancamStudio</a><br>"
            "<b>후원하기:</b> <a href=\"https://buymeacoffee.com/maplensakura\" style=\"color:#FBBF24;\">Buy Me a Coffee</a> &nbsp;·&nbsp; <b>라이선스:</b> GNU AGPL-3.0<br><br>"
            "<b>하드웨어 모드:</b> {mode}<br>"
            "<b>FFmpeg:</b> {ffmpeg}<br>"
            "<b>FFprobe:</b> {ffprobe}<br>"
            "<b>프리셋 폴더:</b> {presets}<br>"
            "<b>진단 로그:</b> {log}"
        ),
        "dialog.not_found": "찾을 수 없음",
        "dialog.export_title": "직캠 영상 내보내기",
        "dialog.mov_filter": "MOV 영상 (*.mov)",
        "dialog.mp4_filter": "MP4 영상 (*.mp4)",
        "dialog.export_complete_title": "내보내기 완료",
        "dialog.export_complete_body": (
            "저장 경로: {path}\n"
            "인코더: {encoder}  |  {w}x{h} @ {fps:.2f}fps\n"
            "프레임: {frames}  |  오디오: {audio}  |  소요 시간: {elapsed:.1f}초"
        ),
        "dialog.export_error_title": "내보내기 오류",
        "toast.preset_saved": "프리셋 저장됨: {name}",
        "toast.export_cancelled": "내보내기가 취소되었습니다.",
        # Inspector tabs
        "tab.trim": "편집",
        "tab.framing": "구도·안정화",
        # Onboarding & multi-segment trim (v3.3-A)
        "onboard.title": "영상을 불러왔습니다! 시작 방식을 선택하세요:",
        "onboard.btn_trim": "✂️ 먼저 구간 편집",
        "onboard.btn_direct_pick": "🎯 전체 영상에서 대상 선택",
        "timeline.set_in": "시작 [I]",
        "timeline.zoom_out": "-",
        "timeline.zoom_in": "+",
        "timeline.zoom_reset": "{pct}%",
        "timeline.set_out": "종료 [O]",
        "timeline.split": "분할 [S]",
        "timeline.disable_seg": "구간 비활성",
        "timeline.enable_seg": "구간 활성",
        "trim.group_summary": "유지 구간 요약",
        "trim.no_video": "영상을 열면 구간 편집을 시작할 수 있습니다.",
        "trim.summary_text": "유지 {en} / {tot} 구간 · 출력 {eff} / 원본 {full}",
        "trim.shortcut_hint": "단축키: [I] 시작 · [O] 종료 · [S] 분할 · [Del] 활성/비활성 (텍스트 입력 중 자동 차단).",
        "trim.untracked_warn": "안내: 활성 구간 중 추적되지 않은 구간이 있습니다. 재추적을 권장합니다.",
        "trim.group_segments": "구간 목록 및 라벨",
        "trim.label_placeholder": "라벨 (예: intro, chorus, ending_fairy)",
        "trim.seg_start_short": "시작",
        "trim.seg_end_short": "종료",
        "trim.preview_head_short": "▶ 앞",
        "trim.preview_tail_short": "▶ 끝",
        "trim.group_transition": "구간 전환 효과",
        "trim.trans_hard_cut": "하드 컷 (20ms 팝 노이즈 방지)",
        "trim.trans_cross_dissolve": "크로스 디졸브",
        "trim.trans_dip_black": "딥 투 블랙",
        "trim.trans_dip_white": "플래시 화이트",
        "trim.trans_duration": "전환 길이",
        "trim.group_master_fade": "인트로 / 아웃트로 페이드",
        "trim.intro_fade": "인트로 페이드인",
        "trim.outro_fade": "아웃트로 페이드아웃",
        "trim.master_fade_hint": "영상·워터마크·오디오를 함께 순수 검정에서 페이드인/아웃합니다 (구간 전환과 독립).",
        "trim.trans_single_hint": "2개 이상 구간을 활성화하면 병합 전환 효과를 설정할 수 있습니다.",
        "trim.trans_multi_hint": "미리보기 재생 및 병합 출력 시 구간 사이에 실시간 적용됩니다 (색보정 → 전환 → 워터마크).",
        "trim.reset_full": "전체 영상으로 초기화",
        "trim.next_track": "다음: 대상 선택 및 추적 →",
        "trim.smart_cut_group": "스마트 컷 추천",
        "trim.smart_cut_min_gap": "장기 이탈 기준",
        "trim.smart_cut_min_clip": "최소 클립 길이",
        "trim.smart_cut_padding": "앞뒤 여유 (±)",
        "trim.smart_cut_apply": "타임라인에 추천 적용",
        "trim.smart_cut_summary": "장기 이탈 {gaps}구간(총 {missing}) 감지. {keep}개 클립으로 분할 추천.",
        "trim.smart_cut_none": "현재 기준에서 장기 이탈 구간이 없습니다.",
        "toast.smart_cut_detected": "장기 이탈 {gaps}구간({missing}) 감지 — [컷 편집] 탭에서 {keep}개 클립 제안을 확인하세요.",
        "toast.smart_cut_applied": "스마트 컷 추천을 적용했습니다({n}개 클립). Ctrl+Z로 되돌릴 수 있습니다.",
        "toast.relock_done": "재잠금 및 재추적 완료 (남은 경고 {warnings}건).",
        "toast.relock_cancelled": "재잠금이 취소되었습니다.",
        "status.relocking": "재잠금 및 재추적 중...",
        "status.relock_progress": "재잠금 {pct}%  {fps:.0f}fps  ETA {m:02d}:{s:02d}",
        "dialog.relock_error_title": "재잠금 실패",
        "trim.retrack": "대상 재선택 및 추적",
        "picker.keep_ranges_only": "활성 구간만 추출 및 추적 ({n}개, 총 {dur:.1f}s)",
        "toast.trim_mode_ready": "편집 모드: I / O / S / Del 로 편집 후 '다음'을 눌러 추적하세요.",
        "toast.trim_keep_one": "최소 1개 구간은 활성화되어 있어야 합니다.",
        "toast.trim_delete_keep_one": "삭제할 수 없습니다: 최소 1개의 활성 구간이 남아 있어야 합니다.",
        "toast.trim_too_short": "재생 헤드가 구간 경계에 너무 가깝습니다 (최소 0.10s).",
        "tab.color": "색보정",
        "tab.watermark": "워터마크",
        "tab.export": "내보내기",
        "slider.double_click_reset": "라벨을 더블클릭하면 기본값으로 초기화됩니다",
        # Framing tab
        "framing.group_reframe": "리프레임 및 구도",
        "framing.group_custom_res": "사용자 지정 비율 / 해상도 (자동 짝수 Mod-2)",
        "framing.custom_width": "너비:",
        "framing.custom_height": "높이:",
        "framing.custom_ratio_label": "현재 비율: {ratio} (홀수 입력 시 짝수 자동 보정)",
        "framing.custom_ratio_calc": "비율:",
        "framing.custom_apply_ratio": "비율 적용",
        "framing.custom_swap_wh": "가로/세로 전환 ⇄",
        "framing.custom_match_source": "원본 해상도 맞춤",
        "framing.zoom": "확대 (Zoom)",
        "framing.rotation": "회전 (Rotation)",
        "framing.headroom_y": "수직 오프셋 / 머리 위치",
        "framing.vertical_dir_hint": "▼ 여백 늘리기 (-%)  ｜  ▲ 머리 올리기 (+%)",
        "framing.vertical_clamp_zoom1": "1.0x에서는 세로 여유가 없습니다. 확대를 조금 올리면 머리를 위로 올릴 수 있습니다.",
        "framing.vertical_clamp_bottom": "원본 하단 경계에 도달했습니다. 더 올리려면 확대를 조금 높이세요.",
        "framing.vertical_clamp_top": "원본 상단 경계에 도달했습니다. 더 내리려면 확대를 조금 높이세요.",
        "framing.headroom_x": "수평 오프셋",
        "framing.group_smoothing": "카메라 스무딩 (One-Euro + 미세 데드존)",
        "framing.smooth_cutoff": "부드러움 (Cutoff Hz)",
        "framing.micro_deadzone": "One-Euro 미세 데드존 (%)",
        "framing.group_lock": "고정 잠금 및 Y축 댐핑",
        "framing.stationary_lock": "고정 잠금 (Stationary Lock / 삼각대 모드)",
        "framing.lock_deadzone": "잠금 데드존 폭 (% 크롭 너비)",
        "framing.zone_tight": "타이트 Tight",
        "framing.zone_normal": "보통 Normal",
        "framing.zone_tripod": "삼각대 Tripod",
        "framing.deadzone_tag": "모드: {zone} ({pct:.1f}%)  [{tight} 4–8% · {normal} 9–13% · {tripod} 14–20%]",
        "framing.anchor_mode": "앵커 모드:",
        "framing.anchor_smart_core": "스마트 코어 (팔 흔들림 방지)",
        "framing.anchor_bbox_center": "표준 바운딩 박스 중심",
        "framing.vertical_lock": "수직 잠금 / 강한 Y축 댐핑 (상하 흔들림 억제)",
        "framing.vlock_hint": "머리 위 여백은 위의 '수직 오프셋 / 머리 위치' 값을 사용합니다 (기본 0% ≈ 상단 10%).",
        "framing.vertical_stabilize": "세로 영상 손떨림 보정 모드 (9:16 핸드헬드)",
        "framing.vstab_hint_active": "이축 얼굴/상체 코어 손떨림 보정 활성 중 (현재 줌 {zoom:.2f}× · 권장 1.15×–1.20×, 검은 테두리 없음).",
        "framing.vstab_hint_low_zoom": "줌 {zoom:.2f}×에서는 보정 여유가 부족합니다. 최적의 안정화를 위해 1.15×–1.20×로 높이세요.",
        "framing.vstab_hint_detected": "세로 영상이 감지되었습니다. 위 '세로 영상 손떨림 보정 모드'로 핸드헬드 미세 흔들림을 줄일 수 있습니다.",
        "framing.reset": "구도 설정 초기화",
        # Color tab
        "color.wb_eyedropper": "화이트밸런스 스포이드 (흰색/회색 영역 클릭)",
        "color.group_wb": "화이트밸런스",
        "color.temp": "색온도 (Temperature)",
        "color.tint": "색조 (Tint)",
        "color.group_tone": "톤 및 색상",
        "color.exposure": "노출 (EV)",
        "color.contrast": "대비 (Contrast)",
        "color.highlights": "하이라이트",
        "color.shadows": "섀도우",
        "color.saturation": "채도 (Saturation)",
        "color.vibrance": "생동감 (Vibrance)",
        "color.reset": "색보정 초기화",
        "color.histogram_empty": "히스토그램 (RGB / 휘도)",
        "color.wb_short": "WB",
        "color.compare_short": "비교",
        "color.reset_short": "초기화",
        "color.sub_basic": "Basic",
        "color.sub_slice": "Color Slice",
        "color.sub_lut": "3D LUT",
        "color.whites": "흰색 영역 (Whites)",
        "color.blacks": "검정 영역 (Blacks)",
        "color.group_slices": "7-벡터 Color Slice",
        "color.slice_red": "빨강",
        "color.slice_yellow": "노랑",
        "color.slice_green": "초록",
        "color.slice_cyan": "시안",
        "color.slice_blue": "파랑",
        "color.slice_magenta": "마젠타",
        "color.slice_skin": "피부톤 Skin",
        "color.slice_editing": "편집 중: {name}",
        "color.slice_hue": "색조 이동 (Hue)",
        "color.slice_sat": "채도 (Sat)",
        "color.slice_lum": "밀도 / 밝기 (Density)",
        "color.reset_slice": "이 색상 초기화",
        "color.reset_all_slices": "모든 슬라이스 초기화",
        "color.group_lut": "3D LUT (.cube)",
        "color.lut_load": ".cube LUT 불러오기...",
        "color.lut_clear": "지우기",
        "color.lut_none": "불러온 .cube LUT 없음",
        "color.lut_loaded": "{name} ({size}×{size}×{size})",
        "color.lut_missing": "LUT 파일 없음: {name}",
        "color.lut_intensity": "LUT 강도 (Intensity)",
        "color.lut_hint": "표준 17³/33³/65³ Adobe .cube LUT(DOMAIN_MIN/MAX 포함) 지원.",
        "color.dialog_lut_title": "3D .cube LUT 불러오기",
        "color.dialog_lut_filter": "Cube 3D LUT (*.cube);;모든 파일 (*.*)",
        "color.lut_error_title": "LUT 불러오기 오류",
        "color.lut_error_body": ".cube LUT 파일을 분석할 수 없습니다:\n{err}",
        "color.scope_histogram": "히스토그램",
        "color.scope_vectorscope": "벡터스코프",
        "color.vectorscope_empty": "벡터스코프 (Rec.709)",
        "color.skin_roi_btn": "🎯 피부 ROI",
        "color.skin_roi_clear": "×",
        "color.skin_roi_badge": "ROI",
        "color.profile_placeholder": "컬러 프로필...",
        "color.profile_save": "저장",
        "color.profile_delete": "삭제",
        "color.profile_save_title": "컬러 프로필 저장",
        "color.profile_save_prompt": "프로필 이름 (presets/color/*.json에 저장):",
        "color.profile_overwrite_title": "컬러 프로필 덮어쓰기",
        "color.profile_overwrite_body": "컬러 프로필 '{name}'이(가) 이미 있습니다. 덮어쓰시겠습니까?",
        "color.profile_delete_title": "컬러 프로필 삭제",
        "color.profile_delete_body": "컬러 프로필 '{name}'을(를) 삭제하시겠습니까?",
        "color.profile_error_title": "컬러 프로필 오류",
        "color.profile_saved_toast": "컬러 프로필 저장됨: {name}",
        "color.profile_applied_toast": "컬러 프로필 적용됨: {name}",
        "color.profile_deleted_toast": "컬러 프로필 삭제됨: {name}",
        # Watermark tab
        "wm.enable": "워터마크 오버레이 사용",
        "wm.group_logo": "PNG 로고 (투명 배경 지원)",
        "wm.load_png": "PNG 로고 불러오기...",
        "wm.clear": "지우기",
        "wm.no_png": "불러온 PNG 없음",
        "wm.logo_scale": "로고 크기",
        "wm.group_text": "사용자 지정 텍스트",
        "wm.text_placeholder": "예: @SakuraFancam",
        "wm.text_color": "글자 색상",
        "wm.drop_shadow": "그림자 효과",
        "wm.text_size": "글자 크기",
        "wm.group_pos": "불투명도 및 빠른 위치",
        "wm.opacity": "불투명도",
        "wm.pos_top_left": "좌측 상단",
        "wm.pos_top_right": "우측 상단",
        "wm.pos_bottom_left": "좌측 하단",
        "wm.pos_bottom_right": "우측 하단",
        "wm.pos_label_corner": "위치: {pos} (미리보기에서 드래그하여 자유 배치)",
        "wm.pos_label_custom": "위치: 사용자 지정 ({x:.2f}, {y:.2f})",
        "wm.dialog_png_title": "워터마크 PNG 이미지 선택",
        "wm.dialog_png_filter": "PNG 이미지 (*.png);;모든 이미지 (*.png *.webp)",
        "wm.dialog_color_title": "워터마크 글자 색상 선택",
        # Export tab
        "export.group_smart_rec": "원본 분석 및 스마트 추천",
        "export.rec_no_video": "영상을 불러오면 해상도, 비트 심도, 비트레이트를 자동 분석합니다.",
        "export.rec_source_line": "원본: {w}×{h} @ {fps:.2f}fps · {bits} · {codec} · {br} (유효 크롭 {crop_w}×{crop_h})",
        "export.rec_summary_line": "추천: {out_w}×{out_h} · {codec} · {rc}\n이유: {res_reason}; {codec_reason}; {rc_reason}",
        "export.rec_status_active": "● 스마트 추천 적용 중",
        "export.rec_status_custom": "● 사용자 설정 중 (자동 덮어쓰기 중지)",
        "export.rec_auto_apply": "영상 불러올 때 추천 설정 자동 적용",
        "export.rec_reapply": "추천 설정 다시 적용",
        "export.rec_reason_res_4k_vertical": "네이티브 4K 세로 원본 유지",
        "export.rec_reason_res_4k_crop": "2K QHD(1440×2560)로 YouTube/Shorts 1080p 강등 방지 및 IG 2K 선명도 유지",
        "export.rec_reason_res_1080p": "1080p/1440p 유효 크롭에 최적",
        "export.rec_reason_res_720p": "720p 이하 원본에 맞춰 용량 낭비 방지",
        "export.rec_reason_res_matched": "화면 비율 유효 크롭에 맞춤",
        "export.rec_reason_res_custom": "사용자 지정 짝수 해상도 유지",
        "export.rec_reason_codec_h264_nvenc": "8-bit 원본 -> X / IG / TikTok / YouTube 100% 호환 H.264 NVENC 추천",
        "export.rec_reason_codec_h264_cpu": "8-bit 원본 -> X / IG / TikTok / YouTube 100% 호환 H.264 CPU 추천",
        "export.rec_reason_codec_hevc10_nvenc": "10-bit 원본 -> 계조 보존용 H.265 10-bit NVENC 추천",
        "export.rec_reason_codec_hevc10_cpu": "10-bit 원본 -> 계조 보존용 H.265 10-bit CPU 추천",
        "export.rec_reason_rc_auto_match_cap": "원본 비트레이트의 1.25배 이하로 제한",
        "export.rec_reason_rc_cq_master": "충분한 원본 비트레이트로 고화질 CQ 사용",
        "export.rec_reason_rc_cq_high": "원본 비트레이트에 적합한 균형 CQ",
        "export.group_quick": "원클릭 내보내기 프리셋",
        "export.preset_social_2k": "SNS 범용 2K (X / IG / YouTube · H.264 1440p)",
        "export.preset_youtube_4k60_master": "YouTube 4K60 마스터 (H.265 10-bit · CQ 16)",
        "export.preset_social_media": "숏폼 경량 1080p (H.264 1080p · 25M)",
        "export.preset_editing_mezzanine": "편집용 중간 코덱 (ProRes 422 LT · MOV)",
        "export.group_codec": "코덱 및 컨테이너",
        "export.probing_hw": "하드웨어 인코더 감지 중...",
        "export.group_rc": "비트레이트 / 화질 제어",
        "export.mezzanine_note": "ProRes / DNxHR은 선택한 프로파일·해상도·FPS에 따라 비트레이트가 자동 결정됩니다.",
        "export.rc_auto_match": "원본 자동 맞춤 (Auto-Match Source)",
        "export.rc_custom_vbr": "사용자 지정 비트레이트 (VBR)",
        "export.rc_constant_quality": "고정 화질 모드 (CQ / CRF)",
        "export.am_smart_crop": "스마트 크롭 비율 조정 (면적 + 하한)",
        "export.am_match_source": "원본 비트레이트 100% 유지",
        "export.am_load_video": "영상을 불러오면 원본 비트레이트를 확인할 수 있습니다.",
        "export.target_bitrate": "목표 비트레이트",
        "export.vbr_detail": "VBR: 목표 {target:.0f}M · 최대 {maxr:.1f}M · 버퍼 {buf:.0f}M",
        "export.cq_near_lossless": "무손실급 (15)",
        "export.cq_high": "고화질 (18)",
        "export.cq_balanced": "균형 (22)",
        "export.cq_custom": "사용자 지정",
        "export.cq_value_label": "CQ / CRF 값:",
        "export.cq_note": "NVENC는 -rc vbr -cq Q -b:v 0(피크 제한 없음)을 사용합니다. 숫자가 작을수록 고화질입니다.",
        "export.group_fidelity": "컬러 메타데이터 및 오디오",
        "export.preserve_color": "원본 컬러 메타데이터 유지",
        "export.color_meta_default": "컬러: 기본 Rec.709 (영상을 불러오면 자동 감지)",
        "export.color_meta_detected": "감지됨: {cs} / {trc} / {prim} / {rng}",
        "export.copy_audio": "오디오 패스스루 (호환 시 -c:a copy 무손실 복사)",
        "export.audio_none_loaded": "오디오: 불러온 영상 없음",
        "export.audio_no_stream": "오디오: 원본에 오디오 트랙 없음",
        "export.audio_disabled": "오디오: 비활성화 (영상만 출력)",
        "export.audio_copy_ok": "오디오: {codec} -> 무손실 복사 (-c:a copy) → {ext}",
        "export.audio_fallback": "오디오: {codec}은(는) {ext}와 호환되지 않음 -> AAC 320k 자동 변환",
        "export.audio_edited_aac": "오디오: 편집/전환 스무딩 적용됨 -> AAC 320k 재인코딩 (.mp4)",
        "export.audio_edited_pcm": "오디오: 편집/전환 스무딩 적용됨 -> PCM 24-bit 재인코딩 (.mov)",
        "export.group_mode": "다중 구간 내보내기 모드",
        "export.mode_merge": "하나의 영상으로 병합 (Merge)",
        "export.mode_batch": "구간별 개별 파일 일괄 출력 (Batch Split)",
        "export.mode_merge_summary": "유지 {n}개 구간 · {trans} ({dur:.2f}s) · 예상 총 길이 {eff:.1f}s",
        "export.mode_merge_single_summary": "편집된 1개 구간 · 예상 길이 {eff:.1f}s",
        "export.mode_batch_summary": "개별 파일 {n}개 출력 · 총 {eff:.1f}s",
        "export.filename_preview_label": "출력 파일명 미리보기:",
        "export.filename_preview_more": "... (외 {n}개)",
        "status.batch_export_progress": "구간 {idx}/{tot} · {pct}% | {fps:.1f} fps | 남은 시간 {m:02d}:{s:02d}",
        "dialog.batch_export_dir_title": "일괄 내보내기 폴더 선택",
        "dialog.batch_export_complete_title": "일괄 내보내기 완료",
        "dialog.batch_export_complete_body": (
            "{count}개 구간 영상을 내보냈습니다:\n{dir}\n\n"
            "인코더: {encoder} | 오디오: {audio}\n"
            "소요 시간: {elapsed:.1f}초\n\n파일:\n{files}"
        ),
        "export.group_est": "예상 출력 정보",
        "export.est_output": "출력 형식: {fmt} · {w}×{h} @ {fps:.2f}fps",
        "export.est_bitrate": "예상 비트레이트: {prefix}{mbps:.1f} Mbps (비디오)",
        "export.est_filesize_dur": "예상 파일 크기: {prefix}{size} ({dur:.1f}초)",
        "export.est_filesize_none": "예상 파일 크기: -- (영상을 불러오면 계산됩니다)",
        "export.hw_av1_nvenc": "하드웨어 AV1 NVENC 가속이 확인되었습니다.",
        "export.hw_av1_cpu": "AV1은 기본 CPU libsvtav1을 사용합니다 (이 GPU는 AV1 NVENC 미지원).",
        "export.hw_hevc10_probe": "10-bit main10: hevc_nvenc (p010le) 우선, 미지원 시 libx265로 폴백.",
        "export.hw_hevc10_nvenc": "활성 인코더: hevc_nvenc (GPU 10-bit 가속, main10 / p010le).",
        "export.hw_hevc10_cpu": "활성 인코더: CPU libx265 (10-bit main10 / yuv420p10le).",
        "export.hw_hevc8_probe": "8-bit HEVC: hevc_nvenc 우선, 미지원 시 libx265로 폴백.",
        "export.hw_hevc8_nvenc": "활성 인코더: hevc_nvenc (GPU 하드웨어 가속).",
        "export.hw_hevc8_cpu": "활성 인코더: CPU libx265.",
        "export.hw_h264_probe": "8-bit H.264: h264_nvenc 우선, 미지원 시 libx264로 폴백.",
        "export.hw_h264_nvenc": "활성 인코더: h264_nvenc (GPU 하드웨어 가속).",
        "export.hw_h264_cpu": "활성 인코더: CPU libx264.",
        "export.hw_prores": "활성 인코더: prores_ks (CPU, 10-bit 4:2:2 MOV).",
        "export.hw_dnxhr": "활성 인코더: dnxhd / DNxHR (CPU, {pix} MOV).",
        # Timeline bar
        "timeline.prev_frame": "< 이전 프레임",
        "timeline.play": "재생",
        "timeline.pause": "일시정지",
        "timeline.next_frame": "다음 프레임 >",
        "timeline.timecode": "{cur} / {tot}  |  프레임 {f_cur} / {f_tot}",
        "timeline.issues_zero": "빨간 경고: 0",
        "timeline.red_markers": "빨간 경고: {n}",
        "timeline.issues_split": "빨간 경고: {red} · 일시 알림: {yellow}",
        "timeline.prev_issue": "이전 ?",
        "timeline.next_issue": "다음 ?",
        "timeline.relock": "현재 위치 재잠금",
        "timeline.warn_guidance": "안내: 타임라인 '?' 배지 클릭(또는 Alt+좌/우)으로 저신뢰 구간을 찾아 양방향 부분 재연결할 수 있습니다. 녹색 띠는 고신뢰 잠금 구간입니다.",
        # Target Picker dialog
        "picker.window_title": "멀티 프레임 대상 선택 및 AI 자동 추적",
        "picker.step_title": "1단계: 여러 각도에서 추적할 대상 선택",
        "picker.step_sub": (
            "정면·측면·뒷모습 등 4~8장의 키프레임에서 대상 인물을 클릭하세요. "
            "같은 프레임의 겹치지 않는 다른 인물들은 오인식 방지를 위해 자동으로 네거티브 샘플로 등록됩니다."
        ),
        "picker.keyframes": "추출 장수:",
        "picker.resample": "다시 추출",
        "picker.stride": "감지 간격:",
        "picker.stride_auto": "자동 (Auto)",
        "picker.stride_1": "1 (모든 프레임)",
        "picker.stride_n": "{n} ({n}배 빠름)",
        "picker.face": "얼굴 인식:",
        "picker.face_auto": "자동 (CUDA->CPU)",
        "picker.face_cuda": "CUDA",
        "picker.face_cpu": "CPU",
        "picker.face_off": "끄기 (신체 Re-ID만 사용)",
        "picker.selected_badge": "선택됨",
        "picker.sel_zero": "선택됨: 0개 샘플 (4~8장 클릭 권장)",
        "picker.sel_few": "선택됨: {n}개 샘플 ({need}+개 각도 추가 권장)",
        "picker.sel_ready": "선택됨: {n}개 샘플 (추적 준비 완료)",
        "picker.clear": "선택 초기화",
        "picker.ready": "준비됨",
        "picker.cancel": "취소",
        "picker.start": "AI 자동 추적 시작",
        "picker.extracting": "키프레임 추출 중...",
        "picker.extracted": "키프레임 {n}장 추출 완료 ({w}x{h} @ {fps:.1f}fps)",
        "picker.extract_failed": "추출 실패",
        "picker.extract_error_title": "키프레임 추출 오류",
        "picker.init_trackers": "AI 추적 모델 초기화 중...",
        "picker.track_progress": "{done}/{total} ({pct}%) | {fps:.1f} fps | 남은 시간 {m:02d}:{s:02d}",
        "picker.track_done": "완료 ({frames} 프레임, 경고 {warnings}건)",
        "picker.track_cancelled": "추적이 취소되었습니다",
        "picker.track_failed": "추적 실패",
        "picker.track_error_title": "추적 오류",
        "picker.cancelling": "추적 취소 중...",
        "picker.tile_refreshing": "샘플 #{idx} 다시 추출 중 ({ts:.2f}s 부근)...",
        "picker.tile_refreshed": "샘플 #{idx} 업데이트 → {ts:.2f}s ({delta:+.1f}s)",
        "picker.tile_refresh_failed": "샘플 #{idx} 다시 추출 실패: {err}",
        # Preview canvas
        "preview.placeholder": "여기에 영상을 드롭하거나 '영상 열기'를 클릭하세요",
        "preview.thirds": "3분할선",
        "preview.safe_zone": "세이프 존",
        "preview.eyedropper": "WB 스포이드",
        "preview.wb_patch_3": "3×3",
        "preview.wb_patch_5": "5×5",
        "preview.compare": "전후 비교 (길게 누르기)",
        "preview.original_badge": "원본",
        "preview.status_locked": "LOCKED",
        "preview.status_following": "FOLLOWING",
        "preview.status_lost": "LOST",
        "preview.no_video": "영상 없음",
        "preview.zoom_reset": "{pct}%",
        "preview.wb_hover_hud": "WB {sz}×{sz}  R:{r:.0f} G:{g:.0f} B:{b:.0f}",
        "preview.proxy_build": "⚡ 부드러운 프록시",
        "preview.proxy_building": "⏳ 프록시 {pct}% (취소)",
        "preview.proxy_ready": "⚡ 프록시 ON",
        "preview.proxy_ready_segments": "⚡ 프록시(구간)",
        "preview.proxy_rebuild_segments": "유지 구간만 프록시 재생성",
        "preview.audio_scrub": "🎧",
        "preview.proxy_off": "프록시 OFF",
        "preview.hdr_sdr_on": "HDR → SDR",
        "preview.hdr_sdr_off": "HDR 원본",
        "preview.auto_proxy_action": "고부하 4K / HDR 영상 백그라운드 프록시 자동 생성",
        "preview.mode_source": "원본",
        "preview.mode_output": "결과물",
        "timeline.play_loading": "로딩 중...",
        "toast.proxy_ready": "720p 짧은 GOP 프록시 준비 완료! 재생과 스크러빙은 프록시를, 정지 확대·WB·내보내기는 원본을 사용합니다.",
        "toast.proxy_cancelled": "프록시 생성이 취소되었습니다.",
        "toast.proxy_failed": "프록시 생성 실패: {err}",
        "toast.auto_proxy_enabled": "고부하 4K / HDR 영상의 백그라운드 프록시 자동 생성을 켰습니다.",
        "toast.proxy_ready_segments": "유지 구간의 720p 미리보기 프록시가 준비되었습니다.",
        "toast.audio_scrub_enabled": "스크럽 오디오 미리듣기를 켰습니다.",
        "toast.audio_scrub_disabled": "스크럽 오디오 미리듣기를 껐습니다.",
        "toast.auto_proxy_disabled": "백그라운드 프록시 자동 생성을 껐습니다 (필요 시 수동으로 생성할 수 있습니다).",
        "toast.hdr_sdr_toggled_on": "HDR → SDR (BT.709) 톤 매핑을 켰습니다 (미리보기 및 내보내기에 적용).",
        "toast.hdr_sdr_toggled_off": "HDR → SDR 톤 매핑을 껐습니다 (원본 HDR 값 표시).",
        "wm.font_label": "글꼴:",
        "wm.font_default": "(기본 시스템 글꼴)",
        "wm.import_font": "가져오기...",
        "wm.dialog_font_title": "사용자 지정 글꼴 가져오기",
        "wm.dialog_font_filter": "글꼴 파일 (*.ttf *.otf *.ttc);;모든 파일 (*.*)",
        "wm.font_error_title": "글꼴 오류",
        "wm.font_error_body": "선택한 글꼴을 불러올 수 없습니다:\n{err}",
        "wm.align_center_x": "가로 중앙",
        "wm.align_bottom_center": "하단 중앙",
        "wm.pos_x": "X:",
        "wm.pos_y": "Y:",
        "framing.group_auto_zoom": "동적 Auto Zoom",
        "framing.auto_zoom": "Auto Zoom 사용 (펌핑 방지)",
        "framing.auto_zoom_target": "목표 인물 높이 비율",
        "framing.auto_zoom_max": "최대 자동 줌 상한",
        "framing.auto_zoom_deadzone": "호흡 방지 데드존",
        "framing.auto_zoom_damping": "줌 댐핑 부드러움",
        # Re-Lock dialog
        "relock.window_title": "빠른 대상 재잠금 — 프레임 #{frame} ({pts:.2f}s)",
        "relock.info": (
            "프레임 #{frame} ({pts:.2f}s)에서 올바른 대상 인물 박스를 클릭하거나, "
            "원하는 지점을 직접 클릭해 수동 앵커를 지정하세요. 앞뒤 프레임이 부드럽게 자동 보간됩니다."
        ),
        "relock.detecting": "원본 프레임에서 인물 감지 중...",
        "relock.yolo_unavailable": "YOLO 사용 불가 (수동 클릭은 정상 작동): {err}",
        "relock.detected": "{n}명 감지됨 — 인물 박스 또는 원하는 지점을 클릭하세요.",
        "relock.click_first": "먼저 프레임에서 대상 위치를 클릭해 주세요.",
        "relock.cancel": "취소",
        "relock.mode_forward": "구간 끝까지 강제 재추적",
        "relock.ctx_exclude_person": "인물 [{id}] 제외 (대상 아님)",
        "relock.clear_exclusions": "제외 초기화 ({n})",
        "relock.apply": "재잠금 적용",
        "status.excluding": "오인식 인물 제외 및 대상 재탐색 중...",
        "toast.relock_converged": "재잠금이 자동 합류되었습니다 ({tracked:.1f}s 추적, {saved:.1f}s 단축, 남은 빨간 경고 {warnings}건).",
        "toast.exclude_done": "오인식 인물을 제외하고 부분 재추적을 완료했습니다 (활성 제외 {count}건).",
        "toast.exclude_done_converged": "오인식 인물을 제외하고 {tracked:.1f}s 만에 자동 합류했습니다 (활성 제외 {count}건).",
        "toast.exclude_cleared": "세션 제외 {n}건을 모두 초기화했습니다.",
        # Spotlight Guided Tour
        "tutorial.step_counter": "{cur} / {total}",
        "tutorial.btn_prev": "이전",
        "tutorial.btn_next": "다음",
        "tutorial.btn_done": "완료",
        "tutorial.btn_skip": "건너뛰기",
        "tutorial.step1_title": "1. 영상 열기",
        "tutorial.step1_body": (
            "'영상 열기'를 누르거나 직캠 파일을 드래그해 시작하세요. "
            "고용량 4K/10-bit 영상은 미리보기 바의 '⚡ 프록시'로 720p 부드러운 재생이 가능합니다."
        ),
        "tutorial.step2_title": "2. 타임라인 및 파형 편집",
        "tutorial.step2_body": (
            "오디오 파형을 보며 I / O / S 단축키로 구간을 비파괴 편집·분할할 수 있습니다. "
            "Ctrl + 휠로 최대 20배 확대하고 구간 경계를 드래그해 정밀하게 다듬으세요."
        ),
        "tutorial.step3_title": "3. 대상 선택 및 AI 추적",
        "tutorial.step3_body": (
            "'대상 선택'에서 12개 프레임의 주인공을 클릭하면 LED 오인식 방지와 함께 자동 추적됩니다. "
            "가림이 생기면 빨간 경고 구간에서 '재잠금'으로 자연스럽게 복구할 수 있습니다."
        ),
        "tutorial.step4_title": "4. 구도 및 손떨림 보정",
        "tutorial.step4_body": (
            "'구도/안정화' 탭에서 삼각대 고정 모드, 수직 보정, 다이내믹 자동 줌을 조절하세요. "
            "9:16은 기본 2K(1440×2560)로 설정되어 YouTube Shorts와 IG에서 선명하게 유지됩니다."
        ),
        "tutorial.step5_title": "5. 색보정 및 워터마크",
        "tutorial.step5_body": (
            "7색 컬러 슬라이스, Rec.709 피부톤 벡터스코프, .cube 3D LUT로 무대 조명을 보정하세요. "
            "'워터마크' 탭에서는 투명 PNG 로고나 사용자 폰트를 추가해 자유롭게 배치할 수 있습니다."
        ),
        "tutorial.step6_title": "6. 스마트 내보내기",
        "tutorial.step6_body": (
            "8-bit 원본은 SNS 호환성이 뛰어난 2K H.264, 10-bit 원본은 H.265 10-bit를 자동 추천합니다. "
            "'SNS 범용 2K' 원클릭 프리셋과 병합/분할 내보내기를 상황에 맞게 선택하세요."
        ),
        # First-launch AI Model Downloader
        "model_setup.window_title": "최초 실행 AI 모델 설정",
        "model_setup.heading": "필수 AI 모델 다운로드",
        "model_setup.desc": (
            "오픈소스 라이선스 준수 및 경량 배포를 위해 누락된 {count}개의 AI 모델"
            "(총 약 {size_mb:.0f} MB)을 공식 배포처에서 직접 다운로드합니다:\n{target}"
        ),
        "model_setup.license_title": "InsightFace 모델 라이선스 안내 (비상업적 연구 목적 전용)",
        "model_setup.license_body": (
            "InsightFace buffalo_l 얼굴 인식 모델(det_10g.onnx, w600k_r50.onnx)은 비상업적 연구 목적으로만 제공됩니다. "
            "본 배포본에는 포함되지 않으며, 사용자 동의 후 공식 릴리스에서 직접 다운로드됩니다."
        ),
        "model_setup.license_accept": "InsightFace 모델을 비상업적 연구 및 개인 용도로만 사용하는 데 동의합니다.",
        "model_setup.status_pending": "대기 중",
        "model_setup.status_downloading": "다운로드 중...",
        "model_setup.status_done": "설치 완료",
        "model_setup.status_failed": "실패",
        "model_setup.ready": "공식 배포처에서 다운로드할 준비가 되었습니다.",
        "model_setup.downloading": "모델 {idx}/{total} 다운로드 중: {name}...",
        "model_setup.progress_mb": "다운로드 중 {idx}/{total} · {dl_mb:.1f} / {tot_mb:.1f} MB ({pct}%)",
        "model_setup.progress_unknown": "다운로드 중 {idx}/{total} · {dl_mb:.1f} MB...",
        "model_setup.cancelling": "다운로드 취소 중...",
        "model_setup.cancelled": "다운로드가 취소되었으며 임시 파일이 정리되었습니다.",
        "model_setup.failed": "다운로드 실패. 네트워크를 확인한 뒤 '다시 시도'를 눌러 주세요.",
        "model_setup.done": "필수 AI 모델 설치가 모두 완료되었습니다!",
        "model_setup.btn_download": "모델 다운로드",
        "model_setup.btn_retry": "다시 시도",
        "model_setup.btn_cancel": "취소",
        "model_setup.btn_skip": "나중에",
        "model_setup.btn_close": "계속",
        # v3.4.0 Menu Bar, Output Folder, Shortcuts & Update Checker
        "menu.file": "파일 (File)",
        "menu.file.open_video": "영상 열기...",
        "menu.file.save_preset": "프리셋 저장 (.json)...",
        "menu.file.load_preset": "프리셋 불러오기 (.json)...",
        "menu.file.export": "영상 내보내기...",
        "menu.file.open_output_dir": "최근 출력 폴더 열기",
        "menu.file.exit": "종료",
        "menu.edit": "편집 (Edit)",
        "menu.edit.undo": "실행 취소",
        "menu.edit.redo": "다시 실행",
        "menu.edit.trim_in": "시작 인 지점 설정",
        "menu.edit.trim_out": "종료 아웃 지점 설정",
        "menu.edit.trim_split": "현재 위치에서 분할",
        "menu.edit.trim_toggle": "현재 구간 비활성화 / 활성화",
        "menu.edit.trim_reset": "전체 영상으로 초기화",
        "menu.edit.reset_color": "색보정 초기화",
        "menu.view": "보기 (View)",
        "menu.view.source_preview": "원본 전체 화면 미리보기",
        "menu.view.inspector": "우측 속성 패널",
        "menu.view.scope": "색상 스코프 (히스토그램 / 벡터스코프)",
        "menu.view.tracking_overlay": "추적 상태 및 크롭 오버레이",
        "menu.view.thirds": "3분할 구도 가이드",
        "menu.view.safe_zone": "SNS 안전 영역 가이드",
        "menu.view.waveform": "타임라인 오디오 파형",
        "menu.view.zoom_reset": "미리보기 확대 100% 초기화",
        "menu.view.timeline_fit": "타임라인 전체 보기",
        "menu.view.language": "언어 (Language)",
        "menu.tools": "도구 (Tools)",
        "menu.tools.pick_target": "추적 대상 선택...",
        "menu.tools.relock_here": "현재 프레임에서 대상 재고정",
        "menu.tools.clear_exclusions": "세션 제외 목록 초기화 ({n})",
        "menu.tools.auto_proxy": "고용량 영상 자동 백그라운드 프록시",
        "menu.tools.rebuild_seg_proxy": "유지 구간 기준으로 프록시 재생성",
        "menu.tools.audio_scrub": "오디오 스크러빙",
        "menu.tools.hdr_tonemap": "자동 HDR → SDR 톤 매핑",
        "menu.tools.model_manager": "AI 모델 관리 및 다운로드...",
        "menu.tools.model_manager_title": "AI 모델 관리",
        "menu.tools.models_all_ready": "필수 AI 모델이 모두 설치되어 바로 사용할 수 있습니다.",
        "menu.tools.open_presets_dir": "프리셋 폴더 열기",
        "menu.help": "도움말 (Help)",
        "menu.help.tutorial": "대화형 빠른 둘러보기",
        "menu.help.shortcuts": "단축키 목록...",
        "menu.help.check_updates": "업데이트 확인...",
        "menu.help.open_logs_dir": "로그 폴더 열기",
        "menu.help.about": "{app_name} 정보",
        "top.open_output_folder": "폴더 열기",
        "status.open_output_link": "출력 폴더 열기",
        "status.export_done_bar": "내보내기 완료: {name}",
        "dialog.open_output_folder": "출력 폴더 열기",
        "toast.output_folder_missing": "출력 경로를 찾을 수 없습니다: {path}",
        "export.group_last_export": "최근 내보내기 완료",
        "export.open_output_folder_btn": "탐색기에서 출력 파일 표시",
        "shortcuts.title": "키보드 단축키 목록",
        "shortcuts.subtitle": "재생, 다중 구간 편집, 보기 전환 및 작업 흐름 단축키 안내입니다. 텍스트 입력창에 포커스가 있을 때는 단일 키 단축키가 자동으로 일시 중지됩니다.",
        "shortcuts.cat_playback": "재생 및 타임라인 탐색",
        "shortcuts.cat_trim": "다중 구간 트림",
        "shortcuts.cat_view": "미리보기 및 보기 전환",
        "shortcuts.cat_workflow": "파일, 추적 및 편집 워크플로",
        "shortcuts.key_space": "미리보기 재생 / 일시 정지",
        "shortcuts.key_step": "1프레임 뒤로 / 앞으로 이동",
        "shortcuts.key_tl_zoom_in": "타임라인 확대",
        "shortcuts.key_tl_zoom_out": "타임라인 축소",
        "shortcuts.key_tl_reset": "타임라인 전체 보기 (100%)",
        "shortcuts.key_tl_wheel": "커서 기준 타임라인 확대/축소 (1x–20x)",
        "shortcuts.key_tl_pan": "확대된 타임라인 좌우 이동",
        "shortcuts.key_set_in": "현재 위치를 시작 인 지점으로 설정",
        "shortcuts.key_set_out": "현재 위치를 종료 아웃 지점으로 설정",
        "shortcuts.key_split": "현재 위치에서 구간 분할",
        "shortcuts.key_toggle_seg": "현재 구간 비활성화 또는 활성화",
        "shortcuts.key_toggle_preview_mode": "미리보기 원본 / 결과물 화면 전환",
        "shortcuts.key_toggle_inspector": "우측 속성 패널 표시 / 숨기기",
        "shortcuts.key_toggle_thirds": "3분할 구도 가이드 전환",
        "shortcuts.key_preview_zoom_reset": "미리보기 확대 및 이동 100% 초기화",
        "shortcuts.key_shortcuts": "단축키 목록 창 열기",
        "shortcuts.key_open_video": "원본 영상 열기",
        "shortcuts.key_pick_target": "추적 대상 선택 창 열기",
        "shortcuts.key_relock": "현재 프레임에서 대상 재고정",
        "shortcuts.key_undo": "이전 작업 실행 취소 (최대 60단계)",
        "shortcuts.key_redo": "실행 취소한 작업 다시 실행",
        "shortcuts.key_export": "직캠 영상 내보내기",
        "shortcuts.key_exit": "프로그램 종료",
        "update.dialog_title": "업데이트 확인",
        "update.available_header": "새 버전 v{latest}을(를) 사용할 수 있습니다 (현재: v{current})",
        "update.notes_label": "업데이트 요약:",
        "update.notes_empty": "전체 변경 내역은 GitHub Releases 페이지에서 확인하세요.",
        "update.keep_models_note": "업데이트 안내: 새 포터블 압축 파일을 새 폴더에 압축 해제한 뒤 기존 models/ 폴더(및 사용자 presets/)만 복사하면 AI 모델을 다시 다운로드하지 않고 안전하게 업데이트할 수 있습니다.",
        "update.btn_skip": "이 버전 건너뛰기",
        "update.btn_later": "나중에",
        "update.btn_open_releases": "GitHub 다운로드 페이지 열기",
        "update.status_checking": "GitHub에서 최신 버전을 확인하는 중...",
        "update.badge_new": "⬆ v{ver}",
        "update.up_to_date_body": "현재 최신 버전(v{version})을 사용 중입니다.",
        "update.check_failed_body": "지금은 업데이트를 확인할 수 없습니다.\n\n상세 정보: {err}",
        # v3.4.0 Phase 3: Project Save / Load (.afproj), Relink, Recent Projects & Dirty Guard
        "app.title_with_project": "{app_name} — {project} ({filename}, {w}x{h} @ {fps:.2f}fps)",
        "menu.file.open_project": "프로젝트 열기 (.afproj)...",
        "menu.file.recent_projects": "최근 프로젝트",
        "menu.file.recent_empty": "(최근 프로젝트 없음)",
        "menu.file.recent_clear": "최근 프로젝트 목록 지우기",
        "menu.file.save_project": "프로젝트 저장",
        "menu.file.save_project_as": "다른 이름으로 프로젝트 저장...",
        "shortcuts.key_open_project": "저장된 프로젝트 열기 (.afproj)",
        "shortcuts.key_save_project": "현재 프로젝트 저장 (.afproj)",
        "shortcuts.key_save_project_as": "다른 이름으로 프로젝트 저장",
        "dialog.open_project_title": "AutoFancam 프로젝트 열기",
        "dialog.save_project_title": "AutoFancam 프로젝트 저장",
        "dialog.project_filter": "AutoFancam 프로젝트 (*.afproj);;모든 파일 (*.*)",
        "dialog.project_save_error_title": "프로젝트 저장 실패",
        "dialog.project_save_error_body": "프로젝트 파일을 저장할 수 없습니다:\n{err}",
        "dialog.project_load_error_title": "프로젝트 불러오기 실패",
        "dialog.project_load_error_body": "프로젝트 파일을 읽을 수 없습니다:\n{err}",
        "dialog.project_missing_title": "프로젝트 파일을 찾을 수 없음",
        "dialog.project_missing_body": "파일이 더 이상 존재하지 않아 최근 프로젝트 목록에서 제거합니다:\n{path}",
        "dialog.unsaved_title": "저장되지 않은 변경 사항",
        "dialog.unsaved_body": "'{name}'에 저장되지 않은 편집 내용이 있습니다.\n계속하기 전에 프로젝트를 저장하시겠습니까?",
        "dialog.unsaved_save": "프로젝트 저장",
        "dialog.unsaved_discard": "변경 사항 버리기",
        "dialog.unsaved_cancel": "취소",
        "dialog.relink_title": "원본 영상 다시 연결",
        "dialog.relink_body": "프로젝트의 원본 영상 파일을 찾을 수 없습니다:\n{path}\n\n원본 정보: {w}x{h}, {dur:.1f}초.\n이동된 원본 영상을 선택하여 다시 연결하세요.",
        "dialog.relink_locate": "원본 영상 찾기...",
        "dialog.relink_cancel": "취소",
        "dialog.relink_browse_title": "다시 연결할 원본 영상 선택",
        "dialog.relink_mismatch_title": "원본 영상 불일치 경고",
        "dialog.relink_mismatch_body": "선택한 영상 '{filename}'의 규격이 프로젝트에 기록된 원본과 다릅니다.\n\n원본 기록: {exp_w}x{exp_h}, {exp_dur:.1f}초\n선택한 파일: {act_w}x{act_h}, {act_dur:.1f}초\n\n다른 영상을 연결하면 추적 좌표와 편집 구간이 어긋날 수 있습니다.",
        "dialog.relink_reselect": "다른 파일 선택",
        "dialog.relink_continue": "그래도 계속",
        "toast.project_saved": "프로젝트 저장됨: {name}",
        "toast.project_loaded": "프로젝트 불러옴: {name}",
        "toast.project_loaded_relinked": "원본을 다시 연결해 프로젝트를 불러왔습니다: {name} (Ctrl+S로 새 경로 저장)",
        "status.project_saved": "프로젝트 저장됨: {name}",
        "status.project_loaded": "프로젝트 불러옴: {name}",
        # Phase 1–3 upgrades: segment-aware picking, '?' bidirectional Re-Lock, optional Face DB
        "top.pick_target_segments": "지정 구간 대상 선택",
        "top.pick_target_segments_tip": "유지된 {n}개 구간(총 {dur:.1f}초) 내에서만 키프레임을 추출하고 추적합니다.",
        "menu.tools.pick_target_segments": "지정 구간에서 추적 대상 선택...",
        "menu.tools.face_library": "얼굴 라이브러리 (선택)...",
        "onboard.title_trimmed": "{n}개 유지 구간 설정됨(총 {dur:.1f}초) — 추적할 대상을 선택하세요:",
        "onboard.btn_pick_segments": "🎯 지정 구간에서 대상 선택",
        "picker.step_title_segments": "1단계: 지정 유지 구간 내에서 대상 선택 ({n}개 구간 · 총 {dur:.1f}초)",
        "picker.step_sub_segments": "아래 키프레임은 편집한 유지 구간 내에서만 추출되었습니다. 다양한 각도에서 3–8장을 선택한 뒤 자동 추적을 시작하세요.",
        "picker.facedb_active": "얼굴 DB 활성: {name}",
        "picker.facedb_active_excl": "얼굴 DB 활성: {name} · 같은 그룹 {n}명 제외",
        "picker.sel_facedb_zero": "얼굴 DB 준비 완료({name}) — 0장으로도 바로 추적 가능. 정면·측면·뒷모습 키프레임을 많이 선택할수록 뒷모습·가림 구간이 더 안정적입니다",
        "picker.sel_facedb_boosted": "얼굴 DB + 의상 샘플 {n}장 선택됨 (추적 준비 완료)",
        "shortcuts.key_jump_question": "이전 / 다음 '?' 저신뢰 마커로 이동",
        "toast.relock_bidirectional": "양방향 부분 재연결 완료 (이전 {bwd:.1f}초 + 이후 {fwd:.1f}초, 남은 '?' {warnings}건).",
        "facedb.pill_off": "얼굴 DB: 꺼짐 ▾",
        "facedb.pill_active": "얼굴 DB: {name} ▾",
        "facedb.pill_active_tip": "오프라인 얼굴 DB 판정 활성: {label} (Impostor Margin으로 같은 그룹 {n}명 제외).",
        "facedb.menu_off": "꺼짐 (기본 세션 모드)",
        "facedb.menu_empty_group": "(등록된 멤버 없음)",
        "facedb.menu_exclude_teammates": "같은 그룹의 다른 멤버를 제외 대상으로 사용",
        "facedb.menu_manage": "얼굴 라이브러리 관리...",
        "facedb.dialog_title": "오프라인 얼굴 라이브러리 (선택)",
        "facedb.groups_members": "그룹 및 멤버 목록",
        "facedb.add_group": "+ 그룹",
        "facedb.add_member": "+ 멤버",
        "facedb.rename": "이름 변경",
        "facedb.delete": "삭제",
        "facedb.add_group_title": "새 그룹 / 분류",
        "facedb.add_group_prompt": "그룹 또는 분류 이름을 입력하세요:",
        "facedb.add_member_title": "새 멤버",
        "facedb.add_member_prompt": "멤버 이름을 입력하세요:",
        "facedb.rename_title": "이름 변경",
        "facedb.rename_prompt": "새 이름을 입력하세요:",
        "facedb.delete_title": "삭제 확인",
        "facedb.delete_group_confirm": "그룹 '{name}'과(와) 소속 멤버를 모두 삭제할까요?",
        "facedb.delete_member_confirm": "멤버 '{name}'과(와) 저장된 얼굴 특징을 모두 삭제할까요?",
        "facedb.member_tree_row": "{name} ({n}장)",
        "facedb.no_member_selected": "선택된 멤버 없음",
        "facedb.select_or_create_hint": "왼쪽에서 그룹과 멤버를 만든 뒤 선명한 단독 사진 3–10장을 드래그하세요.",
        "facedb.member_sub": "{group}  ·  얼굴 특징 샘플 {n}개 등록됨",
        "facedb.drop_title": "선명한 단독 참고 사진 3–10장을 여기에 드롭",
        "facedb.drop_sub": "얼굴 특징 벡터를 자동 추출하며 얼굴 없음·단체 사진·흐린 사진을 자동 필터링합니다.",
        "facedb.browse_photos": "사진 추가...",
        "facedb.browse_dialog_title": "멤버 단독 참고 사진 선택",
        "facedb.samples_header": "등록된 얼굴 특징 샘플 (원본 사진 미저장)",
        "facedb.sample_row": "샘플 #{idx}  ·  얼굴 {w}×{h}px  ·  신뢰 {det:.2f}  ·  선명도 {blur:.0f}",
        "facedb.remove_sample": "제거",
        "facedb.clear_samples": "전체 삭제",
        "facedb.privacy_note": "완전 오프라인 이중 격리: 512차원 얼굴 벡터와 128px 썸네일만 저장하며 세션 의상/신체 Re-ID와 절대 혼합하지 않습니다.",
        "facedb.use_member": "이 멤버로 추적",
        "facedb.close": "닫기",
        "facedb.importing": "{n}장의 사진에서 얼굴 특징을 추출하는 중...",
        "facedb.importing_file": "처리 중 ({done}/{total}): {name}",
        "facedb.import_summary_ok": "얼굴 샘플 {ok}개를 등록했습니다.",
        "facedb.import_summary_skipped": "{ok}개 등록, {skip}장 자동 제외 ({details}).",
        "facedb.import_failed": "사진 가져오기 실패: {err}",
        "facedb.reason_no_face": "얼굴 없음",
        "facedb.reason_multi_face": "다인 사진",
        "facedb.reason_too_small": "얼굴 너무 작음",
        "facedb.reason_too_blurry": "너무 흐림",
        "facedb.reason_mismatch": "다른 인물 의심",
        "facedb.reason_read_error": "파일 읽기 오류",
    },
}


# =============================================================================
# Hover Tooltips (Plain-language explanations for beginners & pros)
# =============================================================================

TOOLTIPS: dict[str, dict[str, str]] = {
    LANG_EN: {
        # Top bar
        "top.language": "Switch interface language immediately without restarting.",
        "top.aspect": "Output aspect ratio (e.g., 9:16 for YouTube Shorts/TikTok/Reels, 4:5 for Instagram).",
        "top.res": "Output pixel resolution. Higher resolution preserves more detail if the source footage is 4K.",
        "top.quick_codec": "Quick codec switcher synced with the Export tab on the right.",
        "top.save_preset": "Save current framing, stabilization, color, watermark, and export settings to a JSON file.",
        "top.load_preset": "Load previously saved Studio settings from a JSON preset file.",
        "top.undo": "Undo the last framing, color, aspect ratio, reset, or preset change (Ctrl+Z).",
        "top.redo": "Redo the previously undone change (Ctrl+Y / Ctrl+Shift+Z).",
        "top.tutorial": "Replay the 6-step interactive spotlight guided tour at any time.",
        # Framing & Stabilization
        "framing.zoom": (
            "Zooms into the tracked subject (1.0x = full crop height). "
            "Increase for closer upper-body shots; edges are automatically clamped to prevent black borders."
        ),
        "framing.custom_res": "Set any output width and height (320–4320 px). Odd numbers automatically snap to even (mod-2) for FFmpeg and NVENC compatibility.",
        "framing.custom_apply_ratio": "Computes the largest native mod-2 resolution inside your source video matching the entered W:H ratio (e.g. 4:3, 5:7, 21:9).",
        "framing.custom_swap_wh": "Instantly swaps Width and Height to toggle between portrait and landscape.",
        "framing.custom_match_source": "Sets custom output dimensions directly to the source video's resolution (snapped to even pixels).",
        "framing.rotation": (
            "Levels tilted stage footage (-15° to +15°). "
            "Automatically scales slightly inside the frame so no black corners ever appear."
        ),
        "framing.headroom_y": (
            "Adjusts vertical framing offset (head position).\n"
            "• Positive (+%): Raises the subject's head higher (less headroom).\n"
            "• Negative (-%): Lowers the subject (more headroom).\n"
            "Default 0% with Vertical Lock keeps ~10% headroom."
        ),
        "framing.headroom_x": (
            "Shifts the subject slightly left or right inside the output frame for asymmetrical composition."
        ),
        "framing.smooth_cutoff": (
            "One-Euro smoothing cutoff frequency (Hz). "
            "Lower values = silkier, slower camera glide; higher values = snappier response for fast choreography."
        ),
        "framing.micro_deadzone": (
            "v1 per-frame micro-deadzone (%) for the One-Euro filter. "
            "Ignores tiny detection jitters smaller than this threshold (separate from Stationary Lock Deadzone below)."
        ),
        "framing.stationary_lock": (
            "Offline lookahead dual-state tripod lock:\n"
            "• Holds the camera rock-steady while the performer dances in place (no micro-sway).\n"
            "• Smoothly transitions with an S-curve when they walk across the stage."
        ),
        "framing.lock_deadzone": (
            "Horizontal deadzone width (% of crop width) before Stationary Lock unlocks and follows:\n"
            "• Tight (4–8%): Keeps subject tightly centered, unlocks quickly.\n"
            "• Normal (9–13%): Balanced for most K-pop / idol stage choreography.\n"
            "• Tripod (14–20%): Maximum locked stillness like a real tripod camera."
        ),
        "framing.anchor_mode": (
            "Chooses how the horizontal tracking center is computed:\n"
            "• Smart Core: Uses a width-clamped torso median so waving arms or props won't pull the camera.\n"
            "• Standard BBox Center: Uses the raw full bounding box center (more reactive to wide poses)."
        ),
        "framing.anchor_smart_core": (
            "Smart Core (Recommended): Anchors to the stable torso core so outstretched arms don't drag the frame."
        ),
        "framing.anchor_bbox_center": (
            "Standard BBox Center: Tracks the geometric center of the entire detected person box."
        ),
        "framing.vertical_lock": (
            "Heavily damps vertical bounce and jump jitter so the horizon stays steady during energetic dances, "
            "keeping headroom aligned with the 'Headroom / Vertical' slider above."
        ),
        "framing.vertical_stabilize": (
            "Dedicated dual-axis (X & Y) high-frequency shake reduction for native or rotated 9:16 portrait fancams.\n"
            "Uses face/upper-torso anchoring with gentle zoom margin (default 1.18×, adjustable) and guarantees zero black borders."
        ),
        # Color
        "color.wb_eyedropper": (
            "Click this button, then click a neutral white or gray area on the preview (e.g., white shirt or stage floor) "
            "to auto-correct stage lighting color cast. Avoid blown-out highlights (>245)."
        ),
        "color.temp": "Shifts color warmth: negative = cooler/bluer, positive = warmer/yellower.",
        "color.tint": "Balances green vs. magenta cast (useful under LED stage lighting).",
        "color.exposure": "Overall brightness adjustment in photographic stops (EV).",
        "color.contrast": "Expands or softens the difference between darks and brights.",
        "color.highlights": "Recovers or boosts bright areas such as spotlights and illuminated skin.",
        "color.shadows": "Lifts dark stage backgrounds and outfits, or deepens blacks.",
        "color.saturation": "Adjusts intensity of all colors uniformly.",
        "color.vibrance": "Smartly boosts muted colors while protecting already vivid colors and skin tones.",
        "color.histogram": "Live RGB and Rec.709 luminance distribution of the current preview frame (before watermark overlay).",
        "color.compare": "Toggle Before/After comparison to inspect the ungraded image.",
        "color.reset": "Reset all Basic sliders, 7 Color Slices, and loaded 3D LUT back to neutral defaults.",
        "color.whites": "Fine-tunes the brightest white clipping point without shifting midtones.",
        "color.blacks": "Fine-tunes the deepest black floor to deepen stage shadows or lift crushed blacks.",
        "color.slice_panel": "DaVinci Resolve-style 7-vector selective color control with smooth raised-cosine hue windows.",
        "color.slice_skin": "Targeted Skin Tone slice (~20°) with low-saturation gating so pure gray and white backgrounds stay untouched.",
        "color.slice_hue": "Shifts the hue angle of the selected color slice (-30° to +30°).",
        "color.slice_sat": "Boosts or reduces saturation only inside the selected color slice.",
        "color.slice_lum": "Adjusts density/brightness of the selected color slice (lower for richer color density).",
        "color.lut_panel": "Loads a standard Adobe .cube 3D LUT and bakes it together with all controls into a single unified 33³ LUT.",
        "color.lut_intensity": "Blends the loaded .cube 3D LUT from 0% (bypassed) to 100% (full strength).",
        "color.vectorscope": (
            "Rec.709 YCbCr Vectorscope (+Cb right, +Cr up) showing 75%/100% saturation rings, "
            "6 primary targets (R/Mg/B/Cy/G/Yl), and the 123° Skin Tone Line (I-Line) for accurate skin grading."
        ),
        "color.skin_roi": (
            "Enable Skin Scope ROI: drag a box over the subject's face or click once to create an 8%×8% box. "
            "Automatically disables the WB Eyedropper to avoid conflicts."
        ),
        "color.skin_roi_clear": "Clear the Skin Scope ROI and return to full-frame Vectorscope.",
        "color.profile_select": (
            "Apply a standalone Color Profile (Basic / 7-Vector Color Slice / 3D LUT only). "
            "Never alters Framing, Aspect Ratio, Auto Zoom, Watermark, or Export; undoable in 1 step."
        ),
        "color.profile_save": "Save current Basic, Color Slice, and 3D LUT settings to presets/color/*.json.",
        "color.profile_delete": "Delete the currently selected Color Profile JSON file.",
        "timeline.set_in": "Mark playhead as segment start (disables earlier span, recoverable via Undo or re-enable). Shortcut: I.",
        "timeline.zoom_out": "Zoom out timeline. Shortcut: Ctrl + -.",
        "timeline.zoom_in": "Zoom in timeline (up to 20x). Shortcut: Ctrl + = or Ctrl + Wheel.",
        "timeline.zoom_reset": "Reset timeline zoom to 100% (Fit to Window). Shortcut: Shift + Z.",
        "timeline.set_out": "Mark playhead as segment end (disables later span, recoverable via Undo or re-enable). Shortcut: O.",
        "timeline.split": "Split the current segment at the playhead without discarding anything. Shortcut: S.",
        "timeline.toggle_seg": "Toggle the segment under the playhead between kept and skipped (gray). Shortcut: Delete.",
        "trim.segment_toggle": "Include or skip this segment during preview playback, tracking, and export.",
        "trim.segment_jump": "Jump playhead to the start of this segment.",
        "trim.segment_delete": "Delete this segment non-destructively (supports Ctrl+Z Undo and Reset to Full Video).",
        "trim.segment_delete_disabled": "Cannot delete the last remaining or only enabled segment.",
        "trim.label_input": "Optional short label used as filename suffix during Batch Split export (illegal characters auto-cleaned).",
        "trim.seg_start": "Fine-tune this segment's start time (In point). Clamped to avoid overlapping adjacent enabled segments.",
        "trim.seg_end": "Fine-tune this segment's end time (Out point). Clamped to avoid overlapping adjacent enabled segments.",
        "trim.seg_nudge": "Nudge boundary by ±0.10 s with instant preview and 1-step Undo.",
        "trim.preview_head": "Preview 2.5 seconds from segment start and auto-stop (includes Intro fade).",
        "trim.preview_tail": "Preview the last 2.5 seconds to segment end and auto-stop (includes Outro fade).",
        "trim.transition": "Transition effect applied live in Preview and between adjacent enabled segments in Merge mode.",
        "preview.status_pill": "Tracking status badge: Green LOCKED = steady lock, Blue FOLLOWING = smooth tracking, Red LOST = occluded/bridged.",
        "trim.trans_hard_cut": "Direct cut with automatic 20ms audio micro-fade to eliminate clicks.",
        "trim.trans_cross_dissolve": "Overlapping smooth alpha blend between clips paired with audio acrossfade.",
        "trim.trans_dip_black": "Symmetric fade out to pure black and back in (color LUT applied first, watermark stays steady).",
        "trim.trans_dip_white": "Quick flash-to-white transition popular for stage fancams (watermark stays steady).",
        "trim.trans_duration": "Duration of transition between adjacent segments (0.20s-1.00s, auto-clamped to 45% of shorter clip).",
        "trim.master_fade": "Independent post-watermark fade-in/out to pure black for both video and audio. In Batch Split mode, applied individually to each exported clip.",
        "trim.intro_fade": "Fade in video, watermark, and audio from pure black at the beginning (0.10-5.00 s).",
        "trim.outro_fade": "Fade out video, watermark, and audio to pure black at the end (0.10-5.00 s).",
        "trim.reset_full": "Restore the entire source video as a single enabled segment.",
        "trim.next_track": "Open Target Picker and run AI sampling/tracking strictly on enabled segments.",
        "trim.smart_cut_min_gap": "Minimum continuous target absence duration required before suggesting a cut (4–30s). Short 2–3s occlusions are never cut.",
        "trim.smart_cut_min_clip": "Minimum valid clip length (1–10s) used to ignore brief false-positive blips during a long absence.",
        "trim.smart_cut_padding": "Extra breathing margin added before and after each kept clip (0.0–2.0s) so edits feel natural.",
        "trim.smart_cut_apply": "Non-destructively apply suggested cuts to the timeline (gray out absent gaps). Supports Ctrl+Z undo.",
        "picker.keep_ranges_only": "When enabled, 12 keyframes and AI tracking only run inside kept segments (saves time and avoids black/MC frames).",
        # Watermark
        "wm.enable": "Toggle PNG logo and/or custom text watermark overlay on preview and final export.",
        "wm.logo": "Load a transparent PNG logo (alpha channel supported) to overlay on your fancam.",
        "wm.logo_scale": "Logo width relative to the output frame width.",
        "wm.text": "Optional credit text (e.g., your channel handle). Typing automatically enables the watermark.",
        "wm.text_color": "Pick the color of the custom text watermark.",
        "wm.drop_shadow": "Adds a soft dark shadow behind the text so it remains readable over bright stage lights.",
        "wm.text_size": "Text height relative to the output frame width.",
        "wm.opacity": "Transparency of both PNG logo and text (0.0 = invisible, 1.0 = fully solid).",
        "wm.position": "Snap watermark to a corner, or drag it directly on the preview canvas for custom placement.",
        # Export Presets
        "export.preset_social_2k": (
            "Best universal SNS upload (X / Instagram / YouTube Shorts): 9:16 1440×2560 (2K QHD), "
            "H.264 8-bit, Constant Quality CQ 19 — avoids YouTube 1080p downgrade and X H.265 rejection."
        ),
        "export.preset_youtube_4k60_master": (
            "Best for YouTube 4K60 archival uploads: H.265 10-bit (prevents stage light banding), "
            "Constant Quality CQ 16, lossless audio passthrough."
        ),
        "export.preset_social_media": (
            "Best for TikTok / Instagram Reels / YouTube Shorts: 9:16 1080×1920, universally compatible H.264 8-bit, "
            "25 Mbps VBR."
        ),
        "export.preset_editing_mezzanine": (
            "Best for importing into DaVinci Resolve / Premiere / Final Cut: Apple ProRes 422 LT (.mov), "
            "10-bit 4:2:2 intra-frame for butter-smooth timeline editing."
        ),
        # Export Codecs
        "export.codec": (
            "Video compression format and container:\n"
            "• H.264 8-bit: Maximum device/SNS compatibility.\n"
            "• H.265 8-bit: Smaller files than H.264 at similar quality.\n"
            "• H.265 10-bit: Best for concert/stage lighting — prevents ugly color banding in gradients.\n"
            "• ProRes 422 / DNxHR: Large, near-lossless editing intermediates (MOV).\n"
            "• AV1: Highest compression efficiency (CPU libsvtav1 is slower; GPU av1_nvenc requires RTX 40+)."
        ),
        "export.codec_h264_8bit": (
            "H.264 8-bit (.mp4): Most widely compatible format for phones, social apps, and older players."
        ),
        "export.codec_hevc_8bit": (
            "H.265 / HEVC 8-bit (.mp4): Great quality-to-size ratio; hardware-accelerated on modern GPUs."
        ),
        "export.codec_hevc_10bit": (
            "H.265 10-bit main10 (.mp4): Recommended for dark stages & colorful spotlights — "
            "10-bit depth dramatically reduces color banding in fog and lighting gradients."
        ),
        "export.codec_prores_422_proxy": (
            "ProRes 422 Proxy (.mov): Lightweight 10-bit 4:2:2 editing format for fast offline cuts."
        ),
        "export.codec_prores_422_lt": (
            "ProRes 422 LT (.mov): Balanced 10-bit 4:2:2 editing intermediate; smaller than Standard with great quality."
        ),
        "export.codec_prores_422_standard": (
            "ProRes 422 Standard (.mov): Broadcast-grade 10-bit 4:2:2 editing master (large file size)."
        ),
        "export.codec_dnxhr_sq": (
            "DNxHR SQ (.mov, 8-bit 4:2:2): Avid/Resolve standard-quality editing intermediate."
        ),
        "export.codec_dnxhr_hq": (
            "DNxHR HQ (.mov, 8-bit 4:2:2): High-quality editing intermediate for Windows/Resolve workflows."
        ),
        "export.codec_dnxhr_hqx": (
            "DNxHR HQX (.mov, 10-bit 4:2:2): 10-bit mastering intermediate for heavy color grading without banding."
        ),
        "export.codec_av1": (
            "AV1 (.mp4): Next-gen ultra-efficient codec.\n"
            "• CPU (libsvtav1): Works on all PCs with great compression, but encodes slower.\n"
            "• GPU (av1_nvenc): Much faster, automatically used only when verified on RTX 40-series+ GPUs."
        ),
        "export.smart_rec": (
            "Analyzes source resolution, effective 9:16 crop size, bit depth, and bitrate to "
            "suggest an optimal export profile without unnecessarily enlarging small files."
        ),
        "export.rec_auto_apply": "When checked, newly opened videos automatically use the recommended export profile.",
        "export.rec_reapply": "Restore the recommended resolution, codec, and bitrate settings for the current video.",
        # Export Rate Control
        "export.rate_control": (
            "Controls how bitrate and quality are allocated:\n"
            "• Auto-Match Source: Matches your source video's bitrate automatically.\n"
            "• Custom VBR: Sets an exact target Mbps (great for platform upload limits).\n"
            "• Constant Quality (CQ / CRF): Maintains consistent visual quality; lower number = higher quality."
        ),
        "export.rc_auto_match": (
            "Auto-Match Source: Automatically calculates target bitrate from the input video's bitrate."
        ),
        "export.rc_custom_vbr": (
            "Custom VBR: Variable bitrate centered around your chosen target Mbps (10–300 Mbps)."
        ),
        "export.rc_constant_quality": (
            "Constant Quality (CQ / CRF): Allocates more data to complex stage motion and less to static scenes. "
            "Lower number = higher quality and larger file."
        ),
        "export.auto_match_strategy": (
            "How Auto-Match Source scales the source bitrate:\n"
            "• Smart Crop-Scaled: Scales bitrate proportionally to the cropped pixel area (with a quality safety floor) to avoid bloated files.\n"
            "• Match Source (100%): Keeps 100% of the source bitrate for maximum preservation."
        ),
        "export.am_smart_crop": (
            "Smart Crop-Scaled: Adjusts bitrate by output-vs-source pixel ratio with a safe minimum floor."
        ),
        "export.am_match_source": (
            "Match Source (100%): Targets the exact same video bitrate as your original uncropped file."
        ),
        "export.target_bitrate": (
            "Average target video bitrate in Mbps (10–300 Mbps). Higher Mbps preserves fine confetti, LED screens, and fast motion."
        ),
        "export.cq_value": (
            "Constant Quality (CQ / CRF) scale (1–51):\n"
            "• Smaller number = HIGHER quality & larger file (e.g., 15 = near-lossless, 18 = high, 22 = balanced).\n"
            "• Larger number = stronger compression & smaller file."
        ),
        "export.preserve_color": (
            "Preserves source color space, transfer, primaries, and range (e.g., Rec.709) so colors don't look washed out after export."
        ),
        "export.copy_audio": (
            "Copies the original audio stream bit-for-bit (-c:a copy) with zero re-encoding loss whenever the container supports it; "
            "automatically falls back to high-quality AAC 320 kbps if incompatible (e.g., PCM into MP4)."
        ),
        "export.mode": "Choose whether to merge all enabled segments into one video or export each segment as its own file.",
        "export.mode_merge": "Merge all kept segments in order with the selected transition (Hard Cut, Cross Dissolve, Dip to Black/White).",
        "export.mode_batch": "Export each kept segment as a standalone file inside a chosen folder using sanitized segment labels as suffixes.",
        "export.filename_preview": "Live preview of sanitized output filenames based on source name, segment order, labels, and container format.",
        # Timeline & Re-Lock & Picker
        "timeline.scrubber": "Drag to scrub (async coalesced + RAM cache). Drag enabled segment edges to trim In/Out. Waveform shows audio peaks. Ctrl + Wheel zooms (1x-20x), Middle-drag / Shift + Wheel pans, Shift + Z resets. Amber = brief auto-bridged; Red = recommended to inspect; Green = manual re-lock.",
        "timeline.issues": "Two-tier warnings: Red = long loss or switch risk (recommended to check); Amber = brief gap already auto-bridged.",
        "timeline.jump_issue": "Jump straight to the previous/next RED warning segment to inspect or fix.",
        "timeline.relock": (
            "Opens the full-resolution source frame at the current timestamp so you can click the correct performer "
            "and smoothly repair a tracking slip or occlusion."
        ),
        "picker.keyframes": "Number of evenly spaced frames sampled across the video for multi-angle identity building.",
        "picker.stride": (
            "Detection interval during AI tracking:\n"
            "• 1 = detect every frame (most accurate).\n"
            "• 2–5 = faster tracking with motion interpolation in between; Auto chooses based on FPS."
        ),
        "picker.face": (
            "ArcFace facial recognition backend:\n"
            "• Auto / CUDA: Fast & accurate identity lock.\n"
            "• Off: Uses body appearance Re-ID only (faster if faces are tiny or always masked)."
        ),
        "picker.tile_refresh": "Refresh this tile with another frame (+1.5s / -1.5s / +3.0s / -3.0s cycle, clamped to video bounds).",
        "preview.wb_patch": "White balance median sample patch size (3×3 is ideal for small targets like eye sclera; 5×5 averages out heavier noise).",
        "preview.zoom_reset": "Click to reset preview zoom and pan back to 100% fit. Scroll wheel zooms toward cursor; drag to pan.",
        "preview.zoom_in": "Zoom in preview (up to 8x) for precise inspection and WB picking.",
        "preview.zoom_out": "Zoom out preview.",
        "preview.audio_mute": "Mute or unmute preview audio playback.",
        "preview.audio_volume": "Adjust preview playback volume (does not affect exported audio).",
        "preview.audio_scrub": "Play short anti-click audio snippets while scrubbing timeline, dragging segment edges, or nudging bounds.",
        "preview.audio_none": "Source video has no audio stream.",
        "preview.proxy": "Builds a GPU-accelerated 720p short-GOP H.264 proxy (-g 15 -bf 0) for instant scrubbing and silky 60fps playback. Settled zoom >1.5x, WB eyedropper, Re-Lock, and final export always use the original file. Right-click to toggle Auto Background Proxy for heavy 4K / HDR footage.",
        "preview.hdr_sdr": "Detected HDR (PQ/HLG) source. Automatically tone-maps footage to Rec.709 SDR across preview, proxy, AI tracking, and export to prevent washed-out colors. Click to toggle on or off.",
        "preview.mode_source": "Source Full-Frame Preview (F3): Shows the full uncropped original frame with HDR-to-SDR, LUT color grading, WB eyedropper, and (after tracking) live output crop & target tracking box overlays. Output watermark dragging is locked in Source mode.",
        "preview.mode_output": "Output Preview (F3): Shows the final cropped & stabilized output composition (9:16, 2:3, Custom, etc.) with color grading, transitions, watermark, and Intro/Outro fades.",
        "wm.font": "Select a system font or imported custom font for text watermarks.",
        "wm.import_font": "Import a custom .ttf, .otf, or .ttc font file (copied into portable fonts/ folder).",
        "wm.align_center_x": "Snap watermark horizontally to the exact center (X = 50%).",
        "wm.align_bottom_center": "Snap watermark to bottom center (X = 50%, Y = 90%).",
        "framing.auto_zoom": "Smoothly zooms in when the subject walks far away and eases back out when they approach. Uses a large median window, deadband, and heavy damping to prevent pumping.",
        "framing.auto_zoom_target": "Desired subject bounding-box height as a percentage of output frame height (50%–85%).",
        "framing.auto_zoom_max": "Maximum allowed automatic zoom factor to avoid over-cropping distant footage.",
        "framing.auto_zoom_deadzone": "Relative height change threshold (±%) ignored to suppress breathing from arm raises, jumps, or squats.",
        "framing.auto_zoom_damping": "Smoothing multiplier controlling how gradually Auto Zoom reacts to sustained distance changes.",
        "relock.mode": "Unchecked (default): Smart Bridge automatically stops once re-tracking converges cleanly with the healthy downstream track. Checked: forces full re-tracking to the segment end.",
        "relock.clear_exclusions": "Clears all session 'Not Target' exclusions without affecting your original IdentityBank.",
        "relock.apply": "Enriches IdentityBank with the selected person (and negatives), re-tracks the segment, and refreshes stabilization & warnings.",
        "export.open_output_folder": "Open Windows Explorer and highlight the most recently exported file or batch output folder.",
        "update.badge_current": "Current version. Click to check GitHub Releases for updates.",
        "update.badge_available": "A newer release is available on GitHub! Click to view release notes and download.",
        "facedb.pill": "Optional offline Face DB: select a registered member as face referee (never mixed with session body Re-ID) or leave Off for standard workflow.",
        "facedb.use_member": "Activate this member for upcoming target tracking (same-group teammates excluded by default).",
    },
    LANG_ZH_TW: {
        # Top bar
        "top.language": "即時切換介面語言，無須重新啟動程式。",
        "top.aspect": "輸出畫面比例（例如 9:16 適合 YouTube Shorts／TikTok／Reels，4:5 適合 Instagram）。",
        "top.res": "輸出解析度。若原始影片為 4K，選擇較高解析度可保留更多細節。",
        "top.quick_codec": "快速切換輸出編碼格式（與右側「匯出設定」分頁即時同步）。",
        "top.save_preset": "將目前的構圖、穩定化、調色、浮水印與匯出設定存成 JSON 預設檔。",
        "top.load_preset": "從 JSON 預設檔快速套用先前儲存的工作站設定。",
        "top.undo": "復原上一步構圖、調色、比例、重設或套用預設操作（Ctrl+Z）。",
        "top.redo": "重做已復原的操作（Ctrl+Y / Ctrl+Shift+Z）。",
        "top.tutorial": "隨時重新播放 6 步互動聚光燈新手導覽。",
        # Framing & Stabilization
        "framing.zoom": (
            "放大裁切畫面（1.0x 為原始高度滿框）。\n"
            "調大可拉近特寫；程式會自動保護邊界，絕不出現黑邊。"
        ),
        "framing.custom_res": "自由輸入寬高（320–4320 px）。輸入單數會自動進位成偶數（mod-2），避免 FFmpeg / NVENC 編碼報錯。",
        "framing.custom_apply_ratio": "依輸入的 W:H 比例（例如 4:3、5:7、21:9），自動從原片最大原生範圍計算出合適的偶數解析度。",
        "framing.custom_swap_wh": "一鍵對調寬度與高度，快速切換橫向與直向輸出。",
        "framing.custom_match_source": "直接將自訂寬高對齊目前原片的原始解析度（自動偶數化）。",
        "framing.rotation": (
            "修正舞台拍攝歪斜角度（-15° 至 +15°）。\n"
            "系統會自動內縮裁切邊界，確保旋轉後完全沒有黑角。"
        ),
        "framing.headroom_y": (
            "調整畫面垂直構圖位置（頭頂留白）。\n"
            "• 正數 (+%)：將主角頭部拉高（減少頭頂留白）。\n"
            "• 負數 (-%)：將主角向下壓（增加頭頂留白）。\n"
            "開啟「垂直鎖定」時，預設 0% 會保留約 10% 頭頂留白。"
        ),
        "framing.headroom_x": "微調人物在輸出畫面中的左右偏置，方便做出非對稱構圖。",
        "framing.smooth_cutoff": (
            "One-Euro 平滑濾波器的截止頻率 (Hz)：\n"
            "• 數值越小：運鏡越滑順、緩慢（電影感）。\n"
            "• 數值越大：跟隨反應越靈敏，適合高速走位舞步。"
        ),
        "framing.micro_deadzone": (
            "v1 逐格微小死區 (%)，供 One-Euro 平滑濾波使用：\n"
            "忽略小於此比例的 AI 偵測微震（與下方「鎖定死區寬度」分開獨立運作）。"
        ),
        "framing.stationary_lock": (
            "離線前瞻雙狀態「腳架防晃模式」：\n"
            "• 目標原地跳舞／小幅律動時，鏡頭完全鎖死不動，消除左右拉扯感。\n"
            "• 目標真正走位移動時，以流暢 S 曲線平滑跟拍，不生硬卡頓。"
        ),
        "framing.lock_deadzone": (
            "決定人物水平移動多少（佔裁切寬度 %）才解鎖跟拍：\n"
            "• Tight (4–8%)：人物緊貼畫面中央，移動即快速解鎖跟隨。\n"
            "• Normal (9–13%)：大多數偶像舞台直拍的最佳平衡點。\n"
            "• Tripod (14–20%)：極致穩定，宛如真實腳架定鏡拍攝。"
        ),
        "framing.anchor_mode": (
            "決定計算水平追蹤中心的基準方式：\n"
            "• 智慧軀幹核心 (Smart Core)：以寬度夾限鎖定身體軀幹，揮手、舉道具不會把鏡頭拉歪。\n"
            "• 標準人物框中心 (Standard BBox)：直接取整個人物框中心，對大動作展開較敏感。"
        ),
        "framing.anchor_smart_core": "智慧軀幹核心（推薦）：過濾大幅揮手與四肢外擴，避免鏡頭跟著手臂左右晃動。",
        "framing.anchor_bbox_center": "標準人物框中心：直接使用偵測框幾何中心作為追蹤參考點。",
        "framing.vertical_lock": (
            "強力抑制上下跳躍與步伐造成的垂直震盪，讓畫面水平線保持穩定；\n"
            "頭頂高度可直接透過上方「頭頂留白 / 垂直偏移」滑桿微調。"
        ),
        "framing.vertical_stabilize": (
            "專為原生直片或手機旋轉 9:16 直式飯拍設計的雙軸（X 與 Y）高頻防手震模式。\n"
            "以臉部／上半身核心平滑手持高倍微震，啟用時自動提供建議縮放餘量（預設 1.18×，可自由微調）並保證零黑邊。"
        ),
        # Color
        "color.wb_eyedropper": (
            "點擊後在預覽畫面中點選「白色或中性灰」區域（如白襯衫、白色舞台線），\n"
            "即可自動校正舞台偏色（請避開過曝死白區域 >245）。"
        ),
        "color.temp": "調整畫面冷暖色調：往左偏冷藍、往右偏暖黃。",
        "color.tint": "調整綠／洋紅平衡，特別適合修正舞台 LED 燈光偏色。",
        "color.exposure": "以攝影曝光級數 (EV) 調整整體明暗。",
        "color.contrast": "增強或柔和畫面明暗反差。",
        "color.highlights": "拉回過亮的聚光燈與臉部高光細節，或提亮亮部。",
        "color.shadows": "提亮暗部服裝與舞台陰影細節，或加深黑色層次。",
        "color.saturation": "均勻增減畫面所有色彩的濃淡。",
        "color.vibrance": "智慧提升較淡色彩的鮮豔度，同時保護膚色與高飽和區域不溢色。",
        "color.histogram": "即時顯示目前預覽畫面（未疊加浮水印前）的 RGB 與亮度分佈。",
        "color.compare": "切換 Before/After 檢視，快速比對調色前與調色後效果。",
        "color.reset": "將基礎滑桿、7 向量分色與已載入的 3D LUT 全部重設回預設值。",
        "color.whites": "微調畫面最亮的白色邊緣，不會大幅改變中間調亮度。",
        "color.blacks": "微調畫面最暗的黑位，可壓實舞台暗部或還原死黑細節。",
        "color.slice_panel": "仿 DaVinci Resolve Color Slice 的 7 向量分色微調，使用平滑 Raised-Cosine 權重窗自然過渡。",
        "color.slice_skin": "獨立膚色向量（約 20°），附低飽和平滑門控，保護純灰與純白背景不受影響。",
        "color.slice_hue": "微調所選色系的色相角度（-30° 至 +30°）。",
        "color.slice_sat": "僅增強或減淡所選色系的飽和度。",
        "color.slice_lum": "調整所選色系的密度與亮度（數值調低可令色彩更深沉紮實）。",
        "color.lut_panel": "載入標準 Adobe .cube 3D LUT，並與所有調色參數一併烘焙成單一 33³ 統一 LUT。",
        "color.lut_intensity": "控制 .cube 3D LUT 混合強度（0% 完全旁路，100% 全強度）。",
        "color.vectorscope": (
            "標準 Rec.709 YCbCr 矢量示波器（X=+Cb 向右、Y=+Cr 向上），顯示 75%/100% 飽和度參考圓、"
            "6 主色目標點（R/Mg/B/Cy/G/Yl）與 123° 膚色基準線（I-Line），方便精準校正膚色。"
        ),
        "color.skin_roi": (
            "開啟膚色局部檢視：於預覽畫面拖曳選框或單擊（自動建立 8%×8% 方框）框住主角臉部，"
            "示波器將僅顯示該局部像素點；啟用時會自動關閉白平衡滴管。"
        ),
        "color.skin_roi_clear": "一鍵清除膚色局部框，返回全畫面矢量示波器。",
        "color.profile_select": (
            "套用獨立調色預設集（僅改動 Basic / 7 向量分色 / 3D LUT），"
            "完全不會改動構圖、比例、Auto Zoom、浮水印或匯出設定，並支援 1 步復原。"
        ),
        "color.profile_save": "將目前 Basic、Color Slice 與 3D LUT 參數獨立儲存至 presets/color/*.json。",
        "color.profile_delete": "刪除目前所選的調色預設集 JSON 檔案。",
        "timeline.set_in": "將播放頭設為起點（前面會標灰停用，可隨時啟用或 Ctrl+Z 還原）。快捷鍵：I。",
        "timeline.zoom_out": "縮小時間軸檢視比例。快捷鍵：Ctrl + -。",
        "timeline.zoom_in": "放大時間軸檢視比例（最高 20x）。快捷鍵：Ctrl + = 或 Ctrl + 滾輪。",
        "timeline.zoom_reset": "還原時間軸為 100% 全覽（Fit to Window）。快捷鍵：Shift + Z。",
        "timeline.set_out": "將播放頭設為終點（後面會標灰停用，可隨時啟用或 Ctrl+Z 還原）。快捷鍵：O。",
        "timeline.split": "於播放頭位置將目前段落一分為二，不會刪除任何畫面。快捷鍵：S。",
        "timeline.toggle_seg": "切換播放頭所在段落的保留／停用（灰色跳過）狀態。快捷鍵：Delete。",
        "trim.segment_toggle": "勾選即保留此段落參與預覽、追蹤與匯出；取消勾選會變灰跳過。",
        "trim.segment_jump": "將播放頭跳轉至此段落起點。",
        "trim.segment_delete": "刪除此段落（非破壞性操作，支援 Ctrl+Z 復原，按「重設為完整影片」可還原完整時間軸）。",
        "trim.segment_delete_disabled": "無法刪除：至少須保留 1 個啟用段落。",
        "trim.label_input": "選填短標籤，批次獨立輸出時會自動加到檔名尾端（自動清理非法字元）。",
        "trim.seg_start": "精準微調此段落起點（In），自動限制範圍以避免重疊覆蓋相鄰啟用段。",
        "trim.seg_end": "精準微調此段落終點（Out），自動限制範圍以避免重疊覆蓋相鄰啟用段。",
        "trim.seg_nudge": "以 ±0.10 秒步長快速微調邊界，即時預覽並支援單步 Ctrl+Z 還原。",
        "trim.preview_head": "由起點試播 2.5 秒並自動停止（含片頭淡入預覽）。",
        "trim.preview_tail": "由終點前 2.5 秒試播至段尾並自動停止（含片尾淡出預覽）。",
        "trim.transition": "選擇相鄰啟用段落之間的過渡效果，於預覽播放與合併輸出同步即時套用。",
        "preview.status_pill": "追蹤狀態指示：綠燈 LOCKED = 穩定鎖定、藍燈 FOLLOWING = 平順跟隨、紅燈 LOST = 遮擋或橋接中。",
        "trim.trans_hard_cut": "直接硬切並自動加上 20ms 音訊 micro-fade，防止剪接點爆音。",
        "trim.trans_cross_dissolve": "兩段頭尾平滑 alpha 疊化，音訊同步 acrossfade。",
        "trim.trans_dip_black": "對稱漸暗至純黑再漸亮（先套調色，浮水印常駐不閃黑）。",
        "trim.trans_dip_white": "直拍常用閃白轉場（先套調色，浮水印常駐不閃白）。",
        "trim.trans_duration": "轉場時長（0.20s–1.00s，系統會自動限制不超過較短段落的 45%）。",
        "trim.master_fade": "獨立於段落轉場的片頭淡入與片尾淡出，會將畫面、浮水印與音訊同步淡入淡出至純黑。於逐段獨立匯出模式下，會分別套用於每個匯出片段。",
        "trim.intro_fade": "於影片開頭將畫面、浮水印與音訊從純黑平滑淡入（0.10–5.00 秒）。",
        "trim.outro_fade": "於影片結尾將畫面、浮水印與音訊平滑淡出至純黑（0.10–5.00 秒）。",
        "trim.reset_full": "一鍵還原為單一完整啟用影片。",
        "trim.next_track": "開啟選角視窗，僅針對已啟用區段抽樣與 AI 追蹤。",
        "trim.smart_cut_min_gap": "觸發分段建議所需的最短連續離場時間（4–30 秒），避免 2–3 秒短遮擋被誤切。",
        "trim.smart_cut_min_clip": "最短有效片段長度（1–10 秒），自動忽略離場期間誤閃過的短雜訊。",
        "trim.smart_cut_padding": "在每個保留片段前後各多留的緩衝時間（0.0–2.0 秒），讓切入切出更自然。",
        "trim.smart_cut_apply": "無損套用建議至時間軸（將離場段設為灰色停用，支援 Ctrl+Z 還原與手動微調）。",
        "picker.keep_ranges_only": "開啟後 12 張關鍵影格與 AI 追蹤僅會處理保留區段，節省時間並避開黑場／過場無效影格。",
        # Watermark
        "wm.enable": "開啟或關閉預覽與匯出影片上的 PNG Logo／文字浮水印。",
        "wm.logo": "載入去背 PNG Logo（支援半透明 Alpha 通道）疊加於直拍畫面。",
        "wm.logo_scale": "調整 Logo 佔輸出畫面寬度的比例。",
        "wm.text": "輸入自訂署名文字（例如頻道帳號），輸入後會自動啟用浮水印。",
        "wm.text_color": "選擇自訂文字浮水印的字體顏色。",
        "wm.drop_shadow": "替文字加上深色陰影，避免在強烈舞台燈光下看不清楚。",
        "wm.text_size": "調整文字佔輸出畫面寬度的大小比例。",
        "wm.opacity": "控制 PNG Logo 與文字的不透明度（0.0 全透明 ～ 1.0 完全不透明）。",
        "wm.position": "快速對齊至畫面四角，或直接於中央預覽畫布上用滑鼠自由拖曳位置。",
        # Export Presets
        "export.preset_social_2k": (
            "社群通用 2K 首選（X / IG / YouTube Shorts）：\n"
            "9:16 1440×2560（2K QHD）、H.264 8-bit、恆定畫質 CQ 19，避免 YouTube 降為 1080p 且 100% 通過 X 上載。"
        ),
        "export.preset_youtube_4k60_master": (
            "最適合上傳 YouTube 4K60 高畫質母帶：\n"
            "H.265 10-bit（有效防止舞台燈光色帶）、恆定畫質 CQ 16 與無損音訊直通。"
        ),
        "export.preset_social_media": (
            "最適合 TikTok / Instagram Reels / YouTube Shorts：\n"
            "9:16 1080×1920、相容性最高的 H.264 8-bit、25M VBR，手機播放零問題。"
        ),
        "export.preset_editing_mezzanine": (
            "最適合匯入 DaVinci Resolve / Premiere / Final Cut 進階剪輯：\n"
            "Apple ProRes 422 LT (.mov)，10-bit 4:2:2 幀內編碼，時間軸拖拉極度順暢。"
        ),
        # Export Codecs
        "export.codec": (
            "選擇影片壓縮編碼與檔案格式：\n"
            "• H.264 8-bit：裝置與社群平台相容性最高。\n"
            "• H.265 8-bit：同畫質下檔案比 H.264 更小。\n"
            "• H.265 10-bit：舞台暗景與彩燈首選！可大幅減少漸層色帶（Banding）。\n"
            "• ProRes 422 / DNxHR：專業剪輯用中間格式（MOV，檔案較大但剪輯極順）。\n"
            "• AV1：壓縮率最高（CPU libsvtav1 較慢；GPU av1_nvenc 需 RTX 40 系列以上）。"
        ),
        "export.codec_h264_8bit": "H.264 8-bit (.mp4)：相容性最高，幾乎所有手機、瀏覽器與社群 App 皆可直接播放。",
        "export.codec_hevc_8bit": "H.265 / HEVC 8-bit (.mp4)：壓縮效率比 H.264 更高，支援 GPU 硬體加速，畫質與體積均衡。",
        "export.codec_hevc_10bit": (
            "H.265 10-bit main10 (.mp4)：演唱會／舞台燈光首選！\n"
            "10-bit 色深能有效防止煙霧、雷射與暗部漸層產生一圈圈的色帶斷層（Banding）。"
        ),
        "export.codec_prores_422_proxy": "ProRes 422 Proxy (.mov)：最輕量的 10-bit 4:2:2 剪輯代理檔，適合快速粗剪。",
        "export.codec_prores_422_lt": "ProRes 422 LT (.mov)：體積與畫質最均衡的 10-bit 4:2:2 剪輯中間檔。",
        "export.codec_prores_422_standard": "ProRes 422 Standard (.mov)：廣播級 10-bit 4:2:2 剪輯母帶（檔案體積較大）。",
        "export.codec_dnxhr_sq": "DNxHR SQ (.mov, 8-bit 4:2:2)：Avid / Resolve 標準畫質剪輯中間檔。",
        "export.codec_dnxhr_hq": "DNxHR HQ (.mov, 8-bit 4:2:2)：高畫質剪輯中間檔，Windows 剪輯流程相容度極佳。",
        "export.codec_dnxhr_hqx": "DNxHR HQX (.mov, 10-bit 4:2:2)：10-bit 高階剪輯母帶，適合後續重度調色且不易出現色帶。",
        "export.codec_av1": (
            "AV1 (.mp4)：次世代超高壓縮率編碼。\n"
            "• CPU (libsvtav1)：所有電腦皆可用、同碼率畫質極佳，但編碼耗時較長。\n"
            "• GPU (av1_nvenc)：速度極快，僅在系統確認 RTX 40 系列以上硬體支援時自動啟用。"
        ),
        "export.smart_rec": (
            "根據原片解析度、9:16 有效裁切尺寸、是否 10-bit 與原片碼率自動推薦最佳輸出方案，"
            "避免過度放大低清影片或令低碼率影片檔案暴漲。"
        ),
        "export.rec_auto_apply": "勾選後，每次載入新影片都會自動套用推薦方案；手動改動任何參數後會自動切換為自訂設定中。",
        "export.rec_reapply": "一鍵重新套用目前影片的智慧推薦解析度、編碼器與碼率設定。",
        # Export Rate Control
        "export.rate_control": (
            "決定影片碼率與畫質的分配策略：\n"
            "• 自動對齊原始影片：直接參考原片碼率估算，最省心。\n"
            "• 自訂目標碼率 (VBR)：精準指定 Mbps，適合控制上傳檔案大小。\n"
            "• 恆定畫質 (CQ / CRF)：依畫面複雜度自動給碼率；數值越小畫質越高。"
        ),
        "export.rc_auto_match": "自動對齊原始影片：依來源影片碼率自動換算合適的輸出碼率。",
        "export.rc_custom_vbr": "自訂目標碼率 (VBR)：手動設定平均碼率（10–300 Mbps），兼顧動態峰值與檔案體積。",
        "export.rc_constant_quality": (
            "恆定畫質 (CQ / CRF)：動態劇烈（彩帶、閃光燈）時自動拉高碼率保畫質。\n"
            "注意：數值越小＝畫質越高、檔案越大。"
        ),
        "export.auto_match_strategy": (
            "選擇自動對齊原始碼率的換算方式：\n"
            "• 智慧裁切比例縮放：依直拍裁切後的像素面積比例換算碼率（並設畫質下限），避免檔案無謂膨脹。\n"
            "• 完全比照原始碼率 (100%)：直接沿用原片 100% 碼率，極致保留細節。"
        ),
        "export.am_smart_crop": "智慧裁切比例縮放：依輸出與原片像素面積比自動調整碼率，並保留解析度安全下限。",
        "export.am_match_source": "完全比照原始碼率 (100%)：與未裁切的原始影片採用完全相同的視訊碼率。",
        "export.target_bitrate": "設定目標視訊碼率（10–300 Mbps）。舞台彩帶、LED 背景牆或 4K60 建議設定較高碼率。",
        "export.cq_value": (
            "恆定畫質數值（1～51）：\n"
            "• 數值越小＝畫質越高、檔案越大（15 近乎無損、18 高畫質、22 均衡）。\n"
            "• 數值越大＝壓縮越強、檔案越小。"
        ),
        "export.preserve_color": (
            "將原片的色彩空間、Gamma 與色域資訊（如 Rec.709）原封不動寫入輸出檔，\n"
            "避免匯出後在不同播放器出現發灰或色偏。"
        ),
        "export.copy_audio": (
            "當輸出容器相容時，直接以 -c:a copy 無損複製原片音軌（零重新壓縮失真）；\n"
            "若不相容（如 PCM 寫入 MP4）則自動回退至高音質 AAC 320 kbps。"
        ),
        "export.mode": "選擇將保留段落合併成單一影片，或逐段獨立輸出為多個檔案。",
        "export.mode_merge": "按順序將所有啟用段落合併為單一影片，並套用所選轉場效果（硬切、疊化、黑場／閃白）。",
        "export.mode_batch": "將每個啟用段落獨立匯出至指定資料夾，並自動以清理後的段落標籤命名。",
        "export.filename_preview": "依原片檔名、段落序號、標籤與容器格式即時預覽最終輸出檔名。",
        # Timeline & Re-Lock & Picker
        "timeline.scrubber": "拖曳時間軸（非同步合併解碼＋記憶體快取）；移至啟用段邊緣可拖拉微調起止時間。背景為音訊聲浪圖。Ctrl+滾輪縮放（1x–20x），中鍵拖曳／Shift+滾輪平移，Shift+Z 還原全覽。淺黃為短暫自動銜接；紅色為建議檢查；綠線為手動重鎖。",
        "timeline.issues": "兩級警示統計：紅色為較長失聯或高換人風險（建議檢查）；淺黃為短暫遮擋且多已自動銜接。",
        "timeline.jump_issue": "直接跳至上一個／下一個「紅色待檢位」，免除手動逐段尋找。",
        "timeline.relock": (
            "開啟目前時間點的原始解析度畫面，手動點選正確人物或位置，\n"
            "系統會自動局部重追蹤並平滑橋接修復。"
        ),
        "picker.keyframes": "於整支影片等距抽取的關鍵影格數量，用於建立目標人物的多角度特徵庫。",
        "picker.stride": (
            "AI 追蹤時的偵測間隔：\n"
            "• 1 = 逐格偵測（精準度最高）。\n"
            "• 2–5 = 跳格偵測並自動內插補間，追蹤速度倍增；選「自動」將依影片 FPS 決定。"
        ),
        "picker.face": (
            "ArcFace 人臉辨識運算裝置：\n"
            "• 自動 / CUDA：速度快且最能防止多人交錯跳錯人。\n"
            "• 關閉：僅使用人體外觀 Re-ID（當畫面中人物極小或全程戴口罩時可選用）。"
        ),
        "picker.tile_refresh": "於該格前後循環重新抽幀（+1.5s / -1.5s / +3.0s / -3.0s，自動限制於影片範圍內）。",
        "preview.wb_patch": "白平衡中位數取樣範圍（3×3 適合眼白等細微區域，抗邊緣雜訊；5×5 適合大面積牆面／衣物）。",
        "preview.zoom_reset": "點擊還原預覽至 100% 適配大小。滾輪可以游標為中心縮放（1x–8x），拖曳平移畫面。",
        "preview.zoom_in": "放大預覽（最高 8x），方便檢視細節與精準吸色。",
        "preview.zoom_out": "縮小預覽。",
        "preview.audio_mute": "切換預覽聲音靜音／開啟。",
        "preview.audio_volume": "調整預覽播放音量（不影響最終匯出影片音量）。",
        "preview.audio_scrub": "拖曳時間軸、段邊界或微調起止秒數時即時播放聲音微片段，方便對準歌聲斷句位置。",
        "preview.audio_none": "原始影片沒有音軌。",
        "preview.proxy": "以硬體加速建立暫存 720p 短 GOP（-g 15 -bf 0）H.264 代理檔，讓 60fps 播放與拖曳時間軸極速流暢。停定放大（>1.5x）、白平衡吸色、重鎖與最終匯出依然 100% 使用原片。右鍵可切換重型 4K／HDR 影片背景自動建立代理。",
        "preview.hdr_sdr": "偵測到 HDR（PQ／HLG）片源。自動於預覽、代理、AI 追蹤與最終匯出套用統一的 BT.709 SDR 色調映射，避免畫面發灰過曝；點按可手動開關。",
        "preview.mode_source": "原片全畫面預覽（F3）：以原始比例顯示完整畫面，方便剪輯段落、尋找主角出場與精準吸色；支援 HDR→SDR、LUT 調色與 B/A 對比，追蹤後會即時疊加顯示成片裁切框與目標追蹤框（原片模式下已鎖定浮水印避免誤拖）。",
        "preview.mode_output": "成片預覽（F3）：顯示最終裁切與穩定化後的輸出構圖（如 9:16、2:3 或自訂比例），包含調色、轉場、浮水印與片頭片尾淡入淡出效果。",
        "wm.font": "選擇系統內建字型或已匯入的自訂字型套用至文字浮水印。",
        "wm.import_font": "匯入自訂 .ttf / .otf / .ttc 字型（會安全複製至 Portable fonts/ 資料夾）。",
        "wm.align_center_x": "將浮水印一鍵水平置中（X = 50%）。",
        "wm.align_bottom_center": "將浮水印對齊底部正中（X = 50%, Y = 90%）。",
        "framing.auto_zoom": "主角持續遠離時自動平滑拉近，靠近時緩緩拉遠。採用大窗口中位數、防呼吸死區與重阻尼濾波，避免舉手或跳躍時畫面反覆伸縮。",
        "framing.auto_zoom_target": "目標人物框高度佔輸出畫面高度的理想百分比（50%–85%）。",
        "framing.auto_zoom_max": "限制最大自動放大倍率，避免主角距離過遠時過度裁切導致畫質模糊。",
        "framing.auto_zoom_deadzone": "忽略此百分比內（±%）的短暫高度起伏，防止主角舉手、蹲低或跳躍造成呼吸縮放。",
        "framing.auto_zoom_damping": "控制自動縮放反應速度與阻尼柔順度，數值越大越沉穩平滑。",
        "relock.mode": "預設未勾選：採用智能局部橋接，與後方正常軌跡穩定匯合後即自動停止；勾選後將強制重追蹤至段落結尾。",
        "relock.clear_exclusions": "清除本次會話中所有「這不是目標」排斥記錄，不影響原始 IdentityBank。",
        "relock.apply": "將所選主角特徵補入 IdentityBank（並排除同格冒名者），實際重跑追蹤並更新穩定軌跡與紅區警示。",
        "export.open_output_folder": "開啟檔案總管並直接反白最近匯出的成品檔案或批次輸出資料夾。",
        "update.badge_current": "目前版本號。點擊可連線至 GitHub 檢查最新版本。",
        "update.badge_available": "GitHub 已有新版本發布！點擊檢視更新摘要與下載連結。",
        "facedb.pill": "可選式離線人物臉部庫：選取已建檔成員作人臉裁判（絕不與當場服裝 Re-ID 混用），預設未啟用不影響原有流程。",
        "facedb.use_member": "套用此成員作為接下來追蹤的人臉裁判（預設自動排除同組合其他成員）。",
    },
    LANG_JA: {
        # Top bar
        "top.language": "再起動なしで表示言語を即座に切り替えます。",
        "top.aspect": "出力アスペクト比（YouTube Shorts/TikTok/Reels は 9:16、Instagram は 4:5 が定番です）。",
        "top.res": "出力解像度。ソースが 4K の場合、高解像度を選ぶと細部を保てます。",
        "top.quick_codec": "右側の「書き出し」タブと連動するクイックコーデック選択です。",
        "top.save_preset": "現在の構図・安定化・カラー・透かし・書き出し設定を JSON プリセットとして保存します。",
        "top.load_preset": "保存済みの JSON プリセットから設定を一括復元します。",
        "top.undo": "直前の構図・カラー・比率・リセット・プリセット変更を元に戻します (Ctrl+Z)。",
        "top.redo": "元に戻した操作をやり直します (Ctrl+Y / Ctrl+Shift+Z)。",
        "top.tutorial": "6 ステップのインタラクティブ・ガイドツアーをいつでも再生します。",
        # Framing & Stabilization
        "framing.zoom": (
            "追尾対象にズームインします（1.0x = 元フレーム縦幅いっぱい）。\n"
            "アップ寄りの構図に調整でき、黒縁が出ないよう自動で境界保護されます。"
        ),
        "framing.custom_res": "任意の幅と高さ（320〜4320 px）を指定できます。奇数はFFmpeg/NVENC互換のため自動で偶数(mod-2)に補正されます。",
        "framing.custom_apply_ratio": "入力した W:H 比率（例: 4:3、5:7、21:9）に合わせ、元動画から最大の偶数解像度を自動計算します。",
        "framing.custom_swap_wh": "幅と高さをワンクリックで入れ替え、縦横を切り替えます。",
        "framing.custom_match_source": "元動画の解像度（偶数補正済み）にカスタムサイズを合わせます。",
        "framing.rotation": (
            "傾いたステージ映像を水平に補正します（-15°〜+15°）。\n"
            "回転時の四隅の黒角が出ないよう自動で内側へ収めます。"
        ),
        "framing.headroom_y": (
            "縦方向の構図位置（頭上の余白）を調整します。\n"
            "• プラス (+%)：頭を上へ引き上げ（余白を減らす）。\n"
            "• マイナス (-%)：被写体を下へ下げ（余白を増やす）。\n"
            "「縦ロック」オン時の初期値 0% で上端約 10% の余白を保ちます。"
        ),
        "framing.headroom_x": "被写体を画面内で左右に少しずらしたいときに使用します。",
        "framing.smooth_cutoff": (
            "One-Euro 平滑化フィルタのカットオフ周波数 (Hz)：\n"
            "• 値が小さいほど：映画のように滑らかでゆったりしたカメラワーク。\n"
            "• 値が大きいほど：素早いフォーメーション移動に俊敏に追従。"
        ),
        "framing.micro_deadzone": (
            "v1 のフレーム単位微小デッドゾーン (%)：\n"
            "この範囲未満の微細な検出ブレを無視します（下の「ロック・デッドゾーン幅」とは別設定です）。"
        ),
        "framing.stationary_lock": (
            "オフライン先読み・二状態「三脚ロックモード」：\n"
            "• その場で踊っている間はカメラを完全に固定して細かい横揺れを防止。\n"
            "• ステージを移動する瞬間だけ S カーブで滑らかに追従へ移行します。"
        ),
        "framing.lock_deadzone": (
            "定点ロックが解除されて追従を始める横方向の許容幅（クロップ幅に対する %）：\n"
            "• Tight (4–8%)：常に中央付近をキープし、素早く追従。\n"
            "• Normal (9–13%)：多くのダンスステージ映像に最適なバランス。\n"
            "• Tripod (14–20%)：本物の三脚で撮ったような最大限の静止感。"
        ),
        "framing.anchor_mode": (
            "横方向の追尾中心の算出方式：\n"
            "• スマート体幹コア (Smart Core)：胴体中心を基準にするため、腕振りやペンライトでカメラが引っ張られません。\n"
            "• 標準バウンディングボックス中心：全身枠の中心を使用（大きなポーズ変化に敏感）。"
        ),
        "framing.anchor_smart_core": "スマート体幹コア（推奨）：腕の振りや衣装の広がりによる不要な横揺れを抑えます。",
        "framing.anchor_bbox_center": "標準バウンディングボックス中心：検出された人物枠の幾何中心をそのまま追尾します。",
        "framing.vertical_lock": (
            "ジャンプやステップによる上下ブレを強力に抑え、水平線を安定させます。\n"
            "頭上の余白は上の「ヘッドルーム / 縦位置」スライダーで調整できます。"
        ),
        "framing.vertical_stabilize": (
            "ネイティブ縦動画や回転タグ付き9:16縦撮りファンカム専用の2軸（X・Y）高周波手ブレ補正モードです。\n"
            "顔・上半身コア基準で手持ち微ブレを抑え、推奨ズーム余白（初期 1.18×・微調整可）と黒縁ゼロを両立します。"
        ),
        # Color
        "color.wb_eyedropper": (
            "ボタンを押してからプレビュー上の白または無彩色グレー部分をクリックすると、\n"
            "照明の色被りを自動補正します（白飛び >245 の部分は避けてください）。"
        ),
        "color.temp": "色温度を調整します（左＝クール/青み、右＝ウォーム/暖色）。",
        "color.tint": "緑〜マゼンタのバランスを調整します（LED ステージ照明の補正に有効）。",
        "color.exposure": "全体の明るさを露出段数 (EV) 単位で調整します。",
        "color.contrast": "明暗差を強めたり柔らかくしたりします。",
        "color.highlights": "スポットライトや明るい肌の白飛びを抑えたり強調したりします。",
        "color.shadows": "暗い背景や衣装のディテールを持ち上げたり引き締めたりします。",
        "color.saturation": "映像全体の色鮮やかさを均一に調整します。",
        "color.vibrance": "肌色や既に鮮やかな色を守りつつ、淡い色だけを自然に引き上げます。",
        "color.histogram": "現在のプレビュー画像（透かし合成前）のRGBおよび輝度分布を表示します。",
        "color.compare": "Before/After比較を切り替え、グレーディング前後を確認します。",
        "color.reset": "基本スライダー、7ベクターColor Slice、3D LUTをすべてリセットします。",
        "color.whites": "中間調を保ったまま最も明るい白レベルを微調整します。",
        "color.blacks": "最も暗い黒レベルを微調整し、引き締めや黒つぶれの軽減を行います。",
        "color.slice_panel": "DaVinci Resolve風の7ベクター選択的カラー調整。滑らかなRaised-Cosine窓で自然に移行します。",
        "color.slice_skin": "肌色専用スライス（約20°）。低彩度ゲートによりグレーや白背景を保護します。",
        "color.slice_hue": "選択した色の色相角度を微調整します（-30°〜+30°）。",
        "color.slice_sat": "選択した色域のみの彩度を調整します。",
        "color.slice_lum": "選択した色域の濃度・輝度を調整します（下げると色が引き締まります）。",
        "color.lut_panel": "標準Adobe .cube 3D LUTを読み込み、全調整と共に単一の33³ LUTへベイクします。",
        "color.lut_intensity": "読み込んだ.cube 3D LUTの適用強度（0%〜100%）を調整します。",
        "color.vectorscope": (
            "標準 Rec.709 YCbCr ベクトルスコープ（+Cb 右、+Cr 上）。75%/100% 彩度リング、"
            "6 原色ターゲット（R/Mg/B/Cy/G/Yl）、123° スキントーンライン（I-Line）を表示します。"
        ),
        "color.skin_roi": (
            "肌 ROI モード：プレビュー上で顔をドラッグ囲み、または単クリック（自動 8%×8% 枠）すると、"
            "その範囲のピクセルのみ表示します。WB スポイトは自動でオフになります。"
        ),
        "color.skin_roi_clear": "肌 ROI 枠を解除し、全画面ベクトルスコープへ戻ります。",
        "color.profile_select": (
            "独立カラープロファイルを適用（Basic / Color Slice / 3D LUT のみ）。"
            "構図・比率・Auto Zoom・透かし・書き出しは一切変更せず、1ステップで元に戻せます。"
        ),
        "color.profile_save": "現在の Basic・Color Slice・3D LUT 設定を presets/color/*.json に保存します。",
        "color.profile_delete": "選択中のカラープロファイル JSON ファイルを削除します。",
        "timeline.set_in": "再生ヘッドを開始位置に設定（手前はグレーで無効化、復元可能）。ショートカット: I。",
        "timeline.zoom_out": "タイムラインを縮小します。ショートカット: Ctrl + -。",
        "timeline.zoom_in": "タイムラインを拡大します（最大 20x）。ショートカット: Ctrl + = / Ctrl + ホイール。",
        "timeline.zoom_reset": "タイムラインを 100% 全体表示に戻します。ショートカット: Shift + Z。",
        "timeline.set_out": "再生ヘッドを終了位置に設定（後ろはグレーで無効化、復元可能）。ショートカット: O。",
        "timeline.split": "再生ヘッド位置で区間を 2 つに分割します。ショートカット: S。",
        "timeline.toggle_seg": "再生ヘッド位置の区間を有効／無効（スキップ）に切り替えます。ショートカット: Delete。",
        "trim.segment_toggle": "プレビュー・追跡・出力でこの区間を使用するか切り替えます。",
        "trim.segment_jump": "この区間の開始位置へジャンプします。",
        "trim.segment_delete": "この区間を削除します（非破壊編集：Ctrl+Z の取り消しや「フル動画にリセット」で復元可能）。",
        "trim.segment_delete_disabled": "削除不可：有効な区間を少なくとも 1 つ残す必要があります。",
        "trim.label_input": "個別バッチ出力時のファイル名末尾に付くラベル（禁止文字は自動置換）。",
        "trim.seg_start": "この区間の開始位置（In）を微調整します。隣接する有効区間と重ならないよう制限されます。",
        "trim.seg_end": "この区間の終了位置（Out）を微調整します。隣接する有効区間と重ならないよう制限されます。",
        "trim.seg_nudge": "境界を ±0.10 秒刻みで微調整し、即時プレビューと Undo に対応します。",
        "trim.preview_head": "開始位置から 2.5 秒間プレビュー再生して自動停止します（フェードイン込み）。",
        "trim.preview_tail": "終了 2.5 秒前から区間末尾までプレビュー再生して自動停止します（フェードアウト込み）。",
        "trim.transition": "隣接する有効区間へ適用するトランジション。プレビュー再生と結合出力の両方に即時反映されます。",
        "preview.status_pill": "トラッキング状態バッジ：緑 LOCKED = 安定ロック、青 FOLLOWING = スムーズ追従、赤 LOST = 遮蔽・補間中。",
        "trim.trans_hard_cut": "20ms マイクロフェード付きのハードカット（クリック音防止）。",
        "trim.trans_cross_dissolve": "滑らかなアルファブレンドと音声クロスフェード。",
        "trim.trans_dip_black": "純黒へのフェードアウト・イン（透かしは安定維持）。",
        "trim.trans_dip_white": "ライブ撮影向けのホワイトフラッシュ（透かしは安定維持）。",
        "trim.trans_duration": "トランジションの長さ（0.20s–1.00s、短い区間の 45% 以内に自動制限）。",
        "trim.master_fade": "区間トランジションとは独立したフェードイン／アウトです。映像・透かし・音声を同期して純黒へフェードし、分割書き出し時は各クリップに個別適用されます。",
        "trim.intro_fade": "冒頭で映像・透かし・音声を純黒から滑らかにフェードインします（0.10–5.00 秒）。",
        "trim.outro_fade": "末尾で映像・透かし・音声を純黒へ滑らかにフェードアウトします（0.10–5.00 秒）。",
        "trim.reset_full": "動画全体を 1 つの有効区間に戻します。",
        "trim.next_track": "ターゲット選択を開き、有効区間のみ追跡します。",
        "trim.smart_cut_min_gap": "カット提案を行う最短の連続不在時間（4〜30秒）。2〜3秒の一時遮蔽では分割しません。",
        "trim.smart_cut_min_clip": "最短有効クリップ長（1〜10秒）。不在中の誤検出ノイズを除外します。",
        "trim.smart_cut_padding": "各有効区間の前後に追加する自然な余白時間（0.0〜2.0秒）。",
        "trim.smart_cut_apply": "提案をタイムラインに非破壊適用します（不在区間を無効化、Ctrl+Z対応）。",
        "picker.keep_ranges_only": "有効時、12 枚のキーフレーム抽出と AI 追跡を有効区間のみに限定します。",
        # Watermark
        "wm.enable": "プレビューおよび書き出し映像への透かし（ロゴ／テキスト）表示を切り替えます。",
        "wm.logo": "透過 PNG ロゴ（アルファチャンネル対応）を読み込んで重ねます。",
        "wm.logo_scale": "出力フレーム幅に対するロゴの表示サイズ比率です。",
        "wm.text": "チャンネル名などのクレジット文字。入力すると自動で透かしが有効になります。",
        "wm.text_color": "テキスト透かしの文字色を選択します。",
        "wm.drop_shadow": "文字の背後に影を付け、強いステージ照明の上でも読みやすくします。",
        "wm.text_size": "出力フレーム幅に対する文字サイズ比率です。",
        "wm.opacity": "ロゴとテキスト全体の不透明度（0.0 透明 〜 1.0 不透明）。",
        "wm.position": "四隅へワンクリック配置、またはプレビュー画面上でドラッグして自由配置できます。",
        # Export Presets
        "export.preset_social_2k": (
            "SNS 汎用 2K 定番（X / Instagram / YouTube Shorts）：\n"
            "9:16 1440×2560 (2K QHD)、H.264 8-bit、CQ 19。YouTube の 1080p 降格や X の H.265 拒否を回避します。"
        ),
        "export.preset_youtube_4k60_master": (
            "YouTube 4K60 高画質投稿に最適：\n"
            "H.265 10-bit（照明のバンディング防止）、固定品質 CQ 16、無劣化音声コピー。"
        ),
        "export.preset_social_media": (
            "TikTok / Instagram Reels / YouTube Shorts に最適：\n"
            "9:16 1080×1920、互換性最高の H.264 8-bit、25M VBR。"
        ),
        "export.preset_editing_mezzanine": (
            "DaVinci Resolve / Premiere / Final Cut での再編集向け：\n"
            "Apple ProRes 422 LT (.mov)、10-bit 4:2:2 でタイムライン編集が非常に軽快です。"
        ),
        # Export Codecs
        "export.codec": (
            "映像コーデックとコンテナ形式を選択します：\n"
            "• H.264 8-bit：スマホ・SNS で最も高い互換性。\n"
            "• H.265 8-bit：同画質で H.264 より軽量。\n"
            "• H.265 10-bit：暗所・ステージ照明に最適！グラデーションの縞模様（バンディング）を防ぎます。\n"
            "• ProRes 422 / DNxHR：編集用中間フォーマット（MOV）。\n"
            "• AV1：最高効率（CPU libsvtav1 は低速、GPU av1_nvenc は RTX 40 以降が必要）。"
        ),
        "export.codec_h264_8bit": "H.264 8-bit (.mp4)：あらゆるスマホ・ブラウザ・SNS で確実に再生できる定番形式。",
        "export.codec_hevc_8bit": "H.265 / HEVC 8-bit (.mp4)：高効率かつ GPU 加速対応で画質と容量のバランスが良好。",
        "export.codec_hevc_10bit": (
            "H.265 10-bit main10 (.mp4)：ライブ照明・スモーク映像に最適！\n"
            "10-bit 階調により暗いグラデーションの段差（カラーバンディング）を劇的に軽減します。"
        ),
        "export.codec_prores_422_proxy": "ProRes 422 Proxy (.mov)：軽量な 10-bit 4:2:2 編集用プロキシ形式。",
        "export.codec_prores_422_lt": "ProRes 422 LT (.mov)：容量と画質のバランスに優れた 10-bit 4:2:2 編集用中間形式。",
        "export.codec_prores_422_standard": "ProRes 422 Standard (.mov)：放送・仕上げ品質の 10-bit 4:2:2 マスター形式（大容量）。",
        "export.codec_dnxhr_sq": "DNxHR SQ (.mov, 8-bit 4:2:2)：Avid / Resolve 標準品質の編集用中間形式。",
        "export.codec_dnxhr_hq": "DNxHR HQ (.mov, 8-bit 4:2:2)：高品質な編集用中間形式（Windows 環境と高相性）。",
        "export.codec_dnxhr_hqx": "DNxHR HQX (.mov, 10-bit 4:2:2)：本格的なグレーディングに耐える 10-bit 編集マスター形式。",
        "export.codec_av1": (
            "AV1 (.mp4)：次世代の超高圧縮コーデック。\n"
            "• CPU (libsvtav1)：全環境で動作し高効率ですがエンコードに時間がかかります。\n"
            "• GPU (av1_nvenc)：超高速ですが RTX 40 シリーズ等の対応 GPU が検出された場合のみ使用されます。"
        ),
        "export.smart_rec": (
            "元動画の解像度・有効クロップ・ビット深度・ビットレートから最適な書き出し設定を提案し、"
            "不要な拡大やファイル肥大化を防ぎます。"
        ),
        "export.rec_auto_apply": "オンにすると、新しい動画を読み込んだ際に推奨設定を自動適用します。",
        "export.rec_reapply": "現在の動画に対する推奨の解像度・コーデック・ビットレートを再適用します。",
        # Export Rate Control
        "export.rate_control": (
            "ビットレート・画質の制御方式：\n"
            "• ソースに自動一致：元動画のビットレートを基準に自動設定。\n"
            "• カスタム VBR：目標 Mbps を直接指定。\n"
            "• 固定品質 (CQ / CRF)：シーンの複雑さに応じて自動配分。値が小さいほど高画質です。"
        ),
        "export.rc_auto_match": "ソースに自動一致：元動画のビットレートから適正値を自動算出します。",
        "export.rc_custom_vbr": "カスタム VBR：指定した目標ビットレート（10〜300 Mbps）を中心に可変制御します。",
        "export.rc_constant_quality": (
            "固定品質 (CQ / CRF)：激しい動きや紙吹雪には自動で高ビットレートを配分。\n"
            "値が小さいほど高画質・大容量になります。"
        ),
        "export.auto_match_strategy": (
            "ソース一致時のスケーリング方式：\n"
            "• スマートクロップ比率調整：クロップ後の画素面積比に合わせて最適化（下限保護付き）し容量肥大を防ぎます。\n"
            "• ソースそのまま (100%)：元動画のビットレートを 100% 維持します。"
        ),
        "export.am_smart_crop": "スマートクロップ比率調整：出力と元映像の面積比に応じて最適化し、最低品質下限を保証します。",
        "export.am_match_source": "ソースそのまま (100%)：クロップ前の元動画と同一のビデオビットレートを目標にします。",
        "export.target_bitrate": "平均目標ビットレート（10〜300 Mbps）。4K60 や紙吹雪・LED 背景では高めを推奨します。",
        "export.cq_value": (
            "固定品質 (CQ / CRF) スケール（1〜51）：\n"
            "• 数値が小さいほど高画質＆大容量（15=ニアロスレス、18=高画質、22=バランス）。\n"
            "• 数値が大きいほど高圧縮＆小容量。"
        ),
        "export.preserve_color": (
            "元動画の色空間・ガンマ・色域（Rec.709 等）を保持し、書き出し後の色褪せや色ズレを防ぎます。"
        ),
        "export.copy_audio": (
            "コンテナ互換時は元音声を -c:a copy で無劣化コピーします。\n"
            "非互換時（MP4 に PCM 等）は自動で高品質な AAC 320 kbps へ変換されます。"
        ),
        "export.mode": "有効区間を 1 本に結合するか、区間ごとに個別ファイルで書き出すか選択します。",
        "export.mode_merge": "選択中のトランジション（ハードカット・ディゾルブ・黒／白フェード）で結合出力します。",
        "export.mode_batch": "指定フォルダへ各区間を個別ファイルとして書き出します（ラベルを安全化して付与）。",
        "export.filename_preview": "元ファイル名・番号・ラベル・形式から生成される出力ファイル名のプレビューです。",
        # Timeline & Re-Lock & Picker
        "timeline.scrubber": "ドラッグでスクラブ（非同期統合＋RAMキャッシュ）。有効区間の端をドラッグして開始/終了を微調整。背景は音声波形。Ctrl+ホイール拡大縮小（1x–20x）、中ボタン/Shift+ホイール移動、Shift+Zリセット。黄=短時間自動復帰、赤=要確認、緑=手動再ロック。",
        "timeline.issues": "2段階警告：赤＝長時間の見失い・誤追尾リスク（確認推奨）、黄＝自動復帰済みの短時間ブレ。",
        "timeline.jump_issue": "前後の「赤警告（要確認）」区間へ直接ジャンプします。",
        "timeline.relock": (
            "現在フレームの原寸ソース画像を開き、正しい対象をクリックして\n"
            "追尾ズレや遮蔽区間を滑らかに修復します。"
        ),
        "picker.keyframes": "動画全体から等間隔で抽出するキーフレーム数。多角度から対象特徴を学習します。",
        "picker.stride": (
            "AI 追尾時の検出間隔：\n"
            "• 1 = 全フレーム検出（最高精度）。\n"
            "• 2〜5 = 補間を併用して高速化。「自動」は FPS に応じて最適化します。"
        ),
        "picker.face": (
            "ArcFace 顔認識バックエンド：\n"
            "• 自動 / CUDA：高速かつ高精度に本人を識別。\n"
            "• オフ：体型・衣装 Re-ID のみを使用（顔が極小または常時マスク時に有用）。"
        ),
        "picker.tile_refresh": "この枠の前後から再抽出（+1.5s / -1.5s / +3.0s / -3.0s の循環、動画範囲内に制限）。",
        "preview.wb_patch": "WB 中央値サンプリング範囲（3×3 は白目など細部に最適、5×5 は広範囲向け）。",
        "preview.zoom_reset": "クリックで 100% 表示にリセット。ホイールでカーソル中心ズーム（1x–8x）、ドラッグでパン移動。",
        "preview.zoom_in": "プレビューを拡大（最大 8x）。細部確認やスポイト取得に便利です。",
        "preview.zoom_out": "プレビューを縮小。",
        "preview.audio_mute": "プレビュー音声のミュートを切り替えます。",
        "preview.audio_volume": "プレビュー再生音量を調整します（書き出し音声には影響しません）。",
        "preview.audio_scrub": "タイムラインや区間端のドラッグ・微調整時に短い音声を即時再生し、歌の切れ目を合わせやすくします。",
        "preview.audio_none": "元動画に音声トラックがありません。",
        "preview.proxy": "GPU 加速で 720p 短GOP（-g 15 -bf 0）代理ファイルを生成し、60fps 再生とタイムラインスクラブを高速化します。停止拡大・WB取得・再ロック・書き出しは原画を使用します。右クリックで重い 4K／HDR 動画の自動代理生成を切り替えられます。",
        "preview.hdr_sdr": "HDR（PQ／HLG）素材を検出しました。プレビュー・代理・AI 追跡・書き出しで統一された BT.709 SDR トーンマッピングを自動適用し、白飛びや色褪せを防ぎます。クリックで切替可能。",
        "preview.mode_source": "元動画フルフレーム表示（F3）：トリミング前の元映像全体を表示し、カット編集や推しの登場位置確認に便利です。HDR→SDR・LUT 色補正・WB スポイトに対応し、トラッキング後は出力クロップ枠と追尾枠を重ねて表示します（透かしドラッグはロックされます）。",
        "preview.mode_output": "出力プレビュー（F3）：最終的なクロップ・手ブレ補正後の出力構図（9:16・2:3・カスタム等）を色補正・トランジション・透かし・フェード込みで表示します。",
        "wm.font": "テキスト透かしに使用するシステムフォントまたはカスタムフォントを選択します。",
        "wm.import_font": "カスタム .ttf / .otf / .ttc フォントを読み込みます（fonts/ フォルダへ安全にコピー）。",
        "wm.align_center_x": "透かしを水平中央（X = 50%）に揃えます。",
        "wm.align_bottom_center": "透かしを下部中央（X = 50%, Y = 90%）に揃えます。",
        "framing.auto_zoom": "被写体が離れたときに自動で滑らかにズームインし、近づくと戻します。大窓中央値・デッドゾーン・強ダンピングでポンピングを防ぎます。",
        "framing.auto_zoom_target": "出力画面の高さに対する被写体バウンディングボックス高さの目標比率（50%〜85%）。",
        "framing.auto_zoom_max": "過度の拡大による画質低下を防ぐ自動ズーム上限倍率。",
        "framing.auto_zoom_deadzone": "腕上げ・ジャンプ・しゃがみによる一時的な高さ変化（±%）を無視して呼吸揺れを抑えます。",
        "framing.auto_zoom_damping": "距離変化に対するズーム追従の滑らかさ（大きいほど重厚で安定）。",
        "relock.mode": "未チェック（既定）：スマート局所ブリッジで正常軌跡に合流すると自動停止します。チェックすると区間末尾まで強制再追跡します。",
        "relock.clear_exclusions": "セッション中の「対象外」除外リストをすべてクリアします。",
        "relock.apply": "選択した人物の特徴を IdentityBank に補強して再追跡し、安定化軌跡と警告マーカーを更新します。",
        "export.open_output_folder": "エクスプローラーを開き、直近に書き出したファイルまたは出力フォルダを選択表示します。",
        "update.badge_current": "現在のバージョンです。クリックすると GitHub で更新を確認します。",
        "update.badge_available": "新しいバージョンが GitHub に公開されています。クリックして詳細とダウンロードページを開きます。",
        "facedb.pill": "任意のオフライン顔DB：登録メンバーを顔判定に利用できます（衣装 Re-ID とは完全分離）。未設定でも通常通り動作します。",
        "facedb.use_member": "このメンバーを次の追尾の顔判定に適用します（同グループ他メンバーは既定で除外）。",
    },
    LANG_KO: {
        # Top bar
        "top.language": "프로그램을 재시작하지 않고 즉시 인터페이스 언어를 변경합니다.",
        "top.aspect": "출력 화면 비율 (YouTube Shorts/TikTok/Reels는 9:16, 인스타그램은 4:5 권장).",
        "top.res": "출력 해상도. 원본이 4K인 경우 높은 해상도를 선택하면 디테일이 더 잘 보존됩니다.",
        "top.quick_codec": "오른쪽 '내보내기' 탭과 실시간 연동되는 빠른 코덱 선택기입니다.",
        "top.save_preset": "현재 구도·안정화·색보정·워터마크·내보내기 설정을 JSON 프리셋으로 저장합니다.",
        "top.load_preset": "저장된 JSON 프리셋 파일에서 설정을 한 번에 불러옵니다.",
        "top.undo": "이전 구도, 색보정, 비율, 초기화 또는 프리셋 변경을 되돌립니다 (Ctrl+Z).",
        "top.redo": "실행 취소한 작업을 다시 실행합니다 (Ctrl+Y / Ctrl+Shift+Z).",
        "top.tutorial": "6단계 스포트라이트 인터랙티브 가이드를 언제든 다시 재생합니다.",
        # Framing & Stabilization
        "framing.zoom": (
            "추적 대상을 확대합니다 (1.0x = 원본 높이 전체 크롭).\n"
            "상반신 클로즈업에 유용하며, 검은 테두리가 생기지 않도록 경계가 자동 보호됩니다."
        ),
        "framing.custom_res": "임의의 너비와 높이(320–4320 px)를 지정합니다. 홀수는 FFmpeg/NVENC 호환을 위해 자동으로 짝수(mod-2)로 보정됩니다.",
        "framing.custom_apply_ratio": "입력한 W:H 비율(예: 4:3, 5:7, 21:9)에 맞춰 원본에서 가능한 최대 짝수 해상도를 자동 계산합니다.",
        "framing.custom_swap_wh": "너비와 높이를 즉시 맞바꿔 가로/세로 방향을 전환합니다.",
        "framing.custom_match_source": "원본 영상의 해상도(짝수 보정 적용)로 사용자 지정 크기를 맞춥니다.",
        "framing.rotation": (
            "기울어진 무대 영상의 수평을 맞춥니다 (-15° ~ +15°).\n"
            "회전 시 검은 모서리가 생기지 않도록 내부 영역이 자동으로 안전 조정됩니다."
        ),
        "framing.headroom_y": (
            "세로 구도 위치(머리 위 여백)를 조절합니다.\n"
            "• 양수 (+%): 머리를 위로 올림 (여백 감소).\n"
            "• 음수 (-%): 인물을 아래로 내림 (여백 증가).\n"
            "'수직 잠금' 사용 시 기본값 0%는 상단 약 10% 여백을 유지합니다."
        ),
        "framing.headroom_x": "출력 프레임 안에서 인물의 좌우 위치를 미세 조정합니다.",
        "framing.smooth_cutoff": (
            "One-Euro 스무딩 컷오프 주파수 (Hz):\n"
            "• 낮을수록: 영화처럼 부드럽고 느긋한 카메라 무빙.\n"
            "• 높을수록: 빠른 동선 이동에 즉각 반응."
        ),
        "framing.micro_deadzone": (
            "v1 프레임별 미세 데드존 (%) — One-Euro 필터용:\n"
            "이 값보다 작은 미세 감지 떨림을 무시합니다 (아래 '잠금 데드존 폭'과는 별개)."
        ),
        "framing.stationary_lock": (
            "오프라인 선행 예측 2상태 '삼각대 고정 모드':\n"
            "• 제자리 안무 중에는 카메라를 단단히 고정해 잔흔들림을 없앱니다.\n"
            "• 무대 이동이 시작되면 부드러운 S-커브로 자연스럽게 따라갑니다."
        ),
        "framing.lock_deadzone": (
            "고정 잠금이 풀리고 추적을 시작하는 가로 허용 폭 (크롭 너비 대비 %):\n"
            "• Tight (4–8%): 중앙 유지력 우선, 빠르게 추적 전환.\n"
            "• Normal (9–13%): 대부분의 아이돌 무대 직캠에 가장 균형 잡힌 설정.\n"
            "• Tripod (14–20%): 실제 삼각대 촬영처럼 최대한 정적인 화면 유지."
        ),
        "framing.anchor_mode": (
            "가로 추적 중심 계산 방식 선택:\n"
            "• 스마트 코어 (Smart Core): 몸통 중심을 기준으로 잡아 팔을 크게 흔들어도 카메라가 끌려가지 않습니다.\n"
            "• 표준 바운딩 박스 중심: 전체 인물 박스의 중심을 그대로 추적합니다."
        ),
        "framing.anchor_smart_core": "스마트 코어 (권장): 팔 뻗기·소품 동작에 의한 불필요한 화면 흔들림을 방지합니다.",
        "framing.anchor_bbox_center": "표준 바운딩 박스 중심: 감지된 전체 인물 영역의 기하학적 중심을 사용합니다.",
        "framing.vertical_lock": (
            "점프나 스텝으로 인한 상하 흔들림을 강하게 억제하여 수평을 안정적으로 유지합니다.\n"
            "머리 위 여백은 위의 '헤드룸 / 수직 오프셋' 슬라이더로 조절하세요."
        ),
        "framing.vertical_stabilize": (
            "네이티브 세로 영상 및 회전 태그가 있는 9:16 세로 직캠 전용 이축(X/Y) 고주파 손떨림 보정 모드입니다.\n"
            "얼굴·상체 코어 기준으로 핸드헬드 미세 떨림을 부드럽게 억제하며, 권장 줌 여유(기본 1.18×, 조절 가능)로 검은 테두리를 방지합니다."
        ),
        # Color
        "color.wb_eyedropper": (
            "버튼을 누른 뒤 미리보기에서 흰색 또는 중립 회색(흰 셔츠, 무대 바닥 등)을 클릭하면\n"
            "무대 조명 색 편향을 자동 보정합니다. 과노출(>245) 영역은 피해 주세요."
        ),
        "color.temp": "색온도 조절: 왼쪽은 차가운 푸른 톤, 오른쪽은 따뜻한 노란 톤.",
        "color.tint": "그린 / 마젠타 색조 균형 (무대 LED 조명 색 보정에 효과적).",
        "color.exposure": "사진 노출 스톱(EV) 단위로 전체 밝기를 조절합니다.",
        "color.contrast": "어두운 영역과 밝은 영역의 대비를 조절합니다.",
        "color.highlights": "스포트라이트나 밝은 피부의 하이라이트 디테일을 복원하거나 강조합니다.",
        "color.shadows": "어두운 무대 배경과 의상 디테일을 살리거나 블랙을 깊게 만듭니다.",
        "color.saturation": "화면 전체의 색 채도를 균일하게 조절합니다.",
        "color.vibrance": "피부 톤과 이미 선명한 색은 보호하면서 옅은 색만 자연스럽게 살립니다.",
        "color.histogram": "현재 미리보기(워터마크 합성 전)의 RGB 및 휘도 분포를 실시간 표시합니다.",
        "color.compare": "Before/After 비교를 전환하여 색보정 전후를 빠르게 확인합니다.",
        "color.reset": "기본 슬라이더, 7-벡터 슬라이스, 불러온 3D LUT를 모두 초기화합니다.",
        "color.whites": "중간 톤을 유지하면서 가장 밝은 흰색 클리핑 지점을 미세 조정합니다.",
        "color.blacks": "가장 어두운 검정 영역을 미세 조정해 암부를 눌러주거나 디테일을 살립니다.",
        "color.slice_panel": "DaVinci Resolve 스타일의 7-벡터 선택적 색상 보정(부드러운 Raised-Cosine 가중치 적용).",
        "color.slice_skin": "피부톤 전용 슬라이스(~20°). 저채도 게이트로 순수 회색/흰색 배경을 보호합니다.",
        "color.slice_hue": "선택한 색상의 색조 각도를 조정합니다(-30° ~ +30°).",
        "color.slice_sat": "선택한 색상 영역의 채도만 조정합니다.",
        "color.slice_lum": "선택한 색상 영역의 밀도와 밝기를 조정합니다(낮추면 색이 더 깊어집니다).",
        "color.lut_panel": "표준 Adobe .cube 3D LUT를 불러와 모든 보정과 함께 단일 33³ LUT로 베이크합니다.",
        "color.lut_intensity": "불러온 .cube 3D LUT 적용 강도를 0%~100%로 조절합니다.",
        "color.vectorscope": (
            "표준 Rec.709 YCbCr 벡터스코프(+Cb 오른쪽, +Cr 위). 75%/100% 채도 원, "
            "6개 원색 타깃(R/Mg/B/Cy/G/Yl) 및 123° 스킨톤 라인(I-Line)을 표시합니다."
        ),
        "color.skin_roi": (
            "피부 ROI 모드: 미리보기에서 얼굴을 드래그하거나 한 번 클릭(자동 8%×8% 박스)하면 "
            "해당 영역 픽셀만 표시합니다. WB 스포이드는 자동으로 꺼집니다."
        ),
        "color.skin_roi_clear": "피부 ROI 박스를 해제하고 전체 화면 벡터스코프로 돌아갑니다.",
        "color.profile_select": (
            "독립 컬러 프로필 적용(Basic / Color Slice / 3D LUT만 변경). "
            "구도/비율/Auto Zoom/워터마크/내보내기는 유지되며 1단계 실행 취소를 지원합니다."
        ),
        "color.profile_save": "현재 Basic, Color Slice 및 3D LUT 설정을 presets/color/*.json에 저장합니다.",
        "color.profile_delete": "선택한 컬러 프로필 JSON 파일을 삭제합니다.",
        "timeline.set_in": "재생 헤드를 시작 지점으로 설정합니다 (이전 구간 비활성화, 복원 가능). 단축키: I.",
        "timeline.zoom_out": "타임라인을 축소합니다. 단축키: Ctrl + -.",
        "timeline.zoom_in": "타임라인을 확대합니다 (최대 20x). 단축키: Ctrl + = 또는 Ctrl + 휠.",
        "timeline.zoom_reset": "타임라인을 100% 전체 보기로 되돌립니다. 단축키: Shift + Z.",
        "timeline.set_out": "재생 헤드를 종료 지점으로 설정합니다 (이후 구간 비활성화, 복원 가능). 단축키: O.",
        "timeline.split": "재생 헤드 위치에서 현재 구간을 둘로 나눕니다. 단축키: S.",
        "timeline.toggle_seg": "재생 헤드 아래 구간의 유지/건너뛰기(회색) 상태를 전환합니다. 단축키: Delete.",
        "trim.segment_toggle": "미리보기, 추적, 내보내기에 이 구간을 포함할지 선택합니다.",
        "trim.segment_jump": "이 구간의 시작 위치로 이동합니다.",
        "trim.segment_delete": "이 구간을 비파괴적으로 삭제합니다 (Ctrl+Z 실행 취소 및 '전체 영상으로 초기화'로 복원 가능).",
        "trim.segment_delete_disabled": "삭제할 수 없습니다: 최소 1개의 활성 구간이 남아 있어야 합니다.",
        "trim.label_input": "개별 일괄 내보내기 시 파일명 뒤에 붙는 짧은 라벨 (금지 문자 자동 정리).",
        "trim.seg_start": "이 구간의 시작 시간(In)을 미세 조정합니다. 인접 활성 구간과 겹치지 않도록 자동 제한됩니다.",
        "trim.seg_end": "이 구간의 종료 시간(Out)을 미세 조정합니다. 인접 활성 구간과 겹치지 않도록 자동 제한됩니다.",
        "trim.seg_nudge": "경계를 ±0.10초 단위로 미세 조정하며 즉시 미리보기 및 실행 취소를 지원합니다.",
        "trim.preview_head": "시작 지점부터 2.5초 미리 재생 후 자동 정지합니다 (인트로 페이드 포함).",
        "trim.preview_tail": "종료 2.5초 전부터 구간 끝까지 미리 재생 후 자동 정지합니다 (아웃트로 페이드 포함).",
        "trim.transition": "인접한 활성 구간 사이에 적용할 전환 효과입니다. 미리보기 재생과 병합 출력에 실시간 반영됩니다.",
        "preview.status_pill": "추적 상태 배지: 초록 LOCKED = 안정 고정, 파랑 FOLLOWING = 부드러운 추적, 빨강 LOST = 가림/보간 중.",
        "trim.trans_hard_cut": "팝 노이즈 방지용 20ms 오디오 마이크로 페이드가 적용된 하드 컷.",
        "trim.trans_cross_dissolve": "부드러운 알파 블렌드와 오디오 크로스페이드.",
        "trim.trans_dip_black": "순수 블랙으로 페이드 아웃/인 (워터마크는 깜빡이지 않음).",
        "trim.trans_dip_white": "직캠에서 자주 쓰이는 화이트 플래시 전환 (워터마크는 깜빡이지 않음).",
        "trim.trans_duration": "전환 길이 (0.20s–1.00s, 짧은 구간의 45% 이내로 자동 제한).",
        "trim.master_fade": "구간 전환과 독립된 인트로/아웃트로 페이드입니다. 영상·워터마크·오디오를 함께 순수 검정으로 페이드하며, 분할 내보내기 시 각 클립에 개별 적용됩니다.",
        "trim.intro_fade": "시작 부분에서 영상·워터마크·오디오를 순수 검정에서 부드럽게 페이드인합니다 (0.10–5.00초).",
        "trim.outro_fade": "끝 부분에서 영상·워터마크·오디오를 순수 검정으로 부드럽게 페이드아웃합니다 (0.10–5.00초).",
        "trim.reset_full": "원본 전체 영상을 단일 활성 구간으로 복원합니다.",
        "trim.next_track": "대상 선택 창을 열어 활성 구간만 AI 추적을 실행합니다.",
        "trim.smart_cut_min_gap": "분할 추천을 위한 최소 연속 이탈 시간(4~30초). 2~3초 짧은 가림은 자르지 않습니다.",
        "trim.smart_cut_min_clip": "최소 유효 클립 길이(1~10초). 이탈 중 짧은 오탐 노이즈를 걸러냅니다.",
        "trim.smart_cut_padding": "각 유지 구간 앞뒤에 추가할 자연스러운 여유 시간(0.0~2.0초).",
        "trim.smart_cut_apply": "추천 분할을 타임라인에 비파괴 적용합니다 (이탈 구간 비활성화, Ctrl+Z 지원).",
        "picker.keep_ranges_only": "활성화 시 12장 키프레임과 AI 추적을 유지 구간 안에서만 실행합니다.",
        # Watermark
        "wm.enable": "미리보기 및 최종 내보내기 영상의 PNG 로고 / 텍스트 워터마크 표시를 켜거나 끕니다.",
        "wm.logo": "투명 배경(알파 채널)을 지원하는 PNG 로고를 불러와 영상 위에 표시합니다.",
        "wm.logo_scale": "출력 프레임 너비 대비 로고 크기 비율입니다.",
        "wm.text": "채널명 등 사용자 지정 텍스트. 입력하면 워터마크가 자동으로 활성화됩니다.",
        "wm.text_color": "텍스트 워터마크의 글자 색상을 선택합니다.",
        "wm.drop_shadow": "글자 뒤에 어두운 그림자를 추가해 밝은 무대 조명 위에서도 잘 보이게 합니다.",
        "wm.text_size": "출력 프레임 너비 대비 글자 크기 비율입니다.",
        "wm.opacity": "로고 및 텍스트 워터마크의 불투명도 (0.0 투명 ~ 1.0 완전 불투명).",
        "wm.position": "네 모서리로 빠르게 정렬하거나, 미리보기 캔버스에서 직접 드래그해 배치할 수 있습니다.",
        # Export Presets
        "export.preset_social_2k": (
            "SNS 범용 2K 추천 (X / Instagram / YouTube Shorts):\n"
            "9:16 1440×2560 (2K QHD), H.264 8-bit, CQ 19. YouTube 1080p 강등과 X의 H.265 거부를 방지합니다."
        ),
        "export.preset_youtube_4k60_master": (
            "YouTube 4K60 마스터 업로드 추천:\n"
            "H.265 10-bit (무대 조명 밴딩 방지), 고정 화질 CQ 16, 무손실 오디오 패스스루."
        ),
        "export.preset_social_media": (
            "TikTok / Instagram Reels / YouTube Shorts 추천:\n"
            "9:16 1080×1920, 호환성이 가장 높은 H.264 8-bit, 25M VBR."
        ),
        "export.preset_editing_mezzanine": (
            "DaVinci Resolve / Premiere / Final Cut 후반 편집용:\n"
            "Apple ProRes 422 LT (.mov), 10-bit 4:2:2 인트라 프레임으로 타임라인 편집이 매우 쾌적합니다."
        ),
        # Export Codecs
        "export.codec": (
            "비디오 코덱 및 컨테이너 형식 선택:\n"
            "• H.264 8-bit: 기기·SNS 호환성 최고.\n"
            "• H.265 8-bit: 같은 화질에서 H.264보다 작은 용량.\n"
            "• H.265 10-bit: 콘서트·무대 조명 추천! 그라데이션 색 계단 현상(밴딩)을 크게 줄입니다.\n"
            "• ProRes 422 / DNxHR: 전문 편집용 중간 포맷 (MOV).\n"
            "• AV1: 최고 압축 효율 (CPU libsvtav1은 느림, GPU av1_nvenc는 RTX 40 이상 필요)."
        ),
        "export.codec_h264_8bit": "H.264 8-bit (.mp4): 거의 모든 스마트폰·브라우저·SNS 앱에서 문제없이 재생되는 표준 형식.",
        "export.codec_hevc_8bit": "H.265 / HEVC 8-bit (.mp4): H.264보다 효율이 높고 GPU 가속을 지원하는 균형 잡힌 형식.",
        "export.codec_hevc_10bit": (
            "H.265 10-bit main10 (.mp4): 어두운 무대·스모그·화려한 조명 영상에 강력 추천!\n"
            "10-bit 색 심도로 조명 그라데이션의 색 띠 현상(Banding)을 효과적으로 방지합니다."
        ),
        "export.codec_prores_422_proxy": "ProRes 422 Proxy (.mov): 가벼운 10-bit 4:2:2 오프라인 편집용 프록시 포맷.",
        "export.codec_prores_422_lt": "ProRes 422 LT (.mov): 용량과 화질의 균형이 뛰어난 10-bit 4:2:2 편집 중간 포맷.",
        "export.codec_prores_422_standard": "ProRes 422 Standard (.mov): 방송·마스터링급 10-bit 4:2:2 편집 포맷 (대용량).",
        "export.codec_dnxhr_sq": "DNxHR SQ (.mov, 8-bit 4:2:2): Avid / Resolve 표준 화질 편집 중간 포맷.",
        "export.codec_dnxhr_hq": "DNxHR HQ (.mov, 8-bit 4:2:2): Windows / Resolve 워크플로에 적합한 고화질 편집 포맷.",
        "export.codec_dnxhr_hqx": "DNxHR HQX (.mov, 10-bit 4:2:2): 심화 색보정에 적합한 10-bit 마스터링 중간 포맷.",
        "export.codec_av1": (
            "AV1 (.mp4): 차세대 초고효율 코덱.\n"
            "• CPU (libsvtav1): 모든 PC에서 사용 가능하고 압축률이 뛰어나지만 인코딩 속도가 느립니다.\n"
            "• GPU (av1_nvenc): 매우 빠르며, RTX 40 시리즈 등 지원 GPU가 확인된 경우에만 자동 사용됩니다."
        ),
        "export.smart_rec": (
            "원본 해상도, 유효 크롭 크기, 10-bit 여부 및 비트레이트를 분석해 "
            "불필요한 확대나 용량 팽창 없이 최적의 내보내기 프로필을 추천합니다."
        ),
        "export.rec_auto_apply": "선택 시 새 영상을 열 때 추천 설정을 자동으로 적용합니다.",
        "export.rec_reapply": "현재 영상에 대한 추천 해상도, 코덱, 비트레이트 설정을 다시 적용합니다.",
        # Export Rate Control
        "export.rate_control": (
            "비트레이트 및 화질 할당 방식:\n"
            "• 원본 자동 맞춤: 원본 영상의 비트레이트를 기준으로 자동 설정.\n"
            "• 사용자 지정 VBR: 원하는 목표 Mbps를 직접 지정.\n"
            "• 고정 화질 (CQ / CRF): 장면 복잡도에 따라 자동 배분. 숫자가 작을수록 고화질입니다."
        ),
        "export.rc_auto_match": "원본 자동 맞춤: 원본 영상의 비트레이트를 읽어 알맞은 출력 비트레이트를 자동 계산합니다.",
        "export.rc_custom_vbr": "사용자 지정 VBR: 설정한 목표 비트레이트(10~300 Mbps)를 중심으로 가변 인코딩합니다.",
        "export.rc_constant_quality": (
            "고정 화질 (CQ / CRF): 꽃가루·빠른 조명 변화 구간에 더 많은 데이터를 배분합니다.\n"
            "숫자가 작을수록 화질이 높고 파일 크기가 커집니다."
        ),
        "export.auto_match_strategy": (
            "원본 비트레이트 계산 방식:\n"
            "• 스마트 크롭 비율 조정: 크롭된 픽셀 면적 비율에 맞춰 비트레이트를 최적화(안전 하한 포함)하여 불필요한 용량 증가를 막습니다.\n"
            "• 원본 비트레이트 100% 유지: 원본과 동일한 비트레이트를 그대로 유지합니다."
        ),
        "export.am_smart_crop": "스마트 크롭 비율 조정: 출력/원본 픽셀 면적 비율로 비트레이트를 조정하며 최소 화질 하한을 보장합니다.",
        "export.am_match_source": "원본 100% 유지: 크롭 전 원본 파일과 동일한 비디오 비트레이트를 목표로 합니다.",
        "export.target_bitrate": "평균 목표 비디오 비트레이트 (10~300 Mbps). 4K60·꽃가루·LED 배경 영상은 높게 설정하세요.",
        "export.cq_value": (
            "고정 화질 (CQ / CRF) 수치 (1~51):\n"
            "• 숫자가 작을수록 고화질 & 대용량 (15=무손실급, 18=고화질, 22=균형).\n"
            "• 숫자가 클수록 강한 압축 & 작은 용량."
        ),
        "export.preserve_color": (
            "원본의 색 공간·감마·색역(Rec.709 등) 메타데이터를 유지해 내보내기 후 물 빠진 색감을 방지합니다."
        ),
        "export.copy_audio": (
            "컨테이너와 호환될 때 원본 오디오를 재인코딩 없이 -c:a copy로 무손실 복사합니다.\n"
            "비호환 시(예: PCM → MP4) 고음질 AAC 320 kbps로 자동 변환됩니다."
        ),
        "export.mode": "유지 구간을 하나의 영상으로 병합할지, 구간별 개별 파일로 출력할지 선택합니다.",
        "export.mode_merge": "선택한 전환 효과(하드 컷, 디졸브, 블랙/화이트 딥)로 모든 유지 구간을 병합합니다.",
        "export.mode_batch": "선택한 폴더에 각 유지 구간을 정리된 라벨 파일명으로 개별 저장합니다.",
        "export.filename_preview": "원본 이름, 순서, 라벨, 포맷에 따른 출력 파일명 실시간 미리보기입니다.",
        # Timeline & Re-Lock & Picker
        "timeline.scrubber": "드래그로 스크러빙(비동기 병합 + RAM 캐시). 활성 구간 가장자리 드래그로 시작/종료 미세 조정. 배경은 오디오 파형. Ctrl+휠 확대/축소(1x–20x), 휠 드래그/Shift+휠 이동, Shift+Z 초기화. 노란색=짧은 자동 복구, 빨간색=확인 권장, 초록색=수동 재잠금.",
        "timeline.issues": "2단계 경고: 빨간색=긴 이탈·인물 전환 위험(확인 권장), 노란색=대부분 자동 복구된 짧은 가림.",
        "timeline.jump_issue": "이전/다음 빨간 확인 필요 구간으로 바로 이동합니다.",
        "timeline.relock": (
            "현재 프레임의 원본 해상도 화면을 열어 올바른 인물을 클릭하면,\n"
            "추적 이탈이나 가림 구간을 앞뒤 프레임과 부드럽게 이어 복구합니다."
        ),
        "picker.keyframes": "영상 전체에서 균등 간격으로 추출할 키프레임 장수입니다. 다양한 각도의 인물 특징을 학습합니다.",
        "picker.stride": (
            "AI 추적 감지 간격:\n"
            "• 1 = 모든 프레임 감지 (최고 정확도).\n"
            "• 2~5 = 중간 보간으로 속도 향상. '자동'은 FPS에 맞춰 자동 선택합니다."
        ),
        "picker.face": (
            "ArcFace 얼굴 인식 백엔드:\n"
            "• 자동 / CUDA: 빠르고 정확하게 동일 인물 식별.\n"
            "• 끄기: 신체 외형 Re-ID만 사용 (얼굴이 너무 작거나 마스크 착용 시 유용)."
        ),
        "picker.tile_refresh": "이 타일 앞뒤에서 다른 프레임을 다시 추출합니다 (+1.5s / -1.5s / +3.0s / -3.0s 순환, 영상 범위 내 제한).",
        "preview.wb_patch": "화이트밸런스 중앙값 샘플링 크기 (3×3은 눈 흰자 등 미세 영역에 적합, 5×5는 넓은 영역에 적합).",
        "preview.zoom_reset": "클릭하여 100% 맞춤 크기로 초기화. 마우스 휠로 커서 중심 확대/축소 (1x–8x), 드래그로 이동.",
        "preview.zoom_in": "미리보기 확대 (최대 8x).",
        "preview.zoom_out": "미리보기 축소.",
        "preview.audio_mute": "미리보기 오디오 음소거를 전환합니다.",
        "preview.audio_volume": "미리보기 재생 볼륨을 조절합니다 (내보내기 오디오에는 영향 없음).",
        "preview.audio_scrub": "타임라인·구간 경계 드래그 및 미세 조정 시 짧은 오디오를 즉시 재생해 보컬 끊김 위치를 맞춥니다.",
        "preview.audio_none": "원본 영상에 오디오 트랙이 없습니다.",
        "preview.proxy": "GPU 가속 720p 짧은 GOP(-g 15 -bf 0) H.264 프록시를 생성해 60fps 재생과 타임라인 스크러빙을 빠르게 만듭니다. 정지 확대(>1.5x), WB 추출, 재잠금, 최종 내보내기는 항상 원본을 사용합니다. 우클릭으로 고부하 4K/HDR 자동 프록시 생성을 전환할 수 있습니다.",
        "preview.hdr_sdr": "HDR(PQ/HLG) 소스가 감지되었습니다. 미리보기·프록시·AI 추적·내보내기 전반에 통합 BT.709 SDR 톤 매핑을 자동 적용해 색이 바래는 현상을 방지합니다. 클릭하여 켜거나 끌 수 있습니다.",
        "preview.mode_source": "원본 전체 화면 미리보기(F3): 자르기 전 원본 프레임 전체를 표시하여 구간 편집과 주인공 등장 위치 확인에 편리합니다. HDR→SDR, LUT 색보정, WB 스포이드를 지원하며 추적 후에는 출력 크롭 프레임과 추적 박스를 함께 표시합니다(워터마크 드래그 잠금).",
        "preview.mode_output": "결과물 미리보기(F3): 최종 크롭 및 안정화가 적용된 출력 구도(9:16, 2:3, 사용자 지정 등)를 색보정, 전환 효과, 워터마크, 페이드와 함께 표시합니다.",
        "wm.font": "텍스트 워터마크에 사용할 시스템 글꼴 또는 가져온 사용자 지정 글꼴을 선택합니다.",
        "wm.import_font": "사용자 지정 .ttf / .otf / .ttc 글꼴을 가져옵니다 (fonts/ 폴더로 안전 복사).",
        "wm.align_center_x": "워터마크를 가로 중앙(X = 50%)에 맞춥니다.",
        "wm.align_bottom_center": "워터마크를 하단 중앙(X = 50%, Y = 90%)에 맞춥니다.",
        "framing.auto_zoom": "인물이 멀어지면 부드럽게 줌인하고 가까워지면 자연스럽게 줌아웃합니다. 큰 중앙값 창, 데드존, 강한 댐핑으로 펌핑을 방지합니다.",
        "framing.auto_zoom_target": "출력 프레임 높이 대비 인물 박스의 목표 높이 비율 (50%–85%).",
        "framing.auto_zoom_max": "멀리 있는 장면이 과도하게 흐려지지 않도록 최대 자동 줌 배율을 제한합니다.",
        "framing.auto_zoom_deadzone": "손 들기·점프·앉기 등 일시적인 높이 변화(±%)를 무시하여 호흡 줌을 방지합니다.",
        "framing.auto_zoom_damping": "지속적인 거리 변화에 대한 자동 줌의 부드러운 반응 계수입니다.",
        "relock.mode": "기본값(미체크): 스마트 부분 브리지로 뒤쪽 정상 궤적과 안정적으로 합류하면 자동 중지합니다. 체크 시 구간 끝까지 강제 재추적합니다.",
        "relock.clear_exclusions": "원본 IdentityBank를 건드리지 않고 세션의 모든 '대상 아님' 제외 기록을 초기화합니다.",
        "relock.apply": "선택한 인물 특징을 IdentityBank에 추가하고 세그먼트를 재추적해 안정화 궤적과 경고를 갱신합니다.",
        "export.open_output_folder": "파일 탐색기를 열어 방금 내보낸 파일 또는 배치 출력 폴더를 바로 표시합니다.",
        "update.badge_current": "현재 버전입니다. 클릭하여 GitHub 최신 업데이트를 확인합니다.",
        "update.badge_available": "GitHub에 새 버전이 출시되었습니다! 클릭하여 변경 사항과 다운로드 링크를 확인하세요.",
        "facedb.pill": "선택형 오프라인 얼굴 DB: 등록된 멤버를 얼굴 판정 기준으로 사용할 수 있습니다(세션 의상 Re-ID와 완전 분리). 꺼짐 상태에서도 기본 작업 흐름은 동일합니다.",
        "facedb.use_member": "선택한 멤버를 다음 추적의 얼굴 판정에 적용합니다(기본값으로 같은 그룹 멤버 제외).",
    },
}


def tr(key: str, **kwargs: Any) -> str:
    """Look up localized UI text for the active language with English fallback."""
    lang_map = STRINGS.get(_current_language, STRINGS[LANG_EN])
    text = lang_map.get(key)
    if text is None:
        text = STRINGS[LANG_EN].get(key, key)
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text


def raw_tip(key: str, **kwargs: Any) -> str:
    """Look up plain localized tooltip text with English fallback."""
    lang_map = TOOLTIPS.get(_current_language, TOOLTIPS[LANG_EN])
    text = lang_map.get(key)
    if text is None:
        text = TOOLTIPS[LANG_EN].get(key, "")
    if kwargs and text:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text


def tip(key: str, footnote_key: str | None = None, **kwargs: Any) -> str:
    """Look up rich-text formatted tooltip (auto-wrapping HTML) for QToolTip."""
    text = raw_tip(key, **kwargs)
    if not text:
        return ""
    footnote = tr(footnote_key) if footnote_key else None
    return format_rich_tooltip(text, footnote=footnote)
