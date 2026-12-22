"""Lightweight Qt-independent multi-step Undo / Redo snapshot manager."""

from __future__ import annotations

import copy
from typing import Any

# Keys that affect tracking trajectory / stabilization geometry and require recomputation
_TRAJECTORY_KEYS: tuple[str, ...] = (
    "aspect_ratio",
    "output_width",
    "output_height",
    "zoom",
    "rotation_deg",
    "headroom_x",
    "headroom_y",
    "one_euro_min_cutoff",
    "deadzone_ratio",
    "stationary_lock_enabled",
    "stationary_deadzone_width",
    "anchor_mode",
    "vertical_lock_enabled",
    "auto_zoom_enabled",
    "auto_zoom_target_height",
    "auto_zoom_max_zoom",
    "auto_zoom_deadzone",
    "auto_zoom_damping",
)


def _values_equal(a: Any, b: Any, tol: float = 1e-6) -> bool:
    if type(a) is bool or type(b) is bool:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(_values_equal(a[k], b[k], tol=tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(_values_equal(x, y, tol=tol) for x, y in zip(a, b))
    return a == b


class StudioUndoManager:
    """Bounded snapshot stack retaining baseline + up to max_steps undo actions."""

    def __init__(self, max_steps: int = 60) -> None:
        self.max_steps = max(1, int(max_steps))
        self._entries: list[tuple[dict[str, Any], str]] = []
        self._index: int = -1

    def reset(self, initial_state: dict[str, Any]) -> None:
        """Clear history and establish a fresh baseline snapshot."""
        self._entries = [(copy.deepcopy(initial_state), "baseline")]
        self._index = 0

    def push(self, state: dict[str, Any], label: str = "") -> bool:
        """Push a new state snapshot if it differs from the current entry."""
        snap = copy.deepcopy(state)
        if 0 <= self._index < len(self._entries):
            cur_state = self._entries[self._index][0]
            if _values_equal(cur_state, snap):
                return False
            # Discard redo branch when a new edit occurs after undoing
            if self._index < len(self._entries) - 1:
                del self._entries[self._index + 1 :]
        self._entries.append((snap, str(label)))
        max_entries = self.max_steps + 1
        if len(self._entries) > max_entries:
            overflow = len(self._entries) - max_entries
            del self._entries[:overflow]
        self._index = len(self._entries) - 1
        return True

    def can_undo(self) -> bool:
        return self._index > 0

    def can_redo(self) -> bool:
        return 0 <= self._index < (len(self._entries) - 1)

    def undo_count(self) -> int:
        return max(0, self._index)

    def redo_count(self) -> int:
        if self._index < 0:
            return 0
        return max(0, len(self._entries) - 1 - self._index)

    def undo(self) -> dict[str, Any] | None:
        """Step backward one snapshot and return a deep copy, or None if unavailable."""
        if not self.can_undo():
            return None
        self._index -= 1
        return copy.deepcopy(self._entries[self._index][0])

    def redo(self) -> dict[str, Any] | None:
        """Step forward one snapshot and return a deep copy, or None if unavailable."""
        if not self.can_redo():
            return None
        self._index += 1
        return copy.deepcopy(self._entries[self._index][0])

    def current_state(self) -> dict[str, Any] | None:
        if 0 <= self._index < len(self._entries):
            return copy.deepcopy(self._entries[self._index][0])
        return None

    def current_label(self) -> str:
        if 0 <= self._index < len(self._entries):
            return self._entries[self._index][1]
        return ""

    @staticmethod
    def needs_trajectory_recompute(
        prev_state: dict[str, Any] | None, next_state: dict[str, Any] | None
    ) -> bool:
        """Return True only when framing, output size, smoothing, or stabilization changed."""
        if prev_state is None or next_state is None:
            return True
        return any(
            not _values_equal(prev_state.get(k), next_state.get(k))
            for k in _TRAJECTORY_KEYS
        )
