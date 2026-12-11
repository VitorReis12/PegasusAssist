"""
actions/interface_mode.py — switch the assistant's own window between the full
interface and the compact one (the face and the latest conversation).

The same switch is on screen as the COMPACT button in the dock and as
Ctrl+Shift+M; this is the spoken way. It touches nothing but the assistant's own
window: no other application, no setting, nothing is closed.

The compact view declines while the screen is locked, a video, picture or camera
is on the display, or the set-up is unfinished (gui/window.py says why in the
log). When the answer is "not now" this tool cannot tell — the switch happens on
the interface's own thread a moment later — so it reports what was requested,
not that the window has already changed.
"""
from __future__ import annotations

from core import outcome

_MODES = {
    "compact": "compact", "small": "compact", "mini": "compact", "min": "compact",
    "full": "full", "normal": "full", "big": "full", "large": "full", "expand": "full",
    "toggle": "toggle", "switch": "toggle",
}


def interface_mode(parameters: dict, player=None) -> str:
    wanted = str(parameters.get("mode") or "toggle").strip().lower()
    mode = _MODES.get(wanted)
    if mode is None:
        return outcome.failed("interface_mode", f"unknown mode '{wanted}'",
                              accepted="compact, full, toggle")
    if player is None or not hasattr(player, "set_interface_mode"):
        return outcome.failed("interface_mode", "the interface is not available here")

    current = str(getattr(player, "interface_mode", "") or "")
    if mode == current:
        return outcome.done("interface_mode", mode=mode, note="it already was")
    player.set_interface_mode(mode)
    return outcome.started("interface_mode", mode=mode)


TOOL = {
    "name": "interface_mode",
    "description": (
        "Switch the assistant's own window between the FULL interface and the small "
        "COMPACT one (just the face and the latest requests and answers). Use it only "
        "when the user asks to change the interface, the window size or the view — e.g. "
        "'compact mode', 'small interface', 'modo compacto', 'interface pequena', "
        "'volte para a interface completa', 'tela cheia do assistente'. mode: "
        "'compact', 'full' or 'toggle'. It changes nothing else on the computer: it is "
        "not for resizing, minimising or closing other programs' windows "
        "(use window_control for those)."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "mode": {"type": "STRING",
                     "description": "'compact', 'full' or 'toggle' (default)"},
        },
        "required": [],
    },
    "handler": interface_mode,
    "tier": "core",
    "brief": "Switches the assistant's own window between the full and the compact interface.",
}
