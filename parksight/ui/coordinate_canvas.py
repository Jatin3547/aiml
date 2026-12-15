from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from parksight.core.spaces import normalize_spaces, rectangle_space


_HTML = """
<div class="editor">
  <div class="toolbar" role="toolbar" aria-label="Parking-space editor">
    <button type="button" data-mode="rectangle" aria-pressed="true">Draw Rectangle</button>
    <button type="button" data-mode="select" aria-pressed="false">Select / Edit</button>
    <span class="separator" aria-hidden="true"></span>
    <button type="button" data-action="undo" aria-label="Undo (Ctrl+Z)">Undo</button>
    <button type="button" data-action="redo" aria-label="Redo (Ctrl+Y)">Redo</button>
    <button type="button" data-action="delete" aria-label="Delete Selected (Delete)">Delete Selected</button>
    <button type="button" data-action="clear">Clear All</button>
  </div>
  <div class="canvas-wrap"><canvas tabindex="0" role="application" aria-label="Parking-space drawing canvas" aria-describedby="editor-status"></canvas></div>
  <div class="status" id="editor-status" aria-live="polite"></div>
</div>
"""

_CSS = """
.editor { color:var(--st-text-color); font:inherit; }
.toolbar { display:flex; gap:.4rem; align-items:center; flex-wrap:wrap; margin:0 0 .5rem; }
button { border:1px solid var(--st-border-color); border-radius:.45rem; background:var(--st-secondary-background-color); color:var(--st-text-color); padding:.4rem .68rem; font:inherit; font-size:.88rem; cursor:pointer; }
button:hover:not(:disabled) { border-color:var(--st-primary-color); }
button[aria-pressed="true"] { border-color:var(--st-primary-color); box-shadow:inset 0 0 0 1px var(--st-primary-color); }
button:disabled { opacity:.48; cursor:not-allowed; }
button:focus-visible, canvas:focus-visible { outline:2px solid var(--st-primary-color); outline-offset:2px; }
.separator { width:1px; height:1.5rem; margin:0 .15rem; background:var(--st-border-color); }
.canvas-wrap { width:100%; overflow:auto; }
canvas { display:block; width:auto; height:auto; max-width:100%; max-height:min(72vh,800px); border:1px solid var(--st-border-color); padding:0; touch-action:none; cursor:crosshair; }
.status { min-height:1.2em; margin-top:.3rem; font-size:.82rem; color:var(--st-secondary-text-color); }
"""

_JS = Path(__file__).with_name("coordinate_editor.mjs").read_text(encoding="utf-8")

_DRAW = st.components.v2.component("parksight_space_shape_editor", html=_HTML, css=_CSS, js=_JS)


def draw_spaces(image_bytes: bytes, spaces: list[dict], *, key: str) -> list[dict]:
    """Edit four-corner parking regions on an image; points remain source pixels."""
    component_state = st.session_state.get(key, {})
    current = component_state.get("spaces", spaces)
    editor_state = component_state.get("editor_state", {})
    mime = "image/jpeg" if image_bytes.startswith(b"\xff\xd8") else "image/png"
    image_uri = f"data:{mime};base64," + base64.b64encode(image_bytes).decode("ascii")
    result = _DRAW(
        key=key,
        data={"image": image_uri, "spaces": current, "editor_state": editor_state},
        on_spaces_change=lambda: None,
        on_editor_state_change=lambda: None,
        height=860,
        width="stretch",
    )
    return result.spaces if result.spaces is not None else current


def draw_coordinates(image_bytes: bytes, rectangles: list, *, key: str) -> list:
    """Backward-compatible adapter for callers that still expect rectangle boxes."""
    spaces = [rectangle_space(rect, index + 1) for index, rect in enumerate(rectangles)]
    drawn = draw_spaces(image_bytes, spaces, key=key)
    result = []
    for space in normalize_spaces(drawn):
        x_values = [point[0] for point in space["points"]]
        y_values = [point[1] for point in space["points"]]
        result.append(((round(min(x_values)), round(min(y_values))), (round(max(x_values)), round(max(y_values)))))
    return result
