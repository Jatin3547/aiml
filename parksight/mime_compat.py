"""Seed standard MIME types when Windows registry access is unavailable."""
from __future__ import annotations

import mimetypes


def ensure_mime_types() -> None:
    if mimetypes._db is not None:
        return
    previous_state = mimetypes.inited
    mimetypes.inited = True
    try:
        mimetypes._db = mimetypes.MimeTypes()
    finally:
        mimetypes.inited = previous_state
