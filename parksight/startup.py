"""Launch Streamlit with standard MIME types when Windows registry access is restricted."""
from __future__ import annotations

import sys

from parksight.mime_compat import ensure_mime_types

def main() -> None:
    ensure_mime_types()
    from streamlit.web.cli import main as streamlit_main

    sys.argv = ["streamlit", "run", "app.py", *sys.argv[1:]]
    streamlit_main()


if __name__ == "__main__":
    main()
