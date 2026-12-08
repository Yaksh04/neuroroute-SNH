"""Entry point for the Live-capable Streamlit Cloud deployment."""

import sys
from pathlib import Path

root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)

from app.streamlit_app import main

if __name__ == "__main__":
    main()
