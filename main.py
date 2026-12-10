"""Launch Study Buddy's Streamlit dashboard."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    app = Path(__file__).parent / "app" / "streamlit_app.py"
    raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)]))
