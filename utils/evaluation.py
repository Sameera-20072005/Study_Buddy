"""Small, dependency-light retrieval analytics for inspection and export."""
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from config.settings import settings

def save_retrieval_report(matches: list[dict], directory: Path | None = None) -> tuple[Path, Path]:
    """Write a CSV of retrieved chunks and a similarity chart; return their paths."""
    directory = directory or settings.reports_dir
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    frame = pd.DataFrame([{"source": m.get("source", ""), "page": m["page"], "similarity": m["similarity"], "text": m["text"]} for m in matches])
    csv_path = directory / f"retrieval_{stamp}.csv"
    png_path = directory / f"retrieval_{stamp}.png"
    frame.to_csv(csv_path, index=False)
    fig, axis = plt.subplots(figsize=(7, max(2, len(frame) * 0.55)))
    if not frame.empty:
        labels = [f"Page {p}" for p in frame["page"]]
        axis.barh(labels, frame["similarity"], color="#4f46e5")
        axis.set_xlim(0, 1)
    axis.set_xlabel("Cosine similarity")
    axis.set_title("Retrieved PDF passages")
    fig.tight_layout()
    fig.savefig(png_path, dpi=140)
    plt.close(fig)
    return csv_path, png_path
