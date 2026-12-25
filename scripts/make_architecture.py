"""Draw the updated (as-implemented) architecture diagram -> docs/architecture.png (the report's figure)."""
from scripts import make_report_figures as figures

if __name__ == "__main__":
    figures.OUT = figures.APP / "docs"
    figures.architecture()
