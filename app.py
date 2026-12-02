"""Run the disease UI for Streamlit's default app.py entry point."""
from pathlib import Path
from runpy import run_path

run_path(str(Path(__file__).with_name("leaf_app.py")), run_name="__main__")
