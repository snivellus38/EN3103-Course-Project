"""Build the LaTeX report: pdflatex -> biber -> pdflatex -> pdflatex.

``latexmk`` needs Perl, which is not part of every Windows setup, so the sequence is
run explicitly. Output goes to report/build/; a summary of undefined references,
undefined citations and overfull boxes is printed at the end.

Usage::

    python scripts/build_report.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
BUILD = REPORT / "build"


def run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, cwd=REPORT, capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    if result.returncode != 0:
        print(result.stdout[-4000:])
        print(result.stderr[-2000:])
        raise SystemExit(f"failed: {' '.join(cmd)}")


def main() -> int:
    sys.stdout.reconfigure(errors="replace")  # LaTeX logs may contain bytes the console cannot show
    BUILD.mkdir(exist_ok=True)
    latex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
             "-output-directory=build", "main.tex"]
    run(latex)
    run(["biber", "build/main"])
    run(latex)
    run(latex)
    log = (BUILD / "main.log").read_text(encoding="utf-8", errors="replace")
    undefined_refs = sorted(set(re.findall(r"Reference `([^']+)' on page", log)))
    undefined_cites = sorted(set(re.findall(r"Citation '([^']+)' on page", log)))
    overfull = len(re.findall(r"^Overfull \\hbox", log, flags=re.M))
    pages = re.search(r"\((\d+) pages", log.replace("\n", ""))  # TeX wraps log lines
    print(f"built report/build/main.pdf ({pages.group(1) if pages else '?'} pages)")
    print(f"undefined references: {undefined_refs or 'none'}")
    print(f"undefined citations: {undefined_cites or 'none'}")
    print(f"overfull hboxes: {overfull}")
    return 1 if undefined_refs or undefined_cites else 0


if __name__ == "__main__":
    sys.exit(main())
