"""Audit the numbers quoted in the notebooks and typed into the report (Definition of Done, plan.md §14.1).

1. Notebooks: every notebook is executed headless, and every number quoted in a markdown cell that states a result
   (the *Check* and *Insight* parts) must appear in the outputs of its code cells. Conditions of the example
   (temperatures, pressures, current densities and similar inputs) are listed in ``CONDITIONS`` and exempt.
2. Report: every number typed into the LaTeX sources (main text and appendices, not the generated tables or the
   macros) is listed with its context. Inputs and definitions (``CONDITIONS``) are accepted; everything else must
   come from results_macros.tex, so the script lists it for review.

Usage::

    python scripts/audit_numbers.py [--no-execute]   # exit code 1 if a result is not found / typed
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
REPORT = ROOT / "report"

# Conditions, definitions and inputs that may be typed: temperatures (°C, K), pressures (bar), current densities
# (A/cm²), powers, counts, coverage levels, years and literature inputs stated as such.
CONDITIONS = {
    "0", "0.01", "0.026", "0.03", "0.1", "0.3", "0.5", "1", "1.1", "1.8", "2", "3", "4", "5", "6", "9", "10", "12",
    "14", "15", "16", "17", "18", "19", "20", "22", "24", "25", "26", "27", "28", "30", "31", "38", "40", "41", "50",
    "51", "60", "70", "75", "80", "100", "101.325", "117", "115", "127", "150", "178", "183", "212", "200", "273.15",
    "298.15", "303", "333.15", "353.15", "400", "450", "500", "600", "700", "800", "1000", "1073.15", "1100", "1200",
    "2000", "2024", "2025", "2026", "3.6", "0.9", "0.95", "95", "99", "1.96", "12.5",
}
# Literal numbers of the report reviewed one by one (2026-10-19): inputs, definitions and names, not results.
REVIEWED = {
    ("sections/02_theory.tex", "0.005139"): "Springer et al. (1991) conductivity correlation",
    ("sections/02_theory.tex", "0.00326"): "Springer et al. (1991) conductivity correlation",
    ("appendices/A_derivations.tex", "0.005139"): "Springer et al. (1991) conductivity correlation",
    ("appendices/A_derivations.tex", "0.00326"): "Springer et al. (1991) conductivity correlation",
    ("appendices/A_derivations.tex", "1268"): "Springer et al. (1991) activation temperature",
    ("sections/03_methods.tex", "1997"): "name of the standard IAPWS-IF97",
    ("sections/03_methods.tex", "2018"): "name of the CODATA 2018 adjustment",
    ("appendices/A_derivations.tex", "298"): "lower limit of the Shomate range (NIST)",
    ("appendices/A_derivations.tex", "23"): "reference temperature of the Chemours thicknesses",
    ("appendices/A_derivations.tex", "2.5"): "percentile of a 95 % interval",
    ("appendices/A_derivations.tex", "97.5"): "percentile of a 95 % interval",
    ("appendices/B_thermochemical_data.tex", "8"): "numerical tolerance",
    ("appendices/C_datasets.tex", "4.0"): "licence version (CC BY 4.0)",
    ("appendices/C_datasets.tex", "0.006"): "first current step of D9 (dataset description)",
    ("appendices/C_datasets.tex", "14.1"): "published value of Bühre et al. (2024) used as a check",
    ("appendices/C_datasets.tex", "0.2"): "digitization bound documented in data/digitized/D9/LOG.md",
    ("appendices/C_datasets.tex", "3.0"): "first current step of the D2 sweeps (dataset description)",
    ("appendices/C_datasets.tex", "4000"): "samples per hold in the D2 files (dataset description)",
    ("appendices/E_identifiability.tex", "7"): "numerical rank tolerance",
    ("appendices/E_identifiability.tex", "0.285"): "design of the in-silico study",
    ("appendices/E_identifiability.tex", "8"): "design of the in-silico study",
    ("appendices/E_identifiability.tex", "11"): "design of the in-silico study",
    # M5/M7 (2026-10-20)
    ("sections/04_results.tex", "2022"): "year of the DOE status (name of a benchmark)",
    ("sections/05_discussion.tex", "2022"): "year of the DOE status (name of a benchmark)",
    ("appendices/D_worked_calculations.tex", "2022"): "year of the DOE status (name of a benchmark)",
    ("appendices/C_datasets.tex", "8"): "activation time of the D7 stack and figure number of the source (description)",
    ("appendices/C_datasets.tex", "7"): "figure number of the source of D7",
    ("appendices/C_datasets.tex", "0.6"): "impedance current density of D7 (dataset description)",
    ("appendices/C_datasets.tex", "1.5"): "impedance current density of D7 (dataset description)",
}
NUMBER = re.compile(r"(?<![\w.\\])[-−]?\d+(?:\.\d+)?(?:e[-+]?\d+)?(?![\w.])")
SECTION_HEADS = re.compile(r"\*\*(Given|Find|Solution|Check|Insight)[^*]*\*\*")


def _numbers(text: str) -> list[str]:
    text = re.sub(r"`[^`]*`", " ", text)  # code spans name files and functions
    text = re.sub(r"\$[^$]*\$", lambda m: " " + m.group(0).strip("$") + " ", text)  # keep numbers in math
    text = re.sub(r"\b(WE|DR|ID|F|T|M|P|RQ|D|WS|E)-?\d+[a-z]?\b", " ", text)  # item and dataset names
    text = re.sub(r"\b\d+(st|nd|rd|th)\b", " ", text)
    text = re.sub(r"\b(?:H|O)₂\b|₂|₃|⁻¹|⁻²|²|³", " ", text)
    return [n.replace("−", "-").lstrip("-") for n in NUMBER.findall(text)]


def _result_parts(markdown: str) -> str:
    """The Check and Insight parts of a markdown cell (the whole cell if it has no Given/Find/Solution heads)."""
    heads = list(SECTION_HEADS.finditer(markdown))
    if not heads:
        return ""
    out = []
    for k, h in enumerate(heads):
        end = heads[k + 1].start() if k + 1 < len(heads) else len(markdown)
        if h.group(1) in ("Check", "Insight"):
            out.append(markdown[h.end():end])
    return "\n".join(out)


def _outputs(nb) -> str:
    chunks = []
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        chunks.append(cell.source)  # numbers computed and printed, or given as inputs in the code
        for o in cell.get("outputs", []):
            if "text" in o:
                chunks.append(o["text"])
            for key in ("text/plain", "text/html"):
                if key in o.get("data", {}):
                    chunks.append(o["data"][key])
    return "\n".join(chunks)


def _found(number: str, haystack: str) -> bool:
    if number in haystack:
        return True
    try:
        x = float(number)
    except ValueError:
        return False
    decimals = len(number.split(".")[1]) if "." in number else 0
    for candidate in NUMBER.findall(haystack):
        try:
            y = float(candidate.replace("−", "-"))
        except ValueError:
            continue
        for scale in (1.0, 1e3, 1e-3, 100.0, 0.01):
            if round(abs(y) * scale, decimals) == x:
                return True
    return False


def audit_notebooks(execute: bool = True, only: list[str] | None = None) -> list[tuple[str, str, str]]:
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor

    missing = []
    for path in sorted(NOTEBOOKS.glob("*.ipynb")):
        if only and not any(path.name.startswith(prefix) for prefix in only):
            continue
        nb = nbformat.read(path, as_version=4)
        if execute:
            ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NOTEBOOKS)}})
        haystack = _outputs(nb)
        for cell in nb.cells:
            if cell.cell_type != "markdown":
                continue
            for n in _numbers(_result_parts(cell.source)):
                if n not in CONDITIONS and not _found(n, haystack):
                    line = next((l for l in cell.source.splitlines() if n in l), "")
                    missing.append((path.name, n, line.strip()[:110]))
        print(f"{path.name}: checked")
    return missing


def _strip_tex(line: str) -> str:
    line = re.sub(r"(?<!\\)%.*", "", line)  # comments
    line = re.sub(r"\\[dt]?frac\s*\d\d", " ", line)  # \tfrac32 is a fraction, not the number 32
    line = re.sub(r"\\(label|cref|Cref|ref|cite|textcite|input|includegraphics|file|todo|url|eqref|crefrange)"
                  r"(\[[^\]]*\])?\{[^}]*\}", " ", line)
    line = re.sub(r"\\[A-Za-z]+", " ", line)  # macro names (including the result macros)
    line = re.sub(r"\b(WE|DR|ID|F|T|M|P|RQ|D|WS|E|N|NR|H)-?\d+[a-z]?\b", " ", line)
    line = re.sub(r"\b[A-Z]\d+\b", " ", line)
    return line


def audit_report() -> tuple[list[tuple[str, int, str, str]], int]:
    """Typed numbers that are neither conditions nor reviewed inputs, and the number of reviewed ones."""
    typed, reviewed = [], 0
    files = sorted((REPORT / "sections").glob("*.tex")) + sorted((REPORT / "appendices").glob("*.tex"))
    for path in files:
        name = path.relative_to(REPORT).as_posix()
        for k, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for n in _numbers(_strip_tex(raw)):
                if n in CONDITIONS:
                    continue
                if (name, n) in REVIEWED:
                    reviewed += 1
                    continue
                typed.append((name, k, n, raw.strip()[:100]))
    return typed, reviewed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-execute", action="store_true", help="use the stored outputs (stripped in git)")
    parser.add_argument("--only", nargs="*", help="notebook name prefixes to audit (default: all)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    missing = audit_notebooks(execute=not args.no_execute, only=args.only)
    print(f"\nNotebooks: {len(missing)} quoted numbers not found in the outputs")
    for name, n, line in missing:
        print(f"  {name}: {n!r} in: {line}")
    typed, reviewed = audit_report()
    print(f"\nReport: {reviewed} reviewed inputs and definitions; {len(typed)} other typed numbers")
    for name, k, n, line in typed:
        print(f"  {name}:{k}: {n!r} in: {line}")
    return 1 if missing or typed else 0


if __name__ == "__main__":
    raise SystemExit(main())
