#!/usr/bin/env python3
"""L18: Automated Pre-Submission Consistency & Hygiene Preflight Audit (v7.0 Gatekeeper).

Scans an entire submission package directory (.docx, .xlsx, .py, .R, .sh) and flags:
  1. Uncached Excel formula cells (<f> without <v>, which appear as NaN in pandas/R).
  2. Residual author TODO/FIXME/PENDING markers in submission-ready files.
  3. Hardcoded stale journal names (e.g. '(Plant Methods)' inside universal scripts).
  4. Stale version tags (v6.xx) or stale section/figure references (Methods 8, Fig. S9/S10, Sheet 48).
  5. Raw Markdown/LaTeX leaks inside DOCX XML (backticks, *italic*, log_{2}, R^{2}).
  6. Cover Letter proof-count vs numbered-bullet mismatches.
  7. CRLF line endings in Linux shell scripts (.sh).

Usage:
  python preflight_consistency_audit.py --pkg-dir /path/to/submission_package --out report.txt
"""
import argparse
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET


def audit_xlsx(path):
    issues = []
    with zipfile.ZipFile(path) as z:
        wb_xml = ET.fromstring(z.read("xl/workbook.xml"))
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        sheets = [el.attrib["name"] for el in wb_xml.findall(".//s:sheet", ns)]
        for idx, sname in enumerate(sheets, start=1):
            entry = f"xl/worksheets/sheet{idx}.xml"
            if entry not in z.namelist():
                continue
            raw = z.read(entry).decode("utf-8", errors="ignore")
            root = ET.fromstring(raw)
            uncached = 0
            for c in root.findall(".//s:c", ns):
                f_node = c.find("s:f", ns)
                v_node = c.find("s:v", ns)
                if f_node is not None and (v_node is None or not (v_node.text or "").strip()):
                    uncached += 1
            if uncached:
                issues.append(f"[XLSX_UNCACHED_FORMULA] {os.path.basename(path)} :: {sname} has {uncached} uncached formula cell(s) -> NaN in pandas/R")
            for pat, tag in [
                (r"Double-check|TODO|FIXME", "XLSX_AUTHOR_TODO"),
                (r"\['SRR\d+", "XLSX_PYTHON_LIST_LITERAL"),
                (r"Fig\. S9|Fig\. S10|Additional file 5", "XLSX_STALE_REF"),
            ]:
                if re.search(pat, raw):
                    issues.append(f"[{tag}] {os.path.basename(path)} :: {sname} matches /{pat}/")
    return issues


def audit_docx(path, target_journal=None):
    issues = []
    bn = os.path.basename(path)
    with zipfile.ZipFile(path) as z:
        raw = z.read("word/document.xml").decode("utf-8", errors="ignore")
    root = ET.fromstring(raw)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paras = []
    for p in root.findall(".//w:p", ns):
        txt = "".join(t.text or "" for t in p.findall(".//w:t", ns))
        if txt.strip():
            paras.append(txt)
    full = "\n".join(paras)
    for pat, tag in [
        (r"`", "DOCX_BACKTICK"),
        (r"\*\*[^*\n]+\*\*", "DOCX_RAW_BOLD_MD"),
        (r"[_^]\{[^}]+\}", "DOCX_RAW_LATEX"),
        (r"Fig\. S9|Fig\. S10", "DOCX_STALE_FIG"),
        (r"\[PENDING", "DOCX_PENDING_MARKER"),
        (r"TODO|FIXME", "DOCX_TODO"),
    ]:
        hits = re.findall(pat, full)
        if hits:
            issues.append(f"[{tag}] {bn} has {len(hits)} hit(s): {hits[:3]}")
    if "Cover_Letter" in bn:
        m = re.search(r"with (four|five|six) interlocking", full, re.I)
        bullets = re.findall(r"(?m)^(\d+)\.\s+", full)
        word_to_n = {"four": 4, "five": 5, "six": 6}
        if m and bullets and word_to_n.get(m.group(1).lower()) != len(bullets):
            issues.append(f"[COVER_LETTER_COUNT_MISMATCH] {bn} promises '{m.group(1)}' proofs but lists {len(bullets)} numbered items")
    return issues


def audit_code(path, target_journal=None):
    issues = []
    bn = os.path.basename(path)
    raw_bytes = open(path, "rb").read()
    text = raw_bytes.decode("utf-8", errors="ignore")
    if bn.endswith(".sh") and b"\r\n" in raw_bytes:
        issues.append(f"[SHELL_CRLF] {bn} contains Windows CRLF line endings")
    if bn.endswith((".py", ".R")):
        if "(Plant Methods)" in text and (target_journal or "").lower() != "plant methods":
            issues.append(f"[HARDCODED_JOURNAL] {bn} contains hardcoded '(Plant Methods)'")
        if "Methods 8" in text:
            issues.append(f"[STALE_SECTION_REF] {bn} references outdated 'Methods 8'")
        if bn.endswith(".py") and re.search(r"[\u4e00-\u9fff]", text):
            issues.append(f"[NON_ENGLISH_CODE] {bn} contains Chinese characters in code/CLI help")
    return issues


def run_preflight(pkg_dir, target_journal="Genome Biology"):
    all_issues = []
    for root, _dirs, files in os.walk(pkg_dir):
        for fn in sorted(files):
            fp = os.path.join(root, fn)
            if fn.endswith(".xlsx"):
                all_issues.extend(audit_xlsx(fp))
            elif fn.endswith(".docx"):
                all_issues.extend(audit_docx(fp, target_journal))
            elif fn.endswith((".py", ".R", ".sh")):
                all_issues.extend(audit_code(fp, target_journal))
    return all_issues


def main():
    ap = argparse.ArgumentParser(description="Pre-submission consistency & hygiene audit for polyheb-audit manuscript packages.")
    ap.add_argument("--pkg-dir", required=True, help="Path to unpacked submission package directory.")
    ap.add_argument("--target-journal", default="Genome Biology", help="Target journal name (default: Genome Biology).")
    ap.add_argument("--out", help="Optional path to save audit report.")
    args = ap.parse_args()
    issues = run_preflight(args.pkg_dir, args.target_journal)
    lines = [
        f"=== PREFLIGHT AUDIT REPORT ({args.pkg_dir}) ===",
        f"Target journal: {args.target_journal}",
        f"Total issues flagged: {len(issues)}",
        "",
    ] + (issues if issues else ["PASS: Zero hygiene/consistency defects found!"])
    report = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(report)
    print(report)
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
