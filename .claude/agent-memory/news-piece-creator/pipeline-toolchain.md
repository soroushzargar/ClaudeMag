---
name: Pipeline toolchain
description: What tools are available for PDF generation and combining in the ClaudeMag environment
type: project
---

pdflatex is installed at /usr/bin/pdflatex (TeX Live 2023/Debian). Always run from the articles/ directory with two passes per file.

**IMPORTANT:** In cloud Linux sessions, pdflatex may not be in PATH even if previously installed. Always run `apt-get update` before attempting installation, then `apt-get install -y texlive-latex-base texlive-latex-extra texlive-fonts-recommended texlive-latex-recommended`. The package lists need updating before apt can find texlive packages (confirmed 2026-12-07). `apt-get update` may produce no output but succeeds silently — this is normal.

**GIT HEAD STATE:** Sessions may start in a detached HEAD state (e.g., from a previous session that left a dangling commit). Always check `git status` and if HEAD is detached, cherry-pick any stranded commit to main before making a new commit, then `git checkout main`. Push may fail with non-fast-forward if another session already pushed the cherry-picked commit to origin; use `git pull --rebase origin main` before pushing again (confirmed 2026-12-16).

pdfunite (poppler-utils) fails to install due to 404s on noble-updates. Use ghostscript (gs) to combine PDFs:

```bash
gs -dBATCH -dNOPAUSE -q -sDEVICE=pdfwrite \
  -sOutputFile=output.pdf \
  input1.pdf input2.pdf input3.pdf ...
```

ghostscript 10.02.1 is available at /usr/bin/gs (installed via apt --fix-missing). Confirmed working on 2026-08-31.

PyPDF2 v3.0.1 also installed as fallback. pypdf v6.x has cffi import errors — use PyPDF2 if gs unavailable.

texlive packages installed: texlive-latex-base, texlive-latex-recommended, texlive-fonts-recommended, texlive-latex-extra. May need to run apt-get install -y --fix-missing texlive-latex-recommended texlive-fonts-recommended texlive-latex-extra if pdflatex is missing.

pdftk (pdftk-java) also available and confirmed working as of 2026-09-07:
```bash
pdftk file1.pdf file2.pdf file3.pdf cat output combined.pdf
```

**Why:** pdfunite apt install fails with 404s; ghostscript also sometimes fails. pdftk-java installs cleanly with --fix-missing and is a reliable fallback.
**How to apply:** Try pdftk first for combining; fall back to gs; then PyPDF2 if both fail.
