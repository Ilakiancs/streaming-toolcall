#!/bin/sh
# Build the PVLDB submission PDF. Needs tectonic (runs BibTeX itself). The official template targets pdflatex;
# for the final PDF/A check, also build on Overleaf or with pdflatex + bibtex as the template's README says.
set -e
cd "$(dirname "$0")"
tectonic -X compile main.tex
