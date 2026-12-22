#!/bin/sh
# Build the PVLDB submission PDF. Needs tectonic (runs BibTeX itself). PVLDB Vol. 20 asks for the unmodified
# template and 12 pages excluding references (appendix and acknowledgements count); it sets no PDF/A or engine
# requirement (vldb.org/pvldb/volumes/20/submission and /formatting, read 22 Dec 2026). All fonts are embedded.
set -e
cd "$(dirname "$0")"
tectonic -X compile main.tex
