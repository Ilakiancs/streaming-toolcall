"""One-shot conversion of paper/draft.md into the PVLDB Vol. 20 template (paper/vldb/main.tex).

draft.md stays the single source: edit it and rerun this script (main.tex is generated; do not edit it by hand).
Steps:
  * title and abstract are lifted into \\title and the abstract environment; the References and Before-submission
    sections are dropped (refs.bib replaces the first, notes/ keeps the second);
  * section numbers are removed from headings (LaTeX numbers them, in the same order, so "§3.5" stays right);
  * [Key] and [Key, locator] citations become \\cite / \\cite[locator] (raw LaTeX, which pandoc passes through);
  * the one display formula becomes LaTeX math, and the Unicode math symbols are mapped to math commands;
  * pandoc (tools/tables.lua) turns pipe tables into tabularx floats.

    python3 -I paper/vldb/tools/convert.py      (needs pandoc)
"""
import re, subprocess
from pathlib import Path

VLDB = Path(__file__).resolve().parent.parent
ROOT = VLDB.parent.parent
CITES = {'GNT 2011': 'gnt2011', 'EQA-streamed': 'eqastreamed', 'CallDiff': 'calldiff', 'llm-dialects': 'llmdialects',
         'HF': 'hfresponseparsing', 'llama.cpp': 'llamacppautoparser', 'CanIToolCall': 'canitoolcall',
         'Mohri 1997': 'mohri1997', 'Choffrut 1978': 'choffrut1978'}
CAPTIONS = [  # in order of appearance
    'Delay of each feature, in characters, on inputs certified earliest in both policies; the maximum over the n '
    'payload characters.',
    'Typed values under the fallback contract (CanIToolCall) and the declared contract.',
    'Length of argument values in characters: typed (a non-string declared type) and string values.',
    'One-line mutants of the parser, checked against the unmodified parser: all 8 are caught.',
    'Inputs certified by the checker.',
    'Engines against the earliest-emission bound on the fixtures, in tokens of each format\'s tokenizer.',
    'Engines against the bound on real model outputs, replayed on the models\' own tokens.',
    'What engines report for calls the model never finished.',
    'Per-token cost of the earlystream plugin on vLLM\'s call path (CPU profile, 64 KB Hermes input).',
]
UNI = {'⊑': r'\sqsubseteq', '⊒': r'\sqsupseteq', '⊏': r'\sqsubset', '⊆': r'\subseteq', '∈': r'\in', '∧': r'\wedge',
       '≤': r'\le', '≥': r'\ge', '≠': r'\neq', '→': r'\rightarrow', '∎': r'\blacksquare', 'Σ': r'\Sigma',
       'Δ': r'\Delta', '′': r"'", '−': '-', 'ⁿ': '^{n}', '₂': '_{2}', '⅓': r'\tfrac{1}{3}'}


def main():
    md = (ROOT / 'paper/draft.md').read_text()
    lines = md.split('\n')
    title = lines[0].lstrip('# ').strip()
    a0 = md.index('## Abstract\n'); a1 = md.index('## 1 Introduction')
    abstract, body = md[a0 + len('## Abstract\n'):a1], md[a1:md.index('## References')]
    body = re.sub(r'(?m)^(#+) \d+(\.\d+)* ', r'\1 ', body)
    body = body.replace('    E(p) = glb { M(p·c) : c ∈ C(p) }.',
                        '```{=latex}\n\\[ E(p) \\;=\\; \\mathrm{glb}\\,\\{\\, M(p\\cdot c) : c \\in C(p) \\,\\}. \\]\n```')

    # citations the Markdown draft names without brackets
    for a, b in [("We take M from CanIToolCall's fixtures and", "We take M from CanIToolCall's fixtures [CanIToolCall] and"),
                 ("[Mohri 1997, Thm 6, after Choffrut 1978]", "[Mohri 1997, Thm 6] [Choffrut 1978]")]:
        assert body.count(a) == 1, a
        body = body.replace(a, b)

    def cite(m):
        key, loc = m.group(1), m.group(3)
        return f'\\cite[{loc}]{{{CITES[key]}}}' if loc else f'\\cite{{{CITES[key]}}}'
    pat = re.compile(r'\[(' + '|'.join(map(re.escape, CITES)) + r')(, ([^\]]+))?\]')
    abstract, body = pat.sub(cite, abstract), pat.sub(cite, body)

    def tex(s, extra=()):
        r = subprocess.run(['pandoc', '-f', 'markdown-auto_identifiers+lists_without_preceding_blankline', '-t', 'latex', '--wrap=preserve',
                            '--shift-heading-level-by=-1', '--lua-filter', str(VLDB / 'tools/tables.lua'), *extra],
                           input=s, capture_output=True, text=True, check=True)
        out = r.stdout
        for u, t in UNI.items():
            out = out.replace(u, f'\\ensuremath{{{t}}}')
        out = out.replace('｜', r'\textbar{}')
        out = out.replace('\\begin{itemize}\n\\tightlist', '\\begin{itemize}').replace('\\tightlist\n', '')
        return out

    abs_tex, body_tex = tex(abstract), tex(body)
    assert body_tex.count('TABLECAPTION') == len(CAPTIONS), body_tex.count('TABLECAPTION')
    for c in CAPTIONS:
        body_tex = body_tex.replace('TABLECAPTION', c, 1)
    head = (VLDB / 'tools/preamble.tex').read_text()
    doc = head.replace('@TITLE@', title).replace('@ABSTRACT@', abs_tex.strip())
    doc = doc.replace('@BODY@', body_tex.strip())
    (VLDB / 'main.tex').write_text(doc)
    print('wrote', VLDB / 'main.tex', len(doc), 'chars')


if __name__ == '__main__':
    main()
