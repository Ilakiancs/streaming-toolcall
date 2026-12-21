-- Pandoc filter for the VLDB conversion: Markdown pipe tables become table / table* floats with tabularx, so they
-- fit acmart's two-column layout (pandoc's default longtable does not). A table whose widest row is long spans both
-- columns. Cells keep their inline formatting.

local function cell_latex(cell)
  local blocks = cell.contents or cell
  local doc = pandoc.Pandoc(blocks)
  local s = pandoc.write(doc, 'latex'):gsub('\n', ' ')
  return s
end

local function row_cells(row)
  return row.cells or row
end

local function plain_len(cells)
  local n = 0
  for _, c in ipairs(cells) do n = n + #pandoc.utils.stringify(c.contents or c) + 3 end
  return n
end

function Table(tbl)
  local head_rows = tbl.head.rows
  local body_rows = {}
  for _, b in ipairs(tbl.bodies) do
    for _, r in ipairs(b.body) do table.insert(body_rows, r) end
  end
  local ncol = #tbl.colspecs
  local widest = 0
  for _, r in ipairs(head_rows) do widest = math.max(widest, plain_len(row_cells(r))) end
  for _, r in ipairs(body_rows) do widest = math.max(widest, plain_len(row_cells(r))) end
  local wide = ncol >= 5 or (ncol >= 4 and widest > 90)
  local env = wide and 'table*' or 'table'
  local width = wide and '\\textwidth' or '\\columnwidth'
  local first = (not wide and ncol <= 3) and '0.45' or '0.24'
  local spec = '>{\\raggedright\\arraybackslash}p{' .. first .. '\\linewidth}' ..
    string.rep('>{\\raggedright\\arraybackslash}X', ncol - 1)
  if ncol == 1 then spec = '>{\\raggedright\\arraybackslash}X' end
  local out = {}
  table.insert(out, '\\begin{' .. env .. '}[t]')
  table.insert(out, '\\centering\\small')
  table.insert(out, '\\caption{TABLECAPTION}')
  table.insert(out, '\\begin{tabularx}{' .. width .. '}{' .. spec .. '}')
  table.insert(out, '\\toprule')
  local function emit(r)
    local cs = {}
    for _, c in ipairs(row_cells(r)) do table.insert(cs, cell_latex(c)) end
    table.insert(out, table.concat(cs, ' & ') .. ' \\\\')
  end
  for _, r in ipairs(head_rows) do emit(r) end
  table.insert(out, '\\midrule')
  for _, r in ipairs(body_rows) do emit(r) end
  table.insert(out, '\\bottomrule')
  table.insert(out, '\\end{tabularx}')
  table.insert(out, '\\end{' .. env .. '}')
  return pandoc.RawBlock('latex', table.concat(out, '\n'))
end

-- Inline code: \texttt with LaTeX escaping and break points, so long markup (`<tool_call>f<arg_key>...`) can wrap
-- inside a column instead of running into the margin.
local ESC = {['\\'] = '\\textbackslash{}', ['{'] = '\\{', ['}'] = '\\}', ['$'] = '\\$', ['&'] = '\\&', ['#'] = '\\#',
             ['^'] = '\\textasciicircum{}', ['%'] = '\\%', ['~'] = '\\textasciitilde{}',
             ['<'] = '\\allowbreak{}\\textless{}', ['>'] = '\\textgreater{}\\allowbreak{}',
             [','] = ',\\allowbreak{}', [':'] = ':\\allowbreak{}', ['"'] = '"', ["'"] = "\\textquotesingle{}",
             ['-'] = '-{}', [' '] = '~\\allowbreak{}', ['_'] = '\\_\\allowbreak{}', ['.'] = '.\\allowbreak{}',
             ['/'] = '/\\allowbreak{}', ['='] = '=\\allowbreak{}'}
function Code(c)
  local out = {}
  for _, cp in utf8.codes(c.text) do
    local ch = utf8.char(cp)
    table.insert(out, ESC[ch] or ch)
  end
  return pandoc.RawInline('latex', '\\texttt{' .. table.concat(out) .. '}')
end
