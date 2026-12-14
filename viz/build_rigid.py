"""Assemble nexus_l_results.html: style + chart/animation helpers from page_template.html, the page body
(rigid_body.html), the data (rigid_data.json) and the page script (rigid_script.js)."""
import pathlib

here = pathlib.Path(__file__).resolve().parent
tpl = (here / "page_template.html").read_text()
head = tpl[tpl.index("<link rel=\"preconnect\""):tpl.index("</style>")]
extra_css = """
.seg { display: flex; flex-wrap: wrap; gap: 6px; padding-bottom: 10px; }
.seg button { font: 500 12.5px/1 var(--f-body); color: var(--ink-2); background: var(--surface); border: 1px solid var(--hair); border-radius: 999px; padding: 7px 11px; cursor: pointer; }
.seg button[aria-pressed="true"] { color: var(--surface); background: var(--ink); border-color: var(--ink); }
.seg button:focus-visible { outline: 2px solid var(--s1); outline-offset: 2px; }
td { vertical-align: top; }
</style>
"""
helpers = tpl[tpl.index("const css = n =>"):tpl.index("const R = D.r_p;")]
helpers = helpers.replace("const fps = 24 * (o.speed || 1);", "const fps = (o.fps || 24) * (o.speed || 1);")
helpers = helpers.replace("clock.textContent = `t = ${(f / 24).toFixed(2)} s`;", "clock.textContent = `t = ${(f / (o.fps || 24)).toFixed(2)} s`;")
assert "o.fps || 24" in helpers
page = ("<title>NEXUS-L Results</title>\n" + head + extra_css + (here / "rigid_body.html").read_text()
        + "\n<script>\nconst D = " + (here / "rigid_data.json").read_text() + ";\nconst LD = " + (here / "learned_data.json").read_text() + ";\n" + helpers
        + (here / "rigid_script.js").read_text() + "\n</script>\n")
(here / "nexus_l_results.html").write_text(page)
print("ok", len(page))
