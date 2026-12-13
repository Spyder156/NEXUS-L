"""Inject viz_data.json into page_template.html -> nexus_friction_probes.html (self-contained page)."""
import pathlib
here = pathlib.Path(__file__).resolve().parent
tpl = (here / "page_template.html").read_text()
data = (here / "viz_data.json").read_text()
assert tpl.count("/*__DATA__*/null") == 1
(here / "nexus_friction_probes.html").write_text(tpl.replace("/*__DATA__*/null", data))
print("ok", len(tpl) + len(data))
