"""静态一致性检查：JS 里引用的 DOM id 是否都存在于 HTML。"""
import re
import pathlib

base = pathlib.Path(__file__).resolve().parent.parent
html = (base / "app/templates/index.html").read_text(encoding="utf-8")
js = (base / "app/static/app.js").read_text(encoding="utf-8")

html_ids = set(re.findall(r'id="([^"]+)"', html))
used = set(re.findall(r'\$\("([^"]+)"\)', js))
used |= set(re.findall(r'\$\("([^"]+)"\)\.', js))
tpl = set(re.findall(r"\$\{`([^`]+)`\}", js))  # 形如 ${`tab-${x}`} 的动态 id

missing = sorted(u for u in used if u not in html_ids and not u.startswith("tab-"))
print(f"HTML 中 id 数量: {len(html_ids)}")
print(f"JS 中引用的 id 数量: {len(used)}")
print(f"缺失的 id: {missing if missing else '无'}")
dyn = sorted(x for x in used if x.startswith("tab-"))
print(f"动态拼接的 id: {dyn if dyn else '无'}")
unused = sorted(html_ids - used)
print(f"HTML 中未被 JS 直接引用（仅 CSS/布局用）: {unused if unused else '无'}")
