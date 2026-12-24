# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown-it-py==3.0.0"]
# ///
"""Turn docs/project_status.md into the one-file web page published as Elliot's claude.ai artifact.

    uv run scripts/status_page/build.py <output.html>
    uv run scripts/status_page/build.py <output.html> <another note> "<page title>" "<one-line description>"

Figures are inlined, math is left for KaTeX, relative links point at GitHub. When and how to publish the result:
notes/README.md section 3, "When the status report is pushed".
"""
import base64
import html
import posixpath
import re
import sys
from pathlib import Path

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "docs" / "project_status.md"
GITHUB = "https://github.com/elliotnelson/self_align_latent/blob/main/"


def plain(inline):
    return "".join(t.content for t in inline.children if t.type in ("text", "code_inline"))


def main(out, src=SRC, page_title=None, about=None):
    src = Path(src).resolve()
    folder = src.parent.relative_to(HERE.parents[1]).as_posix() + "/"
    text = re.sub(r"\A---\n.*?\n---\n", "", src.read_text(), flags=re.S)  # YAML front matter

    # Hide math from the Markdown parser; code (fenced or inline) is matched first and left alone.
    math = []

    def keep(m):
        if m.group("code"):
            return m.group(0)
        math.append(html.escape(m.group(0), quote=False))
        return f"MATHPH{len(math) - 1:04d}X"

    text = re.sub(r"(?P<code>^```.*?^```|`[^`\n]+`)|\$\$.+?\$\$|(?<![\\$])\$(?!\s)[^$]+?(?<!\s)\$", keep, text,
                  flags=re.S | re.M)

    md = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])
    tokens = md.parse(text)
    seen, nav = {}, []
    for i, t in enumerate(tokens):
        if t.type == "heading_open":  # GitHub's heading anchors
            title = plain(tokens[i + 1])
            slug = re.sub(r"[^\w\- ]", "", title.strip().lower()).replace(" ", "-")
            n = seen[slug] = seen.get(slug, -1) + 1
            slug += f"-{n}" if n else ""
            t.attrSet("id", slug)
            if t.tag == "h2" and slug != "contents":
                nav.append(f'<a href="#{slug}">{html.escape(title)}</a>')
        for c in t.children or []:
            if c.type == "link_open" and not re.match(r"#|\w+:", c.attrs["href"]):
                c.attrSet("href", GITHUB + posixpath.normpath(folder + c.attrs["href"]))
            if c.type == "image":
                data = base64.b64encode((src.parent / c.attrs["src"]).read_bytes()).decode()
                c.attrSet("src", f"data:image/svg+xml;base64,{data}")
    body = md.renderer.render(tokens, md.options, {})
    body = re.sub(r"<p>(<img [^>]*>)</p>", r"<figure>\1</figure>", body)
    body = body.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    body = re.sub(r"MATHPH(\d{4})X", lambda m: math[int(m.group(1))], body)

    dead = set(re.findall(r'href="#([^"]+)"', body)) - set(re.findall(r' id="([^"]+)"', body))
    if dead:
        sys.exit(f"links to missing headings: {sorted(dead)}")
    page = (HERE / "template.html").read_text()
    if page_title:
        page = re.sub(r"<title>.*?</title>", lambda _: f"<title>{html.escape(page_title)}</title>", page)
    if about:
        page = re.sub(r'(<meta name="claude:search" content=")[^"]*', lambda m: m.group(1) + html.escape(about), page)
    page = page.replace("<!--NAV-->", "".join(nav)).replace("<!--BODY-->", body)
    Path(out).write_text(page)
    print(f"{out}: {len(page)} bytes, {len(math)} formulas, {body.count('<figure>')} figures, {len(nav)} sections")


if __name__ == "__main__":
    main(*sys.argv[1:])
