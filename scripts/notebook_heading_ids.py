"""MkDocs hook for notebook pages. mkdocs-jupyter gives headings without Latin letters an empty id, so links from the table
of contents and from search results do not jump: give each of them the id its table-of-contents link points to. The "¶"
links after headings are kept out of the search titles. Figures get the description in the "alt" metadata of their cell."""
import json
import re
from html import escape
from pathlib import Path

NO_ALT = 'alt="No description has been provided for this image"'


def on_page_content(html, page, config, files):
    ids, items = {}, list(page.toc)
    while items:
        item = items.pop()
        ids[item.title] = item.id
        items.extend(item.children)

    def heading(match):
        level, title = match.groups()
        anchor = ids.get(title.strip())
        return f'<h{level} id="{anchor}">{title}<a class="anchor-link" href="#{anchor}">' if anchor else match.group(0)

    html = re.sub(r'<h([1-6]) id="">([^<]*)<a class="anchor-link" href="#">', heading, html)
    if page.file.src_path.endswith(".ipynb"):
        cells = json.loads(Path(page.file.abs_src_path).read_text(encoding="utf-8"))["cells"]
        texts = [cell["metadata"]["alt"] for cell in cells if "alt" in cell["metadata"]]
        if len(texts) != html.count(NO_ALT):
            raise ValueError(f"{page.file.src_path}: {html.count(NO_ALT)} figures, {len(texts)} descriptions")
        for text in texts:
            html = html.replace(NO_ALT, f'alt="{escape(text)}"', 1)
    return html.replace('<a class="anchor-link"', '<a data-search-exclude class="anchor-link"')
