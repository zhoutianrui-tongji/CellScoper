"""MkDocs hook for notebook pages. mkdocs-jupyter gives headings without Latin letters an empty id, so links from the table
of contents and from search results do not jump: give each of them the id its table-of-contents link points to. The "¶"
links after headings are kept out of the search titles."""
import re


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
    return html.replace('<a class="anchor-link"', '<a data-search-exclude class="anchor-link"')
