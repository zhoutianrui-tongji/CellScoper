"""MkDocs hook: mkdocs-jupyter gives notebook headings without Latin letters an empty id, so their table-of-contents links
do not jump. Give each of them the id its link points to."""
import re


def on_post_page(output, page, config):
    ids, items = {}, list(page.toc)
    while items:
        item = items.pop()
        ids[item.title] = item.id
        items.extend(item.children)

    def heading(match):
        level, title = match.groups()
        anchor = ids.get(title.strip())
        return f'<h{level} id="{anchor}">{title}<a class="anchor-link" href="#{anchor}">' if anchor else match.group(0)

    return re.sub(r'<h([1-6]) id="">([^<]*)<a class="anchor-link" href="#">', heading, output)
