"""Strip an HTML file to text (scripts/styles dropped). Usage: python -I html2txt.py in.html out.txt"""
import html.parser
import sys


class P(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(); self.out = []; self.skip = 0

    def handle_starttag(self, tag, a):
        if tag in ('script', 'style'): self.skip += 1
        if tag in ('p', 'div', 'br', 'tr', 'li', 'h1', 'h2', 'h3', 'h4', 'section', 'figcaption', 'table'): self.out.append('\n')
        if tag in ('td', 'th'): self.out.append(' | ')

    def handle_endtag(self, tag):
        if tag in ('script', 'style'): self.skip -= 1

    def handle_data(self, d):
        if not self.skip: self.out.append(d)


p = P(); p.feed(open(sys.argv[1], encoding='utf-8', errors='replace').read())
txt = ''.join(p.out)
import re
txt = re.sub(r'\n\s*\n+', '\n\n', txt)
open(sys.argv[2], 'w').write(txt)
