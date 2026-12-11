"""List the first tar members of a .tar.gz from a byte prefix (gzip decoded incrementally, not saved).

Usage: python -I tar_head.py <prefix.bin>"""
import sys
import zlib

data = open(sys.argv[1], 'rb').read()
d = zlib.decompressobj(31)
raw = d.decompress(data)
print('prefix bytes', len(data), 'decoded bytes', len(raw))
pos = 0
while pos + 512 <= len(raw):
    h = raw[pos:pos + 512]
    if h == b'\0' * 512:
        print('zero block at', pos); break
    name = h[0:100].rstrip(b'\0').decode('utf-8', 'replace')
    prefix = h[345:500].rstrip(b'\0').decode('utf-8', 'replace')
    size = int(h[124:136].rstrip(b'\0 ') or b'0', 8)
    typ = h[156:157]
    print(pos, repr(typ), size, (prefix + '/' if prefix else '') + name)
    pos += 512 + (size + 511) // 512 * 512
