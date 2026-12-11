"""Fill gaps of the segmented tar walk: walk sequentially from known header offsets to given stop offsets.

Each START:STOP pair starts at a known header offset (the next header after a finished segment's last
member) and walks until the first header at or after STOP (exclusive). One thread per pair, one output file
per pair (<out_prefix>.<k>), same record format as tar_walk_par.py.

Usage: python -I tar_walk_fill.py <out_prefix> START:STOP [START:STOP ...]"""
import json
import os
import struct
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tar_walk_lib import Ranger, TOTAL, octal, valid_header  # noqa: E402

OUT = sys.argv[1]
PAIRS = [tuple(int(v) for v in p.split(':')) for p in sys.argv[2:]]


def walk(k, pos, stop):
    rg = Ranger()
    f = open(f'{OUT}.{k:02d}', 'w')
    f.write(json.dumps({'fill': k, 'first_header': pos, 'stop': stop}) + '\n')
    long_name = None
    bstart, buf, chunk = -1, b'', 1024
    while pos < TOTAL and (pos < stop or long_name is not None):
        if not (bstart <= pos and pos + 1024 <= bstart + len(buf)):
            bstart, buf = pos, rg.get(pos, chunk)
        h = buf[pos - bstart:pos - bstart + 512]
        if h == b'\0' * 512:
            f.write(json.dumps({'offset': pos, 'type': 'EOF'}) + '\n')
            break
        assert valid_header(h), ('bad header', pos)
        typ = h[156:157].decode()
        size = octal(h[124:136])
        span = 512 + (size + 511) // 512 * 512
        if typ == 'L':
            s = pos - bstart + 512
            data = buf[s:s + size] if s + size <= len(buf) else rg.get(pos + 512, size)
            long_name = data.rstrip(b'\0').decode('utf-8')
            pos += span
            continue
        name = long_name or h[0:100].rstrip(b'\0').decode('utf-8')
        long_name = None
        rec = {'offset': pos, 'type': typ, 'size': size, 'name': name, 'mtime': octal(h[136:148])}
        body = buf[pos - bstart + 512:pos - bstart + 1024]
        if typ == '0' and body[:8] == b'\x89PNG\r\n\x1a\n' and body[12:16] == b'IHDR':
            w, hh, depth, ctype = struct.unpack('>IIBB', body[16:26])
            rec.update(png_w=w, png_h=hh, png_depth=depth, png_colour_type=ctype)
        f.write(json.dumps(rec) + '\n')
        f.flush()
        chunk = 65536 if size < 49152 else 1024
        pos += span
    f.write(json.dumps({'fill_done': k, 'requests': rg.requests, 'bytes': rg.bytes}) + '\n')
    f.close()


ts = [threading.Thread(target=walk, args=(k, a, b)) for k, (a, b) in enumerate(PAIRS)]
[t.start() for t in ts]
[t.join() for t in ts]
print('done', file=sys.stderr)
