"""Parallel, segmented header walk of the MeCoVQA-G+ tar (resumes a sequential walk).

[start, TOTAL) is cut at K-1 points. Segment 0 starts at a known header offset; every other segment resyncs
on the first 512-aligned block at or after its cut that carries the ustar magic and a valid header checksum.
Each segment walks sequentially and stops at the first header at or after the next cut, which is exactly
where the next segment resynced, so segments are independent and their union is the full member list.
Reads 1 KiB after a large member and 64 KiB after a small one (several masks per request). Member bodies
are never stored; only header fields and the PNG IHDR are kept. Each segment writes <out>.<i> as it goes.

Usage: python -I tar_walk_par.py <start_offset> <K> <out_prefix>"""
import json
import os
import struct
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tar_walk_lib import Ranger, TOTAL, octal, valid_header  # noqa: E402

START, K, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
cuts = [START] + [((START + (TOTAL - START) * i // K) // 512) * 512 for i in range(1, K)] + [TOTAL]


def resync(rg, pos):
    """First valid header offset >= pos (512-aligned)."""
    while pos < TOTAL:
        buf = rg.get(pos, 65536)
        for off in range(0, len(buf) - 511, 512):
            if valid_header(buf[off:off + 512]):
                return pos + off
        pos += len(buf)
    return TOTAL


def walk(i):
    rg = Ranger()
    pos = cuts[i] if i == 0 else resync(rg, cuts[i])
    stop = cuts[i + 1]
    f = open(f'{OUT}.{i:02d}', 'w')
    f.write(json.dumps({'segment': i, 'first_header': pos, 'stop': stop}) + '\n')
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
    f.write(json.dumps({'segment_done': i, 'requests': rg.requests, 'bytes': rg.bytes}) + '\n')
    f.close()


t0 = time.time()
ts = [threading.Thread(target=walk, args=(i,)) for i in range(K)]
[t.start() for t in ts]
[t.join() for t in ts]
print('done', f'{time.time() - t0:.0f}s', file=sys.stderr)
