"""Walk every member header of the (uncompressed) MeCoVQA-G+ tar over HTTP Range requests.

Reads 1 KiB at each header offset (the header, GNU long-name blocks, and the PNG signature + IHDR),
never a member body. Writes one JSON line per member: offset, type, size, name, mtime, png w/h.

Usage: python -I tar_walk.py <out.jsonl>"""
import http.client
import json
import struct
import sys
import time
import urllib.parse
import urllib.request

URL = ('https://huggingface.co/datasets/jdh-algo/MeCoVQA-G-Plus/resolve/'
       'ba7545270f1f0da413af71885d11443782036560/MeCoVQA-G%2B.tar.gz')
TOTAL = 5172203520
READ = 1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def resolve():
    op = urllib.request.build_opener(NoRedirect)
    try:
        op.open(urllib.request.Request(URL, method='HEAD'), timeout=60)
    except urllib.error.HTTPError as e:
        return e.headers['Location']
    raise RuntimeError('no redirect')


class Ranger:
    def __init__(self):
        self.new_url()
        self.requests = 0
        self.bytes = 0

    def new_url(self):
        self.loc = resolve()
        u = urllib.parse.urlsplit(self.loc)
        self.host, self.path = u.netloc, u.path + ('?' + u.query if u.query else '')
        self.conn = http.client.HTTPSConnection(self.host, timeout=60)

    def get(self, start, n):
        end = min(start + n, TOTAL) - 1
        for attempt in range(8):
            try:
                self.conn.request('GET', self.path, headers={'Range': f'bytes={start}-{end}'})
                r = self.conn.getresponse()
                body = r.read()
                if r.status == 206 and len(body) == end - start + 1:
                    self.requests += 1
                    self.bytes += len(body)
                    return body
                if r.status in (401, 403):
                    self.new_url()
                    continue
                raise RuntimeError(f'status {r.status} len {len(body)}')
            except Exception as e:
                print('retry', attempt, start, e, file=sys.stderr)
                time.sleep(2 ** attempt)
                try:
                    self.conn.close()
                except Exception:
                    pass
                if attempt >= 2:
                    self.new_url()
                else:
                    self.conn = http.client.HTTPSConnection(self.host, timeout=60)
        raise RuntimeError(f'range {start}')


def octal(b):
    b = b.rstrip(b'\0 ').strip()
    return int(b, 8) if b else 0


def main():
    rg = Ranger()
    out = open(sys.argv[1], 'w')
    pos, long_name, n = 0, None, 0
    t0 = time.time()
    while pos < TOTAL:
        buf = rg.get(pos, READ)
        h = buf[:512]
        if h == b'\0' * 512:
            out.write(json.dumps({'offset': pos, 'type': 'EOF'}) + '\n')
            break
        assert h[257:262] == b'ustar', (pos, h[:120])
        chk = octal(h[148:156])
        assert chk == sum(h[:148]) + 8 * 32 + sum(h[156:]), ('checksum', pos)
        typ = h[156:157].decode()
        size = octal(h[124:136])
        span = 512 + (size + 511) // 512 * 512
        if typ == 'L':  # GNU long name: data blocks hold the name of the next member
            data = buf[512:512 + size] if 512 + size <= len(buf) else rg.get(pos + 512, size)
            long_name = data.rstrip(b'\0').decode('utf-8')
            pos += span
            continue
        posix = h[257:263] == b'ustar\x00'  # GNU magic is 'ustar  \0' and has no prefix field
        prefix = h[345:500].rstrip(b'\0').decode() if posix else ''
        name = long_name or ((prefix + '/' if prefix else '') + h[0:100].rstrip(b'\0').decode('utf-8'))
        long_name = None
        rec = {'offset': pos, 'type': typ, 'size': size, 'name': name, 'mtime': octal(h[136:148])}
        body = buf[512:]
        if typ == '0' and body[:8] == b'\x89PNG\r\n\x1a\n' and body[12:16] == b'IHDR':
            w, hh, depth, ctype = struct.unpack('>IIBB', body[16:26])
            rec.update(png_w=w, png_h=hh, png_depth=depth, png_colour_type=ctype)
        out.write(json.dumps(rec) + '\n')
        n += 1
        if n % 500 == 0:
            print(n, pos, f'{time.time() - t0:.0f}s', file=sys.stderr, flush=True)
        pos += span
    print('members', n, 'requests', rg.requests, 'bytes', rg.bytes, f'{time.time() - t0:.0f}s', file=sys.stderr)


main()
