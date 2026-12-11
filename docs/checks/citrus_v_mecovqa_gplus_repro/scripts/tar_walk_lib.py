"""HTTP Range access to the MeCoVQA-G+ tar on the HF CDN, and tar header helpers."""
import http.client
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

URL = ('https://huggingface.co/datasets/jdh-algo/MeCoVQA-G-Plus/resolve/'
       'ba7545270f1f0da413af71885d11443782036560/MeCoVQA-G%2B.tar.gz')
TOTAL = 5172203520


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def resolve():
    op = urllib.request.build_opener(NoRedirect)
    try:
        op.open(urllib.request.Request(URL, method='HEAD'), timeout=20)
    except urllib.error.HTTPError as e:
        return e.headers['Location']
    raise RuntimeError('no redirect')


def octal(b):
    b = b.rstrip(b'\0 ').strip()
    return int(b, 8) if b else 0


def valid_header(h):
    if len(h) < 512 or h[257:262] != b'ustar':
        return False
    try:
        return octal(h[148:156]) == sum(h[:148]) + 8 * 32 + sum(h[156:512])
    except ValueError:
        return False


class Ranger:
    """Keep-alive HTTPS connection doing Range GETs; re-resolves the signed URL on 401/403 or errors."""

    def __init__(self):
        self.requests = 0
        self.bytes = 0
        self.new_url()

    def new_url(self):
        u = urllib.parse.urlsplit(resolve())
        self.host, self.path = u.netloc, u.path + ('?' + u.query if u.query else '')
        self.conn = http.client.HTTPSConnection(self.host, timeout=20)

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
                    self.conn = http.client.HTTPSConnection(self.host, timeout=20)
        raise RuntimeError(f'range {start}')
