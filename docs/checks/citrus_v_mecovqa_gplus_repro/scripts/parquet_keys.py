"""Read only the __key__ (and __url__) columns of the HF parquet conversion of jdh-algo/MeCoVQA-G-Plus
with HTTP range requests (pyarrow reads the footer, then just those column chunks; no image bytes).

Usage: python -I parquet_keys.py <out.jsonl>"""
import io
import json
import sys
import urllib.request

import pyarrow.parquet as pq

URL = ('https://huggingface.co/datasets/jdh-algo/MeCoVQA-G-Plus/resolve/refs%2Fconvert%2Fparquet/'
       'default/partial-train/{:04d}.parquet')
SIZES = [735848849, 1930041184, 1844087181, 485813729]


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests; counts bytes fetched."""

    def __init__(self, url, size):
        self.url, self.size, self.pos, self.fetched = url, size, 0, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b''
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{self.pos + n - 1}'})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        assert len(data) == n, (len(data), n)
        self.pos += n
        self.fetched += n
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


out = open(sys.argv[1], 'w')
total_fetched = 0
for i, size in enumerate(SIZES):
    f = RangeFile(URL.format(i), size)
    pf = pq.ParquetFile(f)
    print(i, 'rows', pf.metadata.num_rows, 'row groups', pf.metadata.num_row_groups,
          'schema', pf.schema_arrow.names, file=sys.stderr)
    t = pf.read(columns=['__key__', '__url__'])
    for k, u in zip(t.column('__key__').to_pylist(), t.column('__url__').to_pylist()):
        out.write(json.dumps({'shard': i, 'key': k, 'url': u}) + '\n')
    print(i, 'fetched bytes', f.fetched, file=sys.stderr)
    total_fetched += f.fetched
print('total fetched bytes', total_fetched, file=sys.stderr)
