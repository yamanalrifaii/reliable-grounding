"""Page the HF datasets-server /rows endpoint for jdh-algo/MeCoVQA-G-Plus and keep keys + image sizes only.

Usage: python -I page_viewer.py <out.jsonl>
No image bytes are fetched: the endpoint returns signed URLs, which are dropped."""
import json
import sys
import time
import urllib.request

REV = 'ba7545270f1f0da413af71885d11443782036560'
BASE = ('https://datasets-server.huggingface.co/rows?dataset=jdh-algo/MeCoVQA-G-Plus'
        '&config=default&split=train&offset={off}&length=100')


def get(url):
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # 429 / transient
            wait = 2 ** attempt
            print('retry', attempt, e, 'wait', wait, file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(url)


out = open(sys.argv[1], 'w')
off, total = 0, None
while total is None or off < total:
    d = get(BASE.format(off=off))
    total = d['num_rows_total']
    for r in d['rows']:
        x = r['row']
        assert REV in x['__url__'], x['__url__']
        png = x.get('png') or {}
        out.write(json.dumps({'row_idx': r['row_idx'], 'key': x['__key__'],
                              'w': png.get('width'), 'h': png.get('height'),
                              'partial': d.get('partial')}) + '\n')
    off += len(d['rows'])
    if not d['rows']:
        break
    time.sleep(0.5)
print('rows', off, 'of', total, 'partial', d.get('partial'))
