"""Merge the pieces of the tar header walk (sequential part, parallel segments, gap fills) into one list.

Completeness is checked structurally, not by which pieces finished: the first member is at offset 0, every
header offset equals the previous offset + span (allowing for one GNU long-name header in between), and the
list ends at the end-of-archive marker. Duplicate offsets (segment overlaps) keep the longer name.

Usage: python -I merge_members.py <out.jsonl> <piece.jsonl> [<piece.jsonl> ...]"""
import json
import sys

out, pieces = sys.argv[1], sys.argv[2:]
recs = {}
for p in pieces:
    for line in open(p):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line torn by a stopped writer; its member is re-read by another piece
        if 'offset' not in r:
            continue
        old = recs.get(r['offset'])
        if old is None or len(r.get('name', '')) > len(old.get('name', '')):
            recs[r['offset']] = r
members = [recs[o] for o in sorted(recs)]
assert members[0]['offset'] == 0, members[0]
assert members[-1]['type'] == 'EOF', members[-1]
gaps = 0
for a, b in zip(members, members[1:]):
    nxt = a['offset'] + 512 + (a['size'] + 511) // 512 * 512
    if b['offset'] != nxt:
        # a GNU long-name header may sit between two members: 512 + the name (+ NUL) rounded up to 512
        longlink = 512 + (len(b['name'].encode()) + 1 + 511) // 512 * 512
        if not (len(b['name'].encode()) >= 100 and b['offset'] - nxt == longlink):
            gaps += 1
            print('gap', a['offset'], a['name'], '->', b['offset'], b['name'], file=sys.stderr)
print('members', len(members) - 1, 'gaps', gaps, file=sys.stderr)
assert gaps == 0
with open(out, 'w') as f:
    for r in members:
        f.write(json.dumps(r) + '\n')
