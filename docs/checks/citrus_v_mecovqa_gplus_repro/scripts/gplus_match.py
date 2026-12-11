"""Plan §3.2 condition 1: match the public MeCoVQA-G+ release against the U-MRG-14K test set at volume level.

Same procedure as the audit's `mecovqa_match.py` (same `idkeys.key` / `idkeys.samed` keys):
  same_volume  : the test item's (dataset, case) key equals that of some reference image
  exact_image  : SA-Med2D-family test item -> identical SA-Med2D image name;
                 2-D test item (slice None) -> same as same_volume (the case key is the image);
                 IMIS 3-D test item -> same (dataset, case, axis, slice index);
                 BiomedParse 3-D test item -> not checkable (empty), as in the audit.
Rule V (plan §2.3) is applied through the frozen `docs/power/cell_counts.load_flags`, and the volume flag
is then propagated to the whole rule-V `volume_group`.

Before matching G+, the matcher is run on the original MeCoVQA train JSONs and must reproduce the audit's
`meta/mecovqa_match_test.json` (same_volume and exact_image sets) on all 2,480 items.

Usage:
  python -I gplus_match.py --audit-scripts <dir with idkeys.py> --repo <reliable-grounding>
      --flags <umrg_test_item_flags.csv> --audit-meta <data/umrg14k/meta> --mecovqa <MeCoVQA dir>
      --gplus-json <MeCoVQA_Grounding_test_merged_modified_v3.json> --tar-members <members.jsonl>
      --out-csv <items.csv> --out-json <summary.json>
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
from pathlib import Path

GROUP6_ORDER = ['CT', 'MRI', 'XR+MG', 'ENDO+DERM+FUNDUS+OCT', 'PATH', 'US']


def image_names(records: list[dict]) -> set[str]:
    """SA-Med2D image base names (no directory, no '.png') of reference records."""
    out = set()
    for x in records:
        b = os.path.basename(x['image'])
        out.add(b[:-4] if b.endswith('.png') else b)
    return out


class Reference:
    """Image / volume / slice keys of a reference corpus, each mapped to the set of sub-corpus labels."""

    def __init__(self, samed):
        self.samed = samed
        self.img = collections.defaultdict(set)
        self.vol = collections.defaultdict(set)
        self.sl = collections.defaultdict(set)
        self.vol_images = collections.Counter()
        self.ds_count = collections.Counter()
        self.nonstd = 0

    def add(self, names: set[str], label: str) -> None:
        for b in names:
            if '--' not in b:
                self.nonstd += 1
                continue
            k = self.samed(b)
            self.img[k['img']].add(label)
            self.vol[(k['ds'], k['case'])].add(label)
            self.vol_images[(k['ds'], k['case'])] += 1
            self.ds_count[k['ds']] += 1
            if k['slice']:
                self.sl[(k['ds'], k['case'], k['slice'][0], k['slice'][1])].add(label)


def match_item(ref: Reference, k: dict) -> tuple[set, set]:
    """(same_volume labels, exact_image labels) for one keyed test item, as in the audit's matcher."""
    v = ref.vol.get((k['ds'], k['case']), set())
    exact: set = set()
    if k['family'] == 'SA-Med2D':
        exact = ref.img.get(k['img'], set())
    elif k['slice'] is None:
        exact = v
    elif k['family'] == 'IMIS':
        exact = ref.sl.get((k['ds'], k['case'], k['slice'][0], k['slice'][1]), set())
    return set(v), set(exact)


def main() -> None:
    ap = argparse.ArgumentParser()
    for a in ('audit-scripts', 'repo', 'flags', 'audit-meta', 'mecovqa', 'gplus-json', 'tar-members',
              'out-csv', 'out-json'):
        ap.add_argument('--' + a, required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.audit_scripts)
    sys.path.insert(0, str(Path(args.repo) / 'docs' / 'power'))
    from idkeys import key, samed  # noqa: E402  (the audit's keying, unchanged)
    import cell_counts  # noqa: E402  (frozen rule-V loader)

    summary: dict = {}
    flags_rv = cell_counts.load_flags(Path(args.flags),
                                      Path(args.repo) / 'docs/power/outputs/video_source_overrides.csv')
    flags_rv = flags_rv.sort_values('row_idx').reset_index(drop=True)
    assert len(flags_rv) == 2480 and flags_rv['id'].is_unique
    test_keys = {i: key(i) for i in flags_rv['id']}

    # ---- 1. validation: reproduce the audit's MeCoVQA (MedPLIB) match ---------------------------------
    m = Path(args.mecovqa)
    ref_m = Reference(samed)
    for label, rel in (('Grounding', 'train/MeCoVQA-Grounding.json'), ('Region', 'train/MeCoVQA-Region.json'),
                       ('Complex', 'train/MeCoVQA-Complex.json')):
        recs = json.load(open(m / rel))
        names = [os.path.basename(x['image']) for x in recs]
        ref_m.add({b.split('.png')[0] for b in names if '--' in b}, label)
    audit = {r['id']: r for r in json.load(open(Path(args.audit_meta) / 'mecovqa_match_test.json'))}
    mism = 0
    for i, k in test_keys.items():
        v, e = match_item(ref_m, k)
        a = audit[i]
        if sorted(v) != a['same_volume'] or sorted(e) != a['exact_image']:
            mism += 1
    n_sv = sum(1 for a in audit.values() if a['same_volume'])
    n_ex = sum(1 for a in audit.values() if a['exact_image'])
    summary['validation_vs_audit_mecovqa'] = {'items': len(test_keys), 'mismatches': mism,
                                              'audit_same_volume': n_sv, 'audit_exact_image': n_ex}
    print('validation vs audit MeCoVQA match: mismatches', mism, '| audit same-vol', n_sv, 'exact', n_ex)
    assert mism == 0, 'matcher does not reproduce the audit'

    # ---- 2. the G+ release ----------------------------------------------------------------------------
    g = json.load(open(args.gplus_json))
    g_names = image_names(g)
    assert len(g) == len(g_names) == 3157, (len(g), len(g_names))
    members = [json.loads(line) for line in open(args.tar_members)]
    files = [x for x in members if x.get('type') == '0']
    tar_imgs = {x['name'][len('images/'):-4] for x in files if x['name'].startswith('images/')}
    tar_masks = {x['name'] for x in files if x['name'].startswith('masks/')}
    other = sorted(x['name'] for x in files if not x['name'].startswith(('images/', 'masks/')))
    json_masks = set()
    for x in g:
        for t in x['conversations']:
            if t['from'] == 'gpt':
                json_masks.update(re.findall(r'<mask>(.*?)</mask>', t['value']))
    summary['release'] = {
        'tar_members_files': len(files), 'tar_images': len(tar_imgs), 'tar_masks': len(tar_masks),
        'tar_other_files': other, 'json_records': len(g), 'json_images': len(g_names),
        'json_images_missing_from_tar': len(g_names - tar_imgs), 'tar_images_not_in_json': len(tar_imgs - g_names),
        'json_mask_refs': len(json_masks), 'json_masks_missing_from_tar': len(json_masks - tar_masks),
        'tar_masks_not_in_json': len(tar_masks - json_masks),
        'segmentation_turns': sum(sum(1 for t in x['conversations'] if t['from'] == 'gpt') for x in g),
    }
    # origin of each G+ image in the original MeCoVQA release (exact image name)
    origin_sets = {'MeCoVQA-G-test': m / 'test/MeCoVQA_Grounding_test.json'}
    for f in sorted(os.listdir(m / 'zeroshot4grounding')):
        origin_sets['MeCoVQA-zs-' + f[:-5]] = m / 'zeroshot4grounding' / f
    origin_names = {lab: image_names(json.load(open(p))) for lab, p in origin_sets.items()}
    g_train = image_names(json.load(open(m / 'train/MeCoVQA-Grounding.json')))
    origin = {}
    for b in g_names:
        labs = [lab for lab, s in origin_names.items() if b in s]
        origin[b] = ';'.join(labs) if labs else 'new'
    summary['gplus_origin'] = dict(collections.Counter(origin.values()))
    summary['gplus_images_in_mecovqa_g_train'] = len(g_names & g_train)
    g_vols = {(samed(b)['ds'], samed(b)['case']) for b in g_names}
    g_train_vols = {(samed(b)['ds'], samed(b)['case']) for b in g_train if '--' in b}
    summary['gplus_volumes'] = len(g_vols)
    summary['gplus_volumes_also_in_mecovqa_g_train'] = len(g_vols & g_train_vols)
    summary['gplus_by_modality_prefix'] = dict(collections.Counter(b.split('--')[0] for b in g_names))
    summary['gplus_by_dataset'] = dict(collections.Counter(samed(b)['ds'] for b in g_names).most_common())

    ref_g = Reference(samed)
    for b in g_names:
        ref_g.add({b}, origin[b])

    rows = []
    for _, r in flags_rv.iterrows():
        k = test_keys[r['id']]
        v, e = match_item(ref_g, k)
        rows.append({
            'row_idx': int(r['row_idx']), 'id': r['id'], 'modality': r['modality'], 'group6': r['cell'],
            'source_family': r['source_family'], 'source_dataset': r['source_dataset'],
            'volume_group': r['volume_group'],
            'gplus_dataset_present': int(k['ds'] in ref_g.ds_count),
            'gplus_same_volume': int(bool(v)),
            'gplus_same_volume_images': int(ref_g.vol_images.get((k['ds'], k['case']), 0)),
            'gplus_same_volume_origin': ';'.join(sorted(v)),
            'gplus_exact_image': int(bool(e)),
            'mecovqa_grounding_volume': int(r['mecovqa_grounding_volume']),
            'mecovqa_same_volume': int(r['mecovqa_same_volume']),
            'clean_MedReasoner': int(r['clean_MedReasoner']), 'clean_MedPLIB': int(r['clean_MedPLIB']),
            'clean_shared_strict': int(r['clean_shared_strict']),
        })
    # rule V: a volume group is G+-exposed if any of its items is
    grp = collections.defaultdict(int)
    for x in rows:
        grp[x['volume_group']] |= x['gplus_same_volume']
    for x in rows:
        x['gplus_same_volume_group'] = grp[x['volume_group']]
        x['clean_CitrusV_candidate_c1'] = 1 - x['gplus_same_volume_group']
        x['clean_CitrusV_candidate_c2'] = int(x['clean_CitrusV_candidate_c1'] == 1
                                              and x['mecovqa_grounding_volume'] == 0)
    gv = collections.defaultdict(int)
    for x in rows:
        gv[x['volume_group']] |= x['mecovqa_grounding_volume']
    assert all(gv[x['volume_group']] == x['mecovqa_grounding_volume'] for x in rows), 'grounding flag not group-level'

    cols = list(rows[0].keys())
    with open(args.out_csv, 'w', newline='') as f:
        import csv
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

    # ---- 3. tables -------------------------------------------------------------------------------------
    def tab(by: str, subset=None) -> list[dict]:
        out = []
        sub = [x for x in rows if subset is None or x[subset] == 1]
        keys = sorted({x[by] for x in sub}, key=lambda c: GROUP6_ORDER.index(c) if by == 'group6' else c)
        for c in keys + ['ALL']:
            part = [x for x in sub if c == 'ALL' or x[by] == c]
            groups = {x['volume_group'] for x in part}
            out.append({by: c, 'items': len(part), 'groups': len(groups),
                        'gplus_dataset_present': sum(x['gplus_dataset_present'] for x in part),
                        'gplus_same_volume': sum(x['gplus_same_volume_group'] for x in part),
                        'gplus_same_volume_groups': len({x['volume_group'] for x in part
                                                         if x['gplus_same_volume_group']}),
                        'gplus_exact_image': sum(x['gplus_exact_image'] for x in part),
                        'mecovqa_grounding_volume': sum(x['mecovqa_grounding_volume'] for x in part),
                        'gplus_or_grounding_volume': sum(1 for x in part if x['gplus_same_volume_group']
                                                         or x['mecovqa_grounding_volume'])})
        return out

    summary['by_modality'] = tab('modality')
    summary['by_dataset'] = [d for d in tab('source_dataset') if d['gplus_dataset_present'] or d['source_dataset'] == 'ALL']
    summary['by_group6'] = tab('group6')

    def cells(flag: str, base: str | None = None) -> list[dict]:
        sub = [x for x in rows if x[flag] == 1 and (base is None or x[base] == 1)]
        out = []
        for c in GROUP6_ORDER + ['POOLED']:
            part = [x for x in sub if c == 'POOLED' or x['group6'] == c]
            per_cell = collections.defaultdict(set)
            for x in part:
                per_cell[x['group6']].add(x['volume_group'])
            out.append({'cell': c, 'items': len(part), 'groups': len({x['volume_group'] for x in part}),
                        'n_cal': sum(len(s) // 2 for s in per_cell.values())})
        return out

    summary['candidates'] = {
        'c1': cells('clean_CitrusV_candidate_c1'), 'c2': cells('clean_CitrusV_candidate_c2'),
        'c1_and_shared_strict': cells('clean_CitrusV_candidate_c1', 'clean_shared_strict'),
        'c2_and_shared_strict': cells('clean_CitrusV_candidate_c2', 'clean_shared_strict'),
        'shared_strict': cells('clean_shared_strict'),
    }
    hits = [x for x in rows if x['gplus_same_volume_group']]
    summary['hit_origins'] = dict(collections.Counter(o for x in hits for o in x['gplus_same_volume_origin'].split(';') if o))
    summary['hits_in_clean_shared_strict'] = sum(x['clean_shared_strict'] for x in hits)
    summary['hits_in_clean_MedReasoner'] = sum(x['clean_MedReasoner'] for x in hits)
    summary['hits_in_clean_MedPLIB'] = sum(x['clean_MedPLIB'] for x in hits)
    summary['hits_also_grounding_volume'] = sum(x['mecovqa_grounding_volume'] for x in hits)
    summary['hits_also_any_mecovqa_volume'] = sum(x['mecovqa_same_volume'] for x in hits)
    json.dump(summary, open(args.out_json, 'w'), indent=1)
    print(json.dumps({k: summary[k] for k in ('release', 'gplus_origin', 'gplus_volumes',
                                               'gplus_volumes_also_in_mecovqa_g_train', 'hit_origins',
                                               'hits_in_clean_shared_strict', 'hits_in_clean_MedReasoner',
                                               'hits_in_clean_MedPLIB', 'hits_also_grounding_volume',
                                               'hits_also_any_mecovqa_volume')}, indent=1))


if __name__ == '__main__':
    main()
