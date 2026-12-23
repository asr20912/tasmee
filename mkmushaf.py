import json, glob, os, re

JUZ_START = [1, 22, 42, 62, 82, 102, 121, 142, 162, 182, 201, 222, 242, 262, 282,
             302, 322, 342, 362, 382, 402, 422, 442, 462, 482, 502, 522, 542, 562, 582, 602]

def juz_of(page):
    j = 1
    for i, p in enumerate(JUZ_START):
        if page >= p:
            j = i + 1
    return j

pages = {}
for f in sorted(glob.glob('/tmp/mushaf/*.json')):
    n = int(os.path.basename(f).split('.')[0])
    d = json.load(open(f))
    lines = []
    surah = ''
    for l in d['lines']:
        t = l.get('type')
        if t == 'surah-header':
            surah = (l.get('text') or '').strip()
            lines.append({'t': 's', 'name': surah})
        elif t == 'basmala':
            lines.append({'t': 'b'})
        else:
            ws = []
            for w in (l.get('words') or []):
                ws.append([w['location'], w['word']])
            lines.append({'t': 'x', 'w': ws})
    # معلومات الصفحة
    meta = json.load(open(f'/tmp/pages/{n}.json'))
    v0 = meta['verses'][0] if meta.get('verses') else {}
    pages[str(n)] = {
        'lines': lines,
        'surah': surah,
        'juz': v0.get('juz_number') or juz_of(n),
        'hizb': v0.get('hizb_number') or 0,
    }

json.dump(pages, open('app/mushaf.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print('pages', len(pages), 'MB', round(os.path.getsize('app/mushaf.json') / 1e6, 2))
print('531:', pages['531']['surah'], pages['531']['juz'], pages['531']['hizb'], len(pages['531']['lines']))
print('sample line words:', pages['531']['lines'][0]['w'][:3])
