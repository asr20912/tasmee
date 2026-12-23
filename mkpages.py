import json, glob, os

pages = {}
for f in glob.glob('/tmp/pages/*.json'):
    n = int(os.path.basename(f).split('.')[0])
    d = json.load(open(f))
    vs = []
    for v in d.get('verses', []):
        vs.append([v['verse_key'], v['text_uthmani'].strip(), (v.get('text_imlaei') or v['text_uthmani']).strip()])
    pages[str(n)] = vs

# اسم السورة لكل صفحة (أول آية فيها)
quran = json.load(open('quran.json'))
chapters = {str(c[0]): c[1] for c in quran['chapters']}
meta = {}
for n, vs in pages.items():
    if not vs:
        continue
    surahs = []
    for v in vs:
        s = v[0].split(':')[0]
        if s not in surahs:
            surahs.append(s)
    meta[n] = {'surahs': [chapters.get(s, '') for s in surahs], 'count': len(vs)}

out = {'pages': pages, 'meta': meta}
json.dump(out, open('pages.json', 'w'), ensure_ascii=False, separators=(',', ':'))
print('pages', len(pages), 'size MB', round(os.path.getsize('pages.json') / 1e6, 2))
print('531:', meta['531'], [v[0] for v in pages['531']][:3], '...', [v[0] for v in pages['531']][-1])
