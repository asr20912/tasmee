import json

u = json.load(open('/tmp/u.json'))['verses']
i = json.load(open('/tmp/i.json'))['verses']
c = json.load(open('/tmp/c.json'))['chapters']

im = {v['verse_key']: v['text_imlaei'] for v in i}
verses = {}
for v in u:
    k = v['verse_key']
    verses.setdefault(k.split(':')[0], []).append([v['text_uthmani'].strip(), im.get(k, '').strip()])

chapters = [[ch['id'], ch['name_arabic'], ch['verses_count']] for ch in c]
out = {'chapters': chapters, 'verses': verses}
json.dump(out, open('quran.json', 'w'), ensure_ascii=False, separators=(',', ':'))
import os
print('surahs', len(chapters), 'size MB', round(os.path.getsize('quran.json') / 1e6, 2))
print(verses['55'][0], verses['55'][1], verses['55'][2])
