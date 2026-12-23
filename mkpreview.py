import re

html = open('index.html', encoding='utf-8').read()
html = html.replace('<title>تسميع</title>', '<title>معاينة تسميع</title>')
script = '''
<script type="module">
  import { compare } from './norm.js';
  const params = new URLSearchParams(location.search);
  const mode = params.get('m') || 'home';
  if (params.get('t')) document.documentElement.dataset.theme = params.get('t');
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  await wait(2500);
  const T = window.__tasmee;
  T.state.ready = true;
  document.getElementById('modelBar').classList.add('done');
  if (mode !== 'home') {
    T.openPage(531);
    const ws = T.pageWords(531);
    const ref = ws.map((w) => w.text).join(' ');
    const hyp = ws.map((w, i) => (i === 11 ? w.text.replace('\\u064e', '\\u0650') : w.text))
                  .filter((w, i) => i !== 6).join(' ');
    const r = compare(ref, hyp);
    for (const w of r.words) if (w.status === 'missing') w.status = 'review';
    T.state.results[531] = r;
    T.renderPage();
    T.showSummary(r);
    if (mode === 'pop') T.openPop(r.words.findIndex((w) => w.status !== 'ok'));
    if (mode === 'result') T.endSession();
    if (mode === 'hide') { T.state.hideVerses = true; T.renderPage(); }
    if (mode === 'live') { T.state.liveWords = 34; T.paintLive(); }
    if (mode === 'drawer') { document.getElementById('drawer').hidden = false; document.getElementById('drawerBack').hidden = false; }
  }
  document.title = 'ready';
</script>
'''
html = html.replace('</body>', script + '</body>')
open('preview.html', 'w', encoding='utf-8').write(html)
print('preview.html written', len(html))
