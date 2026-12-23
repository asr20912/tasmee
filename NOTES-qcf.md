# خطة دمج قالب المدينة (QCF) — ملاحظات للجولة الجاية

المصدر: /workspace/tasmee/madani (من madani.zip، github.com/SakinaDevGroup/al_quran_madani v1.0)
- fonts/QCF_P001..604.woff2 + surah-header.woff2 + bismillah.woff2 (47MB)
- quran_pages.json: 604 عنصر. كل صفحة { l: [ سطر ] }
  - سطر سورة: {t:'s', s:<رقم>, n:'<جليف>' }
  - سطر بسملة: {t:'b', g:[جليفات]}
  - سطر نص: {t:'a', c:1?, g:[جليف لكل كلمة], r:[[سورة,آية,عددالكلمات], ...] }
- index.html فيه الرندر الكامل: loadPageFont / loadPage / renderLine / fitPage / ornament

## الربط بالكلمات (المهم)
renderLine بيعمل span لكل جليف ويحط data-surah و data-ayah.
الناقص: رقم الكلمة جوه الآية. الحل: عدّ الـspans اللي بنفس (surah,ayah) بالترتيب → index+1.
يبقى عندنا loc = `${surah}:${ayah}:${i}` = نفس فورمات mushaf.json عندنا.

## الخطوات
1. انسخ madani/fonts + quran_pages.json جوه dist (surge بيستحمل 600+ ملف).
2. استبدل renderPage: استخدم رندر الحزمة، وضيف data-loc لكل span.
3. pageWords() تقرأ من spans بدل mushaf.json.
4. طبّق كلاسات ok/bad/miss/read على الـspan بتاع نفس الـloc.
5. الإطار المزخرف + شريط السورة + علامات الآية = موجودين جاهزين في الحزمة.
6. fitPage بتاعتهم بتظبط حجم الخط على مقاس الشاشة (المطلوب).
7. انشر: cd /workspace/tasmee && node_modules/.bin/surge ./dist tasmee-belal.surge.sh
8. صورة من الموقع الحقيقي لصفحة ١ وصفحة ٣.

## ملاحظة ترميز
ترميز جليفات الحزمة مختلف عن qpcV2 في mushaf-layout. متخلطش.
