# تسميع — tasmee

موقع مجاني بالكامل لتسميع القرآن الكريم، من غير حساب ومن غير أي مفتاح مدفوع.

- الموقع المنشور: https://tasmee-belal.surge.sh
- كل حاجة بتشتغل في المتصفح. مفيش سيرفر، ومفيش Web Speech API.
- التعرف على الصوت بيشتغل محليًا بموديل Whisper (`tarteel-base`, sherpa-onnx int8) بيتحمّل من Hugging Face.

## الهيكل

```
app/
  index.html      واجهة الصفحة
  styles.css      التنسيقات (وضع ليلي/نهاري)
  app.js          منطق الجلسة والتمييز على مستوى الكلمة
  asr.js          تشغيل الموديل (ONNX Runtime Web)
  norm.js         تطبيع النص العربي قبل المقارنة
  quran.json      نص القرآن (uthmani + imlaei)
  mushaf.json     صفحات المصحف (604 صفحة، 15 سطر)
  pages.json      فهرس الصفحات
  models/         فلاتر mel
  vendor/ort/     ONNX Runtime Web
  fonts/          Amiri + Cairo
```

## التشغيل محليًا

```bash
cd app
python3 -m http.server 8080
# افتح http://localhost:8080
```

لازم يشتغل على سيرفر (مش `file://`) عشان الـwasm والـCache Storage.

## النشر على surge.sh (المستخدم حاليًا)

```bash
npm install surge
surge ./dist tasmee-belal.surge.sh
```

الحساب على إيميل المشروع، والباسورد محفوظ في الـvault باسم «Surge (tasmee)».

## النشر على GitHub Pages (الخطوة الجاية)

```bash
git init
git add .
git commit -m "tasmee: first deploy"
git branch -M main
git remote add origin https://github.com/<USER>/tasmee.git
git push -u origin main
```

بعدها من الريبو: Settings → Pages → Source: Deploy from a branch → Branch: `main` / root → Save.
الموقع يبقى على `https://<USER>.github.io/tasmee/`.

## الموديل

بيتحمّل من Hugging Face وقت أول تشغيل (مش مرفوع مع الكود):

- https://huggingface.co/shahlarious/next-ayah-models/resolve/main/tarteel-base/tarteel-base-encoder.int8.onnx
- https://huggingface.co/shahlarious/next-ayah-models/resolve/main/tarteel-base/tarteel-base-decoder.int8.onnx
- https://huggingface.co/shahlarious/next-ayah-models/resolve/main/tarteel-base/tarteel-base-tokens.txt

## خصوصية

صوت المستخدم بيفضل في الذاكرة بس، وبيتمسح آخر الجلسة وعند إغلاق الصفحة. مفيش أي حاجة بتترفع لأي سيرفر.
