const ort = require('onnxruntime-node');
const path = require('path');

(async () => {
  const base = path.join(__dirname, 'models', 'whisper-quran');
  const enc = await ort.InferenceSession.create(path.join(base, 'encoder_model_quantized.onnx'));
  const dec = await ort.InferenceSession.create(path.join(base, 'decoder_model_quantized.onnx'));
  console.log('encoder inputs:', enc.inputNames, 'outputs:', enc.outputNames);
  console.log('decoder inputs:', dec.inputNames, 'outputs:', dec.outputNames);
})();
