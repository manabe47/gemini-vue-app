const express = require('express');
const axios = require('axios');
const path = require('path');
const fs = require('fs');
const multer = require('multer');
const { createWorker } = require('tesseract.js');

const app = express();
const PORT = process.env.PORT || 3000;

app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

// ensure uploads dir exists
const uploadsDir = path.join(__dirname, 'public', 'uploads');
// Ollama request timeout (ms), configurable via env
const OLLAMA_TIMEOUT_MS = Number(process.env.OLLAMA_TIMEOUT_MS || 120000);
if (!fs.existsSync(uploadsDir)) fs.mkdirSync(uploadsDir, { recursive: true });

const storage = multer.diskStorage({
  destination: function (req, file, cb) {
    cb(null, uploadsDir);
  },
  filename: function (req, file, cb) {
    const ext = path.extname(file.originalname);
    const name = Date.now() + '-' + Math.random().toString(36).slice(2, 8) + ext;
    cb(null, name);
  }
});
const upload = multer({ storage: storage });

async function runOCR(filePath, lang = 'jpn'){
  const worker = createWorker();
  try{
    await worker.load();
    await worker.loadLanguage(lang);
    await worker.initialize(lang);
    const { data: { text } } = await worker.recognize(filePath);
    await worker.terminate();
    return text;
  }catch(e){
    try{ await worker.terminate(); }catch(_){ }
    return '';
  }
}

app.post('/api/chat', async (req, res) => {
  const { message } = req.body;
  if (!message) return res.status(400).json({ error: 'message required' });

  try {
    const payload = {
      model: process.env.GEMMA_MODEL || 'gemma4:26b',
      messages: [
        { role: 'system', content: 'あなたは優秀なアシスタントです。' },
        { role: 'user', content: message },
      ],
      temperature: 0.7,
    };

    const r = await axios.post('http://localhost:11434/v1/chat/completions', payload, {
      timeout: OLLAMA_TIMEOUT_MS,
    });

    return res.json(r.data);
  } catch (err) {
    return res.status(500).json({ error: err.toString(), details: err.response ? err.response.data : null });
  }
});

// Upload endpoint: accepts multipart/form-data file field 'image'
app.post('/api/upload', upload.single('image'), async (req, res) => {
  if (!req.file) return res.status(400).json({ error: 'file required' });
  const relUrl = `/uploads/${req.file.filename}`;
  const filePath = path.join(uploadsDir, req.file.filename);
  // Run OCR (Japanese by default). This may take time.
  const ocrText = await runOCR(filePath, 'jpn');
  return res.json({ url: relUrl, ocr: ocrText });
});

// Caption endpoint: send image info to model and return completion
app.post('/api/caption', async (req, res) => {
  const { imageUrl, ocrText, prompt } = req.body;
  if (!imageUrl) return res.status(400).json({ error: 'imageUrl required' });
  try{
    const userContent = `画像URL: ${imageUrl}\nOCR抽出テキスト: ${ocrText || ''}\n追加メッセージ: ${prompt || ''}`;
    const payload = {
      model: process.env.GEMMA_MODEL || 'gemma4:26b',
      messages: [
        { role: 'system', content: 'あなたは優秀なアシスタントです。画像の説明や要約、OCR結果を踏まえたコメントを返してください。' },
        { role: 'user', content: userContent },
      ],
      temperature: 0.7,
    };
    const r = await axios.post('http://localhost:11434/v1/chat/completions', payload, { timeout: OLLAMA_TIMEOUT_MS });
    return res.json(r.data);
  }catch(err){
    return res.status(500).json({ error: err.toString(), details: err.response ? err.response.data : null });
  }
});

app.listen(PORT, () => console.log(`Server listening on http://localhost:${PORT}`));
