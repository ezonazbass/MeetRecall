# 🎙️ Meeting Analyzer

AI-powered meeting transcription and analysis system. Upload a meeting recording — the system transcribes it, separates and identifies the speakers, and generates structured AI analyses (summaries, decisions, action items, risks). A built-in chatbot answers follow-up questions about the meeting.

> Developed as an internship project (2026).

## Features

- **🎧 Transcription** — audio is transcribed with OpenAI Whisper (WhisperX supported for word-level alignment; see `WhisperX.ipynb`).
- **🗣️ Speaker identification** — speaker voice embeddings (SpeechBrain ECAPA-TDNN) are stored in Qdrant. Enroll a person once and they are recognized automatically in future recordings. Unidentified segments can be reviewed, batch-identified and confirmed manually through the UI.
- **🧠 7 AI analysis types** — powered by Google Gemini and generated concurrently (up to 3 in parallel):
  1. General summary
  2. Topic-based summary
  3. Risk, impact & mitigation assessment
  4. Key terms glossary
  5. Decisions taken
  6. Action items (with owner and due date when mentioned)
  7. Open questions
- **💬 Meeting chatbot** — asks questions about a specific recording, keeps multi-turn conversation memory, and clearly flags answers that are not grounded in the transcript.
- **🔄 Auto-scan pipeline** — a watchdog service detects newly added files and runs the processing pipeline automatically; a quality gate filters out low-quality segments.
- **📊 Dashboard** — global statistics, per-recording detail views, segment-level audio playback and segment editing.

## Tech Stack

| Component | Technology |
|---|---|
| Backend | FastAPI + Uvicorn |
| Transcription | OpenAI Whisper / WhisperX |
| Speaker embeddings | SpeechBrain (ECAPA-TDNN) |
| Vector database | Qdrant |
| LLM (analysis & chat) | Google Gemini |
| Metadata storage | SQLite |
| Frontend | Single-page HTML/JS |

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file in the root directory:

```env
GEMINI_API_KEY=your_api_key_here
```

## Run

```bash
cd backend
python app.py
```

Then open `index.html` in your browser.

---

## 🇹🇷 Türkçe Özet

Bu proje, toplantı ses kayıtlarını otomatik olarak yazıya döken ve yapay zekayla analiz eden bir sistemdir. Yüklenen kayıt Whisper ile transkript edilir; konuşmacılar ses imzalarına (ECAPA embedding + Qdrant) göre ayrıştırılıp tanınır. Google Gemini ile 7 farklı analiz üretilir: genel özet, konu bazlı özet, risk değerlendirmesi, önemli kavramlar, alınan kararlar, aksiyon maddeleri ve açık sorular. Kayıt hakkında soru sorulabilen, çoklu tur hafızalı bir sohbet asistanı da içerir. Yeni eklenen dosyaları otomatik algılayıp işleyen bir tarama servisi ve segment düzeyinde dinleme/düzenleme yapılabilen bir arayüz ile birlikte gelir.

2026 yaz stajı kapsamında geliştirilmiştir.
