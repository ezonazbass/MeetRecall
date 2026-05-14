# Speaker Diarization & Intelligence System

Audio processing system using:
- OpenAI Whisper (Transcription)
- SpeechBrain (Speaker Identification)
- FastAPI (Backend)
- SQLite (Metadata & Storage)
- Qdrant (Vector Database)
- Google Gemini AI (Summarization & Chat)

## Installation

```bash
pip install -r requirements.txt
```

## Setup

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