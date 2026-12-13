import modal
from typing import Optional
from fastapi import File, Form, UploadFile

app = modal.App("meetrecall-whisperx")

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("ffmpeg", "git")
    .pip_install(
        "torch==2.8.0",
        "torchaudio==2.8.0",
        "whisperx",
        "soundfile",
        "numpy",
        "fastapi[standard]",
        "python-multipart",
    )
    .env({
        "HF_HOME": "/cache/hf",
        "TORCH_HOME": "/cache/torch",
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
    })
)

cache_vol = modal.Volume.from_name("whisperx-cache", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")
@app.cls(
    gpu="T4",
    image=image,
    volumes={"/cache": cache_vol},
    secrets=[hf_secret],
    timeout=900,
    scaledown_window=120,
)
class WhisperXService:
    @modal.enter()
    def load_models(self):
        import whisperx

        self.device = "cuda"
        self.model = whisperx.load_model(
            "large-v3-turbo", self.device, compute_type="float16"
        )
        self.align_model, self.align_metadata = whisperx.load_align_model(
            language_code="tr", device=self.device
        )
        self.diarize_model = whisperx.diarize.DiarizationPipeline(
            device=self.device
        )
        cache_vol.commit()

    @modal.fastapi_endpoint(method="POST")
    async def transcribe(
        self,
        file: UploadFile = File(...),
        language: str = Form("tr"),
        min_speakers: Optional[int] = Form(None),
        max_speakers: Optional[int] = Form(None),
    ):
        import gc
        import os
        import tempfile
        import numpy as np
        import soundfile as sf
        import torch
        import whisperx

        suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
        raw_path = None
        proc_path = None

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(await file.read())
                raw_path = tmp.name

            # 1. Ön işleme (16kHz mono + peak normalization)
            audio = whisperx.load_audio(raw_path)
            max_val = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
            if max_val > 0:
                audio = (audio / max_val) * 0.95

            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_wav:
                proc_path = tmp_wav.name
            sf.write(proc_path, audio, 16000, subtype="PCM_16", format="WAV")
            audio = whisperx.load_audio(proc_path)

            # 2. Transkripsiyon
            result = self.model.transcribe(audio, batch_size=16, language=language)
            if not result.get("segments"):
                return {"segments": []}

            # 3. Kelime hizalama (Alignment)
            if language == "tr":
                align_model, metadata = self.align_model, self.align_metadata
            else:
                align_model, metadata = whisperx.load_align_model(
                    language_code=language, device=self.device
                )
            result = whisperx.align(
                result["segments"], align_model, metadata, audio, self.device
            )

            # 4. Konuşmacı ayrıştırma (Diarization)
            diarize_kwargs = {}
            if min_speakers is not None:
                diarize_kwargs["min_speakers"] = min_speakers
            if max_speakers is not None:
                diarize_kwargs["max_speakers"] = max_speakers

            diarize_segments = self.diarize_model(audio, **diarize_kwargs)
            result = whisperx.assign_word_speakers(diarize_segments, result)

            # 5. Backend'in beklediği temiz JSON formatı
            segments = []
            for seg in result.get("segments", []):
                start = round(float(seg.get("start", 0.0)), 2)
                end = round(float(seg.get("end", 0.0)), 2)
                segments.append({
                    "start": start,
                    "end": end,
                    "speaker": seg.get("speaker", "UNKNOWN"),
                    "text": seg.get("text", "").strip(),
                    "duration": round(end - start, 2),
                })

            return {"segments": segments}
        finally:
            for p in (raw_path, proc_path):
                if p and os.path.exists(p):
                    os.remove(p)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
