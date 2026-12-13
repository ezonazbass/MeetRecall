"""
MODAL WHISPERX SERVICE
----------------------
Yerel backend ile Modal bulutundaki WhisperX + Pyannote GPU endpoint'i
arasındaki HTTP köprüsünü yönetir.
"""

import json
import os
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv

# backend/.env dosyasını çalışma dizininden bağımsız olarak yükle
_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH)


def get_modal_url() -> str:
    url = (os.getenv("MODAL_WHISPERX_URL") or "").strip()
    if not url:
        raise RuntimeError(
            "MODAL_WHISPERX_URL bulunamadı. Lütfen backend/.env dosyasına ekleyin."
        )
    return url


def transcribe_audio_with_modal(
    audio_path: str | Path,
    language: str = "tr",
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    timeout: int = 900,
) -> dict:
    """
    Ses dosyasını Modal'daki WhisperX endpoint'ine gönderir ve
    {"segments": [...]} formatındaki transkript JSON'unu döndürür.
    """
    modal_url = get_modal_url()
    audio_file = Path(audio_path)

    if not audio_file.exists():
        raise FileNotFoundError(f"Ses dosyası bulunamadı: {audio_file}")

    form_data = {"language": language}
    if min_speakers is not None:
        form_data["min_speakers"] = str(min_speakers)
    if max_speakers is not None:
        form_data["max_speakers"] = str(max_speakers)

    print(f"[Modal] Ses dosyası gönderiliyor: {audio_file.name} -> {modal_url}")

    try:
        with open(audio_file, "rb") as f:
            files = {
                "file": (audio_file.name, f, "application/octet-stream"),
            }
            response = requests.post(
                modal_url,
                files=files,
                data=form_data,
                timeout=timeout,
            )
    except requests.Timeout as exc:
        raise RuntimeError(
            f"Modal isteği zaman aşımına uğradı ({timeout} sn)."
        ) from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Modal bağlantı hatası: {exc}") from exc

    if response.status_code != 200:
        detail = response.text[:500]
        raise RuntimeError(
            f"Modal hata döndürdü (HTTP {response.status_code}): {detail}"
        )

    try:
        result = response.json()
    except ValueError as exc:
        raise RuntimeError("Modal yanıtı geçerli JSON değil.") from exc

    if not isinstance(result, dict) or "segments" not in result:
        raise RuntimeError(
            f"Modal beklenmeyen yanıt formatı döndürdü: {str(result)[:300]}"
        )

    print(
        f"[Modal] İşlem tamamlandı: {audio_file.name} "
        f"({len(result['segments'])} segment)"
    )
    return result


def save_modal_transcript(result_data: dict, output_json_path: str | Path) -> Path:
    """Modal'dan dönen JSON sonucunu data/raw klasörüne UTF-8 olarak kaydeder."""
    out_path = Path(output_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)
    return out_path
