import importlib
import os
import re
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv

# backend/.env dosyasını çalışma dizininden bağımsız yükle
_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH)

# Sağlayıcı seçimi: "modal_ollama" | "ollama" | "gemini"
LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
MODAL_LLM_URL = (os.getenv("MODAL_LLM_URL") or "").strip()
OLLAMA_BASE_URL = (os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").strip().rstrip("/")
OLLAMA_MODEL = (os.getenv("OLLAMA_MODEL") or "qwen2.5:7b").strip()
GEMINI_MODEL_NAME = (os.getenv("GEMINI_MODEL") or "gemini-flash-latest").strip()

NOT_FOUND_MARKER = "Bu bilgi toplantı transkriptinde yer almamaktadır."

# Gemini yalnızca LLM_PROVIDER=gemini olduğunda dinamik olarak yüklenir
_gemini_module = None
_gemini_model = None
api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
if LLM_PROVIDER == "gemini":
    if not api_key:
        print("⚠️ UYARI: GEMINI_API_KEY bulunamadı. Lütfen backend/.env dosyasını kontrol edin.")
    else:
        try:
            _gemini_module = importlib.import_module("google.generativeai")
            _gemini_module.configure(api_key=api_key)
            _gemini_model = _gemini_module.GenerativeModel(GEMINI_MODEL_NAME)
        except Exception as _ge:
            print(f"⚠️ Gemini başlatılamadı: {_ge}")

# Geriye dönük uyumluluk
model = _gemini_model

print(f"[LLM] Aktif sağlayıcı: {LLM_PROVIDER}" + (
    f" ({MODAL_LLM_URL})" if LLM_PROVIDER == "modal_ollama"
    else (f" ({OLLAMA_MODEL} @ {OLLAMA_BASE_URL})" if LLM_PROVIDER == "ollama" else f" ({GEMINI_MODEL_NAME})")
))

# =========================================================================
# TOKEN OPTİMİZASYON AYARLARI
# =========================================================================

MAX_INPUT_TOKENS = 120_000

_session_token_usage = {
    "total_input_tokens": 0,
    "total_output_tokens": 0,
    "total_calls": 0,
}

_ERROR_PREFIXES = (
    "Yapay zeka analizi sırasında bir hata oluştu",
    "Sohbet hatası:",
    "Modal LLM hatası:",
    "Ollama bağlantı hatası:",
    "⚠️ Token güvenlik sınırı aşıldı",
    "Analiz edilecek metin bulunamadı.",
)


# =========================================================================
# YARDIMCI FONKSİYONLAR
# =========================================================================

def get_active_llm_info() -> dict:
    return {
        "provider": LLM_PROVIDER,
        "model": "qwen2.5:14b" if LLM_PROVIDER == "modal_ollama" else (
            OLLAMA_MODEL if LLM_PROVIDER == "ollama" else GEMINI_MODEL_NAME
        ),
        "endpoint": MODAL_LLM_URL if LLM_PROVIDER == "modal_ollama" else (
            OLLAMA_BASE_URL if LLM_PROVIDER == "ollama" else "Google Gemini API"
        ),
    }


def is_analysis_error(text: Optional[str]) -> bool:
    """Kayıtlı analiz metni hatalı/yarım kalmış bir denemeye mi ait kontrol eder."""
    if not text or not isinstance(text, str):
        return True
    s = text.strip()
    if len(s) < 15:
        return True
    return any(s.startswith(prefix) for prefix in _ERROR_PREFIXES)


def get_session_token_usage():
    """Oturum boyunca kullanılan toplam token istatistiklerini döndürür."""
    return dict(_session_token_usage)


def count_tokens(text: str) -> int:
    """Metnin yaklaşık token sayısını hesaplar."""
    if not text:
        return 0
    if LLM_PROVIDER == "gemini" and _gemini_model is not None:
        try:
            result = _gemini_model.count_tokens(text)
            return result.total_tokens
        except Exception:
            pass
    # Türkçe için ~3 karakter = 1 token güvenli tahmin
    return max(1, len(text) // 3)


def clean_transcript_for_llm(segments):
    """
    Transkript segmentlerini LLM'e göndermeden önce temizler ve optimize eder.
    - Çok kısa ve anlamsız segmentleri çıkarır (token israfını önler)
    - Ardışık aynı konuşmacının segmentlerini birleştirir (gereksiz tekrarı azaltır)
    """
    FILLER_WORDS = {
        "evet", "evet.", "hayır", "hayır.", "hıhı", "hıhı.", "hmm", "hmm.",
        "tamam", "tamam.", "şey", "şey.", "yani", "yani.", "peki", "peki.",
        "aha", "aha.", "hı", "hı.", "ee", "ee.", "aa", "aa.", "ok", "ok.",
        "anladım", "anladım.", "tabii", "tabii.", "doğru", "doğru."
    }

    cleaned_lines = []
    prev_speaker = None
    prev_text_parts = []

    for s in segments:
        text = (s.get("transcript_text") or "").strip()

        if len(text) < 5 or text.lower().rstrip(".!?,") in FILLER_WORDS:
            continue

        speaker = (
            s.get("verified_person_name")
            or s.get("auto_person_name")
            or s.get("speaker_label", "Bilinmeyen")
        )

        if speaker == prev_speaker:
            prev_text_parts.append(text)
        else:
            if prev_speaker and prev_text_parts:
                merged_text = " ".join(prev_text_parts)
                cleaned_lines.append(f"{prev_speaker}: {merged_text}")
            prev_speaker = speaker
            prev_text_parts = [text]

    if prev_speaker and prev_text_parts:
        merged_text = " ".join(prev_text_parts)
        cleaned_lines.append(f"{prev_speaker}: {merged_text}")

    return "\n".join(cleaned_lines)


def _log_token_usage(input_tokens, output_tokens, analysis_type):
    """Token kullanımını loglar ve oturum sayacını günceller."""
    _session_token_usage["total_input_tokens"] += int(input_tokens or 0)
    _session_token_usage["total_output_tokens"] += int(output_tokens or 0)
    _session_token_usage["total_calls"] += 1

    total = int(input_tokens or 0) + int(output_tokens or 0)
    print(
        f"📊 [{LLM_PROVIDER}] Token Kullanımı [{analysis_type}]: "
        f"Girdi={int(input_tokens or 0):,} + Çıktı={int(output_tokens or 0):,} = Toplam={total:,} | "
        f"Oturum Toplam: {_session_token_usage['total_input_tokens'] + _session_token_usage['total_output_tokens']:,} "
        f"({_session_token_usage['total_calls']} çağrı)"
    )


# =========================================================================
# SAĞLAYICI ÇAĞRI KATMANI (MODAL OLLAMA / LOKAL OLLAMA / GEMINI)
# =========================================================================

def _generate_text(
    prompt: str,
    system_prompt: Optional[str] = None,
    temperature: float = 0.3,
    analysis_type: str = "general",
    num_predict: int = 2048,
) -> str:
    provider = (os.getenv("LLM_PROVIDER") or LLM_PROVIDER or "gemini").strip().lower()

    # 1) MODAL GPU ÜZERİNDE OLLAMA (qwen2.5:14b)
    if provider == "modal_ollama":
        url = (os.getenv("MODAL_LLM_URL") or MODAL_LLM_URL).strip()
        if not url:
            return "Modal LLM hatası: MODAL_LLM_URL backend/.env dosyasında tanımlı değil."
        try:
            resp = requests.post(
                url,
                json={
                    "prompt": prompt,
                    "system": system_prompt or "",
                    "temperature": temperature,
                    "num_ctx": 16384,
                    "num_predict": num_predict,
                },
                timeout=360,
            )
            if resp.status_code != 200:
                return f"Modal LLM hatası: HTTP {resp.status_code} - {resp.text[:240]}"
            data = resp.json()
            text = (data.get("text") or "").strip()
            _log_token_usage(
                data.get("input_tokens") or count_tokens(prompt),
                data.get("output_tokens") or count_tokens(text),
                analysis_type,
            )
            return text or "Modal LLM hatası: Boş yanıt döndü."
        except requests.Timeout:
            return "Modal LLM hatası: İstek zaman aşımına uğradı (ilk açılışta model indiriliyor olabilir, tekrar deneyin)."
        except Exception as e:
            return f"Modal LLM hatası: {str(e)}"

    # 2) LOKAL OLLAMA (http://127.0.0.1:11434)
    if provider == "ollama":
        base_url = (os.getenv("OLLAMA_BASE_URL") or OLLAMA_BASE_URL).strip().rstrip("/")
        model_name = (os.getenv("OLLAMA_MODEL") or OLLAMA_MODEL).strip()
        try:
            payload = {
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_ctx": 8192,
                    "num_predict": num_predict,
                },
            }
            if system_prompt:
                payload["system"] = system_prompt
            resp = requests.post(f"{base_url}/api/generate", json=payload, timeout=300)
            if resp.status_code != 200:
                return f"Ollama bağlantı hatası: HTTP {resp.status_code} - {resp.text[:240]}"
            data = resp.json()
            text = (data.get("response") or "").strip()
            _log_token_usage(
                data.get("prompt_eval_count") or count_tokens(prompt),
                data.get("eval_count") or count_tokens(text),
                analysis_type,
            )
            return text or "Ollama bağlantı hatası: Boş yanıt döndü."
        except Exception as e:
            return f"Ollama bağlantı hatası: {str(e)}"

    # 3) GOOGLE GEMINI API
    if _gemini_model is None or _gemini_module is None:
        return "Yapay zeka analizi sırasında bir hata oluştu: Gemini paketi veya GEMINI_API_KEY tanımlı değil."
    try:
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        generation_config = _gemini_module.GenerationConfig(temperature=temperature)
        response = _gemini_model.generate_content(full_prompt, generation_config=generation_config)
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            meta = response.usage_metadata
            actual_input = getattr(meta, "prompt_token_count", count_tokens(full_prompt))
            actual_output = getattr(meta, "candidates_token_count", 0)
            _log_token_usage(actual_input, actual_output, analysis_type)
        else:
            _log_token_usage(count_tokens(full_prompt), count_tokens(response.text), analysis_type)
        return response.text
    except Exception as e:
        print(f"LLM Error: {e}")
        return f"Yapay zeka analizi sırasında bir hata oluştu: {str(e)}"


# =========================================================================
# ANA ANALİZ FONKSİYONLARI
# =========================================================================

def analyze_transcript(text, analysis_type):
    """Transkripti aktif LLM sağlayıcısı (Modal Qwen2.5-14B / Ollama / Gemini) ile analiz eder."""
    if not text:
        return "Analiz edilecek metin bulunamadı."

    input_token_count = count_tokens(text)
    print(f"📏 Girdi token sayısı: {input_token_count:,} (Limit: {MAX_INPUT_TOKENS:,})")

    if input_token_count > MAX_INPUT_TOKENS:
        return (
            f"⚠️ Token güvenlik sınırı aşıldı. "
            f"Bu transkript {input_token_count:,} token içeriyor (Limit: {MAX_INPUT_TOKENS:,}). "
            f"Lütfen daha kısa bir transkript ile deneyin veya metni bölümlere ayırın."
        )

    prompts = {
        "summary_general": "Aşağıdaki toplantı/konuşma transkriptini genel bir bakış açısıyla, profesyonel bir dille özetle. Ana konuları ve temel mesajları vurgula. Gereksiz detaylara girme, özet ve öz ol.",
        "summary_topic": "Aşağıdaki transkripti konu başlıklarına göre ayır. Her konu başlığı altında nelerin konuşulduğunu kısa maddeler halinde özetle. En fazla 5-7 konu başlığı kullan.",
        "risk_assessment": "Aşağıdaki konuşmayı 'Risk, Etki ve Önlem' perspektifinden değerlendir. Konuşmada geçen olası riskleri, bunların etkilerini ve önlemlerini kısa ve net bir şekilde listele.",
        "terms": "Aşağıdaki konuşmada geçen en önemli 10-15 kavramı, teknik terimi ve anahtar kelimeyi belirle. Her birinin ne anlama geldiğini tek cümleyle açıkla.",
        "decisions": "Aşağıdaki toplantı/konuşma transkriptinde alınan kararları tespit et. Her kararı kısa ve net bir madde halinde listele. Mümkünse kararı kimin aldığını veya hangi bağlamda alındığını belirt. Herhangi bir karar alınmamışsa bunu açıkça belirt.",
        "actions": "Aşağıdaki transkriptte belirlenen aksiyon maddelerini (yapılacak işleri) tespit et. Her aksiyon için varsa sorumlu kişiyi ve varsa son tarihi/zaman ifadesini belirterek madde madde listele. Herhangi bir aksiyon maddesi yoksa bunu açıkça belirt.",
        "open_questions": "Aşağıdaki transkriptte netleşmeyen, tartışmaya açık kalan, karara bağlanmamış veya yanıtsız kalan konuları/soruları tespit et. Her birini kısa ve net bir madde halinde listele. Açık soru yoksa bunu açıkça belirt.",
    }

    instruction = prompts.get(
        analysis_type,
        "Aşağıdaki metni analiz et ve önemli noktaları kısa ve öz biçimde çıkar.",
    )

    system_prompt = (
        "Sen profesyonel bir kurumsal iş analistisin. "
        "Yanıtlarını daima tamamen Türkçe, temiz Markdown formatında, kısa ve net hazırla. "
        "Transkriptte geçmeyen bilgileri uydurma."
    )
    user_prompt = f"""GÖREV: {instruction}

TRANSKRİPT:
{text}"""

    return _generate_text(
        prompt=user_prompt,
        system_prompt=system_prompt,
        temperature=0.3,
        analysis_type=analysis_type,
        num_predict=2048,
    )


def ask_question_about_transcript(transcript, question, history=None):
    """Kullanıcının transkript hakkındaki sorularını aktif LLM sağlayıcısı ile yanıtlar."""
    if not transcript or not question:
        return "Bağlam veya soru eksik."

    input_token_count = count_tokens(transcript)
    if input_token_count > MAX_INPUT_TOKENS:
        return (
            f"⚠️ Transkript çok uzun ({input_token_count:,} token). "
            f"Soru-cevap için maksimum {MAX_INPUT_TOKENS:,} token desteklenmektedir."
        )

    history_block = ""
    if history and isinstance(history, list):
        turns = []
        for item in history[-6:]:
            role = "Kullanıcı" if item.get("role") == "user" else "Asistan"
            content = (item.get("content") or item.get("text") or "").strip()
            if content:
                turns.append(f"{role}: {content}")
        if turns:
            history_block = "\n\nÖNCEKİ SOHBET:\n" + "\n".join(turns)

    system_prompt = (
        "Sen kurumsal bir toplantı asistanısın. Yalnızca verilen transkripte sadık kalarak "
        f"Türkçe, kısa ve net yanıt ver. Eğer bilgi transkriptte yoksa tam olarak şu cümleyi yaz: {NOT_FOUND_MARKER}"
    )
    user_prompt = f"""TRANSKRİPT:
{transcript}{history_block}

SORU:
{question}"""

    return _generate_text(
        prompt=user_prompt,
        system_prompt=system_prompt,
        temperature=0.2,
        analysis_type="chat",
        num_predict=700,
    )
