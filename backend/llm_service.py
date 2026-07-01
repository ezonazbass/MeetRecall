import google.generativeai as genai
import os
import re
from dotenv import load_dotenv

load_dotenv()

# API Yapılandırması
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("⚠️ UYARI: GEMINI_API_KEY bulunamadı. Lütfen .env dosyasını kontrol edin.")

genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-flash-latest")

# =========================================================================
# TOKEN OPTİMİZASYON AYARLARI
# =========================================================================

# Analiz türlerine göre çıktı token limitleri
# Kısa analizlere daha az, detaylı analizlere daha fazla token ayrılır
OUTPUT_TOKEN_LIMITS = {
    "summary_general": 3000,    # Genel özet: tam ve akıcı çıktı için artırıldı
    "summary_topic":   4000,    # Konu bazlı özet: detaylar için artırıldı
    "risk_assessment": 3000,    # Risk değerlendirme: kesilmemesi için artırıldı
    "terms":           2000,    # Terimler: tam liste için artırıldı
    "decisions":       2000,    # Kararlar: liste formatı, kesilmemesi için artırıldı
    "actions":         2000,    # Aksiyonlar: liste formatı, kesilmemesi için artırıldı
    "open_questions":  2000,    # Açık sorular: liste formatı, kesilmemesi için artırıldı
    "chat":            1500,    # Soru-cevap: detaylı yanıtlar için artırıldı
    "default":         2500,    # Varsayılan limit
}

# Girdi token güvenlik sınırı — bu limitin üzerindeki transkriptler reddedilir
MAX_INPUT_TOKENS = 120_000

# Toplam token bütçesi takibi (uygulama oturumu boyunca)
_session_token_usage = {
    "total_input_tokens": 0,
    "total_output_tokens": 0,
    "total_calls": 0,
}


# =========================================================================
# YARDIMCI FONKSİYONLAR
# =========================================================================

def get_session_token_usage():
    """Oturum boyunca kullanılan toplam token istatistiklerini döndürür."""
    return dict(_session_token_usage)


def count_tokens(text):
    """Verilen metnin Gemini modeli için kaç girdi tokena karşılık geldiğini ölçer."""
    try:
        result = model.count_tokens(text)
        return result.total_tokens
    except Exception as e:
        print(f"⚠️ Token sayma hatası: {e}")
        # Hata durumunda kaba bir tahmin yap (~1 token = 4 karakter Türkçe için)
        return len(text) // 3


def clean_transcript_for_llm(segments):
    """
    Transkript segmentlerini LLM'e göndermeden önce temizler ve optimize eder.
    - Çok kısa ve anlamsız segmentleri çıkarır (token israfını önler)
    - Ardışık aynı konuşmacının segmentlerini birleştirir (gereksiz tekrarı azaltır)
    
    Args:
        segments: storage.get_segments_by_run() sonucu dönen segment listesi
        
    Returns:
        str: Temizlenmiş ve birleştirilmiş transkript metni
    """
    # Anlamsız kısa ifadeler — bunlar LLM'e gönderilmez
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
        text = s.get('transcript_text', '').strip()
        
        # Çok kısa veya sadece dolgu kelimesi olan segmentleri atla
        if len(text) < 5 or text.lower().rstrip('.!?,') in FILLER_WORDS:
            continue
        
        # Konuşmacı ismini belirle (öncelik sırası: doğrulanmış > otomatik > etiket)
        speaker = (
            s.get('verified_person_name') or 
            s.get('auto_person_name') or 
            s.get('speaker_label', 'Bilinmeyen')
        )
        
        # Ardışık aynı konuşmacının segmentlerini birleştir (token tasarrufu)
        if speaker == prev_speaker:
            prev_text_parts.append(text)
        else:
            # Önceki konuşmacının birikmiş metnini kaydet
            if prev_speaker and prev_text_parts:
                merged_text = " ".join(prev_text_parts)
                cleaned_lines.append(f"{prev_speaker}: {merged_text}")
            
            # Yeni konuşmacıya geç
            prev_speaker = speaker
            prev_text_parts = [text]
    
    # Son konuşmacının metnini de ekle
    if prev_speaker and prev_text_parts:
        merged_text = " ".join(prev_text_parts)
        cleaned_lines.append(f"{prev_speaker}: {merged_text}")
    
    return "\n".join(cleaned_lines)


def _log_token_usage(input_tokens, output_tokens, analysis_type):
    """Token kullanımını loglar ve oturum sayacını günceller."""
    _session_token_usage["total_input_tokens"] += input_tokens
    _session_token_usage["total_output_tokens"] += output_tokens
    _session_token_usage["total_calls"] += 1
    
    total = input_tokens + output_tokens
    print(f"📊 Token Kullanımı [{analysis_type}]: "
          f"Girdi={input_tokens:,} + Çıktı={output_tokens:,} = Toplam={total:,} | "
          f"Oturum Toplam: {_session_token_usage['total_input_tokens'] + _session_token_usage['total_output_tokens']:,} "
          f"({_session_token_usage['total_calls']} çağrı)")


# =========================================================================
# ANA ANALİZ FONKSİYONLARI
# =========================================================================

def analyze_transcript(text, analysis_type):
    """
    Transkripti Gemini LLM kullanarak analiz eder.
    
    Token Optimizasyonları:
    1. Girdi boyutu kontrolü — MAX_INPUT_TOKENS üzerindeki metinler reddedilir
    2. Analiz türüne göre çıktı token limiti uygulanır
    3. Her çağrının token kullanımı loglanır ve oturum bazında takip edilir
    """
    if not text:
        return "Analiz edilecek metin bulunamadı."

    # --- GİRDİ TOKEN KONTROLÜ ---
    input_token_count = count_tokens(text)
    print(f"📏 Girdi token sayısı: {input_token_count:,} (Limit: {MAX_INPUT_TOKENS:,})")
    
    if input_token_count > MAX_INPUT_TOKENS:
        return (f"⚠️ Token güvenlik sınırı aşıldı. "
                f"Bu transkript {input_token_count:,} token içeriyor (Limit: {MAX_INPUT_TOKENS:,}). "
                f"Lütfen daha kısa bir transkript ile deneyin veya metni bölümlere ayırın.")

    # --- PROMPT HAZIRLA ---
    prompts = {
        "summary_general": "Aşağıdaki toplantı/konuşma transkriptini genel bir bakış açısıyla, profesyonel bir dille özetle. Ana konuları ve temel mesajları vurgula. Gereksiz detaylara girme, özet ve öz ol.",
        "summary_topic": "Aşağıdaki transkripti konu başlıklarına göre ayır. Her konu başlığı altında nelerin konuşulduğunu kısa maddeler halinde özetle. En fazla 5-7 konu başlığı kullan.",
        "risk_assessment": "Aşağıdaki konuşmayı 'Risk, Etki ve Önlem' perspektifinden değerlendir. Konuşmada geçen olası riskleri, bunların etkilerini ve önlemlerini kısa ve net bir şekilde listele.",
        "terms": "Aşağıdaki konuşmada geçen en önemli 10-15 kavramı, teknik terimi ve anahtar kelimeyi belirle. Her birinin ne anlama geldiğini tek cümleyle açıkla.",
        "decisions": "Aşağıdaki toplantı/konuşma transkriptinde alınan kararları tespit et. Her kararı kısa ve net bir madde halinde listele. Mümkünse kararı kimin aldığını veya hangi bağlamda alındığını belirt. Herhangi bir karar alınmamışsa bunu açıkça belirt.",
        "actions": "Aşağıdaki transkriptte belirlenen aksiyon maddelerini (yapılacak işleri) tespit et. Her aksiyon için varsa sorumlu kişiyi ve varsa son tarihi/zaman ifadesini belirterek madde madde listele. Herhangi bir aksiyon maddesi yoksa bunu açıkça belirt.",
        "open_questions": "Aşağıdaki transkriptte netleşmeyen, tartışmaya açık kalan, karara bağlanmamış veya yanıtsız kalan konuları/soruları tespit et. Her birini kısa ve net bir madde halinde listele. Açık soru yoksa bunu açıkça belirt."
    }
    
    instruction = prompts.get(analysis_type, "Aşağıdaki metni analiz et ve önemli noktaları kısa ve öz biçimde çıkar.")
    
    full_prompt = f"""SİSTEM TALİMATI: Sen profesyonel bir iş analistisin.
GÖREV: {instruction}
FORMAT: Yanıtı Markdown formatında, temiz ve okunaklı bir şekilde hazırla. Gereksiz uzatma yapma.
DİL: Tamamen Türkçe.

TRANSKRİPT:
{text}"""

    # --- ÇIKTI TOKEN LİMİTİ ---
    max_output = OUTPUT_TOKEN_LIMITS.get(analysis_type, OUTPUT_TOKEN_LIMITS["default"])

    generation_config = genai.GenerationConfig(
        max_output_tokens=max_output,
        temperature=0.3,  # Daha tutarlı ve odaklı çıktı
    )

    try:
        response = model.generate_content(
            full_prompt,
            generation_config=generation_config
        )
        
        # Token kullanımını logla (API yanıtında varsa gerçek değerleri kullan)
        actual_output_tokens = max_output  # Varsayılan tahmin
        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            meta = response.usage_metadata
            actual_input = getattr(meta, 'prompt_token_count', input_token_count)
            actual_output = getattr(meta, 'candidates_token_count', max_output)
            _log_token_usage(actual_input, actual_output, analysis_type)
        else:
            _log_token_usage(input_token_count, actual_output_tokens, analysis_type)
        
        return response.text
    except Exception as e:
        print(f"LLM Error: {e}")
        return f"Yapay zeka analizi sırasında bir hata oluştu: {str(e)}"


def ask_question_about_transcript(transcript, question):
    """
    Kullanıcının transkript hakkındaki sorularını Gemini kullanarak yanıtlar.
    
    Token Optimizasyonları:
    1. Soru-cevap için daha düşük çıktı token limiti (600)
    2. Girdi boyutu kontrolü
    """
    if not transcript or not question:
        return "Bağlam veya soru eksik."

    # --- GİRDİ TOKEN KONTROLÜ ---
    input_token_count = count_tokens(transcript)
    if input_token_count > MAX_INPUT_TOKENS:
        return (f"⚠️ Transkript çok uzun ({input_token_count:,} token). "
                f"Soru-cevap için maksimum {MAX_INPUT_TOKENS:,} token desteklenmektedir.")

    prompt = f"""Sen bir toplantı asistanısın. Aşağıda bir konuşma/toplantı transkripti yer alıyor. 
Bu transkripti temel alarak kullanıcının sorusunu kısa ve net biçimde yanıtla. 
Sadece verilen metne sadık kal, eğer metinde bilgi yoksa bunu belirt.
Gereksiz uzatma yapma, doğrudan cevap ver.

TRANSKRİPT:
{transcript}

SORU:
{question}"""

    max_output = OUTPUT_TOKEN_LIMITS["chat"]

    generation_config = genai.GenerationConfig(
        max_output_tokens=max_output,
        temperature=0.2,
    )

    try:
        response = model.generate_content(
            prompt,
            generation_config=generation_config
        )
        
        # Token kullanımını logla
        actual_output_tokens = max_output
        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            meta = response.usage_metadata
            actual_input = getattr(meta, 'prompt_token_count', input_token_count)
            actual_output = getattr(meta, 'candidates_token_count', max_output)
            _log_token_usage(actual_input, actual_output, "chat")
        else:
            _log_token_usage(input_token_count, actual_output_tokens, "chat")
        
        return response.text
    except Exception as e:
        return f"Sohbet hatası: {str(e)}"
