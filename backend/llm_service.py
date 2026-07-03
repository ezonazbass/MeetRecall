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



# Girdi token güvenlik sınırı — bu limitin üzerindeki transkriptler reddedilir
MAX_INPUT_TOKENS = 120_000

# Kaydedilmiş bir analizin aslında başarısız/yarım kalmış bir deneme olduğunu
# anlamak için kullanılan işaretler (analyze_transcript'in ürettiği gerçek hata
# metinleriyle birebir eşleşir — genel kelimeler kullanılmaz ki normal özet
# içeriği (örn. "kredi limiti") yanlışlıkla hata sanılmasın).
ANALYSIS_ERROR_MARKERS = [
    "yapay zeka analizi sırasında bir hata oluştu",
    "token güvenlik sınırı aşıldı",
    "analiz edilecek metin bulunamadı",
    "quota exceeded",
]


def is_analysis_error(text):
    """Kaydedilmiş bir analiz metninin aslında hata/yarım kalmış deneme olup olmadığını kontrol eder."""
    if not text:
        return True
    lowered = text.lower()
    return any(marker in lowered for marker in ANALYSIS_ERROR_MARKERS)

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

    generation_config = genai.GenerationConfig(
        temperature=0.3,  # Daha tutarlı ve odaklı çıktı
    )

    try:
        response = model.generate_content(
            full_prompt,
            generation_config=generation_config
        )
        
        # Token kullanımını logla (API yanıtında varsa gerçek değerleri kullan)
        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            meta = response.usage_metadata
            actual_input = getattr(meta, 'prompt_token_count', input_token_count)
            actual_output = getattr(meta, 'candidates_token_count', 0)
            _log_token_usage(actual_input, actual_output, analysis_type)
        else:
            estimated_output = count_tokens(response.text)
            _log_token_usage(input_token_count, estimated_output, analysis_type)
        
        return response.text
    except Exception as e:
        print(f"LLM Error: {e}")
        return f"Yapay zeka analizi sırasında bir hata oluştu: {str(e)}"


# Model, transkriptte cevap bulunamadığında BİREBİR bu cümleyi yazıyor — arayüz
# bu sabit ifadeyi arayarak "bulunamadı" durumunu normal cevaptan ayırt edip
# farklı (uyarı) stilde gösterebilsin diye (is_analysis_error'daki marker mantığıyla aynı yaklaşım).
NOT_FOUND_MARKER = "Bu bilgi toplantı kaydında bulunmuyor."

# Çoklu tur hafızasında token israfını sınırlamak için en fazla bu kadar önceki
# tur (kullanıcı+asistan mesajı) prompt'a dahil edilir.
MAX_HISTORY_TURNS = 6


def ask_question_about_transcript(transcript, question, history=None):
    """
    Kullanıcının transkript hakkındaki sorularını Gemini kullanarak yanıtlar.

    Token Optimizasyonları:
    1. Soru-cevap için daha düşük çıktı token limiti (600)
    2. Girdi boyutu kontrolü

    Args:
        transcript: Temizlenmiş toplantı transkripti
        question: Kullanıcının son sorusu
        history: Önceki tur(lar)ı içeren liste — [{"role": "user"|"assistant", "text": "..."}]
            Takip sorularında ("peki ya bu konuda?") bağlamın korunması için kullanılır.
    """
    if not transcript or not question:
        return "Bağlam veya soru eksik."

    # --- GİRDİ TOKEN KONTROLÜ ---
    input_token_count = count_tokens(transcript)
    if input_token_count > MAX_INPUT_TOKENS:
        return (f"⚠️ Transkript çok uzun ({input_token_count:,} token). "
                f"Soru-cevap için maksimum {MAX_INPUT_TOKENS:,} token desteklenmektedir.")

    history_block = ""
    if history:
        recent_history = history[-MAX_HISTORY_TURNS:]
        history_lines = [
            f"{'Kullanıcı' if turn.get('role') == 'user' else 'Asistan'}: {turn.get('text', '')}"
            for turn in recent_history if turn.get('text')
        ]
        if history_lines:
            history_block = "ÖNCEKİ KONUŞMA (bağlam için):\n" + "\n".join(history_lines) + "\n\n"

    prompt = f"""Sen bir toplantı asistanısın. Aşağıda bir konuşma/toplantı transkripti yer alıyor.
Bu transkripti temel alarak kullanıcının sorusunu kısa ve net biçimde yanıtla.
Sadece verilen metne sadık kal. Eğer transkriptte bu soruyla ilgili hiçbir bilgi yoksa,
başka hiçbir şey eklemeden SADECE şu cümleyi aynen yaz: "{NOT_FOUND_MARKER}"
Kullanıcı önceki sorulara atıfta bulunuyorsa (ör. "peki ya", "bu konuda başka"), aşağıdaki
önceki konuşmayı bağlam olarak kullan.
Gereksiz uzatma yapma, doğrudan cevap ver.

TRANSKRİPT:
{transcript}

{history_block}SORU:
{question}"""

    generation_config = genai.GenerationConfig(
        temperature=0.2,
    )

    try:
        response = model.generate_content(
            prompt,
            generation_config=generation_config
        )
        
        # Token kullanımını logla
        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            meta = response.usage_metadata
            actual_input = getattr(meta, 'prompt_token_count', input_token_count)
            actual_output = getattr(meta, 'candidates_token_count', 0)
            _log_token_usage(actual_input, actual_output, "chat")
        else:
            estimated_output = count_tokens(response.text)
            _log_token_usage(input_token_count, estimated_output, "chat")
        
        return response.text
    except Exception as e:
        return f"Sohbet hatası: {str(e)}"
