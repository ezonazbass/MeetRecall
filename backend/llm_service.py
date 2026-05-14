import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

# API Yapılandırması
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("⚠️ UYARI: GEMINI_API_KEY bulunamadı. Lütfen .env dosyasını kontrol edin.")

genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-flash-latest")

def analyze_transcript(text, analysis_type):
    """
    Transkripti Gemini LLM kullanarak analiz eder.
    """
    if not text:
        return "Analiz edilecek metin bulunamadı."

    prompts = {
        "summary_general": "Aşağıdaki toplantı/konuşma transkriptini genel bir bakış açısıyla, profesyonel bir dille özetle. Ana konuları ve temel mesajları vurgula.",
        "summary_topic": "Aşağıdaki transkripti konu başlıklarına göre ayır. Her konu başlığı altında nelerin konuşulduğunu maddeler halinde özetle.",
        "risk_assessment": "Aşağıdaki konuşmayı 'Risk, Etki ve Önlem' perspektifinden değerlendir. Konuşmada geçen olası riskleri, bunların nelere yol açabileceğini (etki) ve nasıl önlenebileceğini (önlem) detaylandır.",
        "terms": "Aşağıdaki konuşmada geçen önemli kavramları, teknik terimleri ve anahtar kelimeleri belirle. Her birinin ne anlama geldiğini kısaca açıkla."
    }
    
    instruction = prompts.get(analysis_type, "Aşağıdaki metni analiz et ve önemli noktaları çıkar.")
    
    full_prompt = f"""
    SİSTEM TALİMATI: Sen profesyonel bir iş analistisin. 
    GÖREV: {instruction}
    FORMAT: Yanıtı Markdown formatında, temiz ve okunaklı bir şekilde hazırla.
    DİL: Tamamen Türkçe.

    TRANSKRİPT:
    {text}
    """
    
    try:
        response = model.generate_content(full_prompt)
        return response.text
    except Exception as e:
        print(f"LLM Error: {e}")
        return f"Yapay zeka analizi sırasında bir hata oluştu: {str(e)}"
def ask_question_about_transcript(transcript, question):
    """
    Kullanıcının transkript hakkındaki sorularını Gemini kullanarak yanıtlar.
    """
    if not transcript or not question:
        return "Bağlam veya soru eksik."

    prompt = f"""
    Sen bir toplantı asistanısın. Aşağıda bir konuşma/toplantı transkripti yer alıyor. 
    Bu transkripti temel alarak kullanıcının sorusunu yanıtla. 
    Sadece verilen metne sadık kal, eğer metinde bilgi yoksa bunu belirt.

    TRANSKRİPT:
    {transcript}

    SORU:
    {question}
    """
    
    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Sohbet hatası: {str(e)}"
