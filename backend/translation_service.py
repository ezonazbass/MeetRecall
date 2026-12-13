"""
TRANSLATION SERVICE
-------------------
Transkript segmentlerini 0 LLM token maliyetiyle 133 dile çevirir.

Özellikler:
- deep-translator üzerinden desteklenen tüm 133 dili dinamik olarak sunar.
- Satır sonlarını koruyan POST tabanlı Google Translate JSON uç noktasını kullanır
  (sorun olursa deep-translator GoogleTranslator yedeğine düşer).
- Thread-safe hız sınırı koruması (~2 istek/sn) ve 429 exponential backoff içerir.
- Satır sayısı kayarsa bloğu ikiye bölerek (binary split) en az istekle %100 hizalama sağlar.
- Her tamamlanan bloğu callback ile anında SQLite önbelleğine yazabilir.
"""

import re
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import requests
from deep_translator import GoogleTranslator
from deep_translator.exceptions import TooManyRequests

# En sık kullanılan dillerin sırası ve Türkçe görünen adları
POPULAR_CODES = [
    "en", "tr", "de", "fr", "es", "it", "pt", "ru", "ar", "ja", "ko", "zh-CN", "nl", "az"
]

TR_LABELS = {
    "en": "İngilizce",
    "tr": "Türkçe",
    "de": "Almanca",
    "fr": "Fransızca",
    "es": "İspanyolca",
    "it": "İtalyanca",
    "pt": "Portekizce",
    "ru": "Rusça",
    "ar": "Arapça",
    "ja": "Japonca",
    "ko": "Korece",
    "zh-CN": "Çince (Basitleştirilmiş)",
    "zh-TW": "Çince (Geleneksel)",
    "nl": "Felemenkçe",
    "az": "Azerice",
    "pl": "Lehçe",
    "sv": "İsveççe",
    "el": "Yunanca",
    "fa": "Farsça",
    "hi": "Hintçe",
    "uk": "Ukraynaca",
    "id": "Endonezce",
    "vi": "Vietnamca",
    "iw": "İbranice",
    "he": "İbranice",
    "ro": "Rumence",
    "cs": "Çekçe",
    "hu": "Macarca",
    "bg": "Bulgarca",
    "da": "Danca",
    "fi": "Fince",
    "no": "Norveççe",
    "sk": "Slovakça",
    "hr": "Hırvatça",
    "sr": "Sırpça",
    "sl": "Slovence",
    "bs": "Boşnakça",
    "sq": "Arnavutça",
    "mk": "Makedonca",
    "ka": "Gürcüce",
    "hy": "Ermenice",
    "kk": "Kazakça",
    "uz": "Özbekçe",
    "ky": "Kırgızca",
    "tk": "Türkmence",
    "tt": "Tatarca",
    "ug": "Uygurca",
    "ku": "Kürtçe (Kurmanci)",
    "ckb": "Kürtçe (Sorani)",
    "th": "Tayca",
    "ms": "Malayca",
    "tl": "Filipince",
    "ur": "Urduca",
    "bn": "Bengalce",
    "ta": "Tamilce",
    "te": "Telugu",
    "sw": "Svahili",
    "af": "Afrikaanca",
    "ca": "Katalanca",
    "et": "Estonca",
    "lv": "Letonca",
    "lt": "Litvanca",
    "is": "İzlandaca",
    "ga": "İrlandaca",
    "cy": "Galce",
    "la": "Latince",
    "mn": "Moğolca",
}

_LANGUAGES_CACHE: List[Dict] = []
_VALID_CODES_CACHE: set = set()

# Global hız sınırı kilidi — saniyede ~2 istekten fazlasına asla çıkmaz (Google limiti: 5/sn)
_RATE_LOCK = threading.Lock()
_LAST_REQUEST_TS = 0.0
_MIN_REQUEST_INTERVAL = 0.45

_GTX_URL = "https://translate.googleapis.com/translate_a/single"
_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}


def _rate_limit_wait() -> None:
    global _LAST_REQUEST_TS
    with _RATE_LOCK:
        now = time.monotonic()
        elapsed = now - _LAST_REQUEST_TS
        if elapsed < _MIN_REQUEST_INTERVAL:
            time.sleep(_MIN_REQUEST_INTERVAL - elapsed)
        _LAST_REQUEST_TS = time.monotonic()


def get_supported_languages() -> List[Dict]:
    """
    deep-translator (GoogleTranslator) tarafından desteklenen tüm dilleri döner.
    Her öğe: {"code": "en", "name": "İngilizce", "english_name": "English", "popular": True}
    """
    global _LANGUAGES_CACHE, _VALID_CODES_CACHE
    if _LANGUAGES_CACHE:
        return _LANGUAGES_CACHE

    raw_langs = GoogleTranslator().get_supported_languages(as_dict=True)
    code_to_en = {}
    for en_name, code in raw_langs.items():
        if code not in code_to_en:
            code_to_en[code] = en_name.title()

    popular_rank = {code: idx for idx, code in enumerate(POPULAR_CODES)}
    items = []
    for code, en_name in code_to_en.items():
        tr_name = TR_LABELS.get(code, en_name)
        items.append({
            "code": code,
            "name": tr_name,
            "english_name": en_name,
            "popular": code in popular_rank,
        })

    items.sort(
        key=lambda x: (
            0 if x["popular"] else 1,
            popular_rank.get(x["code"], 9999),
            x["name"].lower(),
        )
    )

    _LANGUAGES_CACHE = items
    _VALID_CODES_CACHE = set(code_to_en.keys())
    return _LANGUAGES_CACHE


def is_valid_language(lang_code: str) -> bool:
    if not _VALID_CODES_CACHE:
        get_supported_languages()
    return lang_code in _VALID_CODES_CACHE


def _clean_single_line(text: str) -> str:
    """Segment içi satır sonlarını tek boşluğa indirger (blok hizalaması için)."""
    return re.sub(r"\s+", " ", (text or "").strip())


def _split_long_text(text: str, max_chars: int = 4000) -> List[str]:
    """5000 karakter sınırını aşan tekil segmentleri cümle sınırlarından böler."""
    if len(text) <= max_chars:
        return [text]

    parts = re.split(r"(?<=[.!?])\s+", text)
    chunks: List[str] = []
    current = ""
    for part in parts:
        if not part:
            continue
        if len(part) > max_chars:
            for w in part.split(" "):
                if len(current) + len(w) + 1 > max_chars:
                    if current:
                        chunks.append(current)
                    current = w
                else:
                    current = f"{current} {w}".strip()
        elif len(current) + len(part) + 1 > max_chars:
            if current:
                chunks.append(current)
            current = part
        else:
            current = f"{current} {part}".strip()
    if current:
        chunks.append(current)
    return chunks


def _google_gtx_translate(text: str, target_lang: str) -> str:
    """
    Google Translate POST JSON uç noktası (satır sonlarını korur, URL limitine takılmaz).
    """
    _rate_limit_wait()
    resp = requests.post(
        _GTX_URL,
        params={
            "client": "gtx",
            "sl": "auto",
            "tl": target_lang,
            "dt": "t",
        },
        data={"q": text},
        headers=_HTTP_HEADERS,
        timeout=25,
    )
    if resp.status_code == 429:
        raise TooManyRequests()
    resp.raise_for_status()
    payload = resp.json()
    if not payload or not isinstance(payload, list) or not payload[0]:
        raise RuntimeError("Boş çeviri yanıtı döndü.")
    return "".join(part[0] for part in payload[0] if part and part[0])


def _translate_text_with_fallback(
    text: str,
    target_lang: str,
    dt_translator: GoogleTranslator,
    retries: int = 3,
) -> str:
    """
    Önce satır koruyucu POST JSON uç noktasını dener; 429/ağ hatasında bekleyip
    tekrar dener ve gerekirse deep-translator GoogleTranslator yedeğine düşer.
    """
    last_err = None
    for attempt in range(retries):
        try:
            return _google_gtx_translate(text, target_lang)
        except TooManyRequests as exc:
            last_err = exc
            wait_sec = 2.0 * (2 ** attempt)
            print(f"[Translation] HTTP 429 alındı, {wait_sec:.1f} sn bekleniyor (deneme {attempt + 1}/{retries})...")
            time.sleep(wait_sec)
        except Exception as exc:
            last_err = exc
            # Yedek olarak deep-translator (GoogleTranslator) dene (yalnızca kısa metinlerde URL-safe)
            if len(text) <= 1800:
                try:
                    _rate_limit_wait()
                    res = dt_translator.translate(text)
                    if res is not None:
                        return res
                except TooManyRequests as dt_exc:
                    last_err = dt_exc
                    wait_sec = 2.0 * (2 ** attempt)
                    print(f"[Translation] Yedek serviste 429 alındı, {wait_sec:.1f} sn bekleniyor...")
                    time.sleep(wait_sec)
                    continue
                except Exception as dt_exc:
                    last_err = dt_exc
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))

    raise RuntimeError(f"Çeviri servisi geçici olarak meşgul (lütfen birkaç saniye sonra tekrar deneyin): {last_err}") from last_err


def _translate_single_segment(
    text: str, target_lang: str, dt_translator: GoogleTranslator
) -> str:
    cleaned = _clean_single_line(text)
    if not cleaned:
        return ""
    pieces = _split_long_text(cleaned, max_chars=4000)
    translated_pieces = [
        _translate_text_with_fallback(p, target_lang, dt_translator) for p in pieces
    ]
    return " ".join(tp.strip() for tp in translated_pieces if tp)


def _translate_batch_preserving_order(
    batch: List[Tuple[int, str]],
    target_lang: str,
    dt_translator: GoogleTranslator,
) -> List[Tuple[int, str]]:
    """
    Bloğu tek istekte çevirir; satır sayısı birebir eşleşmezse bloğu ikiye bölerek
    en az istek sayısıyla %100 doğru hizalama sağlar.
    """
    if not batch:
        return []
    if len(batch) == 1:
        seg_id, txt = batch[0]
        return [(seg_id, _translate_single_segment(txt, target_lang, dt_translator))]

    joined = "\n".join(txt for _, txt in batch)
    translated_block = _translate_text_with_fallback(joined, target_lang, dt_translator)
    lines = [ln.strip() for ln in translated_block.splitlines() if ln.strip() != ""]

    if len(lines) == len(batch):
        return [(seg_id, tr_line) for (seg_id, _), tr_line in zip(batch, lines)]

    # Satır sayısı değiştiyse tek tek 20 istek atmak yerine ikiye böl
    mid = len(batch) // 2
    print(
        f"[Translation] Satır sayısı değişti ({len(batch)} -> {len(lines)}), "
        f"blok ikiye bölünüyor ({mid} + {len(batch) - mid})."
    )
    left = _translate_batch_preserving_order(batch[:mid], target_lang, dt_translator)
    right = _translate_batch_preserving_order(batch[mid:], target_lang, dt_translator)
    return left + right


def translate_segments(
    segments: List[Tuple[int, str]],
    target_lang: str,
    batch_char_limit: int = 3500,
    batch_max_items: int = 20,
    on_batch_done: Optional[Callable[[List[Tuple[int, str]]], None]] = None,
) -> List[Tuple[int, str]]:
    """
    [(segment_id, original_text), ...] listesini hedef dile çevirir.
    on_batch_done verilirse her tamamlanan blok anında veritabanına kaydedilebilir.
    """
    if not segments:
        return []

    if not is_valid_language(target_lang):
        raise ValueError(f"Desteklenmeyen hedef dil kodu: {target_lang}")

    dt_translator = GoogleTranslator(source="auto", target=target_lang)
    results: List[Tuple[int, str]] = []
    empty_results: List[Tuple[int, str]] = []

    batches: List[List[Tuple[int, str]]] = []
    current_batch: List[Tuple[int, str]] = []
    current_len = 0

    for seg_id, raw_text in segments:
        cleaned = _clean_single_line(raw_text)
        if not cleaned:
            empty_results.append((seg_id, ""))
            continue

        if len(cleaned) > batch_char_limit:
            if current_batch:
                batches.append(current_batch)
                current_batch = []
                current_len = 0
            batches.append([(seg_id, cleaned)])
            continue

        if (
            current_batch
            and (
                current_len + len(cleaned) + 1 > batch_char_limit
                or len(current_batch) >= batch_max_items
            )
        ):
            batches.append(current_batch)
            current_batch = []
            current_len = 0

        current_batch.append((seg_id, cleaned))
        current_len += len(cleaned) + 1

    if current_batch:
        batches.append(current_batch)

    if empty_results:
        results.extend(empty_results)
        if on_batch_done:
            on_batch_done(empty_results)

    for batch in batches:
        batch_out = _translate_batch_preserving_order(batch, target_lang, dt_translator)
        results.extend(batch_out)
        if on_batch_done and batch_out:
            on_batch_done(batch_out)

    return results
