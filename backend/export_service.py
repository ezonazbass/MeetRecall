"""
EXPORT SERVICE
--------------
Transkriptleri (orijinal, çeviri veya yan yana iki dil olarak)
5 farklı formatta dışa aktarır:
- .txt  (Düz metin)
- .docx (Microsoft Word toplantı tutanağı)
- .pdf  (Türkçe/Unicode destekli kurumsal PDF)
- .srt  (Standart video altyazı formatı)
- .json (Yapısal veri yedeği)
"""

import io
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

SUPPORTED_FORMATS = {"txt", "docx", "pdf", "srt", "json"}
SUPPORTED_MODES = {"original", "translated", "bilingual"}

MIME_TYPES = {
    "txt": "text/plain; charset=utf-8",
    "srt": "application/x-subrip; charset=utf-8",
    "json": "application/json; charset=utf-8",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pdf": "application/pdf",
}


def _resolve_speaker(seg: dict) -> str:
    if seg.get("verified_person_name"):
        return str(seg["verified_person_name"]).strip()
    if seg.get("verification_status") == "auto_matched" and seg.get("auto_person_name"):
        return str(seg["auto_person_name"]).strip()
    return str(seg.get("speaker_label") or seg.get("speaker") or "Bilinmeyen").strip()


def _get_start(seg: dict) -> float:
    val = seg.get("start_time")
    if val is None:
        val = seg.get("start", 0.0)
    return float(val or 0.0)


def _get_end(seg: dict) -> float:
    val = seg.get("end_time")
    if val is None:
        val = seg.get("end", 0.0)
    return float(val or 0.0)


def _get_text(seg: dict) -> str:
    val = seg.get("transcript_text")
    if val is None:
        val = seg.get("text", "")
    return str(val or "").strip()


def _format_clock(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h = ms_total // 3_600_000
    ms_total %= 3_600_000
    m = ms_total // 60_000
    ms_total %= 60_000
    s = ms_total // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_vtt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h = ms_total // 3_600_000
    ms_total %= 3_600_000
    m = ms_total // 60_000
    ms_total %= 60_000
    s = ms_total // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def _wrap_balanced_two_lines(text: str, max_line_chars: int = 42) -> str:
    """Metni en fazla 2 dengeli satıra böler (altyazı okunabilirliği için)."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= max_line_chars:
        return clean

    words = clean.split(" ")
    if len(words) < 2:
        return clean

    # Ortaya en yakın kelime sınırından iki dengeli satıra ayır
    target = len(clean) / 2.0
    best_idx = 1
    best_diff = float("inf")
    running = 0
    for idx in range(1, len(words)):
        running += len(words[idx - 1]) + (1 if idx > 1 else 0)
        diff = abs(running - target)
        if diff < best_diff:
            best_diff = diff
            best_idx = idx

    line1 = " ".join(words[:best_idx]).strip()
    line2 = " ".join(words[best_idx:]).strip()
    return f"{line1}\n{line2}" if line2 else line1


def _split_text_into_cue_chunks(text: str, max_chars: int = 84) -> List[str]:
    """Uzun konuşma bloklarını cümle/kelime sınırlarından ~max_chars parçalarına böler."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    # Önce cümlelerden böl, sığmayan uzun cümleleri kelimelerden böl
    sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", clean) if s.strip()]
    chunks: List[str] = []
    current = ""

    def flush():
        nonlocal current
        if current:
            chunks.append(current.strip())
            current = ""

    for sent in sentences:
        if len(sent) > max_chars:
            flush()
            words = sent.split(" ")
            buf = ""
            for w in words:
                if buf and len(buf) + 1 + len(w) > max_chars:
                    chunks.append(buf)
                    buf = w
                else:
                    buf = f"{buf} {w}".strip()
            if buf:
                chunks.append(buf)
        elif current and len(current) + 1 + len(sent) > max_chars:
            flush()
            current = sent
        else:
            current = f"{current} {sent}".strip()

    flush()
    return chunks or [clean]


def _split_text_into_n_parts(text: str, n: int) -> List[str]:
    """Çeviri metnini orijinalle aynı sayıda (n) dengeli parçaya böler."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if n <= 1 or not clean:
        return [clean] * max(1, n)

    words = clean.split(" ")
    if len(words) <= n:
        out = words + [""] * (n - len(words))
        return out[:n]

    total_chars = len(clean)
    parts: List[str] = []
    start_idx = 0
    for i in range(n - 1):
        target_chars = total_chars / n
        acc = 0
        end_idx = start_idx + 1
        remaining_slots = n - i - 1
        max_end = len(words) - remaining_slots
        while end_idx < max_end:
            next_len = acc + len(words[end_idx - 1]) + (1 if end_idx > start_idx + 1 else 0)
            if abs(next_len - target_chars) > abs(acc - target_chars) and acc > 0:
                break
            acc = next_len
            end_idx += 1
        parts.append(" ".join(words[start_idx:end_idx]))
        start_idx = end_idx
    parts.append(" ".join(words[start_idx:]))
    return parts


def _escape_vtt_text(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def build_subtitle_cues(
    segments: List[dict],
    mode: str = "original",
    translations_map: Optional[Dict[int, str]] = None,
    show_speaker: bool = True,
) -> List[dict]:
    """
    Segmentleri ekranda en fazla 2 satır (~80 karakter) olacak şekilde
    zaman-orantılı altyazı parçalarına (cue) böler.
    """
    rows = _prepare_rows(segments, translations_map or {})
    cues: List[dict] = []

    for row in rows:
        start = row["start"]
        end = max(row["end"], start + 0.4)
        total_dur = end - start
        speaker = row["speaker"]

        if mode == "bilingual":
            orig_chunks = _split_text_into_cue_chunks(row["original"], max_chars=58)
            if not orig_chunks:
                continue
            tr_chunks = _split_text_into_n_parts(row["translated"], len(orig_chunks))
            weights = [max(1, len(c)) for c in orig_chunks]
            total_w = sum(weights)
            cursor = start

            for idx, (o_txt, t_txt, w) in enumerate(zip(orig_chunks, tr_chunks, weights)):
                dur = total_dur * (w / total_w)
                cue_end = end if idx == len(orig_chunks) - 1 else round(cursor + dur, 3)
                prefix = f"{speaker}: " if (show_speaker and idx == 0) else ""
                line1 = f"{prefix}{o_txt}".strip()
                line2 = t_txt.strip()
                text_block = f"{line1}\n{line2}" if line2 else line1
                cues.append({
                    "start": round(cursor, 3),
                    "end": max(round(cursor + 0.25, 3), cue_end),
                    "text": text_block,
                })
                cursor = cue_end
        else:
            raw_text = row["translated"] if mode == "translated" else row["original"]
            chunks = _split_text_into_cue_chunks(raw_text, max_chars=82)
            if not chunks:
                continue
            weights = [max(1, len(c)) for c in chunks]
            total_w = sum(weights)
            cursor = start

            for idx, (chunk_txt, w) in enumerate(zip(chunks, weights)):
                dur = total_dur * (w / total_w)
                cue_end = end if idx == len(chunks) - 1 else round(cursor + dur, 3)
                prefix = f"{speaker}: " if (show_speaker and idx == 0) else ""
                wrapped = _wrap_balanced_two_lines(f"{prefix}{chunk_txt}", max_line_chars=42)
                cues.append({
                    "start": round(cursor, 3),
                    "end": max(round(cursor + 0.25, 3), cue_end),
                    "text": wrapped,
                })
                cursor = cue_end

    return cues


def generate_vtt(
    segments: List[dict],
    mode: str = "original",
    translations_map: Optional[Dict[int, str]] = None,
    show_speaker: bool = True,
) -> bytes:
    """HTML5 <video> <track> için standart WebVTT (.vtt) altyazısı üretir."""
    cues = build_subtitle_cues(
        segments=segments,
        mode=mode,
        translations_map=translations_map,
        show_speaker=show_speaker,
    )
    lines = ["WEBVTT", ""]
    for idx, cue in enumerate(cues, start=1):
        lines.append(str(idx))
        lines.append(f"{_format_vtt_time(cue['start'])} --> {_format_vtt_time(cue['end'])}")
        lines.append(_escape_vtt_text(cue["text"]))
        lines.append("")
    return "\n".join(lines).encode("utf-8")


def _prepare_rows(segments: List[dict], translations_map: Dict[int, str]) -> List[dict]:
    rows = []
    for seg in segments:
        seg_id = seg.get("id")
        start = _get_start(seg)
        end = _get_end(seg)
        orig = _get_text(seg)
        tr = ""
        if seg_id is not None:
            tr = str(
                translations_map.get(seg_id)
                or translations_map.get(str(seg_id))
                or ""
            ).strip()
        rows.append({
            "id": seg_id,
            "start": round(start, 2),
            "end": round(end, 2),
            "duration": round(max(0.0, end - start), 2),
            "clock": f"{_format_clock(start)} - {_format_clock(end)}",
            "speaker": _resolve_speaker(seg),
            "original": orig,
            "translated": tr or orig,
        })
    return rows


def build_content_disposition(filename: str) -> str:
    """Türkçe dosya adlarını HTTP header'larında (RFC 5987) sorunsuz kodlar."""
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    ascii_safe = filename.translate(tr_map)
    ascii_safe = re.sub(r"[^A-Za-z0-9._-]+", "_", ascii_safe).strip("_") or "transcript"
    utf8_encoded = quote(filename)
    return f"attachment; filename=\"{ascii_safe}\"; filename*=UTF-8''{utf8_encoded}"


def build_download_filename(
    recording_name: str, fmt: str, mode: str, lang_code: Optional[str]
) -> str:
    stem = Path(recording_name or "transkript").stem
    stem = re.sub(r'[\\/:*?"<>|]+', "_", stem).strip() or "transkript"
    if mode == "translated" and lang_code:
        suffix = f"_{lang_code}"
    elif mode == "bilingual" and lang_code:
        suffix = f"_orijinal_{lang_code}"
    else:
        suffix = "_orijinal"
    return f"{stem}{suffix}.{fmt}"


def _mode_title(mode: str, lang_name: Optional[str]) -> str:
    if mode == "translated" and lang_name:
        return f"Çeviri ({lang_name})"
    if mode == "bilingual" and lang_name:
        return f"Orijinal + {lang_name} (Yan Yana)"
    return "Orijinal Transkript"


# =========================================================================
# 1. TXT EXPORT
# =========================================================================
def _export_txt(
    recording: dict, rows: List[dict], mode: str, lang_name: Optional[str]
) -> bytes:
    lines = [
        f"Kayıt       : {recording.get('file_name', 'Bilinmeyen')}",
        f"Tür         : {_mode_title(mode, lang_name)}",
        f"Segment     : {len(rows)}",
        "=" * 72,
        "",
    ]

    for row in rows:
        if mode == "bilingual":
            lines.append(f"[{row['clock']}] {row['speaker']}")
            lines.append(f"  Orijinal  : {row['original']}")
            lines.append(f"  {lang_name or 'Çeviri'} : {row['translated']}")
            lines.append("")
        elif mode == "translated":
            lines.append(f"[{row['clock']}] {row['speaker']}: {row['translated']}")
        else:
            lines.append(f"[{row['clock']}] {row['speaker']}: {row['original']}")

    return "\n".join(lines).encode("utf-8-sig")


# =========================================================================
# 2. SRT EXPORT
# =========================================================================
def _export_srt(rows: List[dict], mode: str) -> bytes:
    blocks = []
    for idx, row in enumerate(rows, start=1):
        start_s = _format_srt_time(row["start"])
        end_s = _format_srt_time(max(row["end"], row["start"] + 0.1))
        speaker = row["speaker"]

        if mode == "bilingual":
            body = f"{speaker}: {row['original']}\n{row['translated']}"
        elif mode == "translated":
            body = f"{speaker}: {row['translated']}"
        else:
            body = f"{speaker}: {row['original']}"

        blocks.append(f"{idx}\n{start_s} --> {end_s}\n{body}")

    return ("\n\n".join(blocks) + "\n").encode("utf-8-sig")


# =========================================================================
# 3. JSON EXPORT
# =========================================================================
def _export_json(
    recording: dict,
    rows: List[dict],
    mode: str,
    lang_code: Optional[str],
    lang_name: Optional[str],
) -> bytes:
    out_segments = []
    for row in rows:
        item = {
            "id": row["id"],
            "start": row["start"],
            "end": row["end"],
            "duration": row["duration"],
            "speaker": row["speaker"],
        }
        if mode == "bilingual":
            item["original_text"] = row["original"]
            item["translated_text"] = row["translated"]
        elif mode == "translated":
            item["text"] = row["translated"]
        else:
            item["text"] = row["original"]
        out_segments.append(item)

    payload = {
        "recording_id": recording.get("id"),
        "file_name": recording.get("file_name"),
        "duration_seconds": recording.get("duration_seconds"),
        "export_mode": mode,
        "target_lang": lang_code if mode != "original" else None,
        "target_lang_name": lang_name if mode != "original" else None,
        "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "segment_count": len(out_segments),
        "segments": out_segments,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


# =========================================================================
# 4. DOCX EXPORT (python-docx)
# =========================================================================
def _set_cell_shading(cell, fill_hex: str) -> None:
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _export_docx(
    recording: dict, rows: List[dict], mode: str, lang_name: Optional[str]
) -> bytes:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()

    # Sayfa kenar boşlukları
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    # Normal stil fontu
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    # Başlık
    title_p = doc.add_paragraph()
    title_run = title_p.add_run(recording.get("file_name", "Toplantı Transkripti"))
    title_run.bold = True
    title_run.font.size = Pt(16)
    title_run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    # Meta bilgi satırı
    meta_parts = [_mode_title(mode, lang_name), f"{len(rows)} Segment"]
    if recording.get("duration_seconds"):
        meta_parts.append(f"Süre: {_format_clock(float(recording['duration_seconds']))}")
    meta_p = doc.add_paragraph()
    meta_run = meta_p.add_run("  •  ".join(meta_parts))
    meta_run.font.size = Pt(9.5)
    meta_run.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    if mode == "bilingual":
        # Yan yana 3 sütunlu tablo: Konuşmacı/Zaman | Orijinal | Çeviri
        table = doc.add_table(rows=1, cols=3)
        table.style = "Table Grid"
        table.autofit = False

        col_widths = [Inches(1.45), Inches(2.77), Inches(2.78)]
        headers = ["Konuşmacı", "Orijinal", f"Çeviri ({lang_name or ''})"]
        hdr_cells = table.rows[0].cells
        for idx, text in enumerate(headers):
            hdr_cells[idx].width = col_widths[idx]
            _set_cell_shading(hdr_cells[idx], "1E293B")
            p = hdr_cells[idx].paragraphs[0]
            r = p.add_run(text)
            r.bold = True
            r.font.size = Pt(9.5)
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        for row_idx, row in enumerate(rows):
            tr_cells = table.add_row().cells
            for idx in range(3):
                tr_cells[idx].width = col_widths[idx]
                if row_idx % 2 == 1:
                    _set_cell_shading(tr_cells[idx], "F8FAFC")

            # Konuşmacı + Zaman
            p0 = tr_cells[0].paragraphs[0]
            r_spk = p0.add_run(row["speaker"])
            r_spk.bold = True
            r_spk.font.size = Pt(9.5)
            r_spk.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
            p0.add_run("\n")
            r_time = p0.add_run(row["clock"])
            r_time.font.size = Pt(8)
            r_time.font.color.rgb = RGBColor(0xB4, 0x53, 0x09)

            # Orijinal
            p1 = tr_cells[1].paragraphs[0]
            r1 = p1.add_run(row["original"])
            r1.font.size = Pt(9.5)

            # Çeviri
            p2 = tr_cells[2].paragraphs[0]
            r2 = p2.add_run(row["translated"])
            r2.font.size = Pt(9.5)
    else:
        for row in rows:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)

            r_spk = p.add_run(f"{row['speaker']}  ")
            r_spk.bold = True
            r_spk.font.size = Pt(10.5)
            r_spk.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

            r_time = p.add_run(f"[{row['clock']}]")
            r_time.font.size = Pt(8.5)
            r_time.font.color.rgb = RGBColor(0xD9, 0x77, 0x06)

            text_p = doc.add_paragraph()
            text_p.paragraph_format.space_before = Pt(0)
            text_p.paragraph_format.space_after = Pt(6)
            content = row["translated"] if mode == "translated" else row["original"]
            r_txt = text_p.add_run(content)
            r_txt.font.size = Pt(10)
            r_txt.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# =========================================================================
# 5. PDF EXPORT (fpdf2 — Türkçe & Unicode TTF Font Destekli)
# =========================================================================
def _find_unicode_fonts() -> Tuple[Optional[str], Optional[str], List[str]]:
    """Sistemdeki Unicode TTF fontlarını bulur (Windows/Linux uyumlu)."""
    win_fonts = Path(r"C:\Windows\Fonts")
    candidates = [
        (win_fonts / "arial.ttf", win_fonts / "arialbd.ttf"),
        (win_fonts / "segoeui.ttf", win_fonts / "segoeuib.ttf"),
        (win_fonts / "calibri.ttf", win_fonts / "calibrib.ttf"),
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
         Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
    ]

    regular = None
    bold = None
    for reg_p, bold_p in candidates:
        if reg_p.exists():
            regular = str(reg_p)
            bold = str(bold_p) if bold_p.exists() else str(reg_p)
            break

    fallbacks = []
    for extra in ["seguisym.ttf", "malgun.ttf", "Nirmala.ttf"]:
        p = win_fonts / extra
        if p.exists():
            fallbacks.append(str(p))

    return regular, bold, fallbacks


def _safe_pdf_text(text: str, has_unicode_font: bool) -> str:
    if has_unicode_font:
        return text or ""
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return (text or "").translate(tr_map).encode("latin-1", "replace").decode("latin-1")


def _export_pdf(
    recording: dict, rows: List[dict], mode: str, lang_name: Optional[str]
) -> bytes:
    from fpdf import FPDF
    from fpdf.fonts import FontFace

    class TranscriptPDF(FPDF):
        def footer(self):
            self.set_y(-12)
            self.set_font(self._body_font, "", 8)
            self.set_text_color(148, 163, 184)
            self.cell(
                0,
                8,
                f"MeetRecall  •  Sayfa {self.page_no()}",
                align="C",
            )

    pdf = TranscriptPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(14, 14, 14)

    regular_ttf, bold_ttf, fallback_ttfs = _find_unicode_fonts()
    has_unicode = bool(regular_ttf)

    if has_unicode:
        pdf.add_font("AppUnicode", "", regular_ttf)
        pdf.add_font("AppUnicode", "B", bold_ttf or regular_ttf)
        fallback_names = []
        for idx, fb_path in enumerate(fallback_ttfs):
            fb_name = f"AppFallback{idx}"
            try:
                pdf.add_font(fb_name, "", fb_path)
                fallback_names.append(fb_name)
            except Exception:
                pass
        if fallback_names:
            try:
                pdf.set_fallback_fonts(fallback_names)
            except Exception:
                pass
        body_font = "AppUnicode"
    else:
        body_font = "Helvetica"

    pdf._body_font = body_font
    pdf.add_page()

    # Üst Başlık
    pdf.set_font(body_font, "B", 15)
    pdf.set_text_color(15, 23, 42)
    pdf.multi_cell(
        pdf.epw,
        7.5,
        _safe_pdf_text(recording.get("file_name", "Toplantı Transkripti"), has_unicode),
        new_x="LMARGIN",
        new_y="NEXT",
    )

    meta_parts = [_mode_title(mode, lang_name), f"{len(rows)} Segment"]
    if recording.get("duration_seconds"):
        meta_parts.append(f"Süre: {_format_clock(float(recording['duration_seconds']))}")
    pdf.set_font(body_font, "", 9)
    pdf.set_text_color(100, 116, 139)
    pdf.multi_cell(
        pdf.epw,
        5.5,
        _safe_pdf_text("  •  ".join(meta_parts), has_unicode),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)

    # Ayırıcı çizgi
    pdf.set_draw_color(226, 232, 240)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(5)

    if mode == "bilingual":
        header_style = FontFace(
            emphasis="BOLD", color=(255, 255, 255), fill_color=(30, 41, 59), size_pt=9
        )
        pdf.set_font(body_font, "", 9)
        pdf.set_text_color(30, 41, 59)

        with pdf.table(
            col_widths=(36, 73, 73),
            headings_style=header_style,
            borders_layout="HORIZONTAL_LINES",
            cell_fill_color=(248, 250, 252),
            cell_fill_mode="ROWS",
            line_height=5.2,
            padding=2.5,
        ) as table:
            hdr = table.row()
            hdr.cell(_safe_pdf_text("Konuşmacı", has_unicode))
            hdr.cell(_safe_pdf_text("Orijinal", has_unicode))
            hdr.cell(_safe_pdf_text(f"Çeviri ({lang_name or ''})", has_unicode))

            for row in rows:
                trow = table.row()
                trow.cell(
                    _safe_pdf_text(f"{row['speaker']}\n[{row['clock']}]", has_unicode)
                )
                trow.cell(_safe_pdf_text(row["original"], has_unicode))
                trow.cell(_safe_pdf_text(row["translated"], has_unicode))
    else:
        for row in rows:
            pdf.set_x(pdf.l_margin)
            pdf.set_font(body_font, "B", 10)
            pdf.set_text_color(15, 23, 42)
            spk_line = f"{row['speaker']}   [{row['clock']}]"
            pdf.multi_cell(
                pdf.epw,
                5.5,
                _safe_pdf_text(spk_line, has_unicode),
                new_x="LMARGIN",
                new_y="NEXT",
            )

            pdf.set_x(pdf.l_margin)
            pdf.set_font(body_font, "", 9.8)
            pdf.set_text_color(30, 41, 59)
            body_text = row["translated"] if mode == "translated" else row["original"]
            pdf.multi_cell(
                pdf.epw,
                5.2,
                _safe_pdf_text(body_text, has_unicode),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(3)

    raw_pdf = pdf.output()
    return bytes(raw_pdf)


# =========================================================================
# ANA DIŞA AKTARMA FONKSİYONU
# =========================================================================
def generate_export(
    recording: dict,
    segments: List[dict],
    fmt: str,
    mode: str = "original",
    lang_code: Optional[str] = None,
    lang_name: Optional[str] = None,
    translations_map: Optional[Dict[int, str]] = None,
) -> Tuple[bytes, str, str]:
    """
    (file_bytes, mime_type, download_filename) döner.
    """
    fmt = (fmt or "").lower().strip()
    mode = (mode or "original").lower().strip()

    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Desteklenmeyen format: {fmt}")
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Desteklenmeyen indirme modu: {mode}")

    rows = _prepare_rows(segments, translations_map or {})
    filename = build_download_filename(recording.get("file_name", "transkript"), fmt, mode, lang_code)
    mime_type = MIME_TYPES[fmt]

    if fmt == "txt":
        data = _export_txt(recording, rows, mode, lang_name)
    elif fmt == "srt":
        data = _export_srt(rows, mode)
    elif fmt == "json":
        data = _export_json(recording, rows, mode, lang_code, lang_name)
    elif fmt == "docx":
        data = _export_docx(recording, rows, mode, lang_name)
    elif fmt == "pdf":
        data = _export_pdf(recording, rows, mode, lang_name)
    else:
        raise ValueError(f"Desteklenmeyen format: {fmt}")

    return data, mime_type, filename
