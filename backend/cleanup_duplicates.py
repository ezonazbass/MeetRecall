import sqlite3
from db import get_connection

def merge_duplicates():
    conn = get_connection()
    cur = conn.cursor()
    
    print("[CLEANUP] Veritabanı temizliği ve birleştirme işlemi başlatıldı...")
    
    # 1. Aynı isme sahip kişileri bul
    rows = cur.execute("""
        SELECT full_name, COUNT(*) as count, MIN(id) as master_id 
        FROM persons 
        GROUP BY full_name 
        HAVING count > 1
    """).fetchall()
    
    if not rows:
        print("[INFO] Mükerrer kayıt bulunamadı. Kütüphane temiz görünüyor.")
        conn.close()
        return

    for row in rows:
        name = row['full_name']
        master_id = row['master_id']
        print(f"[LINK] '{name}' ismi için birleştirme yapılıyor (Master ID: {master_id})...")
        
        # Bu isme sahip diğer tüm ID'leri bul
        duplicates = cur.execute("SELECT id FROM persons WHERE full_name = ? AND id != ?", (name, master_id)).fetchall()
        duplicate_ids = [d['id'] for d in duplicates]
        
        if not duplicate_ids:
            continue
            
        # SQL için ID listesi hazırlayalım
        id_placeholders = ",".join(["?"] * len(duplicate_ids))
        
        # 2. REFERANSLARI GÜNCELLE
        # speaker_segments tablosu
        cur.execute(f"UPDATE speaker_segments SET verified_person_id = ? WHERE verified_person_id IN ({id_placeholders})", 
                    [master_id] + duplicate_ids)
        
        # person_voice_samples tablosu
        cur.execute(f"UPDATE person_voice_samples SET person_id = ? WHERE person_id IN ({id_placeholders})", 
                    [master_id] + duplicate_ids)
                    
        # speaker_verifications tablosu
        cur.execute(f"UPDATE speaker_verifications SET assigned_person_id = ? WHERE assigned_person_id IN ({id_placeholders})", 
                    [master_id] + duplicate_ids)

        # 3. KOPYALARI SİL
        cur.execute(f"DELETE FROM persons WHERE id IN ({id_placeholders})", duplicate_ids)
        print(f"[DONE] '{name}' kopyaları ({len(duplicate_ids)} adet) temizlendi.")

    conn.commit()
    conn.close()
    print("[SUCCESS] Temizlik işlemi başarıyla tamamlandı.")

if __name__ == "__main__":
    merge_duplicates()
