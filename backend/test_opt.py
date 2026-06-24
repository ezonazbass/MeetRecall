from db import get_connection
import person_assignment_service

conn = get_connection()
cur = conn.cursor()
cur.execute("UPDATE speaker_segments SET verification_status='unverified', matched_person_id=NULL WHERE diarization_run_id=16")
conn.commit()
conn.close()

person_assignment_service.scan_unverified_segments_in_run(16)
