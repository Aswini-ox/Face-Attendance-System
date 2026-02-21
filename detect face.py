import cv2
import os
import sqlite3
from datetime import datetime

# ================= DATABASE SETUP ================= #

conn = sqlite3.connect("face_data.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    timestamp TEXT,
    face_count INTEGER,
    image_path TEXT
)
""")
conn.commit()

# ================= FACE DETECTOR ================= #

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

if not os.path.exists("captured_faces"):
    os.makedirs("captured_faces")

print("Press 's' to mark attendance")
print("Press 'q' to quit")

# ================= MAIN LOOP ================= #

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # Draw rectangle around faces
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.putText(
        frame,
        f"Faces: {len(faces)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.imshow("Face Attendance System", frame)

    key = cv2.waitKey(1) & 0xFF

    # ================= SAVE ATTENDANCE ================= #

    if key == ord('s'):

        if len(faces) == 0:
            print("No face detected! Cannot mark attendance.")
            continue

        name = input("Enter Name: ").strip()

        if name == "":
            print("Name cannot be empty!")
            continue

        today = datetime.now().strftime("%Y-%m-%d")

        # Prevent duplicate attendance same day
        cursor.execute("""
        SELECT * FROM detections
        WHERE name = ? AND date(timestamp) = ?
        """, (name, today))

        already_marked = cursor.fetchone()

        if already_marked:
            print("Attendance already marked today!")
            continue

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        filename = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        image_path = os.path.join("captured_faces", filename)

        cv2.imwrite(image_path, frame)

        cursor.execute("""
        INSERT INTO detections (name, timestamp, face_count, image_path)
        VALUES (?, ?, ?, ?)
        """, (name, timestamp, len(faces), image_path))

        conn.commit()

        print(f"Attendance marked successfully for {name}!")

    # ================= EXIT ================= #

    if key == ord('q'):
        break

cap.release()
conn.close()
cv2.destroyAllWindows()
