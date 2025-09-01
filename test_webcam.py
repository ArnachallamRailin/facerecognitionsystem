import cv2
import face_recognition
import os
import numpy as np
from PIL import Image

# ----------------------------
# Load known faces
# ----------------------------
path = 'known_faces'
known_images = []
known_names = []

for file_name in os.listdir(path):
    if not file_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue  # Skip non-image files
    file_path = os.path.join(path, file_name)
    try:
        # Open with PIL, convert to RGB, then to numpy array
        img = np.array(Image.open(file_path).convert('RGB'))
        known_images.append(img)
        known_names.append(os.path.splitext(file_name)[0])
    except Exception as e:
        print(f"Skipping file {file_name}: {e}")

# Encode known faces
known_encodings = []
for img in known_images:
    encodings = face_recognition.face_encodings(img)
    if encodings:
        known_encodings.append(encodings[0])

print("Loaded known faces:", known_names)

# ----------------------------
# Open webcam
# ----------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("Starting webcam... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Resize frame for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect faces and get encodings
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    for face_encoding, face_location in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(known_encodings, face_encoding)
        name = "Unknown"

        # Find the best match
        face_distances = face_recognition.face_distance(known_encodings, face_encoding)
        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_names[best_match_index]

        # Scale back up face locations
        top, right, bottom, left = face_location
        top *= 2
        right *= 2
        bottom *= 2
        left *= 2

        # Draw rectangle and label
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        print("Detected:", name)

    cv2.imshow("Face Detection Test", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
