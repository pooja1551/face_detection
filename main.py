import cv2
import mediapipe as mp
import json

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True
)

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    landmark_points = []

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            height, width, _ = frame.shape

            for id, lm in enumerate(face_landmarks.landmark):
                x = lm.x * width
                y = lm.y * height
                z = lm.z * 300  # Scale depth

                landmark_points.append({
                    "id": id,
                    "x": float(x),
                    "y": float(y),
                    "z": float(z)
                })

                # Draw landmark
                cv2.circle(frame, (int(x), int(y)), 1, (0, 255, 0), -1)

    cv2.imshow("Face Landmark Detection", frame)

    key = cv2.waitKey(1) & 0xFF

    # Step 11: Save when 'S' is pressed
    if key == ord('s'):
        if landmark_points:
            with open("landmarks.json", "w") as f:
                json.dump(landmark_points, f, indent=4)
            print("Landmarks saved successfully!")
        else:
            print("No face detected to save.")

    # Quit when 'Q' is pressed
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()