import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import Delaunay

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        landmarks = results.multi_face_landmarks[0].landmark

        # Convert landmarks to numpy array
        points = []
        for lm in landmarks:
            points.append([lm.x, lm.y, lm.z])

        points = np.array(points)

        # Use X and Y for triangulation
        points_2d = points[:, :2]

        # Delaunay triangulation
        delaunay = Delaunay(points_2d)

        tri_indices = []

        # Extract triangle indices safely
        for tri in delaunay.simplices:
            tri_indices.append([tri[0], tri[1], tri[2]])

        # Save OBJ file
        with open("face_mesh.obj", "w") as f:

            # Write vertices
            for p in points:
                f.write(f"v {p[0]} {p[1]} {p[2]}\n")

            # Write faces (OBJ is 1-based indexing)
            for tri in tri_indices:
                f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")

        print("OBJ file saved successfully!")

    cv2.imshow("Face Mesh Generation", frame)

    key = cv2.waitKey(1) & 0xFF

    # Press ESC or Q to exit
    if key == 27 or key == ord('q'):
        break

# Properly release camera
cap.release()
cv2.destroyAllWindows()