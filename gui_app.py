import sys
import cv2
import numpy as np
import mediapipe as mp
from scipy.spatial import Delaunay

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QFrame)
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap, QFont

import pyqtgraph as pg
import pyqtgraph.opengl as gl

class FaceTrackerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("3D Realtime Face Tracker")
        self.resize(1200, 700)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #050508;
            }
            QLabel {
                color: #00f0ff;
                font-family: 'Consolas', 'Courier New', monospace;
                letter-spacing: 2px;
            }
            QPushButton {
                background-color: transparent;
                color: #00f0ff;
                border: 2px solid #00f0ff;
                border-radius: 4px;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: bold;
                font-family: 'Consolas', 'Courier New', monospace;
                text-transform: uppercase;
            }
            QPushButton:hover {
                background-color: rgba(0, 240, 255, 0.2);
                border: 2px solid #fff;
                color: #fff;
            }
            QPushButton:disabled {
                border: 2px solid #334155;
                color: #334155;
                background-color: transparent;
            }
            QFrame {
                background-color: #09090e;
                border: 1px solid #1e293b;
                border-radius: 8px;
            }
            /* Add futuristic neon accents to frames */
            QFrame#cameraFrame, QFrame#view3dFrame {
                border: 1px solid #00f0ff;
            }
        """)

        # MediaPipe initialization
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(refine_landmarks=True)
        
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        
        # State variables
        self.previous_points = None
        self.alpha = 0.6
        self.is_running = False

        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # Header
        header = QLabel("REAL-TIME 3D FACE MAPPING")
        header.setFont(QFont("Consolas", 24, QFont.Bold))
        header.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(header)

        # Content area (Camera + 3D View)
        content_layout = QHBoxLayout()
        content_layout.setSpacing(20)

        # Camera frame
        camera_frame = QFrame()
        camera_frame.setObjectName("cameraFrame")
        camera_layout = QVBoxLayout(camera_frame)
        self.video_label = QLabel("CAMERA FEED [OFFLINE]")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(480, 480)
        self.video_label.setStyleSheet("background-color: #000; border-radius: 4px;")
        camera_layout.addWidget(self.video_label)
        content_layout.addWidget(camera_frame, 1)

        # 3D View frame
        view3d_frame = QFrame()
        view3d_frame.setObjectName("view3dFrame")
        view3d_layout = QVBoxLayout(view3d_frame)
        
        # Setup pyqtgraph 3D widget
        self.view = gl.GLViewWidget()
        self.view.setCameraPosition(distance=3, elevation=0, azimuth=90)
        # Add lighting and background
        self.view.setBackgroundColor('#050508')
        
        self.mesh_item = None
        view3d_layout.addWidget(self.view)
        content_layout.addWidget(view3d_frame, 1)

        main_layout.addLayout(content_layout, 1)

        # Controls
        controls_layout = QHBoxLayout()
        controls_layout.setAlignment(Qt.AlignCenter)
        controls_layout.setSpacing(20)

        self.start_btn = QPushButton("Start Camera")
        self.start_btn.clicked.connect(self.start_tracking)
        self.stop_btn = QPushButton("Stop Camera")
        self.stop_btn.clicked.connect(self.stop_tracking)
        self.stop_btn.setEnabled(False)

        controls_layout.addWidget(self.start_btn)
        controls_layout.addWidget(self.stop_btn)

        main_layout.addLayout(controls_layout)

    def start_tracking(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Failed to open camera")
            return
        
        self.is_running = True
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.timer.start(30) # ~33 fps

    def stop_tracking(self):
        self.is_running = False
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.video_label.clear()
        self.video_label.setText("Camera Feed (Stopped)")
        if self.mesh_item:
            self.view.removeItem(self.mesh_item)
            self.mesh_item = None

        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def closeEvent(self, event):
        self.stop_tracking()
        event.accept()

    def update_frame(self):
        if not self.is_running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.flip(frame, 1) # Mirror image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        # Draw 2D camera output (Optional: draw landmarks on rgb, but user wanted raw feed alongside animated face)
        # We will just show the pure camera feed.
        
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img).scaled(self.video_label.width(), self.video_label.height(), Qt.KeepAspectRatio)
        self.video_label.setPixmap(pixmap)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])

            # smoothing
            if self.previous_points is not None:
                points = self.alpha * points + (1 - self.alpha) * self.previous_points
            self.previous_points = points.copy()

            # center
            points -= np.mean(points, axis=0)
            
            # MediaPipe uses (x right, y down, z back).
            # PyQtGraph GLViewWidget has Z up. 
            # We want face to look at us. X is right, Y is up, Z is towards us.
            # Convert: new_X = x, new_Y = -y, new_Z = -z
            points[:, 1] *= -1
            points[:, 2] *= -1

            # scale for view
            points *= 5.0 

            # blink
            if abs(points[159][1] - points[145][1]) < 0.05:
                points[159][1] = points[145][1]
            if abs(points[386][1] - points[374][1]) < 0.05:
                points[386][1] = points[374][1]

            # eyebrows
            left_brow = [70, 63, 105, 66, 107]
            right_brow = [300, 293, 334, 296, 336]
            for idx in left_brow + right_brow:
                points[idx][1] += 0.01

            # eye depth
            eye_socket = [33, 133, 160, 159, 158, 157, 173, 362, 263, 387, 386, 385, 384, 398]
            for idx in eye_socket:
                points[idx][2] -= 0.05

            # triangulation (using x, y for delaunay projection)
            tri = Delaunay(points[:, :2])

            colors = np.zeros((len(points), 4))
            colors[:] = [1.0, 0.75, 0.6, 1.0] # Skin color + alpha

            # eyebrows color
            for idx in left_brow + right_brow:
                colors[idx] = [0.25, 0.12, 0.05, 1.0]

            # eyes white
            left_eye = [33, 133, 160, 159, 158, 157, 173, 144, 145, 153]
            right_eye = [362, 263, 387, 386, 385, 384, 398, 373, 374, 380]
            for idx in left_eye + right_eye:
                colors[idx] = [1, 1, 1, 1]

            # pupils
            left_pupil = [468, 469, 470, 471, 472]
            right_pupil = [473, 474, 475, 476, 477]
            for idx in left_pupil + right_pupil:
                if idx < len(colors):
                    colors[idx] = [0, 0, 0, 1]
                    points[idx][2] += 0.075

            # ---------- LIPS (PROPER FILL) ----------
            outer_lip = [
                61,146,91,181,84,17,314,405,321,375,
                291,308,324,318,402,317,14,87,178,88,95
            ]
            inner_lip = [
                78,191,80,81,82,13,312,311,310,415,
                308,324,318,402,317,14,87,178
            ]
            for idx in outer_lip + inner_lip:
                colors[idx] = [0.85, 0.1, 0.2, 1.0]
                points[idx][2] += 0.05

            # ---------- MOUTH CAVITY ----------
            cavity = [191, 80, 81, 82, 13, 312, 311, 310, 415]
            for idx in cavity:
                colors[idx] = [0.1, 0.0, 0.0, 1.0]
                points[idx][2] -= 0.01

            # ---------- TEETH ----------
            upper_teeth = [78, 80, 81, 82, 13, 312, 311, 310]
            lower_teeth = [95, 88, 178, 87, 14, 317, 402, 318, 324]
            for idx in upper_teeth:
                colors[idx] = [1, 1, 1, 1.0]
                points[idx][2] += 0.05
            for idx in lower_teeth:
                colors[idx] = [0.95, 0.95, 0.95, 1.0]
                points[idx][2] += 0.06

            # Update mesh
            # PyQtGraph expects colors scaled [0, 1].
            
            # Since PyQtGraph's view has Z up, X right, Y forward.
            # But we generated X right, Y up, Z forward.
            # Let's map it: gl points are (x, z, y)
            mapped_points = np.column_stack((points[:, 0], points[:, 2], points[:, 1]))

            if self.mesh_item is None:
                self.mesh_item = gl.GLMeshItem(
                    vertexes=mapped_points, 
                    faces=tri.simplices, 
                    vertexColors=colors, 
                    smooth=True, 
                    shader='shaded'
                )
                self.view.addItem(self.mesh_item)
            else:
                self.mesh_item.setMeshData(
                    vertexes=mapped_points,
                    faces=tri.simplices,
                    vertexColors=colors
                )

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FaceTrackerApp()
    window.show()
    sys.exit(app.exec_())
