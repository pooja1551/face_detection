import cv2
import mediapipe as mp
import numpy as np
import open3d as o3d
from scipy.spatial import Delaunay

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

cap = cv2.VideoCapture(0)

vis = o3d.visualization.Visualizer()
vis.create_window("3D Face")

mesh = o3d.geometry.TriangleMesh()

added = False
running = True

previous_points=None
alpha=0.6

while running:

    ret,frame=cap.read()
    if not ret:
        break

    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    results=face_mesh.process(rgb)

    if results.multi_face_landmarks:

        landmarks=results.multi_face_landmarks[0].landmark
        points=np.array([[lm.x,lm.y,lm.z] for lm in landmarks])

        # smoothing
        if previous_points is not None:
            points=alpha*points+(1-alpha)*previous_points
        previous_points=points.copy()

        # center
        points-=np.mean(points,axis=0)
        points[:,1]*=-1
        points[:,2]*=-1

        # blink
        if abs(points[159][1]-points[145][1])<0.01:
            points[159][1]=points[145][1]

        if abs(points[386][1]-points[374][1])<0.01:
            points[386][1]=points[374][1]

        # eyebrows
        left_brow=[70,63,105,66,107]
        right_brow=[300,293,334,296,336]

        for idx in left_brow+right_brow:
            points[idx][1]+=0.002

        # eye depth
        eye_socket=[33,133,160,159,158,157,173,362,263,387,386,385,384,398]

        for idx in eye_socket:
            points[idx][2]+=0.01

        # triangulation
        tri=Delaunay(points[:,:2])

        mesh.vertices=o3d.utility.Vector3dVector(points)
        mesh.triangles=o3d.utility.Vector3iVector(tri.simplices)
        mesh.compute_vertex_normals()

        colors=np.zeros((len(points),3))
        colors[:]=[1.0,0.75,0.6]

        # eyebrows color
        for idx in left_brow+right_brow:
            colors[idx]=[0.25,0.12,0.05]

        # eyes white
        left_eye=[33,133,160,159,158,157,173,144,145,153]
        right_eye=[362,263,387,386,385,384,398,373,374,380]

        for idx in left_eye+right_eye:
            colors[idx]=[1,1,1]

        # pupils
        left_pupil=[468,469,470,471,472]
        right_pupil=[473,474,475,476,477]

        for idx in left_pupil+right_pupil:
            if idx<len(colors):
                colors[idx]=[0,0,0]
                points[idx][2]-=0.015

        # ---------- LIPS (PROPER FILL) ----------

        outer_lip=[
        61,146,91,181,84,17,314,405,321,375,
        291,308,324,318,402,317,14,87,178,88,95
        ]

        inner_lip=[
        78,191,80,81,82,13,312,311,310,415,
        308,324,318,402,317,14,87,178
        ]

        for idx in outer_lip+inner_lip:
            colors[idx]=[0.85,0.1,0.2]
            points[idx][2]-=0.01

        # ---------- MOUTH CAVITY ----------

        cavity=[191,80,81,82,13,312,311,310,415]

        for idx in cavity:
            colors[idx]=[0.1,0.0,0.0]
            points[idx][2]+=0.002

        # ---------- TEETH ----------

        upper_teeth=[78,80,81,82,13,312,311,310]
        lower_teeth=[95,88,178,87,14,317,402,318,324]

        for idx in upper_teeth:
            colors[idx]=[1,1,1]
            points[idx][2]-=0.01

        for idx in lower_teeth:
            colors[idx]=[0.95,0.95,0.95]
            points[idx][2]-=0.012

        mesh.vertex_colors=o3d.utility.Vector3dVector(colors)

        if not added:
            vis.add_geometry(mesh)
            added=True
        else:
            vis.update_geometry(mesh)

    vis.poll_events()
    vis.update_renderer()

    cv2.imshow("Webcam",frame)

    key=cv2.waitKey(1)&0xFF
    if key==27 or key==ord('q'):
        running=False

cap.release()
cv2.destroyAllWindows()
vis.destroy_window()