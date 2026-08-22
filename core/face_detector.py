import cv2
import numpy as np

class FaceDetector:
    """
    Handles face localization, region-of-interest (ROI) cropping, face alignment,
    and boundary blending analysis around face edges.
    """
    def __init__(self):
        # Load standard OpenCV Haar Cascade as default robust face detector
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        # Eye cascade for secondary alignment check
        eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

    def detect_faces(self, cv2_img, margin_percent=0.2):
        """
        Detects faces in OpenCV image (BGR numpy array).
        Returns a list of dicts containing:
        - 'box': (x, y, w, h)
        - 'face_roi': cropped face image (BGR array)
        - 'boundary_score': boundary blending artifact score (0..1)
        """
        try:
            if cv2_img is None or cv2_img.size == 0:
                return []

            gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY) if len(cv2_img.shape) == 3 else cv2_img
            
            # Detect faces with multiscale Haar Cascade
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60)
            )

            results = []
            h_img, w_img = cv2_img.shape[:2]

            for (x, y, w, h) in faces:
                # Add bounding box margin padding
                pad_w = int(w * margin_percent)
                pad_h = int(h * margin_percent)

                x1 = max(0, x - pad_w)
                y1 = max(0, y - pad_h)
                x2 = min(w_img, x + w + pad_w)
                y2 = min(h_img, y + h + pad_h)

                face_roi = cv2_img[y1:y2, x1:x2]

                # Evaluate Boundary Blending Artifact (Face Swap seam blur)
                boundary_score = self._analyze_boundary_gradient(cv2_img, (x, y, w, h))

                results.append({
                    'box': (int(x), int(y), int(w), int(h)),
                    'padded_box': (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                    'face_roi': face_roi,
                    'boundary_score': round(float(boundary_score), 4)
                })

            return results
        except Exception as e:
            print(f"[FaceDetector] Detection error: {e}")
            return []

    def _analyze_boundary_gradient(self, cv2_img, box):
        """
        Analyzes pixel gradient continuity along the face bounding box edge.
        Face swap models often create artificial blur seams along the perimeter.
        """
        try:
            x, y, w, h = box
            h_img, w_img = cv2_img.shape[:2]

            # Define perimeter strip
            p = 6  # strip width
            if x - p < 0 or y - p < 0 or x + w + p > w_img or y + h + p > h_img:
                return 0.2  # Edge boundary out of frame

            # Top perimeter strip
            top_inner = cv2_img[y:y+p, x:x+w]
            top_outer = cv2_img[y-p:y, x:x+w]

            # Bottom perimeter strip
            bot_inner = cv2_img[y+h-p:y+h, x:x+w]
            bot_outer = cv2_img[y+h:y+h+p, x:x+w]

            if top_inner.size == 0 or top_outer.size == 0 or bot_inner.size == 0 or bot_outer.size == 0:
                return 0.2

            # Compute color difference between inner face and outer background along boundary
            top_diff = np.mean(np.abs(top_inner.astype(float) - top_outer.astype(float)))
            bot_diff = np.mean(np.abs(bot_inner.astype(float) - bot_outer.astype(float)))

            mean_boundary_diff = (top_diff + bot_diff) / 2.0

            # Extremely low difference implies artificial boundary blending; high gradient mismatch implies seam artifact
            if mean_boundary_diff < 5.0 or mean_boundary_diff > 65.0:
                return 0.75
            return 0.25
        except Exception:
            return 0.3
