import os
import cv2
import numpy as np
import base64
from PIL import Image

from .face_detector import FaceDetector
from .deep_model import DeepfakeClassifier
from .frequency_analyzer import FrequencyAnalyzer
from .artifact_analyzer import ArtifactAnalyzer

class DeepfakeDetectionPipeline:
    """
    Master Ensemble Pipeline for Deepfake Detection.
    Fuses deep learning spatial features, 2D FFT spectral analysis, 
    Error Level Analysis (ELA), and facial boundary metrics.
    """
    def __init__(self, weights_path=None):
        if weights_path is None:
            default_weights = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'deepfake_mesonet.pth')
            if os.path.exists(default_weights):
                weights_path = default_weights

        print(f"[Pipeline] Initializing Deepfake Detection Engine (Weights: {weights_path})...")
        self.face_detector = FaceDetector()
        self.deep_classifier = DeepfakeClassifier(weights_path=weights_path)
        self.freq_analyzer = FrequencyAnalyzer()
        self.artifact_analyzer = ArtifactAnalyzer()

    def process_image(self, cv2_img):
        """
        Processes an image BGR numpy array and returns structured deepfake report.
        """
        if cv2_img is None or cv2_img.size == 0:
            return {
                'status': 'error',
                'message': 'Invalid or empty image provided.'
            }

        # 1. Detect faces
        faces = self.face_detector.detect_faces(cv2_img)
        annotated_img = cv2_img.copy()

        face_results = []
        global_scores = []

        if len(faces) > 0:
            # Analyze each face ROI
            for idx, face in enumerate(faces):
                face_roi = face['face_roi']
                box = face['box']

                # Deep Classifier score
                deep_prob, deep_details = self.deep_classifier.predict_cv2(face_roi)

                # Frequency FFT score
                fft_score, fft_details = self.freq_analyzer.analyze(face_roi)

                # Artifact ELA & Noise score
                artifact_score, artifact_details = self.artifact_analyzer.analyze(face_roi)

                # Boundary Blending score
                boundary_score = face['boundary_score']

                # Calculate Ensemble Weighted Composite Score
                composite_score = (
                    (deep_prob * 0.40) +
                    (fft_score * 0.25) +
                    (artifact_score * 0.20) +
                    (boundary_score * 0.15)
                )
                composite_score = float(np.clip(composite_score, 0.0, 1.0))
                global_scores.append(composite_score)

                # Draw bounding box and label on annotated image
                x, y, w, h = box
                color = (0, 0, 255) if composite_score >= 0.65 else ((0, 165, 255) if composite_score >= 0.40 else (0, 255, 0))
                label = f"Fake: {composite_score * 100:.1f}%"
                
                cv2.rectangle(annotated_img, (x, y), (x + w, y + h), color, 2)
                cv2.putText(annotated_img, label, (x, max(20, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                face_results.append({
                    'face_id': idx + 1,
                    'box': box,
                    'composite_fake_score': round(composite_score, 4),
                    'fake_percentage': round(composite_score * 100.0, 2),
                    'breakdown': {
                        'deep_model_prob': round(deep_prob, 4),
                        'fft_spectral_score': round(fft_score, 4),
                        'ela_artifact_score': round(artifact_score, 4),
                        'boundary_score': round(boundary_score, 4)
                    },
                    'fft_details': fft_details,
                    'artifact_details': artifact_details
                })
        else:
            # Fallback: Analyze full image if no face is detected
            deep_prob, deep_details = self.deep_classifier.predict_cv2(cv2_img)
            fft_score, fft_details = self.freq_analyzer.analyze(cv2_img)
            artifact_score, artifact_details = self.artifact_analyzer.analyze(cv2_img)

            composite_score = float(np.clip(
                (deep_prob * 0.45) + (fft_score * 0.30) + (artifact_score * 0.25),
                0.0, 1.0
            ))
            global_scores.append(composite_score)

            face_results.append({
                'face_id': 0,
                'box': [0, 0, cv2_img.shape[1], cv2_img.shape[0]],
                'composite_fake_score': round(composite_score, 4),
                'fake_percentage': round(composite_score * 100.0, 2),
                'breakdown': {
                    'deep_model_prob': round(deep_prob, 4),
                    'fft_spectral_score': round(fft_score, 4),
                    'ela_artifact_score': round(artifact_score, 4),
                    'boundary_score': 0.0
                },
                'fft_details': fft_details,
                'artifact_details': artifact_details
            })

        # Overall aggregate score
        avg_score = float(np.max(global_scores)) if len(global_scores) > 0 else 0.0
        
        if avg_score >= 0.65:
            decision = 'DEEPFAKE'
            confidence_str = 'High Likelihood of Manipulation'
        elif avg_score >= 0.40:
            decision = 'SUSPICIOUS'
            confidence_str = 'Moderate Artifacts Detected'
        else:
            decision = 'REAL'
            confidence_str = 'Authentic Content'

        # Encode annotated image to Base64
        _, buffer = cv2.imencode('.jpg', annotated_img)
        b64_annotated = f"data:image/jpeg;base64,{base64.b64encode(buffer).decode('utf-8')}"

        primary_face = face_results[0]

        return {
            'status': 'success',
            'overall_decision': decision,
            'confidence_label': confidence_str,
            'overall_fake_score': round(avg_score, 4),
            'overall_fake_percentage': round(avg_score * 100.0, 2),
            'num_faces_detected': len(faces),
            'b64_annotated_image': b64_annotated,
            'b64_spectrum_image': primary_face['fft_details'].get('b64_spectrum_image', ''),
            'b64_ela_image': primary_face['artifact_details'].get('b64_ela_image', ''),
            'radial_profile': primary_face['fft_details'].get('radial_profile', []),
            'faces': face_results
        }
