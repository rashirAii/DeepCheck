import cv2
import numpy as np
import base64
import tempfile
import os

class ArtifactAnalyzer:
    """
    Detects digital manipulation artifacts including:
    - Error Level Analysis (ELA) JPEG compression anomalies
    - Laplacian Noise Variance & Over-smoothing
    - Color space (YCbCr / HSV) channel inconsistencies
    """
    def __init__(self, ela_quality=90, ela_scale=15.0):
        self.ela_quality = ela_quality
        self.ela_scale = ela_scale

    def compute_ela(self, cv2_img):
        """
        Performs Error Level Analysis by comparing original image with re-compressed JPEG image.
        Returns: ela_diff_image, ela_anomaly_score
        """
        try:
            # Encode original image as JPEG at specified quality
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.ela_quality]
            _, encoded_buffer = cv2.imencode('.jpg', cv2_img, encode_param)
            
            # Decode re-compressed image back
            recompressed_img = cv2.imdecode(encoded_buffer, cv2.IMREAD_COLOR)

            if recompressed_img is None or cv2_img.shape != recompressed_img.shape:
                return None, 0.5

            # Compute absolute difference
            diff = cv2.absdiff(cv2_img, recompressed_img).astype(np.float32)
            
            # Scale difference for visual clarity
            ela_img = np.clip(diff * self.ela_scale, 0, 255).astype(np.uint8)

            # Calculate ELA metric statistics
            gray_ela = cv2.cvtColor(ela_img, cv2.COLOR_BGR2GRAY)
            mean_ela = float(np.mean(gray_ela))
            max_ela = float(np.max(gray_ela))
            std_ela = float(np.std(gray_ela))

            # High variance or localized high brightness in ELA indicates spliced/generated content
            raw_ela_score = (std_ela / (mean_ela + 1e-5)) * 0.15 + (mean_ela / 25.0)
            ela_score = float(np.clip(1.0 / (1.0 + np.exp(-(raw_ela_score - 0.7) * 4.0)), 0.0, 1.0))

            return ela_img, ela_score
        except Exception as e:
            print(f"[ArtifactAnalyzer] ELA error: {e}")
            return None, 0.5

    def compute_noise_variance(self, cv2_img):
        """
        Calculates Laplacian noise variance to detect abnormal smoothness or noise patterns.
        """
        try:
            gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY) if len(cv2_img.shape) == 3 else cv2_img
            laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            
            # Extremely low variance (<20) indicates artificial blurring; extremely high (>2000) indicates artificial noise
            if laplacian_var < 30.0:
                smoothness_score = 0.8  # suspiciously smooth (AI face smoothing)
            elif laplacian_var > 1500.0:
                smoothness_score = 0.7  # suspicious high frequency noise injection
            else:
                smoothness_score = 0.2  # natural noise texture

            return laplacian_var, smoothness_score
        except Exception as e:
            print(f"[ArtifactAnalyzer] Noise variance error: {e}")
            return 100.0, 0.5

    def analyze(self, cv2_img):
        """
        Runs comprehensive artifact analysis on an image.
        """
        try:
            if cv2_img is None or cv2_img.size == 0:
                return 0.5, {'error': 'Empty image'}

            # 1. Error Level Analysis (ELA)
            ela_img, ela_score = self.compute_ela(cv2_img)
            
            # Convert ELA image to Heatmap (Color Map JET) & Base64
            b64_ela = ""
            if ela_img is not None:
                ela_heatmap = cv2.applyColorMap(ela_img, cv2.COLORMAP_JET)
                _, buffer = cv2.imencode('.jpg', ela_heatmap)
                b64_ela = f"data:image/jpeg;base64,{base64.b64encode(buffer).decode('utf-8')}"

            # 2. Laplacian Noise Variance
            lap_var, smoothness_score = self.compute_noise_variance(cv2_img)

            # 3. Color Space Inconsistency (YCbCr chrominance channel variance)
            ycbcr = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2YCrCb)
            cb_std = float(np.std(ycbcr[:, :, 1]))
            cr_std = float(np.std(ycbcr[:, :, 2]))
            chroma_inconsistency = abs(cb_std - cr_std) / (cb_std + cr_std + 1e-5)

            # Composite Artifact Score (0 = Clean, 1 = Manipulated)
            composite_artifact_score = float(np.clip(
                (ela_score * 0.55) + (smoothness_score * 0.3) + (chroma_inconsistency * 0.15),
                0.0, 1.0
            ))

            return composite_artifact_score, {
                'artifact_anomaly_score': round(composite_artifact_score, 4),
                'ela_score': round(ela_score, 4),
                'laplacian_variance': round(lap_var, 2),
                'chroma_inconsistency': round(float(chroma_inconsistency), 4),
                'b64_ela_image': b64_ela
            }
        except Exception as e:
            print(f"[ArtifactAnalyzer] Analysis error: {e}")
            return 0.5, {'error': str(e), 'artifact_anomaly_score': 0.5}
