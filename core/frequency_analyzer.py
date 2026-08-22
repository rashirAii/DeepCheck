import cv2
import numpy as np
import base64

class FrequencyAnalyzer:
    """
    Analyzes frequency domain artifacts using 2D Fast Fourier Transform (FFT).
    Generative AI & Face Swap models leave high-frequency grid artifacts and spectral anomalies.
    """
    def __init__(self, size=256):
        self.size = size

    def azimuthal_average(self, image, center=None):
        """
        Computes the radial profile (azimuthal average) of a 2D image spectrum.
        """
        h, w = image.shape
        if center is None:
            center = (int(w / 2), int(h / 2))

        y, x = np.indices((h, w))
        r = np.sqrt((x - center[0])**2 + (y - center[1])**2)
        r = r.astype(int)

        # Average out values per radius bin
        tbin = np.bincount(r.ravel(), image.ravel())
        nr = np.bincount(r.ravel())
        
        # Avoid division by zero
        radial_profile = tbin / np.maximum(nr, 1)
        return radial_profile

    def analyze(self, cv2_img):
        """
        Performs 2D FFT analysis on an OpenCV image (BGR numpy array).
        Returns: spectral_anomaly_score (float 0..1), visual_dict
        """
        try:
            if cv2_img is None or cv2_img.size == 0:
                return 0.5, {'error': 'Empty image provided'}

            # Convert to grayscale and resize for standard spectral resolution
            if len(cv2_img.shape) == 3:
                gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
            else:
                gray = cv2_img.copy()

            gray_resized = cv2.resize(gray, (self.size, self.size))

            # 2D Fast Fourier Transform
            f_transform = np.fft.fft2(gray_resized)
            f_shift = np.fft.fftshift(f_transform)
            
            # Magnitude spectrum (log scaled)
            magnitude_spectrum = 20 * np.log(np.abs(f_shift) + 1e-8)
            
            # Normalize spectrum to 0..255 for visualization
            norm_spectrum = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

            # Radial Profile Analysis
            radial_profile = self.azimuthal_average(magnitude_spectrum)
            
            # High frequency ratio (outer 30% radius of the spectrum)
            cutoff = int(len(radial_profile) * 0.7)
            high_freq_power = np.mean(radial_profile[cutoff:]) if cutoff < len(radial_profile) else 0.0
            low_freq_power = np.mean(radial_profile[:cutoff]) if cutoff > 0 else 1.0
            
            hf_ratio = high_freq_power / (low_freq_power + 1e-8)
            
            # High frequency variance (periodic grid artifacts produce sharp spikes in high-freq profile)
            high_freq_std = float(np.std(radial_profile[cutoff:])) if cutoff < len(radial_profile) else 0.0

            # Calculate composite spectral anomaly score (0 = Natural, 1 = Synthetic Artifacts)
            # Threshold tuned based on real vs GAN power fall-off curve
            raw_score = (hf_ratio * 0.6) + (high_freq_std * 0.04)
            anomaly_score = float(np.clip(1.0 / (1.0 + np.exp(-(raw_score - 0.45) * 6.0)), 0.0, 1.0))

            # Encode spectrum heatmap to Base64 JPEG string for API response
            colormap_spectrum = cv2.applyColorMap(norm_spectrum, cv2.COLORMAP_JET)
            _, buffer = cv2.imencode('.jpg', colormap_spectrum)
            b64_spectrum = base64.b64encode(buffer).decode('utf-8')

            return anomaly_score, {
                'spectral_anomaly_score': round(anomaly_score, 4),
                'high_freq_ratio': round(float(hf_ratio), 4),
                'high_freq_std': round(high_freq_std, 4),
                'b64_spectrum_image': f"data:image/jpeg;base64,{b64_spectrum}",
                'radial_profile': radial_profile[:64].tolist()  # for frontend charts
            }
        except Exception as e:
            print(f"[FrequencyAnalyzer] Analysis error: {e}")
            return 0.5, {'error': str(e), 'spectral_anomaly_score': 0.5}
