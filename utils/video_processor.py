import cv2
import numpy as np

class VideoProcessor:
    """
    Processes video files, samples keyframes, evaluates per-frame deepfake scores,
    and computes temporal consistency metrics across video timelines.
    """
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def process_video(self, video_path, sample_rate=15, max_frames=30):
        """
        Extracts frames from video, passes them to pipeline, and calculates temporal score.
        """
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return {
                    'status': 'error',
                    'message': f'Failed to open video file at {video_path}'
                }

            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration_sec = total_frames / fps if fps > 0 else 0.0

            frame_idx = 0
            processed_count = 0
            frame_timeline = []
            scores = []

            sample_interval = max(1, int(total_frames / max_frames)) if total_frames > max_frames else sample_rate

            while cap.isOpened() and processed_count < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % sample_interval == 0:
                    timestamp_sec = round(frame_idx / fps, 2)
                    res = self.pipeline.process_image(frame)

                    if res.get('status') == 'success':
                        score = res['overall_fake_score']
                        scores.append(score)

                        frame_timeline.append({
                            'frame_index': frame_idx,
                            'timestamp_sec': timestamp_sec,
                            'fake_score': round(score, 4),
                            'decision': res['overall_decision'],
                            'num_faces': res['num_faces_detected']
                        })
                    processed_count += 1

                frame_idx += 1

            cap.release()

            if len(scores) == 0:
                return {
                    'status': 'error',
                    'message': 'No valid frames could be analyzed.'
                }

            # Calculate temporal flicker metric (std of consecutive score differences)
            score_diffs = np.abs(np.diff(scores)) if len(scores) > 1 else [0.0]
            temporal_flicker_std = float(np.std(score_diffs)) if len(score_diffs) > 0 else 0.0

            mean_score = float(np.mean(scores))
            max_score = float(np.max(scores))

            # Aggregate composite video decision
            final_video_score = (mean_score * 0.7) + (max_score * 0.3)
            final_video_score = float(np.clip(final_video_score, 0.0, 1.0))

            if final_video_score >= 0.65:
                video_decision = 'DEEPFAKE'
            elif final_video_score >= 0.40:
                video_decision = 'SUSPICIOUS'
            else:
                video_decision = 'REAL'

            return {
                'status': 'success',
                'video_decision': video_decision,
                'overall_fake_score': round(final_video_score, 4),
                'overall_fake_percentage': round(final_video_score * 100.0, 2),
                'total_frames': total_frames,
                'analyzed_frames': len(scores),
                'fps': round(fps, 2),
                'duration_sec': round(duration_sec, 2),
                'temporal_flicker_std': round(temporal_flicker_std, 4),
                'timeline': frame_timeline
            }
        except Exception as e:
            print(f"[VideoProcessor] Video processing error: {e}")
            return {
                'status': 'error',
                'message': str(e)
            }
