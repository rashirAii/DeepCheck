import os
import sys
import argparse
import cv2
import json

from core.pipeline import DeepfakeDetectionPipeline
from utils.video_processor import VideoProcessor
from utils.report_generator import ReportGenerator

def main():
    parser = argparse.ArgumentParser(description="Deepfake Detection System CLI Tool (100% Offline)")
    parser.add_argument('--image', type=str, help="Path to single image file for deepfake analysis")
    parser.add_argument('--video', type=str, help="Path to video file for temporal deepfake analysis")
    parser.add_argument('--dir', type=str, help="Path to directory for batch scanning")
    parser.add_argument('--output', type=str, help="Path to save output JSON report")
    parser.add_argument('--weights', type=str, help="Optional path to custom PyTorch model weights")

    args = parser.parse_args()

    if not (args.image or args.video or args.dir):
        parser.print_help()
        sys.exit(1)

    print("==========================================================")
    print("  DEEPFAKE DETECTION SYSTEM (Python / Offline Pipeline)")
    print("==========================================================")

    pipeline = DeepfakeDetectionPipeline(weights_path=args.weights)
    video_processor = VideoProcessor(pipeline)

    results = {}

    if args.image:
        if not os.path.exists(args.image):
            print(f"[ERROR] File not found: {args.image}")
            sys.exit(1)
        
        print(f"[*] Analyzing image: {args.image}")
        cv2_img = cv2.imread(args.image)
        if cv2_img is None:
            print("[ERROR] Could not read image.")
            sys.exit(1)

        res = pipeline.process_image(cv2_img)
        res['filename'] = os.path.basename(args.image)
        results = res

        print("\n--- DETECTION VERDICT ---")
        print(f"Decision: {res.get('overall_decision')}")
        print(f"Fake Score: {res.get('overall_fake_percentage')}% ({res.get('overall_fake_score')})")
        print(f"Confidence: {res.get('confidence_label')}")
        print(f"Faces Detected: {res.get('num_faces_detected')}")
        
        if res.get('faces'):
            breakdown = res['faces'][0]['breakdown']
            print("\n--- METRIC BREAKDOWN ---")
            print(f"  - Deep Model Score:    {breakdown['deep_model_prob'] * 100:.1f}%")
            print(f"  - 2D FFT Spectral:     {breakdown['fft_spectral_score'] * 100:.1f}%")
            print(f"  - Error Level (ELA):   {breakdown['ela_artifact_score'] * 100:.1f}%")
            print(f"  - Boundary Blending:   {breakdown['boundary_score'] * 100:.1f}%")

    elif args.video:
        if not os.path.exists(args.video):
            print(f"[ERROR] Video file not found: {args.video}")
            sys.exit(1)

        print(f"[*] Analyzing video file: {args.video}")
        res = video_processor.process_video(args.video)
        res['filename'] = os.path.basename(args.video)
        results = res

        print("\n--- VIDEO DETECTION VERDICT ---")
        print(f"Video Decision: {res.get('video_decision')}")
        print(f"Overall Fake Score: {res.get('overall_fake_percentage')}% ({res.get('overall_fake_score')})")
        print(f"Total Frames Analyzed: {res.get('analyzed_frames')} / {res.get('total_frames')}")
        print(f"Temporal Flicker Std: {res.get('temporal_flicker_std')}")

    elif args.dir:
        if not os.path.exists(args.dir):
            print(f"[ERROR] Directory not found: {args.dir}")
            sys.exit(1)

        print(f"[*] Scanning directory: {args.dir}")
        batch_results = []
        for root, _, files in os.walk(args.dir):
            for file in files:
                ext = file.rsplit('.', 1)[-1].lower() if '.' in file else ''
                filepath = os.path.join(root, file)

                if ext in {'jpg', 'jpeg', 'png', 'webp', 'bmp'}:
                    cv2_img = cv2.imread(filepath)
                    if cv2_img is not None:
                        res = pipeline.process_image(cv2_img)
                        batch_results.append({
                            'file': file,
                            'path': filepath,
                            'decision': res.get('overall_decision'),
                            'fake_score': res.get('overall_fake_score')
                        })
                        print(f" -> {file}: {res.get('overall_decision')} ({res.get('overall_fake_percentage')}%)")

        results = {'batch_scan': batch_results, 'total_scanned': len(batch_results)}

    if args.output:
        json_report = ReportGenerator.generate_json_report(results, filename=args.image or args.video or args.dir)
        with open(args.output, 'w') as f:
            json.dump(json_report, f, indent=2)
        print(f"\n[+] Saved analysis report to: {args.output}")

if __name__ == '__main__':
    main()
