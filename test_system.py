import os
import cv2
import numpy as np
import json
from core.pipeline import DeepfakeDetectionPipeline

def test_pipeline():
    print("[*] Running automated verification test on Deepfake Pipeline...")
    pipeline = DeepfakeDetectionPipeline()

    # Create a synthetic image sample (256x256 RGB)
    synthetic_img = np.uint8(np.random.randint(0, 255, (256, 256, 3)))
    
    # Process image
    result = pipeline.process_image(synthetic_img)
    
    assert result['status'] == 'success', f"Pipeline returned error: {result}"
    assert 'overall_decision' in result, "Missing overall_decision"
    assert 'overall_fake_score' in result, "Missing overall_fake_score"
    assert 'b64_annotated_image' in result, "Missing b64_annotated_image"

    print(" [OK] Pipeline verification test PASSED!")
    print(f"      Decision: {result['overall_decision']}")
    print(f"      Fake Score: {result['overall_fake_percentage']}%")
    print(f"      Faces Detected: {result['num_faces_detected']}")

if __name__ == '__main__':
    test_pipeline()
