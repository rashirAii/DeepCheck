import os
import cv2
import numpy as np
import base64
import json
from flask import Flask, render_template, request, jsonify, send_file, Response
from werkzeug.utils import secure_filename

from core.pipeline import DeepfakeDetectionPipeline
from utils.video_processor import VideoProcessor
from utils.report_generator import ReportGenerator

app = Flask(__name__)

# Upload configuration
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100 MB max limit

ALLOWED_IMAGE_EXT = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}
ALLOWED_VIDEO_EXT = {'mp4', 'avi', 'mov', 'mkv'}

# Initialize Deepfake Detection Pipeline Engine
pipeline = DeepfakeDetectionPipeline()
video_processor = VideoProcessor(pipeline)

# Store last analysis result for report export
last_analysis_result = {}

def allowed_file(filename, allowed_set):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_set

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze_image', methods=['POST'])
def analyze_image():
    global last_analysis_result
    try:
        if 'file' not in request.files:
            return jsonify({'status': 'error', 'message': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'status': 'error', 'message': 'Empty filename'}), 400

        if file and allowed_file(file.filename, ALLOWED_IMAGE_EXT):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Read image with OpenCV
            cv2_img = cv2.imread(filepath)
            if cv2_img is None:
                return jsonify({'status': 'error', 'message': 'Could not read uploaded image'}), 400

            # Execute master pipeline analysis
            result = pipeline.process_image(cv2_img)
            result['filename'] = filename
            last_analysis_result = result

            return jsonify(result)
        else:
            return jsonify({'status': 'error', 'message': 'Invalid image extension'}), 400
    except Exception as e:
        print(f"[app] Image Analysis error: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/analyze_video', methods=['POST'])
def analyze_video():
    global last_analysis_result
    try:
        if 'file' not in request.files:
            return jsonify({'status': 'error', 'message': 'No video uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'status': 'error', 'message': 'Empty filename'}), 400

        if file and allowed_file(file.filename, ALLOWED_VIDEO_EXT):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Execute video processing & temporal analysis
            result = video_processor.process_video(filepath)
            result['filename'] = filename
            last_analysis_result = result

            return jsonify(result)
        else:
            return jsonify({'status': 'error', 'message': 'Invalid video extension'}), 400
    except Exception as e:
        print(f"[app] Video Analysis error: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/analyze_webcam', methods=['POST'])
def analyze_webcam():
    try:
        data = request.get_json()
        if not data or 'image_data' not in data:
            return jsonify({'status': 'error', 'message': 'No frame data'}), 400

        b64_str = data['image_data'].split(',')[1] if ',' in data['image_data'] else data['image_data']
        img_bytes = base64.b64decode(b64_str)
        nparr = np.frombuffer(img_bytes, np.uint8)
        cv2_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if cv2_img is None:
            return jsonify({'status': 'error', 'message': 'Frame decode failed'}), 400

        result = pipeline.process_image(cv2_img)
        return jsonify(result)
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/export_report/<fmt>', methods=['GET'])
def export_report(fmt):
    global last_analysis_result
    if not last_analysis_result:
        return "No analysis data available. Please analyze media first.", 400

    filename = last_analysis_result.get('filename', 'media')

    if fmt == 'json':
        report_data = ReportGenerator.generate_json_report(last_analysis_result, filename)
        return Response(
            json.dumps(report_data, indent=2),
            mimetype="application/json",
            headers={"Content-disposition": f"attachment; filename=deepfake_report_{filename}.json"}
        )
    elif fmt == 'html':
        html_report = ReportGenerator.generate_html_report(last_analysis_result, filename)
        return Response(
            html_report,
            mimetype="text/html",
            headers={"Content-disposition": f"attachment; filename=deepfake_report_{filename}.html"}
        )
    else:
        return "Unsupported format", 400

if __name__ == '__main__':
    print("[Flask] Launching Deepfake Detection Web Server at http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
