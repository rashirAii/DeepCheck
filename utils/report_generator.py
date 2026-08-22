import json
import datetime

class ReportGenerator:
    """
    Generates structured analysis reports in JSON or HTML formats.
    """
    @staticmethod
    def generate_json_report(pipeline_result, filename="media"):
        report = {
            'report_metadata': {
                'generated_at': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'filename': filename,
                'system_version': '1.0.0 (Local Ensemble Engine)'
            },
            'summary': {
                'verdict': pipeline_result.get('overall_decision', 'UNKNOWN'),
                'fake_probability': pipeline_result.get('overall_fake_score', 0.0),
                'fake_percentage': pipeline_result.get('overall_fake_percentage', 0.0),
                'confidence_label': pipeline_result.get('confidence_label', '')
            },
            'details': pipeline_result
        }
        return report

    @staticmethod
    def generate_html_report(pipeline_result, filename="media"):
        metadata = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        verdict = pipeline_result.get('overall_decision', 'UNKNOWN')
        score_pct = pipeline_result.get('overall_fake_percentage', 0.0)
        
        badge_color = "#e74c3c" if verdict == 'DEEPFAKE' else ("#f39c12" if verdict == 'SUSPICIOUS' else "#2ecc71")

        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Deepfake Detection Report - {filename}</title>
            <style>
                body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #0f172a; color: #f8fafc; padding: 30px; }}
                .container {{ max-width: 800px; margin: 0 auto; background: #1e293b; border-radius: 12px; padding: 25px; box-shadow: 0 8px 24px rgba(0,0,0,0.4); }}
                .header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; padding-bottom: 15px; }}
                .verdict-badge {{ background: {badge_color}; color: #fff; padding: 8px 16px; border-radius: 20px; font-weight: bold; font-size: 1.2rem; }}
                .metric-box {{ background: #0f172a; border-radius: 8px; padding: 15px; margin-top: 15px; }}
                .img-container {{ display: flex; gap: 15px; margin-top: 20px; flex-wrap: wrap; }}
                .img-box {{ flex: 1; min-width: 220px; text-align: center; }}
                .img-box img {{ max-width: 100%; border-radius: 8px; border: 1px solid #475569; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h2>Deepfake Forensic Analysis Report</h2>
                    <div class="verdict-badge">{verdict} ({score_pct}%)</div>
                </div>
                <p><strong>Target File:</strong> {filename}</p>
                <p><strong>Generated At:</strong> {metadata}</p>

                <div class="metric-box">
                    <h3>Ensemble Score Breakdown</h3>
                    <ul>
                        <li>Deep Neural Model Score: {pipeline_result.get('faces', [{{}}])[0].get('breakdown', {{}}).get('deep_model_prob', 'N/A')}</li>
                        <li>FFT Spectral Anomaly Score: {pipeline_result.get('faces', [{{}}])[0].get('breakdown', {{}}).get('fft_spectral_score', 'N/A')}</li>
                        <li>Error Level Analysis (ELA) Score: {pipeline_result.get('faces', [{{}}])[0].get('breakdown', {{}}).get('ela_artifact_score', 'N/A')}</li>
                        <li>Boundary Blending Score: {pipeline_result.get('faces', [{{}}])[0].get('breakdown', {{}}).get('boundary_score', 'N/A')}</li>
                    </ul>
                </div>

                <div class="img-container">
                    <div class="img-box">
                        <h4>Annotated Detection</h4>
                        <img src="{pipeline_result.get('b64_annotated_image', '')}" alt="Annotated">
                    </div>
                    <div class="img-box">
                        <h4>2D FFT Spectrum</h4>
                        <img src="{pipeline_result.get('b64_spectrum_image', '')}" alt="FFT Spectrum">
                    </div>
                    <div class="img-box">
                        <h4>ELA Heatmap</h4>
                        <img src="{pipeline_result.get('b64_ela_image', '')}" alt="ELA Heatmap">
                    </div>
                </div>
            </div>
        </body>
        </html>
        """
        return html_content
