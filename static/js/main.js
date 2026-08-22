document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const navBtns = document.querySelectorAll('.nav-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const filePreviewInfo = document.getElementById('file-preview-info');
    const selectedFilename = document.getElementById('selected-filename');
    const clearFileBtn = document.getElementById('clear-file-btn');

    const analyzeBtn = document.getElementById('analyze-btn');
    const loader = document.getElementById('loader');
    const loaderText = document.getElementById('loader-text');
    const resultsPanel = document.getElementById('results-panel');

    let currentFile = null;
    let timelineChart = null;

    // 1. Tab Navigation
    navBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            navBtns.forEach(b => b.classList.remove('active'));
            tabContents.forEach(t => t.style.display = 'none');

            btn.classList.add('active');
            const targetTab = document.getElementById(btn.dataset.tab);
            if (targetTab) targetTab.style.display = 'block';
        });
    });

    // 2. Drag & Drop Upload
    dropZone.addEventListener('click', () => fileInput.click());

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        });
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
        });
    });

    dropZone.addEventListener('drop', (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) handleFileSelection(files[0]);
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) handleFileSelection(e.target.files[0]);
    });

    clearFileBtn.addEventListener('click', () => {
        currentFile = null;
        fileInput.value = '';
        filePreviewInfo.style.display = 'none';
        dropZone.style.display = 'block';
        analyzeBtn.disabled = true;
        resultsPanel.style.display = 'none';
    });

    function handleFileSelection(file) {
        currentFile = file;
        selectedFilename.textContent = file.name;
        dropZone.style.display = 'none';
        filePreviewInfo.style.display = 'flex';
        analyzeBtn.disabled = false;
    }

    // 3. Analysis Submission
    analyzeBtn.addEventListener('click', async () => {
        if (!currentFile) return;

        analyzeBtn.disabled = true;
        loader.style.display = 'block';
        resultsPanel.style.display = 'none';

        const isVideo = currentFile.type.startsWith('video/') || 
                        currentFile.name.match(/\.(mp4|avi|mov|mkv)$/i);

        loaderText.textContent = isVideo ? 
            'Sampling video keyframes & analyzing temporal consistency...' : 
            'Running 2D FFT, ELA, and Deep Classifier pipeline...';

        const formData = new FormData();
        formData.append('file', currentFile);

        const endpoint = isVideo ? '/analyze_video' : '/analyze_image';

        try {
            const response = await fetch(endpoint, {
                method: 'POST',
                body: formData
            });

            const data = await response.json();
            loader.style.display = 'none';
            analyzeBtn.disabled = false;

            if (data.status === 'success') {
                renderResults(data, isVideo);
            } else {
                alert(`Analysis Error: ${data.message || 'Unknown error occurred'}`);
            }
        } catch (err) {
            loader.style.display = 'none';
            analyzeBtn.disabled = false;
            alert(`Network / Processing Error: ${err.message}`);
        }
    });

    // 4. Render Results in Dashboard
    function renderResults(data, isVideo) {
        resultsPanel.style.display = 'block';

        const fakePct = data.overall_fake_percentage || (data.overall_fake_score * 100);
        const decision = isVideo ? data.video_decision : data.overall_decision;

        // Verdict Badge & Title
        const badge = document.getElementById('verdict-badge');
        const title = document.getElementById('verdict-title');
        const confidenceLabel = document.getElementById('confidence-label');

        badge.className = 'verdict-tag';
        if (decision === 'DEEPFAKE') {
            badge.classList.add('tag-fake');
            badge.textContent = 'DEEPFAKE DETECTED';
            title.textContent = 'High Probability of Manipulation';
            confidenceLabel.textContent = 'Severe Artifacts & Spectral Anomalies Identified';
        } else if (decision === 'SUSPICIOUS') {
            badge.classList.add('tag-suspicious');
            badge.textContent = 'SUSPICIOUS';
            title.textContent = 'Moderate Manipulation Indicators';
            confidenceLabel.textContent = 'Localized Artifacts Found';
        } else {
            badge.classList.add('tag-real');
            badge.textContent = 'AUTHENTIC / REAL';
            title.textContent = 'Media Appears Genuine';
            confidenceLabel.textContent = 'Normal Frequency Distribution & Noise Consistency';
        }

        // Gauge Meter
        const gaugeCircle = document.getElementById('gauge-circle');
        const gaugeValue = document.getElementById('gauge-value');
        gaugeValue.textContent = `${fakePct.toFixed(1)}%`;
        
        const deg = (fakePct / 100) * 360;
        const gaugeColor = fakePct >= 65 ? '#ef4444' : (fakePct >= 40 ? '#f59e0b' : '#10b981');
        gaugeCircle.style.background = `conic-gradient(${gaugeColor} ${deg}deg, rgba(255, 255, 255, 0.1) 0deg)`;

        // Breakdown Bars
        let breakdown = { deep_model_prob: 0, fft_spectral_score: 0, ela_artifact_score: 0, boundary_score: 0 };
        if (data.faces && data.faces.length > 0) {
            breakdown = data.faces[0].breakdown;
        }

        updateMetricFill('deep', (breakdown.deep_model_prob || 0) * 100);
        updateMetricFill('fft', (breakdown.fft_spectral_score || 0) * 100);
        updateMetricFill('ela', (breakdown.ela_artifact_score || 0) * 100);
        updateMetricFill('boundary', (breakdown.boundary_score || 0) * 100);

        // Images Preview
        if (data.b64_annotated_image) document.getElementById('img-annotated').src = data.b64_annotated_image;
        if (data.b64_spectrum_image) document.getElementById('img-fft').src = data.b64_spectrum_image;
        if (data.b64_ela_image) document.getElementById('img-ela').src = data.b64_ela_image;

        // Video Timeline
        const timelineContainer = document.getElementById('video-timeline-container');
        if (isVideo && data.timeline) {
            timelineContainer.style.display = 'block';
            renderTimelineChart(data.timeline);
        } else {
            timelineContainer.style.display = 'none';
        }
    }

    function updateMetricFill(id, pct) {
        document.getElementById(`score-${id}`).textContent = `${pct.toFixed(1)}%`;
        document.getElementById(`fill-${id}`).style.width = `${pct}%`;
    }

    function renderTimelineChart(timeline) {
        const ctx = document.getElementById('timeline-chart').getContext('2d');
        if (timelineChart) timelineChart.destroy();

        const labels = timeline.map(t => `${t.timestamp_sec}s`);
        const scores = timeline.map(t => (t.fake_score * 100).toFixed(1));

        timelineChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Frame Fake Score (%)',
                    data: scores,
                    borderColor: '#3b82f6',
                    backgroundColor: 'rgba(59, 130, 246, 0.15)',
                    fill: true,
                    tension: 0.3,
                    pointRadius: 4
                }]
            },
            options: {
                responsive: true,
                scales: {
                    y: { min: 0, max: 100, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } },
                    x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255,255,255,0.05)' } }
                },
                plugins: {
                    legend: { labels: { color: '#f8fafc' } }
                }
            }
        });
    }

    // 5. Real-Time Webcam Stream Logic
    const startWebcamBtn = document.getElementById('start-webcam-btn');
    const stopWebcamBtn = document.getElementById('stop-webcam-btn');
    const webcamFeed = document.getElementById('webcam-feed');
    const webcamCanvas = document.getElementById('webcam-canvas');
    const liveVerdict = document.getElementById('live-verdict');

    let stream = null;
    let webcamTimer = null;

    startWebcamBtn.addEventListener('click', async () => {
        try {
            stream = await navigator.mediaDevices.getUserMedia({ video: true });
            webcamFeed.srcObject = stream;
            startWebcamBtn.style.display = 'none';
            stopWebcamBtn.style.display = 'inline-block';
            liveVerdict.textContent = 'ANALYZING LIVE STREAM...';

            webcamTimer = setInterval(captureWebcamFrame, 1500); // scan every 1.5 seconds
        } catch (e) {
            alert(`Webcam Access Denied or Unavailable: ${e.message}`);
        }
    });

    stopWebcamBtn.addEventListener('click', stopWebcam);

    function stopWebcam() {
        if (stream) {
            stream.getTracks().forEach(t => t.stop());
            webcamFeed.srcObject = null;
        }
        if (webcamTimer) clearInterval(webcamTimer);
        startWebcamBtn.style.display = 'inline-block';
        stopWebcamBtn.style.display = 'none';
        liveVerdict.textContent = 'SYSTEM READY';
    }

    async function captureWebcamFrame() {
        if (!webcamFeed.videoWidth) return;

        webcamCanvas.width = webcamFeed.videoWidth;
        webcamCanvas.height = webcamFeed.videoHeight;
        const ctx = webcamCanvas.getContext('2d');
        ctx.drawImage(webcamFeed, 0, 0);

        const dataUrl = webcamCanvas.toDataURL('image/jpeg', 0.8);

        try {
            const res = await fetch('/analyze_webcam', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image_data: dataUrl })
            });
            const data = await res.json();
            if (data.status === 'success') {
                const pct = data.overall_fake_percentage || 0;
                liveVerdict.textContent = `LIVE VERDICT: ${data.overall_decision} (${pct.toFixed(1)}% Fake)`;
                liveVerdict.style.background = pct >= 65 ? '#ef4444' : (pct >= 40 ? '#f59e0b' : '#10b981');
            }
        } catch (e) {
            console.error('Webcam scan frame failed:', e);
        }
    }
});
