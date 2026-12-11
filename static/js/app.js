document.addEventListener("DOMContentLoaded", () => {
    const state = {
        mode: "single",
        multiFiles: [],
        lastResult: null,
        confidenceChart: null,
        rocChart: null,
        historyChart: null,
        comparisonChart: null,
        metricsLoaded: false,
        edaLoaded: false,
        cameraStream: null,
        visibleRocClasses: ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"],
    };

    const tabMeta = {
        "tab-predictor": {
            title: "Live Fingerprint Predictor",
            subtitle: "Quality check, 7-stage preprocessing, minutiae detection, multi-finger voting, and Grad-CAM.",
        },
        "tab-eda": {
            title: "Exploratory Data Analysis (EDA)",
            subtitle: "Class balance, dermatoglyphic pattern composition, ridge count distributions, and demographics.",
        },
        "tab-metrics": {
            title: "Model Accuracy, Benchmark & ROC",
            subtitle: "CNN vs Random Forest vs SVM comparison, One-vs-Rest ROC curves, confusion matrix, and training curves.",
        },
        "tab-history": {
            title: "Scan History & Export",
            subtitle: "SQLite-persisted log of recent predictions, quality scores, minutiae counts, and CSV export.",
        },
        "tab-about": {
            title: "Pipeline Architecture & Science",
            subtitle: "Overview of quality gating, Gabor/minutiae extraction, custom retraining, and clinical disclaimers.",
        },
    };

    const navBtns = document.querySelectorAll(".nav-btn");
    const panels = document.querySelectorAll(".tab-panel");
    const pageTitle = document.getElementById("page-title");
    const pageSubtitle = document.getElementById("page-subtitle");

    navBtns.forEach((btn) => {
        btn.addEventListener("click", () => {
            const tabId = btn.getAttribute("data-tab");
            navBtns.forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            panels.forEach((p) => p.classList.remove("active"));
            document.getElementById(tabId).classList.add("active");

            pageTitle.textContent = tabMeta[tabId].title;
            pageSubtitle.textContent = tabMeta[tabId].subtitle;

            if (tabId === "tab-eda" && !state.edaLoaded) loadEda();
            if (tabId === "tab-metrics" && !state.metricsLoaded) loadMetrics();
            if (tabId === "tab-history") loadHistory();
        });
    });

    // --- Mode Switch (Single vs Multi-Finger) ---
    const modeSingleBtn = document.getElementById("mode-single-btn");
    const modeMultiBtn = document.getElementById("mode-multi-btn");
    const fileInput = document.getElementById("file-input");
    const multiQueueBox = document.getElementById("multi-queue-box");
    const multiFileList = document.getElementById("multi-file-list");
    const multiCountLabel = document.getElementById("multi-count-label");
    const multiRunBtn = document.getElementById("multi-run-btn");
    const multiClearBtn = document.getElementById("multi-clear-btn");
    const dropTitle = document.getElementById("drop-title");

    function setMode(mode) {
        state.mode = mode;
        modeSingleBtn.classList.toggle("active", mode === "single");
        modeMultiBtn.classList.toggle("active", mode === "multi");
        fileInput.multiple = mode === "multi";
        multiQueueBox.classList.toggle("hidden", mode === "single");
        dropTitle.textContent =
            mode === "multi"
                ? "Drop or select 2–5 finger images for voting"
                : "Drag & drop fingerprint image here";
        renderMultiQueue();
    }

    modeSingleBtn.addEventListener("click", () => setMode("single"));
    modeMultiBtn.addEventListener("click", () => setMode("multi"));

    function renderMultiQueue() {
        multiCountLabel.textContent = `Selected: ${state.multiFiles.length} / 5 fingers`;
        multiFileList.innerHTML = "";
        state.multiFiles.forEach((f) => {
            const chip = document.createElement("span");
            chip.className = "file-chip";
            chip.textContent = f.name;
            multiFileList.appendChild(chip);
        });
        multiRunBtn.disabled = state.multiFiles.length === 0;
    }

    multiClearBtn.addEventListener("click", () => {
        state.multiFiles = [];
        renderMultiQueue();
    });

    multiRunBtn.addEventListener("click", async () => {
        if (state.multiFiles.length === 0) return;
        showLoading("Running multi-finger quality checks & ensemble voting...");
        const fd = new FormData();
        state.multiFiles.forEach((f) => fd.append("files", f));
        try {
            const res = await fetch("/api/predict-multi", { method: "POST", body: fd });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "Multi-finger prediction failed.");
            renderPrediction(data);
        } catch (err) {
            showError(err.message);
        }
    });

    // --- File Upload & Samples ---
    const dropZone = document.getElementById("drop-zone");
    const browseBtn = document.getElementById("browse-btn");
    const sampleCards = document.querySelectorAll(".sample-card");
    const placeholder = document.getElementById("results-placeholder");
    const resultsContent = document.getElementById("results-content");

    browseBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    dropZone.addEventListener("click", (e) => {
        if (e.target.closest("#camera-btn")) return;
        fileInput.click();
    });

    ["dragenter", "dragover"].forEach((ev) => {
        dropZone.addEventListener(ev, (e) => {
            e.preventDefault();
            dropZone.classList.add("dragover");
        });
    });

    ["dragleave", "drop"].forEach((ev) => {
        dropZone.addEventListener(ev, (e) => {
            e.preventDefault();
            dropZone.classList.remove("dragover");
        });
    });

    dropZone.addEventListener("drop", (e) => {
        if (e.dataTransfer.files.length > 0) handleIncomingFiles(e.dataTransfer.files);
    });

    fileInput.addEventListener("change", () => {
        if (fileInput.files.length > 0) handleIncomingFiles(fileInput.files);
        fileInput.value = "";
    });

    function handleIncomingFiles(fileList) {
        sampleCards.forEach((c) => c.classList.remove("selected"));
        const files = Array.from(fileList);
        if (state.mode === "single") {
            predictSingleFile(files[0]);
        } else {
            for (const f of files) {
                if (state.multiFiles.length < 5) state.multiFiles.push(f);
            }
            renderMultiQueue();
        }
    }

    sampleCards.forEach((card) => {
        card.addEventListener("click", async () => {
            const fname = card.getAttribute("data-file");
            try {
                const res = await fetch(`/static/samples/${fname}`);
                if (!res.ok) throw new Error("Sample image could not be loaded.");
                const blob = await res.blob();
                const file = new File([blob], fname, { type: "image/png" });

                if (state.mode === "multi") {
                    if (state.multiFiles.length < 5) {
                        state.multiFiles.push(file);
                        renderMultiQueue();
                    }
                    return;
                }

                sampleCards.forEach((c) => c.classList.remove("selected"));
                card.classList.add("selected");
                await predictSingleFile(file);
            } catch (err) {
                showError(err.message);
            }
        });
    });

    // --- Camera Capture Modal ---
    const cameraBtn = document.getElementById("camera-btn");
    const cameraModal = document.getElementById("camera-modal");
    const closeCameraBtn = document.getElementById("close-camera-btn");
    const captureFrameBtn = document.getElementById("capture-frame-btn");
    const cameraVideo = document.getElementById("camera-video");
    const cameraCanvas = document.getElementById("camera-canvas");
    const cameraError = document.getElementById("camera-error");

    cameraBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        cameraModal.classList.remove("hidden");
        cameraError.classList.add("hidden");
        try {
            state.cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
            cameraVideo.srcObject = state.cameraStream;
        } catch (err) {
            cameraError.textContent = "Camera unavailable or permission denied. Please upload an image instead.";
            cameraError.classList.remove("hidden");
        }
    });

    function closeCamera() {
        cameraModal.classList.add("hidden");
        if (state.cameraStream) {
            state.cameraStream.getTracks().forEach((t) => t.stop());
            state.cameraStream = null;
        }
    }

    closeCameraBtn.addEventListener("click", closeCamera);

    captureFrameBtn.addEventListener("click", () => {
        if (!state.cameraStream) return;
        const ctx = cameraCanvas.getContext("2d");
        ctx.drawImage(cameraVideo, 0, 0, cameraCanvas.width, cameraCanvas.height);
        cameraCanvas.toBlob((blob) => {
            if (!blob) return;
            const file = new File([blob], "camera_capture.png", { type: "image/png" });
            closeCamera();
            if (state.mode === "multi") {
                if (state.multiFiles.length < 5) {
                    state.multiFiles.push(file);
                    renderMultiQueue();
                }
            } else {
                predictSingleFile(file);
            }
        }, "image/png");
    });

    function showLoading(msg = "Running quality gate, Gabor enhancement, minutiae detection & CNN...") {
        resultsContent.classList.add("hidden");
        placeholder.classList.remove("hidden");
        placeholder.innerHTML = `
            <i class="fa-solid fa-spinner fa-spin" style="color: #3b82f6; opacity: 1;"></i>
            <h3>Analyzing Fingerprint</h3>
            <p>${msg}</p>
        `;
    }

    function showError(msg) {
        resultsContent.classList.add("hidden");
        placeholder.classList.remove("hidden");
        placeholder.innerHTML = `
            <i class="fa-solid fa-triangle-exclamation" style="color: #ef4444; opacity: 1;"></i>
            <h3>Scan Not Accepted / Error</h3>
            <p>${msg}</p>
        `;
    }

    async function predictSingleFile(file) {
        showLoading();
        const formData = new FormData();
        formData.append("file", file);
        try {
            const res = await fetch("/api/predict", { method: "POST", body: formData });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "Prediction failed.");
            renderPrediction(data);
        } catch (err) {
            showError(err.message);
        }
    }

    const groupLabels = {
        "A+": "Group A Positive",
        "A-": "Group A Negative",
        "B+": "Group B Positive",
        "B-": "Group B Negative",
        "AB+": "Group AB Positive",
        "AB-": "Group AB Negative",
        "O+": "Group O Positive",
        "O-": "Group O Negative",
    };

    function renderPrediction(data) {
        state.lastResult = data;
        placeholder.classList.add("hidden");
        resultsContent.classList.remove("hidden");

        document.getElementById("pred-group").textContent = data.prediction;
        document.getElementById("pred-label").textContent = groupLabels[data.prediction] || data.prediction;
        document.getElementById("pred-conf").textContent = `${(data.confidence * 100).toFixed(1)}%`;
        document.getElementById("pred-quality").textContent = `${(data.quality_score * 100).toFixed(0)}%`;
        document.getElementById("pred-abo").textContent = data.abo_group;
        document.getElementById("pred-rh").textContent = data.rh_factor;
        document.getElementById("pred-ridges").textContent = data.ridge_count;
        document.getElementById("pred-density").textContent = `${(data.ridge_density * 100).toFixed(1)}%`;
        document.getElementById("pred-endings").textContent = data.ridge_endings ?? "--";
        document.getElementById("pred-bifs").textContent = data.bifurcations ?? "--";

        document.getElementById("low-conf-banner").classList.toggle("hidden", !data.low_confidence);

        const consensusStrip = document.getElementById("consensus-strip");
        consensusStrip.innerHTML = "";
        if (data.consensus) {
            Object.entries(data.consensus).forEach(([modelName, pred]) => {
                const pill = document.createElement("span");
                pill.className = "consensus-pill";
                pill.textContent = `${modelName}: ${pred}`;
                consensusStrip.appendChild(pill);
            });
        }

        const multiBox = document.getElementById("multi-breakdown-box");
        const multiList = document.getElementById("multi-breakdown-list");
        if (data.finger_breakdown && data.finger_breakdown.length > 0) {
            multiBox.classList.remove("hidden");
            multiList.innerHTML = "";
            data.finger_breakdown.forEach((item) => {
                const el = document.createElement("span");
                el.className = `finger-chip ${item.status === "rejected" ? "rejected" : ""}`;
                el.textContent =
                    item.status === "valid"
                        ? `${item.filename}: ${item.prediction} (${(item.confidence * 100).toFixed(0)}%)`
                        : `${item.filename}: Rejected (${item.reason})`;
                multiList.appendChild(el);
            });
        } else {
            multiBox.classList.add("hidden");
        }

        document.getElementById("img-original").src = data.images.original;
        document.getElementById("img-enhanced").src = data.images.enhanced;
        document.getElementById("img-gabor").src = data.images.gabor;
        document.getElementById("img-binarized").src = data.images.binarized;
        document.getElementById("img-skeletonized").src = data.images.skeletonized;
        document.getElementById("img-minutiae").src = data.images.minutiae;
        document.getElementById("img-heatmap").src = data.images.heatmap;

        renderConfidenceChart(data.confidence_breakdown, data.prediction);
    }

    // --- Report Download & Print ---
    document.getElementById("print-report-btn").addEventListener("click", () => window.print());

    document.getElementById("download-report-btn").addEventListener("click", () => {
        if (!state.lastResult) return;
        const d = state.lastResult;
        const html = `<!DOCTYPE html><html><head><meta charset="utf-8"><title>HaemoScan AI Report</title>
        <style>body{font-family:Arial,sans-serif;max-width:760px;margin:2rem auto;color:#111;line-height:1.5}
        .badge{display:inline-block;background:#dc2626;color:#fff;font-size:28px;font-weight:700;padding:10px 22px;border-radius:10px}
        table{width:100%;border-collapse:collapse;margin:1rem 0}th,td{border:1px solid #ddd;padding:8px;text-align:left}
        .warn{background:#fef2f2;border:1px solid #fecaca;padding:12px;border-radius:8px;color:#991b1b;margin-top:1.5rem}</style>
        </head><body>
        <h1>HaemoScan AI — Fingerprint Analysis Report</h1>
        <p>Generated: ${new Date().toISOString()}</p>
        <div class="badge">${d.prediction}</div>
        <p><strong>Confidence:</strong> ${(d.confidence * 100).toFixed(1)}% &nbsp;|&nbsp; <strong>Quality Score:</strong> ${(d.quality_score * 100).toFixed(0)}%</p>
        <table><tr><th>ABO</th><th>Rh Factor</th><th>Ridge Count</th><th>Ridge Density</th><th>Endings</th><th>Bifurcations</th></tr>
        <tr><td>${d.abo_group}</td><td>${d.rh_factor}</td><td>${d.ridge_count}</td><td>${(d.ridge_density * 100).toFixed(1)}%</td><td>${d.ridge_endings}</td><td>${d.bifurcations}</td></tr></table>
        <h3>Model Consensus</h3><p>${Object.entries(d.consensus || {}).map(([k,v]) => `${k}: ${v}`).join(" | ")}</p>
        <div class="warn"><strong>Disclaimer:</strong> Experimental ML demonstration on synthetic dermatoglyphic patterns. Not clinically validated for medical diagnosis.</div>
        </body></html>`;
        const blob = new Blob([html], { type: "text/html" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = `haemoscan_report_${d.prediction}.html`;
        a.click();
    });

    function renderConfidenceChart(breakdown, predicted) {
        const ctx = document.getElementById("confidence-chart").getContext("2d");
        if (state.confidenceChart) state.confidenceChart.destroy();

        const labels = Object.keys(breakdown);
        const values = Object.values(breakdown).map((v) => +(v * 100).toFixed(2));
        const bgColors = labels.map((l) => (l === predicted ? "rgba(239, 68, 68, 0.85)" : "rgba(59, 130, 246, 0.35)"));
        const borderColors = labels.map((l) => (l === predicted ? "#ef4444" : "#3b82f6"));

        state.confidenceChart = new Chart(ctx, {
            type: "bar",
            data: {
                labels,
                datasets: [{
                    label: "Confidence (%)",
                    data: values,
                    backgroundColor: bgColors,
                    borderColor: borderColors,
                    borderWidth: 1,
                    borderRadius: 6,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: { grid: { display: false }, ticks: { color: "#cbd5e1" } },
                    y: { beginAtZero: true, max: 100, grid: { color: "rgba(255,255,255,0.06)" }, ticks: { color: "#94a3b8" } },
                },
                plugins: { legend: { display: false } },
            },
        });
    }

    async function loadEda() {
        try {
            const res = await fetch("/api/eda");
            const data = await res.json();
            if (data.status === "pending") return;
            state.edaLoaded = true;
            document.getElementById("eda-total").textContent = data.total_samples;
            document.getElementById("eda-classes").textContent = data.num_classes;
            document.getElementById("eda-rh-pos").textContent = data.rh_positive_mean_ridges;
            document.getElementById("eda-rh-neg").textContent = data.rh_negative_mean_ridges;
        } catch (err) {
            console.error("EDA load error:", err);
        }
    }

    async function loadMetrics() {
        try {
            const res = await fetch("/api/metrics");
            const data = await res.json();
            if (data.status === "training") {
                document.getElementById("metric-acc").textContent = "Training...";
                setTimeout(loadMetrics, 4000);
                return;
            }
            state.metricsLoaded = true;
            document.getElementById("metric-acc").textContent = `${(data.accuracy * 100).toFixed(1)}%`;
            document.getElementById("metric-roc-macro").textContent = data.macro_roc_auc.toFixed(3);
            document.getElementById("metric-roc-weighted").textContent = data.weighted_roc_auc.toFixed(3);
            document.getElementById("metric-loss").textContent = data.loss.toFixed(3);

            if (data.model_comparison) {
                renderComparison(data.model_comparison);
            }
            renderClassificationTable(data.classification_report, data.roc_curves);
            renderHistoryChart(data.history);
            renderRocControls(data.roc_curves);
        } catch (err) {
            console.error("Metrics load error:", err);
        }
    }

    function renderComparison(comparison) {
        const tbody = document.querySelector("#comparison-table tbody");
        tbody.innerHTML = "";
        comparison.forEach((row) => {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td><strong>${row.model}</strong></td>
                <td>${(row.accuracy * 100).toFixed(1)}%</td>
                <td>${row.macro_f1.toFixed(3)}</td>
                <td>${row.macro_roc_auc.toFixed(3)}</td>
                <td>${row.weighted_roc_auc.toFixed(3)}</td>
            `;
            tbody.appendChild(tr);
        });

        const ctx = document.getElementById("comparison-chart").getContext("2d");
        if (state.comparisonChart) state.comparisonChart.destroy();
        state.comparisonChart = new Chart(ctx, {
            type: "bar",
            data: {
                labels: comparison.map((c) => c.model),
                datasets: [
                    {
                        label: "Accuracy (%)",
                        data: comparison.map((c) => +(c.accuracy * 100).toFixed(1)),
                        backgroundColor: "rgba(59, 130, 246, 0.75)",
                        borderRadius: 6,
                    },
                    {
                        label: "Macro ROC-AUC (%)",
                        data: comparison.map((c) => +(c.macro_roc_auc * 100).toFixed(1)),
                        backgroundColor: "rgba(16, 185, 129, 0.75)",
                        borderRadius: 6,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: { grid: { display: false }, ticks: { color: "#cbd5e1" } },
                    y: { beginAtZero: true, max: 100, grid: { color: "rgba(255,255,255,0.06)" }, ticks: { color: "#94a3b8" } },
                },
                plugins: { legend: { labels: { color: "#f8fafc" } } },
            },
        });
    }

    function renderClassificationTable(report, rocCurves) {
        const tbody = document.querySelector("#report-table tbody");
        tbody.innerHTML = "";
        const classes = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"];

        classes.forEach((cls) => {
            const m = report[cls];
            if (!m) return;
            const aucScore = rocCurves[cls] ? rocCurves[cls].auc.toFixed(3) : "--";
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td><strong>${cls}</strong></td>
                <td>${m.precision.toFixed(3)}</td>
                <td>${m.recall.toFixed(3)}</td>
                <td>${m["f1-score"].toFixed(3)}</td>
                <td>${aucScore}</td>
                <td>${m.support}</td>
            `;
            tbody.appendChild(tr);
        });

        ["macro avg", "weighted avg"].forEach((key) => {
            if (!report[key]) return;
            const m = report[key];
            const tr = document.createElement("tr");
            tr.className = "avg-row";
            tr.innerHTML = `
                <td>${key.toUpperCase()}</td>
                <td>${m.precision.toFixed(3)}</td>
                <td>${m.recall.toFixed(3)}</td>
                <td>${m["f1-score"].toFixed(3)}</td>
                <td>--</td>
                <td>${m.support}</td>
            `;
            tbody.appendChild(tr);
        });
    }

    function renderHistoryChart(history) {
        const ctx = document.getElementById("history-chart").getContext("2d");
        if (state.historyChart) state.historyChart.destroy();
        const labels = history.accuracy.map((_, idx) => `Ep ${idx + 1}`);
        state.historyChart = new Chart(ctx, {
            type: "line",
            data: {
                labels,
                datasets: [
                    { label: "Train Acc (%)", data: history.accuracy.map((v) => +(v * 100).toFixed(2)), borderColor: "#3b82f6", tension: 0.25 },
                    { label: "Val Acc (%)", data: history.val_accuracy.map((v) => +(v * 100).toFixed(2)), borderColor: "#ef4444", tension: 0.25 },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: { grid: { display: false }, ticks: { color: "#94a3b8" } },
                    y: { beginAtZero: true, max: 100, grid: { color: "rgba(255,255,255,0.06)" }, ticks: { color: "#94a3b8" } },
                },
                plugins: { legend: { labels: { color: "#f8fafc" } } },
            },
        });
    }

    const rocPalette = {
        "A+": "#ef4444", "A-": "#f97316", "B+": "#10b981", "B-": "#14b8a6",
        "AB+": "#3b82f6", "AB-": "#8b5cf6", "O+": "#ec4899", "O-": "#eab308",
    };

    function renderRocControls(rocCurves) {
        const toggles = document.getElementById("roc-toggles");
        toggles.innerHTML = "";
        Object.keys(rocCurves).forEach((bg) => {
            const btn = document.createElement("button");
            btn.className = `roc-btn ${state.visibleRocClasses.includes(bg) ? "active" : ""}`;
            btn.innerHTML = `
                <span><i class="fa-solid fa-circle" style="color:${rocPalette[bg]}; font-size:0.55rem; margin-right:6px;"></i>${bg}</span>
                <span class="roc-auc">${rocCurves[bg].auc.toFixed(3)}</span>
            `;
            btn.addEventListener("click", () => {
                btn.classList.toggle("active");
                const i = state.visibleRocClasses.indexOf(bg);
                if (i >= 0) state.visibleRocClasses.splice(i, 1);
                else state.visibleRocClasses.push(bg);
                drawRocChart(rocCurves);
            });
            toggles.appendChild(btn);
        });
        drawRocChart(rocCurves);
    }

    function drawRocChart(rocCurves) {
        const ctx = document.getElementById("roc-chart").getContext("2d");
        if (state.rocChart) state.rocChart.destroy();

        const datasets = [{
            label: "Chance",
            data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
            borderColor: "rgba(255,255,255,0.22)",
            borderDash: [5, 5],
            borderWidth: 1.5,
            pointRadius: 0,
        }];

        state.visibleRocClasses.forEach((bg) => {
            const curve = rocCurves[bg];
            if (!curve) return;
            datasets.push({
                label: `${bg} (AUC ${curve.auc.toFixed(3)})`,
                data: curve.fpr.map((x, idx) => ({ x, y: curve.tpr[idx] })),
                borderColor: rocPalette[bg],
                borderWidth: 2,
                pointRadius: 0,
                tension: 0.1,
            });
        });

        state.rocChart = new Chart(ctx, {
            type: "line",
            data: { datasets },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: { type: "linear", min: 0, max: 1, title: { display: true, text: "False Positive Rate", color: "#94a3b8" }, grid: { color: "rgba(255,255,255,0.06)" }, ticks: { color: "#94a3b8" } },
                    y: { min: 0, max: 1, title: { display: true, text: "True Positive Rate", color: "#94a3b8" }, grid: { color: "rgba(255,255,255,0.06)" }, ticks: { color: "#94a3b8" } },
                },
                plugins: { legend: { display: false } },
            },
        });
    }

    // --- Scan History Tab ---
    async function loadHistory() {
        try {
            const res = await fetch("/api/history");
            const data = await res.json();
            const tbody = document.querySelector("#history-table tbody");
            tbody.innerHTML = "";
            if (!data.scans || data.scans.length === 0) {
                tbody.innerHTML = `<tr><td colspan="9">No scans recorded yet.</td></tr>`;
                return;
            }
            data.scans.forEach((s) => {
                const tr = document.createElement("tr");
                tr.innerHTML = `
                    <td>${s.id}</td>
                    <td>${s.created_at}</td>
                    <td>${s.mode}</td>
                    <td>${s.filenames}</td>
                    <td><strong>${s.prediction}</strong></td>
                    <td>${(s.confidence * 100).toFixed(1)}%</td>
                    <td>${(s.quality_score * 100).toFixed(0)}%</td>
                    <td>${s.ridge_count}</td>
                    <td>${s.ridge_endings} / ${s.bifurcations}</td>
                `;
                tbody.appendChild(tr);
            });
        } catch (err) {
            console.error("History load error:", err);
        }
    }

    document.getElementById("clear-history-btn").addEventListener("click", async () => {
        await fetch("/api/history", { method: "DELETE" });
        loadHistory();
    });
});
