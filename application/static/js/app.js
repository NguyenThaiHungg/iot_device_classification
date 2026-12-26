// IoT Sentinel Guard - Frontend Logic & Chart.js Integration

let categoryChart = null;
let trafficChart = null;
let isStreaming = false;
let streamInterval = null;
let activeRequest = null;
let currentDevicesData = [];

document.addEventListener("DOMContentLoaded", () => {
    initCharts();
    bindEvents();
    fetchSimulationData();
});

function initCharts() {
    // 1. Category Breakdown Chart (Doughnut)
    const ctxCat = document.getElementById("categoryChart").getContext("2d");
    categoryChart = new Chart(ctxCat, {
        type: "doughnut",
        data: {
            labels: [],
            datasets: [{
                data: [],
                backgroundColor: [
                    "#3b82f6", "#10b981", "#f59e0b", "#8b5cf6",
                    "#ec4899", "#06b6d4", "#64748b", "#f97316",
                    "#eab308"
                ],
                borderWidth: 0,
                hoverOffset: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: "right",
                    labels: { color: "#9ca3af", font: { family: "Inter", size: 11 } }
                }
            },
            cutout: "68%"
        }
    });

    // 2. Traffic Volume Chart (Bar)
    const ctxTraffic = document.getElementById("trafficChart").getContext("2d");
    trafficChart = new Chart(ctxTraffic, {
        type: "bar",
        data: {
            labels: [],
            datasets: [
                {
                    label: "Băng thông (Bytes/s)",
                    data: [],
                    backgroundColor: "rgba(59, 130, 246, 0.75)",
                    borderRadius: 6,
                    yAxisID: "y"
                },
                {
                    label: "Tốc độ gói (Pkts/s)",
                    data: [],
                    backgroundColor: "rgba(16, 185, 129, 0.8)",
                    borderRadius: 6,
                    yAxisID: "y1"
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: {
                    ticks: { color: "#9ca3af", font: { family: "Inter", size: 10 } },
                    grid: { color: "rgba(255, 255, 255, 0.04)" }
                },
                y: {
                    type: "linear",
                    position: "left",
                    ticks: { color: "#93c5fd", font: { size: 10 } },
                    grid: { color: "rgba(255, 255, 255, 0.04)" }
                },
                y1: {
                    type: "linear",
                    position: "right",
                    grid: { drawOnChartArea: false },
                    ticks: { color: "#6ee7b7", font: { size: 10 } }
                }
            },
            plugins: {
                legend: {
                    labels: { color: "#9ca3af", font: { family: "Inter", size: 11 } }
                }
            }
        }
    });
}

function bindEvents() {
    const btnSimulate = document.getElementById("btn-simulate");
    const btnAutoStream = document.getElementById("btn-auto-stream");
    const modelSelect = document.getElementById("model-select");
    const sampleSlider = document.getElementById("sample-slider");
    const sampleLabel = document.getElementById("sample-count-lbl");
    const thresholdSlider = document.getElementById("threshold-slider");
    const thresholdLabel = document.getElementById("threshold-lbl");
    const searchBox = document.getElementById("search-box");

    btnSimulate.addEventListener("click", () => fetchSimulationData());

    sampleSlider.addEventListener("input", (e) => {
        sampleLabel.textContent = e.target.value;
    });

    thresholdSlider.addEventListener("input", (e) => {
        thresholdLabel.textContent = `${e.target.value}%`;
        const lowConfidenceHint = document.getElementById("low-confidence-threshold-hint");
        if (lowConfidenceHint) {
            lowConfidenceHint.textContent = `Độ tin cậy < ${e.target.value}%`;
        }
    });

    modelSelect.addEventListener("change", () => {
        fetchSimulationData();
    });

    btnAutoStream.addEventListener("click", () => {
        isStreaming = !isStreaming;
        const streamText = document.getElementById("stream-text");
        if (isStreaming) {
            streamText.textContent = "⏹ Dừng mô phỏng";
            btnAutoStream.style.background = "rgba(239, 68, 68, 0.25)";
            btnAutoStream.style.borderColor = "rgba(239, 68, 68, 0.5)";
            streamInterval = setInterval(() => {
                // Bỏ qua lượt này nếu lần gọi trước chưa xong, tránh chồng yêu cầu
                if (!activeRequest) fetchSimulationData();
            }, 2500);
        } else {
            streamText.textContent = "🔄 Bật mô phỏng từ test.csv";
            btnAutoStream.style.background = "";
            btnAutoStream.style.borderColor = "";
            clearInterval(streamInterval);
        }
    });

    // Ngưỡng do server áp dụng, nên chỉ lấy mẫu lại khi thả thanh trượt
    thresholdSlider.addEventListener("change", () => fetchSimulationData());

    searchBox.addEventListener("input", renderFilteredTable);
}

function renderFilteredTable() {
    const query = document.getElementById("search-box").value.trim().toLowerCase();
    renderTable(currentDevicesData.filter(d =>
        [d.device, d.actual, d.category].some(text => text.toLowerCase().includes(query))
    ));
}

function showError(message) {
    const banner = document.getElementById("error-banner");
    banner.textContent = message || "";
    banner.hidden = !message;
}

async function fetchSimulationData() {
    // Thao tác mới của người dùng thay thế yêu cầu đang chờ
    if (activeRequest) activeRequest.abort();
    const controller = new AbortController();
    activeRequest = controller;

    try {
        const res = await fetch("/api/simulate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                model_id: document.getElementById("model-select").value,
                sample_size: Number(document.getElementById("sample-slider").value),
                threshold: Number(document.getElementById("threshold-slider").value) / 100
            }),
            signal: controller.signal
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok || data.status !== "success") {
            throw new Error(data.message || `Máy chủ trả về lỗi ${res.status}.`);
        }
        showError("");
        updateDashboard(data);
    } catch (err) {
        if (err.name === "AbortError") return;
        console.error("Lỗi khi nạp dữ liệu mô phỏng:", err);
        showError(`Không nạp được dữ liệu mô phỏng: ${err.message}`);
    } finally {
        if (activeRequest === controller) activeRequest = null;
    }
}

function updateDashboard(data) {
    // Cập nhật thẻ KPI
    document.getElementById("total-samples").textContent = data.total_samples;
    document.getElementById("correct-samples").textContent =
        `Đúng ${data.correct_samples}/${data.total_samples} mẫu so với nhãn thật`;
    document.getElementById("unique-devices").textContent = data.unique_devices;
    
    const lowConfidenceBadge = document.getElementById("low-confidence-alerts");
    lowConfidenceBadge.textContent = data.low_confidence_alerts;
    lowConfidenceBadge.style.color = data.low_confidence_alerts > 0 ? "#ef4444" : "#10b981";

    const latencyEl = document.getElementById("latency-val");
    latencyEl.textContent = `${data.avg_latency_us} µs`;
    
    const modeEl = document.getElementById("latency-mode");
    if (data.model_type === "edge") {
        modeEl.textContent = "⚡ Edge candidate · thời gian đo trên máy mô phỏng";
        latencyEl.style.color = "#10b981";
    } else {
        modeEl.textContent = "🌲 Server model · thời gian đo trên máy mô phỏng";
        latencyEl.style.color = "#3b82f6";
    }

    // Cập nhật biểu đồ Category
    const catLabels = Object.keys(data.category_counts);
    const catValues = Object.values(data.category_counts);
    categoryChart.data.labels = catLabels;
    categoryChart.data.datasets[0].data = catValues;
    categoryChart.update();

    // Cập nhật biểu đồ Traffic (8 mẫu đầu tiên)
    const topDevices = data.devices.slice(0, 8);
    trafficChart.data.labels = topDevices.map(d => d.device.substring(0, 14));
    trafficChart.data.datasets[0].data = topDevices.map(d => d.byte_rate);
    trafficChart.data.datasets[1].data = topDevices.map(d => d.pkt_rate);
    trafficChart.update();

    // Cập nhật Bảng danh mục
    currentDevicesData = data.devices;
    renderFilteredTable();
}

function renderTable(devices) {
    const tbody = document.getElementById("inventory-tbody");
    tbody.innerHTML = "";

    if (!devices || devices.length === 0) {
        tbody.innerHTML = `<tr><td colspan="9" class="text-center" style="padding: 24px; color: #9ca3af;">Không tìm thấy thiết bị nào phù hợp</td></tr>`;
        return;
    }

    devices.forEach((d) => {
        const tr = document.createElement("tr");

        let catClass = "cat-other";
        if (d.category === "Camera") catClass = "cat-camera";
        else if (d.category === "Smart Plug/Switch") catClass = "cat-plug";
        else if (d.category === "Sensor/Alarm") catClass = "cat-sensor";
        else if (d.category === "Audio/Media") catClass = "cat-audio";
        else if (d.category === "Non-IoT") catClass = "cat-non-iot";

        const resultBadge = d.is_correct
            ? `<span class="normal-badge">✓ Đúng</span>`
            : `<span class="low-confidence-badge">✗ Sai</span>`;
        const confidenceNote = d.is_low_confidence
            ? `<div class="confidence-note">⚠️ Confidence thấp</div>`
            : "";

        const confColor = d.confidence > 80 ? "#10b981" : (d.confidence > 60 ? "#f59e0b" : "#ef4444");

        tr.innerHTML = `
            <td style="color: #6b7280; font-weight: 600;">${d.id}</td>
            <td style="font-weight: 600;">${d.device}</td>
            <td>${d.actual}</td>
            <td><span class="category-tag ${catClass}">${d.category}</span></td>
            <td>
                <div class="confidence-bar">
                    <div class="confidence-fill" style="width: ${d.confidence}%; background: ${confColor};"></div>
                </div>
                <strong>${d.confidence}%</strong>${confidenceNote}
            </td>
            <td>${d.pkt_rate}</td>
            <td>${d.byte_rate.toLocaleString()} B/s</td>
            <td>
                <span style="font-size: 0.75rem; color: #9ca3af;">TCP: ${d.tcp_ratio}% | DNS: ${d.has_dns ? "Yes" : "No"}</span>
            </td>
            <td>${resultBadge}</td>
        `;
        tbody.appendChild(tr);
    });
}
