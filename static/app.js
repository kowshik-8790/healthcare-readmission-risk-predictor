async function loadHistory() {
  const res = await fetch("/api/predictions");
  if (!res.ok) return;
  const rows = await res.json();
  const container = document.getElementById("history-list");
  container.innerHTML = rows.length
    ? rows.slice(0, 6).map(r => `<div class="history-item"><span>${r.patient_name} (${r.primary_diagnosis})</span><strong>${(r.risk_probability * 100).toFixed(1)}% (${r.risk_tier})</strong></div>`).join("")
    : "<p>No predictions logged yet.</p>";
}

document.getElementById("predict-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const formData = new FormData(e.target);
  const payload = Object.fromEntries(formData.entries());
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  const box = document.getElementById("result-box");
  if (!res.ok) {
    box.className = "result-box";
    box.textContent = data.error || "Prediction failed";
    return;
  }
  box.className = "result-box";
  box.innerHTML = `<strong>${data.patient_name}</strong>: ${data.risk_percentage}% readmission probability (<strong>${data.risk_tier} Risk</strong>)`;
  await loadHistory();
});

loadHistory();
