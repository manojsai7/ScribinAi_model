(() => {
  const micBtn = document.getElementById("mic-btn");
  const micLabel = document.getElementById("mic-btn-label");
  const micTimer = document.getElementById("mic-timer");
  const waveCanvas = document.getElementById("mic-wave");
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const dropTitle = document.getElementById("drop-title");
  const audioPreview = document.getElementById("audio-preview");
  const doctorSelect = document.getElementById("doctor-select");
  const promptInput = document.getElementById("prompt-input");
  const chkPost = document.getElementById("chk-postprocess");
  const chkDates = document.getElementById("chk-dates");
  const chkFallback = document.getElementById("chk-fallback");
  const runBtn = document.getElementById("run-btn");
  const runSpinner = document.getElementById("run-spinner");
  const runLabel = document.getElementById("run-label");
  const errBanner = document.getElementById("error-banner");

  const statusDevice = document.getElementById("status-device");
  const statusModels = document.getElementById("status-models");
  const telBackend = document.getElementById("tel-backend");
  const telSpeed = document.getElementById("tel-speed");
  const hdrName = document.getElementById("hdr-name");
  const hdrDate = document.getElementById("hdr-date");
  const hdrTag = document.getElementById("hdr-tag");
  const tabClean = document.getElementById("tab-clean");
  const tabRaw = document.getElementById("tab-raw");
  const tabSegs = document.getElementById("tab-segments");
  const copyBtn = document.getElementById("copy-btn");
  const downloadBtn = document.getElementById("download-btn");
  const statDuration = document.getElementById("stat-duration");
  const statLatency = document.getElementById("stat-latency");
  const statChunks = document.getElementById("stat-chunks");

  let selectedBlob = null;
  let selectedFilename = "recording.webm";
  let lastResult = null;
  let mediaRecorder = null;
  let audioChunks = [];
  let timerInterval = null;
  let recordStart = 0;
  let animId = null;
  let audioCtx = null;

  async function refreshHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      statusDevice.textContent = `Compute: ${data.device.toUpperCase()}`;
      statusDevice.className = `pill ${data.cuda_available ? "pill-ok" : "pill-warn"}`;

      if (data.doctors && data.doctors.length > 0) {
        doctorSelect.innerHTML = "";
        const labels = [];
        for (const doc of data.doctors) {
          const opt = document.createElement("option");
          opt.value = doc.doctor_id;
          opt.textContent = `${doc.doctor_id} (${doc.backends.join(", ")})`;
          doctorSelect.appendChild(opt);
          labels.push(`${doc.doctor_id}: ${doc.backends[0]}`);
        }
        statusModels.textContent = `Models: ${labels.join(" | ")}`;
        statusModels.className = "pill pill-ok";
      } else {
        statusModels.textContent = "Models: none downloaded locally (enable fallback or sync from S3)";
        statusModels.className = "pill pill-warn";
      }
    } catch (err) {
      statusDevice.textContent = "Server offline";
      statusDevice.className = "pill pill-warn";
    }
  }

  function setAudioSelection(blob, filename) {
    selectedBlob = blob;
    selectedFilename = filename;
    dropTitle.textContent = `Selected: ${filename} (${(blob.size / 1024).toFixed(1)} KB)`;
    audioPreview.src = URL.createObjectURL(blob);
    audioPreview.classList.remove("hidden");
    runBtn.disabled = false;
    errBanner.classList.add("hidden");
  }

  function drawIdleWave() {
    const ctx = waveCanvas.getContext("2d");
    ctx.clearRect(0, 0, waveCanvas.width, waveCanvas.height);
    ctx.strokeStyle = "#243356";
    ctx.beginPath();
    ctx.moveTo(0, waveCanvas.height / 2);
    ctx.lineTo(waveCanvas.width, waveCanvas.height / 2);
    ctx.stroke();
  }

  function startWaveform(stream) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const src = audioCtx.createMediaStreamSource(stream);
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 256;
    src.connect(analyser);
    const buf = new Uint8Array(analyser.frequencyBinCount);
    const ctx = waveCanvas.getContext("2d");

    function render() {
      animId = requestAnimationFrame(render);
      analyser.getByteTimeDomainData(buf);
      ctx.clearRect(0, 0, waveCanvas.width, waveCanvas.height);
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#14b8a6";
      ctx.beginPath();
      const slice = waveCanvas.width / buf.length;
      for (let i = 0; i < buf.length; i++) {
        const y = ((buf[i] / 128.0) * waveCanvas.height) / 2;
        if (i === 0) ctx.moveTo(0, y);
        else ctx.lineTo(i * slice, y);
      }
      ctx.stroke();
    }
    render();
  }

  micBtn.addEventListener("click", async () => {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioChunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) audioChunks.push(e.data); };
      mediaRecorder.onstop = () => {
        clearInterval(timerInterval);
        cancelAnimationFrame(animId);
        if (audioCtx) { audioCtx.close(); audioCtx = null; }
        stream.getTracks().forEach((t) => t.stop());
        drawIdleWave();
        micBtn.classList.remove("recording");
        micLabel.textContent = "Start Live Recording";
        const blob = new Blob(audioChunks, { type: mediaRecorder.mimeType || "audio/webm" });
        setAudioSelection(blob, `mic_${new Date().toISOString().slice(11, 19).replace(/:/g, "")}.webm`);
      };

      mediaRecorder.start();
      micBtn.classList.add("recording");
      micLabel.textContent = "Stop Recording";
      recordStart = Date.now();
      micTimer.textContent = "00:00";
      timerInterval = setInterval(() => {
        const sec = Math.floor((Date.now() - recordStart) / 1000);
        micTimer.textContent = `${String(Math.floor(sec / 60)).padStart(2, "0")}:${String(sec % 60).padStart(2, "0")}`;
      }, 250);
      startWaveform(stream);
    } catch (err) {
      errBanner.textContent = `Microphone unavailable: ${err.message}`;
      errBanner.classList.remove("hidden");
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) setAudioSelection(fileInput.files[0], fileInput.files[0].name);
  });
  dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("dragover"); });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) setAudioSelection(e.dataTransfer.files[0], e.dataTransfer.files[0].name);
  });

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.tab;
      tabClean.classList.toggle("hidden", target !== "clean");
      tabRaw.classList.toggle("hidden", target !== "raw");
      tabSegs.classList.toggle("hidden", target !== "segments");
    });
  });

  runBtn.addEventListener("click", async () => {
    if (!selectedBlob) return;
    errBanner.classList.add("hidden");
    runBtn.disabled = true;
    runSpinner.classList.remove("hidden");
    runLabel.textContent = "Transcribing...";

    const form = new FormData();
    form.append("file", selectedBlob, selectedFilename);
    form.append("doctor_id", doctorSelect.value);
    form.append("apply_postprocess", chkPost.checked);
    form.append("rewrite_commands", chkPost.checked);
    form.append("normalize_dates", chkDates.checked);
    form.append("initial_prompt", promptInput.value.trim());
    form.append("allow_base_fallback", chkFallback.checked);

    try {
      const res = await fetch("/api/transcribe", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Transcription failed");

      lastResult = data;
      tabClean.classList.remove("empty-state");
      tabClean.textContent = data.clean_text || "(empty transcript)";
      tabRaw.textContent = data.raw_text || "(empty transcript)";

      hdrName.textContent = data.header?.patient_name || "--";
      hdrDate.textContent = data.header?.visit_date || "--";
      hdrTag.textContent = data.header?.visit_tag || "--";

      telBackend.textContent = `${data.backend} (${data.compute_type})`;
      telBackend.className = "pill pill-ok";
      telSpeed.textContent = `${data.processing_sec}s (${data.realtime_factor}x RTF)`;
      telSpeed.className = "pill pill-ok";

      statDuration.textContent = `Audio: ${data.audio_duration_sec}s`;
      statLatency.textContent = `Inference: ${data.processing_sec}s`;
      statChunks.textContent = `Chunks: ${data.num_chunks}`;

      tabSegs.innerHTML = "";
      for (const seg of data.segments || []) {
        const row = document.createElement("div");
        row.className = "seg-row";
        const ts = document.createElement("span");
        ts.className = "seg-time";
        ts.textContent = `${seg.start_sec.toFixed(1)}s - ${seg.end_sec.toFixed(1)}s`;
        const txt = document.createElement("span");
        txt.textContent = seg.clean;
        row.appendChild(ts);
        row.appendChild(txt);
        tabSegs.appendChild(row);
      }

      copyBtn.disabled = false;
      downloadBtn.disabled = false;
    } catch (err) {
      errBanner.textContent = err.message;
      errBanner.classList.remove("hidden");
    } finally {
      runBtn.disabled = false;
      runSpinner.classList.add("hidden");
      runLabel.textContent = "Transcribe Clinical Note";
    }
  });

  copyBtn.addEventListener("click", async () => {
    if (!lastResult) return;
    await navigator.clipboard.writeText(lastResult.clean_text);
    const old = copyBtn.textContent;
    copyBtn.textContent = "Copied!";
    setTimeout(() => { copyBtn.textContent = old; }, 1400);
  });

  downloadBtn.addEventListener("click", () => {
    if (!lastResult) return;
    const blob = new Blob([lastResult.clean_text + "\n"], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${lastResult.doctor_id}_transcript.txt`;
    a.click();
  });

  drawIdleWave();
  refreshHealth();
})();
