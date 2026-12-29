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
  const runBtn = document.getElementById("run-btn");
  const runSpinner = document.getElementById("run-spinner");
  const runLabel = document.getElementById("run-label");

  const templateSelect = document.getElementById("template-select");
  const templateFileInput = document.getElementById("template-file-input");
  const SMART_REVIEW_MODEL = "us.anthropic.claude-sonnet-5-5";
  const STRUCTURER_MODEL = "us.anthropic.claude-haiku-5-5";
  function getSelectedBedrockModel() {
    return SMART_REVIEW_MODEL;
  }
  const metaName = document.getElementById("meta-name");
  const metaRecord = document.getElementById("meta-record");
  const metaDob = document.getElementById("meta-dob");
  const metaDoi = document.getElementById("meta-doi");
  const metaVisitDate = document.getElementById("meta-visit-date");
  const priorFileInput = document.getElementById("prior-file-input");
  const priorStatus = document.getElementById("prior-status");
  const chkTplDefaults = document.getElementById("chk-tpl-defaults");
  const genBtn = document.getElementById("gen-btn");
  const genSpinner = document.getElementById("gen-spinner");
  const genLabel = document.getElementById("gen-label");
  const errBanner = document.getElementById("error-banner");

  const statusDevice = document.getElementById("status-device");
  const statusModels = document.getElementById("status-models");
  const statusLexicon = document.getElementById("status-lexicon");
  const telBackend = document.getElementById("tel-backend");
  const telSpeed = document.getElementById("tel-speed");
  const telValidation = document.getElementById("tel-validation");
  const hdrName = document.getElementById("hdr-name");
  const hdrDate = document.getElementById("hdr-date");
  const hdrTag = document.getElementById("hdr-tag");

  const tabClean = document.getElementById("tab-clean");
  const tabStructured = document.getElementById("tab-structured");
  const tabAudit = document.getElementById("tab-audit");
  const tabRaw = document.getElementById("tab-raw");
  const tabSegs = document.getElementById("tab-segments");
  const repairPanel = document.getElementById("repair-panel");
  const repairSummary = document.getElementById("repair-summary");
  const repairList = document.getElementById("repair-list");
  const repairHistory = document.getElementById("repair-history");
  const repairApplyAllBtn = document.getElementById("repair-apply-all-btn");
  const repairCloseBtn = document.getElementById("repair-close-btn");
  const copyBtn = document.getElementById("copy-btn");
  const downloadBtn = document.getElementById("download-btn");
  const downloadDocxBtn = document.getElementById("download-docx-btn");
  const clearPhiBtn = document.getElementById("clear-phi-btn");

  const statDuration = document.getElementById("stat-duration");
  const statLatency = document.getElementById("stat-latency");
  const statChunks = document.getElementById("stat-chunks");
  const statCost = document.getElementById("stat-cost");
  const statRetention = document.getElementById("stat-retention");

  let selectedBlob = null;
  let selectedFilename = "recording.webm";
  let lastResult = null;
  let lastGenerated = null;
  let pendingRepairs = [];
  let acceptedReviews = [];
  let reviewRunHistory = [];
  let mediaRecorder = null;
  let audioChunks = [];
  let timerInterval = null;
  let recordStart = 0;
  let animId = null;
  let audioCtx = null;

  function activateTab(target) {
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === target));
    tabClean.classList.toggle("hidden", target !== "clean");
    tabStructured.classList.toggle("hidden", target !== "structured");
    tabAudit.classList.toggle("hidden", target !== "audit");
    tabRaw.classList.toggle("hidden", target !== "raw");
    tabSegs.classList.toggle("hidden", target !== "segments");
  }

  async function refreshHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      statusDevice.textContent = `Compute: ${data.device.toUpperCase()}`;
      statusDevice.className = `pill ${data.cuda_available ? "pill-ok" : "pill-warn"}`;

      const uiDocs = (data.ui_doctors && data.ui_doctors.length > 0) ? data.ui_doctors : (data.doctors || []);
      if (uiDocs.length > 0) {
        const prevDoc = doctorSelect.value;
        doctorSelect.innerHTML = "";
        const labels = [];
        for (const doc of uiDocs) {
          const opt = document.createElement("option");
          opt.value = doc.doctor_id;
          opt.textContent = doc.display_name || doc.doctor_id;
          doctorSelect.appendChild(opt);
          labels.push(doc.base_doctor_id || doc.doctor_id);
        }
        if (prevDoc && Array.from(doctorSelect.options).some((o) => o.value === prevDoc)) {
          doctorSelect.value = prevDoc;
        } else if (data.default_doctor && Array.from(doctorSelect.options).some((o) => o.value === data.default_doctor)) {
          doctorSelect.value = data.default_doctor;
        }
        statusModels.textContent = `Models: ${labels.join(", ")}`;
        statusModels.className = "pill pill-ok";
      } else {
        statusModels.textContent = "Models: none downloaded locally";
        statusModels.className = "pill pill-warn";
      }

      if (data.lexicon_loaded) {
        statusLexicon.textContent = `Lexicon: ${data.lexicon_terms} terms`;
        statusLexicon.className = "pill pill-ok";
      } else {
        statusLexicon.textContent = "Lexicon: missing";
        statusLexicon.className = "pill pill-warn";
      }

      if (Array.isArray(data.templates) && data.templates.length > 0) {
        const prevTpl = templateSelect.value;
        templateSelect.innerHTML = "";
        const groups = {
          new_patient: { label: "New Patient Evaluation", items: [] },
          followup: { label: "Follow-Up", items: [] },
          cost_letter: { label: "Cost Letters", items: [] },
        };
        const categorizeTemplate = (tpl) => {
          const hay = `${tpl.template_id || ""} ${tpl.display_name || ""} ${tpl.title || ""}`.toLowerCase();
          const secs = Array.isArray(tpl.sections) ? tpl.sections : [];
          if (
            tpl.kind === "cost_letter" ||
            /cost|future[\s_-]*treatment|letter/.test(hay) ||
            secs.includes("salutation") ||
            secs.includes("recommendation_and_cost") ||
            secs.includes("below_is_your_estimated_future_treatment")
          ) {
            return "cost_letter";
          }
          if (/new[\s_-]*patient|patient\s+evaluation|initial[\s_-]*eval|consult/.test(hay)) {
            return "new_patient";
          }
          return "followup";
        };
        for (const tpl of data.templates) {
          if (!tpl.available) continue;
          groups[categorizeTemplate(tpl)].items.push(tpl);
        }
        for (const key of ["new_patient", "followup", "cost_letter"]) {
          const grp = groups[key];
          if (grp.items.length === 0) continue;
          const og = document.createElement("optgroup");
          og.label = grp.label;
          for (const tpl of grp.items) {
            const opt = document.createElement("option");
            opt.value = tpl.template_id;
            const secTag = tpl.dynamic ? ` [${(tpl.sections || []).length} fields]` : "";
            opt.textContent = `${tpl.display_name}${secTag}`;
            og.appendChild(opt);
          }
          templateSelect.appendChild(og);
        }
        if (prevTpl && Array.from(templateSelect.options).some((o) => o.value === prevTpl)) {
          templateSelect.value = prevTpl;
        }
      }

      const ttlMin = data.artifact_ttl_minutes || 60;
      priorStatus.textContent = `${data.prior_docs_count || 0} prior note(s) indexed`;
      if (statRetention) {
        statRetention.textContent = `Temp audio deleted immediately · Auto-purge: ${ttlMin}m`;
      }
    } catch (err) {
      statusDevice.textContent = "Server offline";
      statusDevice.className = "pill pill-warn";
    }
  }

  function parseAudioFilenameMeta(filename) {
    if (!filename) return {};
    const base = filename.replace(/\\/g, "/").split("/").pop().replace(/\.[A-Za-z0-9]{2,5}$/, "").trim();
    if (!base.includes("_")) return {};
    const nullTokens = new Set(["", "null", "none", "n/a", "na", "unknown"]);
    const chunks = base.split("__");
    const parts = chunks[0].split("_");
    const tail = chunks.slice(1).join(" ");
    if (parts.length < 3 || !/^[A-Z]{2,5}-\d{3,6}$/i.test(parts[0].trim())) return {};

    const cleanSlot = (i) => {
      if (i >= parts.length) return "";
      const v = parts[i].trim();
      return nullTokens.has(v.toLowerCase()) ? "" : v;
    };
    const normDate = (raw) => {
      const m = raw.match(/^(\d{1,2})[-/](\d{1,2})[-/](\d{2,4})$/);
      if (!m) return "";
      let [, mm, dd, yy] = m;
      if (yy.length === 2) yy = (parseInt(yy, 10) >= 50 ? "19" : "20") + yy;
      return `${mm.padStart(2, "0")}/${dd.padStart(2, "0")}/${yy}`;
    };
    const titleCaseName = (raw) =>
      raw
        .trim()
        .split(/[\s\-]+/)
        .filter(Boolean)
        .map((p) => p.split("'").map((s) => (s ? s[0].toUpperCase() + s.slice(1).toLowerCase() : "")).join("'"))
        .join(" ");

    const out = {};
    const rawName = cleanSlot(1);
    if (rawName && /[A-Za-z]/.test(rawName) && !/\d/.test(rawName)) out.patient_name = titleCaseName(rawName);
    const rawRec = cleanSlot(2);
    if (rawRec && /^[A-Za-z0-9\-]{3,20}$/.test(rawRec) && /\d/.test(rawRec)) out.record_number = rawRec;
    // Slots 3 (sex), 4 (age), 7 (prior date), 8 (site code) intentionally excluded
    const dob = normDate(cleanSlot(5));
    if (dob) out.dob = dob;
    const doi = normDate(cleanSlot(6));
    if (doi) out.doi = doi;
    const tsMatch = tail.match(/(?<!\d)(\d{4})-(\d{2})-(\d{2})T\d{6}Z?(?![A-Za-z0-9])/i) || base.match(/(?<!\d)(\d{4})-(\d{2})-(\d{2})T\d{6}Z?(?![A-Za-z0-9])/i);
    if (tsMatch) out.visit_date = `${tsMatch[2]}/${tsMatch[3]}/${tsMatch[1]}`;
    return out;
  }

  function applyFilenameMetaToInputs(meta, { resetFirst = false } = {}) {
    if (resetFirst) {
      metaName.value = "";
      metaRecord.value = "";
      metaDob.value = "";
      metaDoi.value = "";
      if (metaVisitDate) metaVisitDate.value = "";
    }
    if (meta.patient_name && (resetFirst || !metaName.value.trim())) metaName.value = meta.patient_name;
    if (meta.record_number && (resetFirst || !metaRecord.value.trim())) metaRecord.value = meta.record_number;
    if (meta.dob && (resetFirst || !metaDob.value.trim())) metaDob.value = meta.dob;
    if (meta.doi && (resetFirst || !metaDoi.value.trim())) metaDoi.value = meta.doi;
    if (metaVisitDate && meta.visit_date && (resetFirst || !metaVisitDate.value.trim())) {
      metaVisitDate.value = meta.visit_date;
    }
  }

  function setAudioSelection(blob, filename) {
    selectedBlob = blob;
    selectedFilename = filename;
    dropTitle.textContent = `Selected: ${filename} (${(blob.size / 1024).toFixed(1)} KB)`;
    audioPreview.src = URL.createObjectURL(blob);
    audioPreview.classList.remove("hidden");
    // Reset prior patient metadata on new upload to prevent cross-file PHI leakage; keep #doctor-select unchanged
    const fnMeta = parseAudioFilenameMeta(filename);
    applyFilenameMetaToInputs(fnMeta, { resetFirst: true });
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

  if (templateFileInput) {
    templateFileInput.addEventListener("change", async () => {
      if (templateFileInput.files.length === 0) return;
      const form = new FormData();
      form.append("file", templateFileInput.files[0]);
      try {
        const res = await fetch("/api/templates/upload", { method: "POST", body: form });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Template upload failed");
        await refreshHealth();
        if (data.template_id) templateSelect.value = data.template_id;
        errBanner.classList.add("hidden");
      } catch (err) {
        errBanner.textContent = err.message;
        errBanner.classList.remove("hidden");
      }
    });
  }

  priorFileInput.addEventListener("change", async () => {
    if (priorFileInput.files.length === 0) return;
    const form = new FormData();
    form.append("file", priorFileInput.files[0]);
    try {
      const res = await fetch("/api/prior-docs/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Prior doc upload failed");
      priorStatus.textContent = `${data.total_prior_docs} indexed (last: ${data.doc.doc_id})`;
    } catch (err) {
      errBanner.textContent = err.message;
      errBanner.classList.remove("hidden");
    }
  });

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });

  function getCleanTranscriptText() {
    if (!tabClean) return "";
    return (tabClean.innerText || tabClean.textContent || "").replace(/\r\n?/g, "\n");
  }

  function renderAuditPanel(asrData, genData) {
    tabAudit.innerHTML = "";
    const addRow = (badgeCls, label, text) => {
      const row = document.createElement("div");
      row.className = "seg-row";
      const left = document.createElement("span");
      left.innerHTML = `<span class="audit-badge ${badgeCls}">${label}</span>`;
      const right = document.createElement("span");
      right.textContent = text;
      row.appendChild(left);
      row.appendChild(right);
      tabAudit.appendChild(row);
    };

    if (asrData && Array.isArray(asrData.audit_log)) {
      for (const a of asrData.audit_log) {
        const cls = a.action === "dropped" ? "badge-drop" : (a.action === "flagged" ? "badge-flag" : "badge-dictated");
        addRow(cls, `${a.stage}:${a.action}`, `${a.reason} | "${a.original}"${a.replacement ? ` -> "${a.replacement}"` : ""}`);
      }
    }

    for (const ar of acceptedReviews) {
      const pct = ar.confidence != null ? ` (${Math.round(ar.confidence * 100)}%)` : "";
      const cat = ar.category ? `[${ar.category}] ` : "";
      addRow(
        "badge-dictated",
        ar.auto_applied ? "smart_review:auto_applied" : "smart_review:accepted",
        `${cat}"${ar.original}" -> "${ar.replacement}"${pct}${ar.rationale ? ` | ${ar.rationale}` : ""}`,
      );
    }

    if (genData) {
      const val = genData.validation || {};
      const st = genData.structured || {};
      if (genData.bedrock_fallback_used || st.bedrock_error) {
        addRow("badge-drop", "stage6:fallback", `Bedrock fallback used: ${genData.bedrock_error || st.bedrock_error}`);
      }
      addRow(val.status === "PASS" ? "badge-dictated" : "badge-flag", `stage7:${val.status || "PASS"}`, `Sentence coverage: ${val.sentence_coverage_pct || 100}% | Checked clinical values: ${val.checked_values || 0}`);
      for (const cr of st.contextual_repairs || []) {
        addRow("badge-dictated", "stage6:repair", `${cr.original || ""} -> ${cr.repaired || ""} (${cr.reason || "low_conf_asr"})`);
      }
      for (const iss of val.issues || []) {
        addRow("badge-flag", `review:${iss.code}`, `${iss.field}: ${iss.message}`);
      }
      for (const [k, pv] of Object.entries(st.provenance || {})) {
        const cls = pv === "PRIOR_DOC" ? "badge-prior" : (pv === "TEMPLATE_DEFAULT" ? "badge-default" : "badge-dictated");
        addRow(cls, pv, `Section '${k}'`);
      }
      for (const [rk, rpv] of Object.entries(st.ros_provenance || {})) {
        const cls = rpv === "TEMPLATE_DEFAULT" ? "badge-default" : "badge-dictated";
        addRow(cls, rpv, `ROS '${rk}'`);
      }
    }

    if (!tabAudit.children.length) {
      tabAudit.textContent = "No flags, replacements, or provenance records yet.";
    }
  }

  runBtn.addEventListener("click", async () => {
    if (!selectedBlob) return;
    errBanner.classList.add("hidden");
    runBtn.disabled = true;
    runSpinner.classList.remove("hidden");
    runLabel.textContent = "Transcribing...";

    const form = new FormData();
    form.append("file", selectedBlob, selectedFilename);
    form.append("doctor_id", doctorSelect.value);
    form.append("apply_postprocess", "true");
    form.append("rewrite_commands", "true");
    form.append("normalize_dates", "true");
    form.append("apply_lexicon", "true");
    form.append("allow_base_fallback", "false");
    form.append("run_smart_review", "true");
    form.append("patient_meta", JSON.stringify(collectPatientMeta()));

    try {
      const submitRes = await fetch("/v1/jobs", { method: "POST", body: form });
      const submitData = await submitRes.json();
      if (!submitRes.ok) throw new Error(submitData.detail || "Job submission failed");

      const jobId = submitData.job_id;
      const laneLabel = submitData.lane ? `${submitData.lane} lane` : "queue";
      const updateStatusLabel = (st) => {
        if (!st) return;
        if (st.status === "queued") {
          const pos = st.queue_position ? `#${st.queue_position} in ` : "";
          runLabel.textContent = `Queued (${pos}${laneLabel})...`;
        } else if (st.status === "transcribing") {
          runLabel.textContent = "Transcribing...";
        } else if (st.status === "reviewing") {
          runLabel.textContent = "Reviewing transcript...";
        } else if (st.status === "structuring") {
          runLabel.textContent = "Formatting template...";
        }
      };
      updateStatusLabel(submitData);

      const waitForTerminal = () =>
        new Promise((resolve, reject) => {
          let settled = false;
          let pollTimer = null;
          let es = null;

          const finish = (err, val) => {
            if (settled) return;
            settled = true;
            if (pollTimer) clearInterval(pollTimer);
            if (es) es.close();
            if (err) reject(err);
            else resolve(val);
          };

          const startPolling = () => {
            if (pollTimer || settled) return;
            pollTimer = setInterval(async () => {
              try {
                const stRes = await fetch(submitData.status_url || `/v1/jobs/${jobId}`);
                const stData = await stRes.json();
                if (!stRes.ok) {
                  finish(new Error(stData.detail || "Failed to fetch job status"));
                  return;
                }
                updateStatusLabel(stData);
                if (stData.status === "done") finish(null, stData);
                else if (stData.status === "failed") finish(new Error(stData.error || "Transcription failed"));
                else if (stData.status === "cancelled") finish(new Error("Transcription job was cancelled"));
              } catch (pollErr) {
                finish(pollErr);
              }
            }, 1500);
          };

          if (typeof EventSource === "function" && submitData.events_url) {
            try {
              es = new EventSource(submitData.events_url);
              es.addEventListener("status", (evt) => {
                try {
                  const stData = JSON.parse(evt.data);
                  updateStatusLabel(stData);
                  if (stData.status === "done") finish(null, stData);
                  else if (stData.status === "failed") finish(new Error(stData.error || "Transcription failed"));
                  else if (stData.status === "cancelled") finish(new Error("Transcription job was cancelled"));
                } catch (_) {
                  // Ignore malformed keepalive/event frame
                }
              });
              es.onerror = () => {
                if (es) { es.close(); es = null; }
                startPolling();
              };
            } catch (_) {
              startPolling();
            }
          } else {
            startPolling();
          }
        });

      await waitForTerminal();
      const res = await fetch(submitData.result_url || `/v1/jobs/${jobId}/result`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Transcription failed");

      lastResult = data;
      lastGenerated = null;
      tabClean.classList.remove("empty-state");
      tabClean.textContent = data.clean_text || "(empty transcript)";
      tabRaw.textContent = data.raw_text || "(empty transcript)";

      // Keep clean transcript verbatim as transcribed; backfill only empty metadata inputs from filename_meta
      if (data.filename_meta) {
        applyFilenameMetaToInputs(data.filename_meta, { resetFirst: false });
      }
      hdrName.textContent = metaName.value.trim() || data.header?.patient_name || "--";
      hdrDate.textContent = (metaVisitDate && metaVisitDate.value.trim()) || data.header?.visit_date || "--";
      hdrTag.textContent = data.header?.visit_tag || "--";

      telBackend.textContent = `${data.backend} (${data.compute_type})${data.backend === "ct2_base" ? " — BASE FALLBACK" : ""}`;
      telBackend.className = data.backend === "ct2_base" ? "pill pill-warn" : "pill pill-ok";
      telSpeed.textContent = `${data.processing_sec}s (${data.realtime_factor}x RTF)`;
      telSpeed.className = "pill pill-ok";

      const nFlags = (data.review_flags || []).length;
      telValidation.textContent = nFlags ? `ASR Flags: ${nFlags}` : "ASR: Clean";
      telValidation.className = `pill ${nFlags ? "pill-warn" : "pill-ok"}`;

      statDuration.textContent = `Audio: ${data.audio_duration_sec}s`;
      statLatency.textContent = `Inference: ${data.processing_sec}s`;
      statChunks.textContent = `Chunks: ${data.num_chunks}`;

      tabSegs.innerHTML = "";
      for (const seg of data.segments || []) {
        const row = document.createElement("div");
        row.className = "seg-row";
        const ts = document.createElement("span");
        ts.className = "seg-time";
        const confStr = seg.avg_word_conf != null ? ` (${Math.round(seg.avg_word_conf * 100)}%)` : "";
        ts.textContent = `${Number(seg.start_sec ?? 0).toFixed(1)}s - ${Number(seg.end_sec ?? 0).toFixed(1)}s${confStr}`;
        const txt = document.createElement("span");
        txt.textContent = seg.clean;
        row.appendChild(ts);
        row.appendChild(txt);
        tabSegs.appendChild(row);
      }

      acceptedReviews = [];
      if (data.smart_review) {
        const sr = data.smart_review;
        if (sr.mode === "apply_patches" && sr.repaired_text) {
          tabClean.textContent = sr.repaired_text;
          lastResult.clean_text = sr.repaired_text;
        }
        const autoApplied = Array.isArray(sr.applied_repairs) ? sr.applied_repairs : [];
        for (const ar of autoApplied) {
          acceptedReviews.push({
            original: ar.original,
            replacement: ar.replacement || ar.proposed_term || ar.corrected || "",
            confidence: ar.confidence,
            category: ar.category || "context_patch",
            rationale: ar.rationale || ar.reason || "",
            auto_applied: true,
          });
        }
        if (statCost) {
          const u = sr.usage || {};
          if (u.estimated_cost_usd != null) {
            statCost.textContent = `Bedrock: $${Number(u.estimated_cost_usd).toFixed(5)} (${u.latency_sec || 0}s)`;
          } else if (sr.model_id) {
            statCost.textContent = `Engine: ${sr.model_id}`;
          }
        }
        renderRepairPanel(sr, "Smart Review (Auto)");
      } else if (data.smart_review_error) {
        if (repairPanel) repairPanel.classList.add("hidden");
        if (repairList) repairList.innerHTML = "";
        pendingRepairs = [];
        errBanner.textContent = `Smart Review unavailable (transcript preserved): ${data.smart_review_error}`;
        errBanner.classList.remove("hidden");
      } else {
        if (repairPanel) repairPanel.classList.add("hidden");
        if (repairList) repairList.innerHTML = "";
        pendingRepairs = [];
      }
      renderAuditPanel(data, null);
      copyBtn.disabled = false;
      downloadBtn.disabled = false;
      genBtn.disabled = false;
      downloadDocxBtn.disabled = true;
      activateTab("clean");
    } catch (err) {
      errBanner.textContent = err.message;
      errBanner.classList.remove("hidden");
    } finally {
      runBtn.disabled = false;
      runSpinner.classList.add("hidden");
      runLabel.textContent = "1. Transcribe Clinical Audio";
    }
  });

  genBtn.addEventListener("click", async () => {
    const transcriptText = getCleanTranscriptText().trim();
    if (!transcriptText) return;
    errBanner.classList.add("hidden");
    genBtn.disabled = true;
    genSpinner.classList.remove("hidden");
    genLabel.textContent = "Structuring & Validating...";

    const patientMeta = collectPatientMeta();

    try {
      const res = await fetch("/api/generate-document", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          transcript: transcriptText,
          template_id: templateSelect.value,
          doctor_id: doctorSelect.value,
          patient_meta: patientMeta,
          explicit_prior_doc_id: metaRecord.value.trim() || null,
          apply_template_defaults: chkTplDefaults.checked,
          bedrock_model_id: STRUCTURER_MODEL,
          use_bedrock: true,
          asr_review_flags: lastResult?.review_flags || [],
          low_conf_spans: lastResult?.low_conf_spans || [],
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Document generation failed");

      lastGenerated = data;
      tabStructured.textContent = data.rendered_txt || "";
      hdrName.textContent = data.structured?.header?.patient_name || hdrName.textContent;
      hdrDate.textContent = data.structured?.header?.visit_date || hdrDate.textContent;
      hdrTag.textContent = data.structured?.title || templateSelect.value;

      const asrFlagsCount = (lastResult?.review_flags || []).length;
      const valStatus = data.validation?.status || "PASS";
      const cov = data.validation?.sentence_coverage_pct ?? 100;
      const asrTag = asrFlagsCount ? ` · ASR Flags: ${asrFlagsCount}` : "";
      telValidation.textContent = `Validation: ${valStatus} (${cov}%)${asrTag}`;
      telValidation.className = `pill ${valStatus === "PASS" && !asrFlagsCount ? "pill-ok" : "pill-warn"}`;

      if (data.bedrock_fallback_used || data.structured?.bedrock_error) {
        const msg = data.bedrock_error || data.structured?.bedrock_error;
        errBanner.textContent = `Warning: Bedrock fell back to offline rule-based structuring (${msg}). Review sections carefully.`;
        errBanner.classList.remove("hidden");
      }

      const usage = data.structured?.usage || {};
      statCost.textContent = usage.estimated_cost_usd != null
        ? `Bedrock: $${usage.estimated_cost_usd.toFixed(5)} (${usage.latency_sec || 0}s)`
        : `Engine: ${data.structured?.model_id || "offline"}`;

      renderAuditPanel(lastResult, data);
      copyBtn.disabled = false;
      downloadBtn.disabled = false;
      downloadDocxBtn.disabled = false;
      activateTab("structured");
    } catch (err) {
      errBanner.textContent = err.message;
      errBanner.classList.remove("hidden");
    } finally {
      genBtn.disabled = false;
      genSpinner.classList.add("hidden");
      genLabel.textContent = "2. Fit Into Template & Generate .docx";
    }
  });

  function escapeRegex(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function buildRepairRegex(original) {
    const trimmed = String(original || "").trim();
    if (!trimmed) return null;
    const leftBound = /^\w/.test(trimmed) ? "(?<!\\w)" : "";
    const rightBound = /\w$/.test(trimmed) ? "(?!\\w)" : "";
    const pattern = trimmed.split(/\s+/).map(escapeRegex).join("\\s+");
    return new RegExp(`${leftBound}${pattern}${rightBound}`, "gi");
  }

  function preserveMatchCase(matched, orig, rep) {
    if (!matched || !orig || !rep) return rep;
    const origFirstLower = /^[a-z]/.test(orig);
    const repFirstLower = /^[a-z]/.test(rep);
    const matchedFirstUpper = /^[A-Z]/.test(matched);
    const matchedAllUpper = matched === matched.toUpperCase() && /[A-Z]/.test(matched);
    if (origFirstLower && repFirstLower && matchedFirstUpper && !matchedAllUpper) {
      return rep[0].toUpperCase() + rep.slice(1);
    }
    return rep;
  }

  function applyRepairToTranscript(original, replacement) {
    const orig = String(original || "").trim();
    const rep = String(replacement || "").trim();
    if (!orig || !rep || !tabClean) return false;
    const cur = getCleanTranscriptText();
    const rx = buildRepairRegex(orig);
    if (!rx || !rx.test(cur)) return false;
    rx.lastIndex = 0;
    const updated = cur.replace(rx, (matched) => preserveMatchCase(matched, orig, rep));
    tabClean.classList.remove("empty-state");
    tabClean.textContent = updated;
    if (lastResult) lastResult.clean_text = updated;
    return true;
  }

  function renderRepairPanel(data, titleLabel = "Term Review") {
    const isAutoApplied = data.mode === "apply_patches";
    const autoApplied = isAutoApplied && Array.isArray(data.applied_repairs) ? data.applied_repairs : [];
    pendingRepairs = isAutoApplied
      ? []
      : (Array.isArray(data.suggestions) ? data.suggestions.map((s) => ({ ...s, _done: false })) : []);
    const abstained = Array.isArray(data.abstained_reviews) ? data.abstained_reviews : [];
    const rejected = Array.isArray(data.rejected_repairs) ? data.rejected_repairs : [];
    const modelLabel = data.model_id || getSelectedBedrockModel();
    const minConfPct = Math.round(((data.min_confidence != null ? data.min_confidence : 0.70)) * 100);
    const patchCount = isAutoApplied ? autoApplied.length : pendingRepairs.length;
    const patchWord = isAutoApplied ? "auto-applied" : "patch(es)";

    repairList.innerHTML = "";
    const u = data.usage || {};
    const tempTag = (u.temperature !== undefined && u.temperature !== null) ? ` · temp ${u.temperature}` : "";
    const latTag = (u.latency_sec != null) ? ` · ${Number(u.latency_sec).toFixed(2)}s` : "";
    const tokTag = (u.input_tokens || u.output_tokens)
      ? ` · ${u.input_tokens || 0} in / ${u.output_tokens || 0} out`
      : "";
    const costTag = (u.estimated_cost_usd != null) ? ` · $${Number(u.estimated_cost_usd).toFixed(4)}` : "";
    repairSummary.textContent = `${titleLabel} (${modelLabel}${tempTag} · min conf ${minConfPct}%): ${patchCount} ${patchWord} · ${abstained.length} abstained · ${rejected.length} blocked${latTag}${tokTag}${costTag}`;
    if (repairHistory) {
      reviewRunHistory.unshift({
        model: modelLabel,
        temp: u.temperature !== undefined && u.temperature !== null ? String(u.temperature) : "--",
        patches: patchCount,
        abstained: abstained.length,
        blocked: rejected.length,
        latency: u.latency_sec != null ? `${Number(u.latency_sec).toFixed(2)}s` : "--",
        tokens: (u.input_tokens || u.output_tokens) ? `${u.input_tokens || 0}/${u.output_tokens || 0}` : "--",
        cost: u.estimated_cost_usd != null ? `$${Number(u.estimated_cost_usd).toFixed(4)}` : "--",
      });
      if (reviewRunHistory.length > 6) reviewRunHistory.pop();
      repairHistory.innerHTML = "";
      if (reviewRunHistory.length >= 1) {
        const hdr = document.createElement("div");
        hdr.style.fontWeight = "600";
        hdr.style.marginBottom = "4px";
        hdr.textContent = "Model Comparison History (this session)";
        repairHistory.appendChild(hdr);
        const tbl = document.createElement("table");
        tbl.style.width = "100%";
        tbl.style.borderCollapse = "collapse";
        tbl.style.fontFamily = "monospace";
        const thead = document.createElement("tr");
        ["Model", "Temp", "Patches", "Abst", "Blk", "Latency", "In/Out", "Est. Cost"].forEach((col) => {
          const th = document.createElement("th");
          th.style.textAlign = "left";
          th.style.padding = "2px 6px 2px 0";
          th.textContent = col;
          thead.appendChild(th);
        });
        tbl.appendChild(thead);
        for (const r of reviewRunHistory) {
          const tr = document.createElement("tr");
          [r.model, r.temp, r.patches, r.abstained, r.blocked, r.latency, r.tokens, r.cost].forEach((val) => {
            const td = document.createElement("td");
            td.style.padding = "2px 6px 2px 0";
            td.textContent = String(val);
            tr.appendChild(td);
          });
          tbl.appendChild(tr);
        }
        repairHistory.appendChild(tbl);
        repairHistory.classList.remove("hidden");
      }
    }
    repairApplyAllBtn.classList.toggle("hidden", isAutoApplied || pendingRepairs.length < 2);

    if (data.model_id === "blocked_residual_phi") {
      const cats = Array.isArray(data.phi_residual_categories) && data.phi_residual_categories.length
        ? ` (${data.phi_residual_categories.join(", ")})`
        : "";
      const note = document.createElement("div");
      note.className = "repair-note";
      note.style.color = "#f59e0b";
      note.textContent = `Smart Review blocked for safety: residual PHI detected${cats}. Transcript left unchanged — verify manually before structuring.`;
      repairList.appendChild(note);
    } else if (isAutoApplied) {
      if (autoApplied.length === 0) {
        const note = document.createElement("div");
        note.className = "repair-note";
        note.textContent = "No high-confidence substitutions needed. Transcript left unchanged for safety.";
        repairList.appendChild(note);
      } else {
        autoApplied.forEach((s) => {
          const row = document.createElement("div");
          row.className = "repair-item applied";
          const diff = document.createElement("div");
          diff.className = "repair-diff";
          const pair = document.createElement("div");
          pair.className = "repair-pair";
          const oldSpan = document.createElement("span");
          oldSpan.className = "repair-old";
          oldSpan.textContent = s.original;
          const arrow = document.createTextNode(" → ");
          const newSpan = document.createElement("span");
          newSpan.className = "repair-new";
          newSpan.textContent = s.replacement || s.proposed_term || s.corrected || "";
          pair.appendChild(oldSpan);
          pair.appendChild(arrow);
          pair.appendChild(newSpan);
          const meta = document.createElement("div");
          meta.className = "repair-meta";
          const pct = s.confidence != null ? `${Math.round(s.confidence * 100)}%` : "--";
          const catTag = s.category ? `[${s.category}] · ` : "";
          meta.textContent = `${catTag}conf ${pct} · ${s.rationale || s.reason || "context patch"}`;
          diff.appendChild(pair);
          diff.appendChild(meta);
          const badge = document.createElement("span");
          badge.className = "pill pill-ok";
          badge.textContent = "Auto-applied";
          row.appendChild(diff);
          row.appendChild(badge);
          repairList.appendChild(row);
        });
      }
    } else if (pendingRepairs.length === 0) {
      const note = document.createElement("div");
      note.className = "repair-note";
      note.textContent = "No high-confidence substitutions proposed. All flagged terms were left unchanged for safety.";
      repairList.appendChild(note);
    }

    pendingRepairs.forEach((s, idx) => {
      const row = document.createElement("div");
      row.className = "repair-item";
      row.dataset.idx = String(idx);

      const diff = document.createElement("div");
      diff.className = "repair-diff";

      const pair = document.createElement("div");
      pair.className = "repair-pair";
      const oldSpan = document.createElement("span");
      oldSpan.className = "repair-old";
      oldSpan.textContent = s.original;
      const arrow = document.createTextNode(" → ");
      const newSpan = document.createElement("span");
      newSpan.className = "repair-new";
      newSpan.textContent = s.replacement || s.proposed_term || s.corrected || "";
      pair.appendChild(oldSpan);
      pair.appendChild(arrow);
      pair.appendChild(newSpan);

      const meta = document.createElement("div");
      meta.className = "repair-meta";
      const pct = s.confidence != null ? `${Math.round(s.confidence * 100)}%` : "--";
      const catTag = s.category ? `[${s.category}] · ` : "";
      meta.textContent = `${catTag}conf ${pct} · ${s.rationale || s.reason || "context patch"}`;
      diff.appendChild(pair);
      diff.appendChild(meta);

      const btns = document.createElement("div");
      btns.className = "repair-btns";
      const acceptBtn = document.createElement("button");
      acceptBtn.type = "button";
      acceptBtn.className = "btn-ghost btn-repair-accept";
      acceptBtn.textContent = "Accept";
      acceptBtn.addEventListener("click", () => {
        if (s._done) return;
        const repText = s.replacement || s.proposed_term || s.corrected || "";
        const ok = applyRepairToTranscript(s.original, repText);
        s._done = true;
        row.classList.add("applied");
        acceptBtn.textContent = ok ? "Applied" : "Not found";
        acceptBtn.disabled = true;
        dismissBtn.disabled = true;
        if (ok) {
          acceptedReviews.push({
            original: s.original,
            replacement: repText,
            confidence: s.confidence,
            category: s.category || "context_patch",
            rationale: s.rationale || s.reason || "",
          });
          renderAuditPanel(lastResult, lastGenerated);
        }
        repairApplyAllBtn.classList.toggle("hidden", pendingRepairs.filter((x) => !x._done).length < 2);
      });

      const dismissBtn = document.createElement("button");
      dismissBtn.type = "button";
      dismissBtn.className = "btn-ghost";
      dismissBtn.textContent = "Dismiss";
      dismissBtn.addEventListener("click", () => {
        s._done = true;
        row.remove();
        repairApplyAllBtn.classList.toggle("hidden", pendingRepairs.filter((x) => !x._done).length < 2);
      });

      btns.appendChild(acceptBtn);
      btns.appendChild(dismissBtn);
      row.appendChild(diff);
      row.appendChild(btns);
      s._row = row;
      s._acceptBtn = acceptBtn;
      s._dismissBtn = dismissBtn;
      repairList.appendChild(row);
    });

    if (abstained.length > 0) {
      const note = document.createElement("div");
      note.className = "repair-note";
      note.textContent = `Abstained (kept as-is): ${abstained.map((a) => a.original).filter(Boolean).join(", ")}`;
      repairList.appendChild(note);
    }

    if (rejected.length > 0) {
      const note = document.createElement("div");
      note.className = "repair-note";
      note.textContent = `Blocked by safety gate: ${rejected.map((r) => `${r.original} (${r.reason})`).join(", ")}`;
      repairList.appendChild(note);
    }

    repairPanel.classList.remove("hidden");
  }

  if (repairCloseBtn) {
    repairCloseBtn.addEventListener("click", () => repairPanel.classList.add("hidden"));
  }

  if (repairApplyAllBtn) {
    repairApplyAllBtn.addEventListener("click", () => {
      if (!tabClean) return;
      const cur = getCleanTranscriptText();
      const pending = pendingRepairs.filter((s) => !s._done);
      if (pending.length === 0) return;

      // Single longest-first, interval-tracked pass matching backend apply_json_patches_inplace()
      const ordered = [...pending].sort((a, b) => {
        const lenDiff = String(b.original || "").trim().length - String(a.original || "").trim().length;
        if (lenDiff !== 0) return lenDiff;
        return Number(b.confidence || 0) - Number(a.confidence || 0);
      });

      const occupied = [];
      const planned = [];
      const appliedItems = new Set();
      const overlapSkippedItems = new Set();

      for (const item of ordered) {
        const orig = String(item.original || "").trim();
        const rep = String(item.replacement || item.proposed_term || item.corrected || "").trim();
        if (!orig || !rep) continue;
        const rx = buildRepairRegex(orig);
        if (!rx) continue;

        let hadRawMatch = false;
        let hadFreeMatch = false;
        for (const m of cur.matchAll(rx)) {
          hadRawMatch = true;
          const s = m.index;
          const e = s + m[0].length;
          if (occupied.some(([os, oe]) => !(e <= os || s >= oe))) {
            continue;
          }
          occupied.push([s, e]);
          planned.push({
            start: s,
            end: e,
            replacement: preserveMatchCase(m[0], orig, rep),
            item,
          });
          hadFreeMatch = true;
        }
        if (hadFreeMatch) {
          appliedItems.add(item);
        } else if (hadRawMatch) {
          overlapSkippedItems.add(item);
        }
      }

      if (planned.length > 0) {
        planned.sort((a, b) => b.start - a.start);
        let out = cur;
        for (const p of planned) {
          out = out.slice(0, p.start) + p.replacement + out.slice(p.end);
        }
        tabClean.classList.remove("empty-state");
        tabClean.textContent = out;
        if (lastResult) lastResult.clean_text = out;
      }

      let anyAccepted = false;
      for (const item of pending) {
        const repText = String(item.replacement || item.proposed_term || item.corrected || "").trim();
        item._done = true;
        if (item._row) item._row.classList.add("applied");
        if (item._acceptBtn) {
          if (appliedItems.has(item)) {
            item._acceptBtn.textContent = "Applied";
            acceptedReviews.push({
              original: item.original,
              replacement: repText,
              confidence: item.confidence,
              category: item.category || "context_patch",
              rationale: item.rationale || item.reason || "",
            });
            anyAccepted = true;
          } else if (overlapSkippedItems.has(item)) {
            item._acceptBtn.textContent = "Skipped (overlap)";
          } else {
            item._acceptBtn.textContent = "Not found";
          }
          item._acceptBtn.disabled = true;
        }
        if (item._dismissBtn) item._dismissBtn.disabled = true;
      }

      if (anyAccepted) {
        renderAuditPanel(lastResult, lastGenerated);
      }
      repairApplyAllBtn.classList.toggle("hidden", pendingRepairs.filter((x) => !x._done).length < 2);
    });
  }

  if (tabClean) {
    tabClean.addEventListener("input", () => {
      const rawText = getCleanTranscriptText();
      const raw = rawText.trim();
      const isPlaceholder = raw.startsWith("Record or upload an audio file");
      const hasText = raw.length > 0 && !isPlaceholder;
      if (hasText) {
        tabClean.classList.remove("empty-state");
        if (lastResult) lastResult.clean_text = rawText;
      }
      if (genBtn) genBtn.disabled = !hasText;
      if (copyBtn) copyBtn.disabled = !hasText;
    });
  }

  function collectPatientMeta() {
    const patientMeta = {};
    if (metaName.value.trim()) patientMeta.patient_name = metaName.value.trim();
    if (metaRecord.value.trim()) patientMeta.record_number = metaRecord.value.trim();
    if (metaDob.value.trim()) patientMeta.dob = metaDob.value.trim();
    if (metaDoi.value.trim()) patientMeta.doi = metaDoi.value.trim();
    if (metaVisitDate && metaVisitDate.value.trim()) patientMeta.visit_date = metaVisitDate.value.trim();
    return patientMeta;
  }

  copyBtn.addEventListener("click", async () => {
    const txt = (!tabStructured.classList.contains("hidden") && lastGenerated)
      ? lastGenerated.rendered_txt
      : (lastResult?.clean_text || getCleanTranscriptText());
    if (!txt) return;
    await navigator.clipboard.writeText(txt);
    const old = copyBtn.textContent;
    copyBtn.textContent = "Copied!";
    setTimeout(() => { copyBtn.textContent = old; }, 1400);
  });

  downloadBtn.addEventListener("click", () => {
    if (lastGenerated?.txt_download_url) {
      window.location.href = lastGenerated.txt_download_url;
      return;
    }
    if (!lastResult) return;
    const blob = new Blob([lastResult.clean_text + "\n"], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${lastResult.doctor_id}_transcript.txt`;
    a.click();
  });

  downloadDocxBtn.addEventListener("click", () => {
    if (lastGenerated?.docx_download_url) {
      window.location.href = lastGenerated.docx_download_url;
    }
  });

  if (clearPhiBtn) {
    clearPhiBtn.addEventListener("click", async () => {
      try {
        const res = await fetch("/api/session-artifacts", { method: "DELETE" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed to clear session artifacts");
        lastResult = null;
        lastGenerated = null;
        tabClean.textContent = "";
        tabClean.innerHTML = 'Record or upload an audio file and click <b>1. Transcribe Clinical Audio</b>, then <b>2. Fit Into Template &amp; Generate .docx</b>.';
        tabClean.classList.add("empty-state");
        tabStructured.textContent = "";
        tabRaw.textContent = "";
        tabSegs.innerHTML = "";
        tabAudit.innerHTML = "";
        hdrName.textContent = "--";
        hdrDate.textContent = "--";
        hdrTag.textContent = "--";
        telValidation.textContent = "Validation: --";
        telValidation.className = "pill pill-muted";
        if (repairPanel) repairPanel.classList.add("hidden");
        if (repairList) repairList.innerHTML = "";
        if (repairHistory) {
          repairHistory.innerHTML = "";
          repairHistory.classList.add("hidden");
        }
        pendingRepairs = [];
        acceptedReviews = [];
        reviewRunHistory = [];
        metaName.value = "";
        metaRecord.value = "";
        metaDob.value = "";
        metaDoi.value = "";
        if (metaVisitDate) metaVisitDate.value = "";
        if (statCost) statCost.textContent = "Bedrock: --";
        copyBtn.disabled = true;
        downloadBtn.disabled = true;
        downloadDocxBtn.disabled = true;
        genBtn.disabled = true;
        errBanner.classList.add("hidden");
        await refreshHealth();
        const old = clearPhiBtn.textContent;
        clearPhiBtn.textContent = `Cleared (${data.deleted_generated || 0} drafts, ${data.deleted_prior_docs || 0} prior)`;
        setTimeout(() => { clearPhiBtn.textContent = old; }, 2200);
      } catch (err) {
        errBanner.textContent = err.message;
        errBanner.classList.remove("hidden");
      }
    });
  }

  drawIdleWave();
  refreshHealth();
})();
