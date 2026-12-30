(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = String(v);
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : String(v));
    }
    for (const child of Array.isArray(children) ? children : [children]) {
      if (child === null || child === undefined || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  let selectedFile = null;
  let pollTimer = null;

  function showError(msg) {
    const banner = $("error-banner");
    banner.textContent = msg;
    banner.hidden = false;
  }

  function clearError() {
    $("error-banner").hidden = true;
    $("error-banner").textContent = "";
  }

  function setProgress(pct, stage, message) {
    $("progress-wrap").hidden = false;
    const clamped = Math.max(0, Math.min(100, Math.round(pct * 100)));
    $("progress-pct").textContent = `${clamped}%`;
    $("progress-stage").textContent = stage;
    $("progress-msg").textContent = message || "";
    $("progress-fill").style.width = `${clamped}%`;
    $("progress-bar-el").setAttribute("aria-valuenow", String(clamped));
  }

  function openLightbox(src, caption) {
    $("lightbox-img").src = src;
    $("lightbox-caption").textContent = caption;
    const dlg = $("lightbox");
    if (typeof dlg.showModal === "function") dlg.showModal();
  }

  $("lightbox-close").addEventListener("click", () => $("lightbox").close());
  $("lightbox").addEventListener("click", (e) => {
    if (e.target === $("lightbox")) $("lightbox").close();
  });

  // Environment badges
  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) return;
      const { environment: env } = await res.json();
      const box = $("env-badges");
      box.replaceChildren();
      const hasPyav = Boolean(env.optional_packages?.av);
      box.append(
        el("span", {
          class: `badge ${env.ffprobe?.installed ? "ok" : hasPyav ? "warn" : "err"}`,
          text: env.ffprobe?.installed ? "FFprobe Ready" : hasPyav ? "Metadata: PyAV Fallback" : "FFprobe Missing",
        }),
        el("span", {
          class: `badge ${env.core_packages?.scenedetect ? "ok" : hasPyav ? "warn" : "err"}`,
          text: env.core_packages?.scenedetect ? "PySceneDetect Ready" : hasPyav ? "Scenes: PyAV Fallback" : "Scene Detector Missing",
        }),
        el("span", {
          class: "badge ok",
          text: `Device: ${env.compute_device || "cpu"}`,
        }),
        el("span", {
          class: `badge ${env.optional_packages?.whisper ? "ok" : "warn"}`,
          text: env.optional_packages?.whisper ? "Whisper Installed" : "Whisper Optional",
        }),
        el("span", {
          class: `badge ${env.optional_packages?.easyocr || env.optional_packages?.paddleocr ? "ok" : "warn"}`,
          text: env.optional_packages?.easyocr || env.optional_packages?.paddleocr ? "OCR Installed" : "OCR Optional",
        })
      );
    } catch {
      // Ignore silent badge load failures
    }
  }

  // Accessible tabs with keyboard support
  const tabBtns = Array.from(document.querySelectorAll(".tab-btn"));
  function activateTab(btn) {
    for (const b of tabBtns) {
      const active = b === btn;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
      b.setAttribute("tabindex", active ? "0" : "-1");
      const panel = $(b.getAttribute("aria-controls"));
      if (panel) panel.hidden = !active;
    }
  }
  tabBtns.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateTab(btn));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        e.preventDefault();
        const next = tabBtns[(idx + 1) % tabBtns.length];
        next.focus();
        activateTab(next);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        const prev = tabBtns[(idx - 1 + tabBtns.length) % tabBtns.length];
        prev.focus();
        activateTab(prev);
      }
    });
  });

  // Upload selection & drag/drop
  const input = $("video-input");
  const dropzone = $("dropzone");
  function setFile(file) {
    selectedFile = file || null;
    if (selectedFile) {
      const mb = (selectedFile.size / (1024 * 1024)).toFixed(2);
      $("file-summary").textContent = `Selected: ${selectedFile.name} (${mb} MB)`;
      $("analyze-btn").disabled = false;
    } else {
      $("file-summary").textContent = "MP4, MOV, MKV, WebM, M4V, AVI — processed locally on this machine";
      $("analyze-btn").disabled = true;
    }
  }
  input.addEventListener("change", () => setFile(input.files[0]));
  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer?.files?.length) setFile(e.dataTransfer.files[0]);
  });

  function buildFormData(includeFile) {
    const fd = new FormData();
    if (includeFile && selectedFile) fd.append("file", selectedFile);
    fd.append("enable_audio_analysis", String($("opt-audio-analysis").checked));
    fd.append("enable_transcription", String($("opt-transcription").checked));
    fd.append("enable_ocr", String($("opt-ocr").checked));
    fd.append("enable_vision_models", String($("opt-vision").checked));
    if (includeFile) {
      fd.append("whisper_model", $("opt-whisper-model").value);
      fd.append("max_scenes", $("opt-max-scenes").value || "60");
    }
    return fd;
  }

  function setBusy(busy) {
    $("analyze-btn").disabled = busy || !selectedFile;
    $("demo-btn").disabled = busy;
  }

  async function startJob(url, includeFile) {
    clearError();
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
    setBusy(true);
    setProgress(0.04, "Submitting", includeFile ? "Uploading video locally…" : "Generating synthetic test clip…");
    try {
      const res = await fetch(url, { method: "POST", body: buildFormData(includeFile) });
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.detail || "Failed to start analysis.");
      pollJob(payload.job_id);
    } catch (err) {
      showError(err.message || "Request failed.");
      setBusy(false);
    }
  }

  $("analyze-btn").addEventListener("click", () => startJob("/api/analyze", true));
  $("demo-btn").addEventListener("click", () => startJob("/api/demo", false));

  function pollJob(jobId) {
    const check = async () => {
      try {
        const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
        const job = await res.json();
        if (!res.ok) throw new Error(job.detail || "Job lookup failed.");
        setProgress(job.progress || 0, job.stage || "running", job.message || "");
        if (job.status === "completed") {
          clearInterval(pollTimer);
          pollTimer = null;
          setBusy(false);
          renderJob(job);
        } else if (job.status === "failed") {
          clearInterval(pollTimer);
          pollTimer = null;
          setBusy(false);
          showError(job.error || job.message || "Analysis failed.");
        }
      } catch (err) {
        clearInterval(pollTimer);
        pollTimer = null;
        setBusy(false);
        showError(err.message || "Lost connection while polling status.");
      }
    };
    check();
    pollTimer = setInterval(check, 500);
  }

  function makeTable(headers, rows) {
    const thead = el("thead", {}, el("tr", {}, headers.map((h) => el("th", { text: h }))));
    const tbody = el("tbody", {}, rows.map((cells) =>
      el("tr", {}, cells.map((c) => el("td", {}, c instanceof Node ? c : document.createTextNode(String(c ?? "")))))
    ));
    return el("div", { class: "table-scroll" }, el("table", {}, [thead, tbody]));
  }

  function makeBarChart(values, labels) {
    const w = 720;
    const h = 160;
    const pad = 26;
    const maxVal = Math.max(0.1, ...values);
    const barW = Math.max(8, (w - pad * 2) / Math.max(1, values.length) - 8);
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("class", "chart-svg");
    values.forEach((v, idx) => {
      const bh = Math.max(4, ((v / maxVal) * (h - pad * 2)));
      const x = pad + idx * ((w - pad * 2) / Math.max(1, values.length)) + 4;
      const y = h - pad - bh;
      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      rect.setAttribute("x", String(x));
      rect.setAttribute("y", String(y));
      rect.setAttribute("width", String(barW));
      rect.setAttribute("height", String(bh));
      rect.setAttribute("rx", "4");
      rect.setAttribute("fill", "#38bdf8");
      const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
      title.textContent = `${labels[idx]}: ${v.toFixed(2)}s`;
      rect.appendChild(title);
      svg.appendChild(rect);

      const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
      txt.setAttribute("x", String(x + barW / 2));
      txt.setAttribute("y", String(h - 8));
      txt.setAttribute("text-anchor", "middle");
      txt.setAttribute("fill", "#9aa7bc");
      txt.setAttribute("font-size", "10");
      txt.textContent = labels[idx];
      svg.appendChild(txt);
    });
    return svg;
  }

  function makeLineChart(points) {
    const w = 720;
    const h = 160;
    const pad = 26;
    const vals = points.map((p) => p.rms_db);
    const minV = Math.min(-70, ...vals);
    const maxV = Math.max(0, ...vals);
    const span = Math.max(1, maxV - minV);
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("class", "chart-svg");
    const coords = points.map((p, idx) => {
      const x = pad + (idx / Math.max(1, points.length - 1)) * (w - pad * 2);
      const y = h - pad - ((p.rms_db - minV) / span) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    const poly = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
    poly.setAttribute("fill", "none");
    poly.setAttribute("stroke", "#34d399");
    poly.setAttribute("stroke-width", "2.5");
    poly.setAttribute("points", coords);
    svg.appendChild(poly);
    const lblTop = document.createElementNS("http://www.w3.org/2000/svg", "text");
    lblTop.setAttribute("x", "8");
    lblTop.setAttribute("y", "16");
    lblTop.setAttribute("fill", "#9aa7bc");
    lblTop.setAttribute("font-size", "10");
    lblTop.textContent = `${maxV.toFixed(0)} dBFS`;
    svg.appendChild(lblTop);
    const lblBot = document.createElementNS("http://www.w3.org/2000/svg", "text");
    lblBot.setAttribute("x", "8");
    lblBot.setAttribute("y", String(h - 8));
    lblBot.setAttribute("fill", "#9aa7bc");
    lblBot.setAttribute("font-size", "10");
    lblBot.textContent = `${minV.toFixed(0)} dBFS`;
    svg.appendChild(lblBot);
    return svg;
  }

  function renderJob(job) {
    const r = job.report;
    const meta = r.metadata || {};
    const scenes = r.scenes || [];
    const ed = r.editing || {};
    const aud = r.audio || {};
    const tr = r.transcript || {};
    const ocr = r.ocr || {};
    const att = r.attention || {};
    const bp = r.recreation_blueprint || {};

    $("results-section").hidden = false;
    $("report-source-name").textContent = r.source_name;
    $("report-status-pill").textContent = r.status;
    $("dl-json").href = `/api/jobs/${encodeURIComponent(job.job_id)}/export/json`;
    $("dl-md").href = `/api/jobs/${encodeURIComponent(job.job_id)}/export/markdown`;
    if (job.has_srt) {
      $("dl-srt").href = `/api/jobs/${encodeURIComponent(job.job_id)}/export/srt`;
      $("dl-srt").hidden = false;
    } else {
      $("dl-srt").hidden = true;
    }

    // KPIs
    const kpis = [
      ["Duration", `${Number(meta.duration_seconds || 0).toFixed(2)}s`],
      ["Resolution", `${meta.display_width || meta.width || "?"} × ${meta.display_height || meta.height || "?"}`],
      ["Aspect / FPS", `${meta.aspect_ratio || "?"} • ${meta.fps || 0} fps`],
      ["Scenes", `${scenes.length}`],
      ["Cuts / Min", `${Number(ed.cuts_per_minute || 0).toFixed(1)}`],
      ["Pacing (est.)", String(ed.pacing_label || "unknown").replace(/_/g, " ")],
    ];
    $("kpi-grid").replaceChildren(...kpis.map(([label, value]) =>
      el("div", { class: "kpi-card" }, [
        el("div", { class: "kpi-label", text: label }),
        el("div", { class: "kpi-value", text: value }),
      ])
    ));

    // Overview panel
    const metaRows = [
      ["File", meta.filename],
      ["Duration", `${meta.duration_seconds}s`],
      ["Container / Codec", `${meta.format_name || "?"} / ${meta.video_codec || "?"}`],
      ["Pixel Format", meta.pixel_format || "?"],
      ["Bitrate", `${Number(meta.bit_rate || 0).toLocaleString()} bps`],
      ["Size", `${Number(meta.size_bytes || 0).toLocaleString()} bytes`],
      ["Rotation", `${meta.rotation_degrees || 0}°`],
      ["Audio Streams", `${meta.audio_streams || 0}`],
      ["Metadata Engine", meta.metadata_engine || "?"],
    ];
    const stageRows = (r.stages || []).map((s) => [
      s.stage,
      el("span", { class: `status-tag status-${s.status}`, text: s.status }),
      `${Number(s.duration_seconds || 0).toFixed(2)}s`,
      s.message,
    ]);
    const ov = $("panel-overview");
    ov.replaceChildren(
      el("div", { class: "two-col" }, [
        el("div", {}, [el("h3", { text: "Technical Metadata" }), makeTable(["Property", "Value"], metaRows)]),
        el("div", {}, [el("h3", { text: "Pipeline Stage Status" }), makeTable(["Stage", "Status", "Time", "Notes"], stageRows)]),
      ])
    );
    if (r.contact_sheet_url) {
      ov.append(
        el("h3", { text: "Scene Contact Sheet" }),
        el("img", {
          src: r.contact_sheet_url,
          alt: "Labeled contact sheet of detected scenes",
          class: "contact-sheet",
          onclick: () => openLightbox(r.contact_sheet_url, "Scene Contact Sheet"),
        })
      );
    }
    ov.append(
      el("h3", { text: "Known Limitations" }),
      el("ul", {}, (r.limitations || []).map((l) => el("li", { text: l })))
    );

    // Scenes panel
    const scPanel = $("panel-scenes");
    scPanel.replaceChildren(el("h3", { text: `Scene-by-Scene Breakdown (${scenes.length} scenes)` }));
    scenes.forEach((s) => {
      const vis = s.visual || {};
      const swRow = el("div", { class: "palette-row" }, (vis.color_palette || []).map((sw) =>
        el("span", { class: "swatch-chip" }, [
          el("span", { class: "swatch-dot", style: `background:${sw.hex}` }),
          `${sw.hex} (${Math.round(sw.proportion * 100)}%)`,
        ])
      ));
      const thumb = s.representative_frame_url
        ? el("img", {
            src: s.representative_frame_url,
            alt: `Representative frame for scene ${s.scene_index}`,
            class: "scene-thumb",
            onclick: () => openLightbox(s.representative_frame_url, `Scene ${s.scene_index} (${s.start_seconds}s–${s.end_seconds}s)`),
          })
        : el("div", { class: "muted", text: "No frame extracted" });
      const info = el("div", {}, [
        el("strong", { text: `Scene ${String(s.scene_index).padStart(2, "0")} — ${s.start_seconds.toFixed(2)}s to ${s.end_seconds.toFixed(2)}s (${s.duration_seconds.toFixed(2)}s)` }),
        el("p", { class: "muted", text: `Transition in (est.): ${s.transition_in} | Camera motion (est.): ${vis.camera_motion_estimate || "unknown"} (mag ${Number(vis.motion_magnitude || 0).toFixed(2)})` }),
        el("p", { text: vis.scene_description || "" }),
        el("p", { class: "muted", text: `Composition: ${vis.composition_note || ""}` }),
        swRow,
        el("ul", {}, (s.observations || []).map((o) =>
          el("li", {}, [
            el("strong", { class: `kind-${o.kind}`, text: `[${o.kind} ${(o.confidence * 100).toFixed(0)}%] ` }),
            `${o.statement} `,
            el("span", { class: "muted", text: `(${o.evidence})` }),
          ])
        )),
      ]);
      scPanel.append(el("article", { class: "scene-card" }, [thumb, info]));
    });

    // Editing & Visual panel
    const edPanel = $("panel-editing");
    const stripColors = ["#38bdf8", "#34d399", "#fbbf24", "#fb923c", "#a78bfa", "#f472b6"];
    const totalDur = Math.max(0.01, Number(meta.duration_seconds || scenes.reduce((a, b) => a + b.duration_seconds, 0)));
    const strip = el("div", { class: "timeline-strip" }, scenes.map((s, i) =>
      el("div", {
        class: "timeline-seg",
        style: `width:${(s.duration_seconds / totalDur) * 100}%; background:${stripColors[i % stripColors.length]}`,
        title: `Scene ${s.scene_index}: ${s.start_seconds}s–${s.end_seconds}s (${s.duration_seconds}s)`,
        text: `S${s.scene_index}`,
      })
    ));
    edPanel.replaceChildren(
      el("h3", { text: "Proportional Scene Timeline" }),
      strip,
      el("p", { text: ed.rhythm_note || "" }),
      makeTable(
        ["Metric", "Value"],
        [
          ["Cuts detected", ed.cuts_detected],
          ["Cuts per minute", ed.cuts_per_minute],
          ["Average shot duration", `${ed.average_shot_duration_seconds}s`],
          ["Median shot duration", `${ed.median_shot_duration_seconds}s`],
          ["Shortest / Longest shot", `${ed.shortest_shot_seconds}s / ${ed.longest_shot_seconds}s`],
          ["Transitions (est.)", Object.entries(ed.transition_counts || {}).map(([k, v]) => `${k}: ${v}`).join(", ") || "none"],
          ["Motion summary", (ed.motion_effects_summary || []).join("; ") || "n/a"],
        ]
      )
    );
    if (scenes.length) {
      edPanel.append(
        el("h3", { text: "Shot Duration Chart" }),
        makeBarChart(scenes.map((s) => s.duration_seconds), scenes.map((s) => `S${s.scene_index}`))
      );
    }

    // Audio & Speech panel
    const auPanel = $("panel-audio");
    auPanel.replaceChildren(el("h3", { text: "Audio Signal Analysis" }));
    if (aud.available) {
      auPanel.append(
        makeTable(
          ["Metric", "Value"],
          [
            ["Engine", aud.engine],
            ["Mean RMS / Peak / Dynamic Range", `${aud.rms_db_mean} dBFS / ${aud.peak_db} dBFS / ${aud.dynamic_range_db} dB`],
            ["Silence ratio", `${(Number(aud.silence_ratio || 0) * 100).toFixed(1)}% (${(aud.silence_segments || []).length} segment(s))`],
            ["SFX / Energy spikes", `${(aud.onset_burst_timestamps || []).length}`],
            ["Estimated BPM", aud.tempo_bpm_estimate ?? "unavailable (install librosa extra)"],
            ["Characteristics (inferred)", aud.music_sfx_note],
            ["Voiceover sync", aud.voiceover_sync_note],
          ]
        )
      );
      if (aud.energy_curve?.length) {
        auPanel.append(el("h3", { text: "Audio Energy Curve (dBFS)" }), makeLineChart(aud.energy_curve));
      }
      if (aud.reason) auPanel.append(el("p", { class: "muted", text: aud.reason }));
    } else {
      auPanel.append(el("p", { class: "muted", text: aud.reason || "No audio stream detected." }));
    }
    auPanel.append(el("h3", { text: "Speech Transcription (Optional Whisper)" }));
    if (tr.available && tr.segments?.length) {
      auPanel.append(
        el("p", { text: `Language: ${tr.language || "?"} | Words: ${tr.word_count} | Pace: ${tr.speaking_rate_wpm || "n/a"} WPM` }),
        makeTable(["Time", "Scene", "Text"], tr.segments.map((sg) => [`${sg.start.toFixed(2)}s–${sg.end.toFixed(2)}s`, sg.scene_index ?? "-", sg.text]))
      );
    } else {
      auPanel.append(el("p", { class: "muted", text: tr.reason || "Transcription disabled." }));
    }
    auPanel.append(el("h3", { text: "On-Screen Text OCR (Optional EasyOCR / PaddleOCR)" }));
    if (ocr.available) {
      auPanel.append(
        el("p", { class: "muted", text: ocr.typography_note || "" }),
        makeTable(["Scene", "Text", "Band", "Conf."], (ocr.items || []).map((i) => [i.scene_index ?? "-", i.text, i.position_band, `${(i.confidence * 100).toFixed(0)}%`]))
      );
    } else {
      auPanel.append(el("p", { class: "muted", text: ocr.reason || "OCR disabled." }));
    }

    // Attention heuristics panel
    const atPanel = $("panel-attention");
    atPanel.replaceChildren(
      el("div", { class: "disclaimer", text: att.disclaimer || "" }),
      el("p", {}, [el("strong", { text: "Opening hook (heuristic): " }), att.opening_hook_summary || ""]),
      el("p", {}, [el("strong", { text: "Story structure (heuristic): " }), att.story_structure_estimate || ""]),
      att.markers?.length
        ? makeTable(
            ["Time", "Category", "Signal", "Conf.", "Rationale"],
            att.markers.map((m) => [
              `${m.start_seconds.toFixed(2)}s–${m.end_seconds.toFixed(2)}s`,
              m.category,
              m.label,
              `${Math.round(m.confidence * 100)}%`,
              m.rationale,
            ])
          )
        : el("p", { class: "muted", text: "No heuristic markers triggered." })
    );

    // Recreation Blueprint panel
    const bpPanel = $("panel-blueprint");
    bpPanel.replaceChildren(
      el("div", { class: "disclaimer", text: bp.estimation_notice || "" }),
      el("p", { text: bp.overview || "" }),
      el("h3", { text: "Scene-by-Scene Editing Instructions" })
    );
    (bp.scene_instructions || []).forEach((item) => {
      bpPanel.append(el("div", { class: "blueprint-card" }, [
        el("strong", { text: `Scene ${item.scene_index} (${item.time_range[0].toFixed(2)}s–${item.time_range[1].toFixed(2)}s)` }),
        el("ul", {}, [
          el("li", {}, [el("strong", { text: "Transition: " }), item.transition_in_suggestion]),
          el("li", {}, [el("strong", { text: "Camera & framing: " }), item.camera_and_framing]),
          el("li", {}, [el("strong", { text: "Lighting & color: " }), item.lighting_and_color]),
          el("li", {}, [el("strong", { text: "Text & typography: " }), item.text_and_typography]),
          el("li", {}, [el("strong", { text: "Motion & effects: " }), item.motion_and_effects]),
          el("li", {}, [el("strong", { text: "Audio & VO: " }), item.audio_and_voiceover]),
        ]),
      ]));
    });
    const guidanceGroups = [
      ["Color Grading Direction (Estimates)", bp.color_grading_direction],
      ["Text & Typography Guidance", bp.typography_and_graphics_guidance],
      ["Animation & Transition Guidance", bp.animation_and_transition_guidance],
      ["Audio & Music Placement", bp.audio_and_music_guidance],
      ["Voiceover & Subtitle Guidance", bp.voiceover_and_subtitle_guidance],
    ];
    guidanceGroups.forEach(([title, lines]) => {
      bpPanel.append(
        el("h3", { text: title }),
        el("ul", {}, (lines || []).map((l) => el("li", { text: l })))
      );
    });
    bpPanel.append(
      el("h3", { text: "Suggested Free Software & Assets" }),
      makeTable(["Tool / Resource", "Purpose"], (bp.suggested_free_software_and_assets || []).map((t) => [t.tool, t.purpose])),
      el("h3", { text: "Final Production Checklist" }),
      el("div", {}, (bp.production_checklist || []).map((step) =>
        el("label", { class: "checklist-item" }, [el("input", { type: "checkbox" }), el("span", { text: step })])
      ))
    );

    // Full Report panel
    const fullPanel = $("panel-full");
    fullPanel.replaceChildren(
      el("h3", { text: "Markdown Report Preview" }),
      el("pre", { class: "raw-pre", text: job.markdown || "" }),
      el("h3", { text: "Raw JSON Report" }),
      el("pre", { class: "raw-pre", text: JSON.stringify(r, null, 2) })
    );

    $("results-section").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  loadHealth();
})();
