from __future__ import annotations
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from app.api.routes import router

app = FastAPI(title="PACS Copilot PoC")
app.include_router(router)

@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """
<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <title>PACS Copilot PoC</title>
    <style>
      :root {
        --bg: #f4f8fb;
        --text: #0f172a;
        --muted: #6b7280;
        --panel: #ffffff;
        --border: #dce7f2;
        --accent: #0ea5a0;
        --accent-dark: #0f766e;
        --accent-soft: #e6fffb;
        --info: #0b3b5b;
        --ring: rgba(14, 165, 160, 0.25);
      }
      * { box-sizing: border-box; }
      body {
        font-family: "Inter", "Segoe UI", Arial, sans-serif;
        margin: 0;
        color: var(--text);
        background:
          radial-gradient(1200px 600px at 20% -10%, #e9f7f6 0%, transparent 60%),
          radial-gradient(900px 500px at 100% 0%, #eef3ff 0%, transparent 55%),
          var(--bg);
      }
      .container {
        max-width: 1040px;
        margin: 28px auto 40px;
        padding: 0 20px;
      }
      .hero {
        background: linear-gradient(135deg, #0ea5a0 0%, #0b3b5b 100%);
        color: #fff;
        border-radius: 16px;
        padding: 20px 22px;
        box-shadow: 0 10px 24px rgba(2, 6, 23, 0.12);
      }
      .hero h2 { margin: 0 0 6px; font-size: 22px; }
      .hero p { margin: 0; opacity: 0.85; font-size: 13px; }
      .grid {
        display: grid;
        grid-template-columns: 1fr 1.1fr;
        gap: 18px;
        margin-top: 16px;
      }
      .panel {
        background: var(--panel);
        border: 1px solid var(--border);
        padding: 18px;
        border-radius: 14px;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.06);
      }
      .panel h3 { margin: 0 0 8px; color: var(--info); }
      .section-title { font-weight: 700; color: var(--info); margin: 14px 0 6px; }
      .notice {
        background: #eef6ff;
        border: 1px solid #cfe3ff;
        color: #0b3b5b;
        border-radius: 12px;
        padding: 12px;
        font-size: 13px;
        line-height: 1.45;
      }
      details {
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 10px 12px;
        background: #fbfdff;
      }
      summary {
        cursor: pointer;
        font-weight: 700;
        color: var(--info);
      }
      .row { display: flex; gap: 12px; align-items: center; }
      label { font-weight: 600; color: var(--info); }
      .muted { color: var(--muted); font-size: 12px; }
      .badge {
        display: inline-block;
        padding: 4px 8px;
        border-radius: 999px;
        background: var(--accent-soft);
        color: #0b5d59;
        font-size: 11px;
        border: 1px solid #b7f3ed;
        margin-left: 8px;
      }
      .status {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 10px;
        border-radius: 999px;
        background: #f8fafc;
        border: 1px solid var(--border);
        font-size: 12px;
      }
      .dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #94a3b8;
      }
      .status.ok .dot { background: #22c55e; }
      .status.err .dot { background: #ef4444; }
      pre {
        white-space: pre-wrap;
        word-break: break-word;
        background: #f8fafc;
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 12px;
        min-height: 80px;
      }
      button {
        padding: 10px 16px;
        border-radius: 10px;
        border: 1px solid var(--accent);
        background: var(--accent);
        color: white;
        font-weight: 700;
        cursor: pointer;
        box-shadow: 0 6px 14px rgba(14, 165, 160, 0.25);
      }
      button:hover { background: var(--accent-dark); border-color: var(--accent-dark); }
      button:focus { outline: 3px solid var(--ring); }
      textarea {
        width: 100%;
        height: 100px;
        border-radius: 10px;
        border: 1px solid var(--border);
        padding: 10px;
        background: #fbfdff;
      }
      input[type="file"] {
        width: 100%;
        border: 1px dashed var(--border);
        padding: 10px;
        border-radius: 10px;
        background: #fbfdff;
      }
      img {
        max-width: 100%;
        border: 1px solid var(--border);
        border-radius: 12px;
        background: #f8fafc;
        display: block;
        margin-top: 6px;
      }
      .footer {
        margin-top: 14px;
        font-size: 12px;
        color: var(--muted);
      }
      @media (max-width: 880px) {
        .grid { grid-template-columns: 1fr; }
      }
    </style>
  </head>
  <body>
    <div class="container">
      <div class="hero">
        <h2>PACS Copilot PoC</h2>
        <p>DICOM 업로드 → CLIP 힌트 → LLM 보조 초안 생성</p>
      </div>

      <div class="grid">
        <form id="upload-form">
          <div class="panel">
            <h3>Upload</h3>
            <div class="section-title">DICOM file</div>
            <input id="dicom_file" name="dicom_file" type="file" accept=".dcm" />
            <div class="section-title">Prior report (optional)</div>
            <textarea id="prior_report" name="prior_report" placeholder="Paste prior report here"></textarea>
            <div style="margin-top: 12px;">
              <button type="submit">Analyze</button>
              <span class="badge">POST /analyze/dicom</span>
            </div>
            <div class="footer">Tip: 단일 DICOM 파일만 지원합니다.</div>
          </div>
        </form>

        <div class="panel">
          <h3>Assistant Panel</h3>
          <div id="status" class="status"><span class="dot"></span><span>Idle</span></div>
          <div class="section-title">안내</div>
          <div class="notice">
            이 패널은 판독을 대신하지 않습니다. 검사 요약·체크리스트·템플릿을 확인하고,
            필요할 때만 선택적으로 활용하세요.
          </div>
          <div class="section-title">Preview</div>
          <img id="preview" alt="DICOM preview" />
          <div class="section-title">Report Draft (optional)</div>
          <details id="draft-box">
            <summary>초안 열기</summary>
            <pre id="draft"></pre>
          </details>
          <div class="section-title">Disclaimer</div>
          <pre id="disclaimer"></pre>
        </div>
      </div>
    </div>

    <script>
      const form = document.getElementById("upload-form");
      const statusEl = document.getElementById("status");
      const draftEl = document.getElementById("draft");
      const disclaimerEl = document.getElementById("disclaimer");
      const previewEl = document.getElementById("preview");
      const draftBoxEl = document.getElementById("draft-box");

      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        statusEl.className = "status";
        statusEl.innerHTML = '<span class="dot"></span><span>Uploading...</span>';
        draftEl.textContent = "";
        disclaimerEl.textContent = "";
        previewEl.removeAttribute("src");
        draftBoxEl.open = false;

        const formData = new FormData(form);
        try {
          const res = await fetch("/analyze/dicom", {
            method: "POST",
            body: formData,
          });
          const data = await res.json();
          if (!res.ok) {
            statusEl.className = "status err";
            statusEl.innerHTML = '<span class="dot"></span><span>Error</span>';
            disclaimerEl.textContent = data.error ? String(data.error) : "요청 처리 중 오류가 발생했습니다.";
            return;
          }

          statusEl.className = "status ok";
          statusEl.innerHTML = '<span class="dot"></span><span>Done</span>';
          if (data.preview_png_base64) {
            previewEl.src = "data:image/png;base64," + data.preview_png_base64;
          }
          draftEl.textContent = data.draft || "";
          disclaimerEl.textContent = data.disclaimer || "";
        } catch (err) {
          statusEl.className = "status err";
          statusEl.innerHTML = '<span class="dot"></span><span>Error</span>';
          disclaimerEl.textContent = String(err);
        }
      });
    </script>
  </body>
</html>
"""
