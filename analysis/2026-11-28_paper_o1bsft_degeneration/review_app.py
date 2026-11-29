"""Local web app for blind G / OK review of the 100 entries in inspection.md.

Run:
    /opt/anaconda3/bin/python analysis/2026-11-28_paper_o1bsft_degeneration/review_app.py
then open http://localhost:8765 in a browser.

Standard library only. inspection.md is read, never written. Progress is saved
after every answer to inspection_answers.json (the source of truth) and
inspection_answers.md (a readable copy with a summary table at the top).
"""

import json
import os
import re
import tempfile
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
INSPECTION_MD = HERE / "inspection.md"
ANSWERS_JSON = HERE / "inspection_answers.json"
ANSWERS_MD = HERE / "inspection_answers.md"
HOST = "127.0.0.1"
PORT = 8765
N_EXPECTED = 100

HEADING_RE = re.compile(r"^## (\d+)\. `([^`]+)` sample (\d+)\s*$")
CALL_RE = re.compile(
    r"^Your call: (\S+)\s*\|\s*label: \*\*(\w+)\*\*, lowest window mean (\S+), "
    r"mean token log-prob (\S+), finish (\S+)\s*$"
)
LABELS = ["flagged", "unflagged", "short"]


# ---------------------------------------------------------------- parsing

def next_nonblank(lines, i):
    """Return the index of the first non-blank line at or after i (or len(lines))."""
    while i < len(lines) and lines[i].strip() == "":
        i += 1
    return i


def parse_inspection(path):
    """Parse inspection.md into (header_lines, entries).

    Each entry is a dict with number, prompt_id, sample_idx, info, text, label,
    window_mean, mean_logprob, finish, plus raw_lines (the entry's original
    lines) and call_line (index of the "Your call" line inside raw_lines).
    A text block ends at a line that is exactly ``` whose next non-blank line
    starts with "Your call:", so backticks or "## " inside the text are safe.
    """
    lines = path.read_text(encoding="utf-8").split("\n")
    header, entries = [], []
    i = 0
    while i < len(lines) and not HEADING_RE.match(lines[i]):
        header.append(lines[i])
        i += 1

    while i < len(lines):
        m = HEADING_RE.match(lines[i])
        assert m, f"line {i + 1}: expected an entry heading, got {lines[i]!r}"
        start = i
        number, prompt_id, sample_idx = int(m.group(1)), m.group(2), int(m.group(3))

        # Italic info line.
        i = next_nonblank(lines, i + 1)
        info_line = lines[i].strip()
        assert info_line.startswith("_") and info_line.endswith("_"), f"line {i + 1}: no info line"
        info = info_line[1:-1]

        # Opening fence.
        i = next_nonblank(lines, i + 1)
        assert lines[i].strip() == "```text", f"line {i + 1}: expected ```text"
        i += 1
        text_start = i

        # Closing fence: a bare ``` followed by the "Your call" line.
        while True:
            assert i < len(lines), f"entry {number}: text block never closed"
            if lines[i].strip() == "```":
                j = next_nonblank(lines, i + 1)
                if j < len(lines) and lines[j].startswith("Your call:"):
                    break
            i += 1
        text = "\n".join(lines[text_start:i])

        # Label line.
        i = next_nonblank(lines, i + 1)
        c = CALL_RE.match(lines[i])
        assert c, f"line {i + 1}: cannot parse label line {lines[i]!r}"
        call_idx = i
        i += 1

        # The entry runs until the next heading that is outside any text block.
        while i < len(lines) and not HEADING_RE.match(lines[i]):
            i += 1

        entries.append({
            "number": number,
            "prompt_id": prompt_id,
            "sample_idx": sample_idx,
            "info": info,
            "text": text,
            "label": c.group(2),
            "window_mean": c.group(3).rstrip(","),
            "mean_logprob": c.group(4).rstrip(","),
            "finish": c.group(5),
            "raw_lines": lines[start:i],
            "call_line": call_idx - start,
        })

    assert len(entries) == N_EXPECTED, f"parsed {len(entries)} entries, expected {N_EXPECTED}"
    numbers = [e["number"] for e in entries]
    assert len(set(numbers)) == N_EXPECTED, "duplicate entry numbers"
    for e in entries:
        assert e["label"] in LABELS, f"entry {e['number']}: unknown label {e['label']}"
    return header, entries


# ---------------------------------------------------------------- saving

def atomic_write(path, content):
    """Write text to path via a temp file in the same folder, then os.replace."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def load_answers():
    """Load saved answers as {entry number (int): record}, or {} if no file yet."""
    if not ANSWERS_JSON.exists():
        return {}
    data = json.loads(ANSWERS_JSON.read_text(encoding="utf-8"))
    return {int(k): v for k, v in data.items()}


def compute_summary(entries, answers):
    """Count G/OK per label and list false positives (flagged, OK) and misses (unflagged/short, G)."""
    counts = {lab: {"G": 0, "OK": 0, "unanswered": 0} for lab in LABELS}
    false_pos, misses = [], []
    for e in entries:
        rec = answers.get(e["number"])
        call = rec["call"] if rec else None
        counts[e["label"]][call or "unanswered"] += 1
        item = {"number": e["number"], "prompt_id": e["prompt_id"],
                "sample_idx": e["sample_idx"], "label": e["label"]}
        if e["label"] == "flagged" and call == "OK":
            false_pos.append(item)
        if e["label"] in ("unflagged", "short") and call == "G":
            misses.append(item)
    return {"counts": counts, "false_positives": false_pos, "misses": misses,
            "answered": len(answers), "total": len(entries)}


def summary_markdown(summary):
    """Render the summary as Markdown: a counts table plus false-positive and miss lists."""
    out = ["## Summary of your calls", "",
           f"Answered: {summary['answered']} of {summary['total']}.", "",
           "| label | G | OK | unanswered |", "|---|---|---|---|"]
    for lab in LABELS:
        c = summary["counts"][lab]
        out.append(f"| {lab} | {c['G']} | {c['OK']} | {c['unanswered']} |")
    out.append("")
    for title, key in [("False positives (flagged, marked OK)", "false_positives"),
                       ("Misses (unflagged or short, marked G)", "misses")]:
        items = summary[key]
        out.append(f"**{title}: {len(items)}**")
        out.append("")
        for it in items:
            out.append(f"- {it['number']}. `{it['prompt_id']}` sample {it['sample_idx']} ({it['label']})")
        if not items:
            out.append("- none")
        out.append("")
    return out


def write_progress(header, entries, answers):
    """Atomically write inspection_answers.json and inspection_answers.md."""
    atomic_write(ANSWERS_JSON, json.dumps({str(k): answers[k] for k in sorted(answers)}, indent=2) + "\n")

    out = summary_markdown(compute_summary(entries, answers)) + ["---", ""] + list(header)
    for e in entries:
        raw = list(e["raw_lines"])
        rec = answers.get(e["number"])
        if rec:
            raw[e["call_line"]] = raw[e["call_line"]].replace("Your call: ____", f"Your call: {rec['call']}", 1)
        out.extend(raw)
    atomic_write(ANSWERS_MD, "\n".join(out))


# ---------------------------------------------------------------- web page

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Degeneration review</title>
<style>
:root { --bg:#fafafa; --fg:#1d1d1f; --muted:#666; --box:#fff; --border:#d0d0d0;
        --g:#b3261e; --ok:#1f6f43; --bar:#3b6fd8; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#16171a; --fg:#e6e6e6; --muted:#9a9a9a; --box:#1f2125; --border:#3a3d43;
          --g:#e0675f; --ok:#4fb57d; --bar:#6f9bff; }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
       font:16px/1.45 -apple-system, system-ui, "Segoe UI", sans-serif; }
main { max-width:900px; margin:0 auto; padding:16px; }
.top { display:flex; justify-content:space-between; gap:8px; flex-wrap:wrap; align-items:baseline; }
.muted { color:var(--muted); font-size:14px; }
.progress { height:8px; background:var(--border); border-radius:4px; margin:8px 0 16px; overflow:hidden; }
.progress div { height:100%; background:var(--bar); width:0; }
h1 { font-size:20px; margin:0; }
code { word-break:break-all; }
pre { background:var(--box); border:1px solid var(--border); border-radius:6px; padding:12px;
      white-space:pre-wrap; word-wrap:break-word; overflow-wrap:anywhere;
      font:14px/1.5 ui-monospace, Menlo, Consolas, monospace; max-height:60vh; overflow-y:auto; }
.buttons { display:flex; gap:12px; margin:12px 0; }
.buttons button { flex:1; font-size:22px; font-weight:600; padding:16px; border-radius:8px;
                  border:3px solid transparent; color:#fff; cursor:pointer; }
#bG { background:var(--g); } #bOK { background:var(--ok); }
.buttons button.chosen { border-color:var(--fg); }
.nav { display:flex; gap:8px; justify-content:space-between; }
.nav button { padding:8px 14px; font-size:15px; border-radius:6px; border:1px solid var(--border);
              background:var(--box); color:var(--fg); cursor:pointer; }
#status { min-height:1.4em; }
table { border-collapse:collapse; margin:8px 0; }
td, th { border:1px solid var(--border); padding:4px 10px; text-align:left; }
#summary { display:none; margin-top:24px; }
</style></head>
<body><main>
  <div class="top">
    <h1 id="title">Entry</h1>
    <span class="muted" id="count"></span>
  </div>
  <div class="progress"><div id="bar"></div></div>
  <div class="muted">prompt <code id="pid"></code> &middot; sample <span id="sidx"></span></div>
  <div class="muted"><em id="info"></em></div>
  <pre id="text"></pre>
  <div class="muted" id="current"></div>
  <div class="buttons">
    <button id="bG" title="key g">G</button>
    <button id="bOK" title="key o">OK</button>
  </div>
  <div class="nav">
    <button id="prev">&larr; previous</button>
    <span class="muted" id="status"></span>
    <button id="next">next &rarr;</button>
  </div>
  <p class="muted">Keys: g = G (gibberish or broken), o = OK, left/right arrows = previous/next.</p>
  <section id="summary"></section>
</main>
<script>
const ENTRIES = __ENTRIES__;
let answers = __ANSWERS__;
let pos = 0;

function firstUnanswered(after) {
  for (let k = 1; k <= ENTRIES.length; k++) {
    const i = (after + k) % ENTRIES.length;
    if (!answers[ENTRIES[i].number]) return i;
  }
  return -1;
}

function render() {
  const e = ENTRIES[pos];
  const done = Object.keys(answers).length;
  document.getElementById('title').textContent = 'Entry ' + e.number + ' of ' + ENTRIES.length;
  document.getElementById('count').textContent = done + ' of ' + ENTRIES.length + ' answered';
  document.getElementById('bar').style.width = (100 * done / ENTRIES.length) + '%';
  document.getElementById('pid').textContent = e.prompt_id;
  document.getElementById('sidx').textContent = e.sample_idx;
  document.getElementById('info').textContent = e.info;
  document.getElementById('text').textContent = e.text;
  document.getElementById('text').scrollTop = 0;
  const rec = answers[e.number];
  document.getElementById('current').textContent = rec ? ('Your call: ' + rec.call) : 'Not answered yet';
  document.getElementById('bG').classList.toggle('chosen', !!rec && rec.call === 'G');
  document.getElementById('bOK').classList.toggle('chosen', !!rec && rec.call === 'OK');
}

async function answer(call) {
  const e = ENTRIES[pos];
  document.getElementById('status').textContent = 'saving...';
  try {
    const r = await fetch('/api/answer', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                           body: JSON.stringify({number: e.number, call: call})});
    if (!r.ok) throw new Error(await r.text());
    answers = (await r.json()).answers;
    document.getElementById('status').textContent = 'saved';
  } catch (err) {
    document.getElementById('status').textContent = 'SAVE FAILED: ' + err.message;
    return;
  }
  const nxt = firstUnanswered(pos);
  if (nxt === -1) { render(); showSummary(); } else { pos = nxt; render(); }
}

async function showSummary() {
  const r = await fetch('/api/summary');
  if (!r.ok) return;
  const s = await r.json();
  const box = document.getElementById('summary');
  box.innerHTML = '';
  const h = document.createElement('h2'); h.textContent = 'Summary (all answered)'; box.appendChild(h);
  const t = document.createElement('table');
  const head = t.insertRow(); ['label', 'G', 'OK'].forEach(x => { const c = document.createElement('th'); c.textContent = x; head.appendChild(c); });
  for (const lab of ['flagged', 'unflagged', 'short']) {
    const row = t.insertRow();
    [lab, s.counts[lab].G, s.counts[lab].OK].forEach(x => { row.insertCell().textContent = x; });
  }
  box.appendChild(t);
  for (const [title, key] of [['False positives (flagged, marked OK)', 'false_positives'],
                              ['Misses (unflagged or short, marked G)', 'misses']]) {
    const p = document.createElement('h3'); p.textContent = title + ': ' + s[key].length; box.appendChild(p);
    const ul = document.createElement('ul');
    for (const it of s[key]) {
      const li = document.createElement('li');
      li.textContent = it.number + '. ' + it.prompt_id + ' sample ' + it.sample_idx + ' (' + it.label + ')';
      ul.appendChild(li);
    }
    if (!s[key].length) { const li = document.createElement('li'); li.textContent = 'none'; ul.appendChild(li); }
    box.appendChild(ul);
  }
  box.style.display = 'block';
}

function move(step) { pos = Math.min(ENTRIES.length - 1, Math.max(0, pos + step)); render(); }

document.getElementById('bG').onclick = () => answer('G');
document.getElementById('bOK').onclick = () => answer('OK');
document.getElementById('prev').onclick = () => move(-1);
document.getElementById('next').onclick = () => move(1);
document.addEventListener('keydown', ev => {
  if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
  if (ev.key === 'g' || ev.key === 'G') answer('G');
  else if (ev.key === 'o' || ev.key === 'O') answer('OK');
  else if (ev.key === 'ArrowLeft') move(-1);
  else if (ev.key === 'ArrowRight') move(1);
});

const start = firstUnanswered(ENTRIES.length - 1);
pos = start === -1 ? 0 : start;
render();
if (start === -1) showSummary();
</script>
</body></html>
"""


def safe_json_for_script(obj):
    """JSON for embedding inside a <script> tag: escape <, >, & so text cannot close the tag."""
    return (json.dumps(obj, ensure_ascii=False)
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))


def public_answers(answers):
    """Answers as sent to the browser: only the call, so the label stays hidden."""
    return {str(k): {"call": v["call"]} for k, v in answers.items()}


def review_entries(entries):
    """The fields shown during blind review (no label, window mean, log-prob or finish reason)."""
    return [{k: e[k] for k in ("number", "prompt_id", "sample_idx", "info", "text")} for e in entries]


# ---------------------------------------------------------------- server

class ReviewHandler(BaseHTTPRequestHandler):
    """Serves the page (GET /), saves answers (POST /api/answer), and the summary (GET /api/summary)."""

    header = None    # set in main()
    entries = None
    answers = None

    def send(self, code, body, ctype="application/json"):
        """Send a response with the given status, body (str) and content type."""
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        """Return the review page, or the summary once all entries are answered."""
        cls = type(self)
        if self.path == "/":
            page = (PAGE.replace("__ENTRIES__", safe_json_for_script(review_entries(cls.entries)))
                        .replace("__ANSWERS__", safe_json_for_script(public_answers(cls.answers))))
            self.send(200, page, "text/html")
        elif self.path == "/api/summary":
            if len(cls.answers) < len(cls.entries):
                self.send(409, json.dumps({"error": "not all entries answered yet"}))
            else:
                self.send(200, json.dumps(compute_summary(cls.entries, cls.answers)))
        else:
            self.send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        """Save one answer {"number": n, "call": "G"|"OK"} and rewrite both progress files."""
        cls = type(self)
        if self.path != "/api/answer":
            self.send(404, json.dumps({"error": "not found"}))
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            number, call = int(body["number"]), body["call"]
        except (ValueError, KeyError, TypeError):
            self.send(400, json.dumps({"error": "bad request"}))
            return
        entry = next((e for e in cls.entries if e["number"] == number), None)
        if entry is None or call not in ("G", "OK"):
            self.send(400, json.dumps({"error": "unknown entry or call"}))
            return
        cls.answers[number] = {
            "call": call,
            "prompt_id": entry["prompt_id"],
            "sample_idx": entry["sample_idx"],
            "label": entry["label"],
            "time": datetime.now().isoformat(timespec="seconds"),
        }
        write_progress(cls.header, cls.entries, cls.answers)
        self.send(200, json.dumps({"answers": public_answers(cls.answers)}))

    def log_message(self, fmt, *args):
        """Keep the terminal quiet; only errors are printed by the base class."""
        pass


def main():
    """Parse inspection.md, load saved progress, and serve on 127.0.0.1:8765."""
    header, entries = parse_inspection(INSPECTION_MD)
    answers = load_answers()
    ReviewHandler.header, ReviewHandler.entries, ReviewHandler.answers = header, entries, answers
    server = HTTPServer((HOST, PORT), ReviewHandler)
    print(f"Parsed {len(entries)} entries; {len(answers)} already answered.")
    print(f"Progress file: {ANSWERS_JSON}")
    print(f"Open http://localhost:{PORT}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Progress is saved.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
