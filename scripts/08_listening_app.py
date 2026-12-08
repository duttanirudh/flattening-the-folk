"""RQ3 part 2: the blind listening test, as a small local web app.

Each listener gets the clips in their own random order. For each clip they choose which tradition
it is, rate how authentic it sounds (1-5), and guess human or AI. Nothing tells them which is which.

Usage:
  python scripts/08_listening_app.py [--config config.yaml]            # this laptop: http://127.0.0.1:5050
  python scripts/08_listening_app.py --lan                             # phones on the same Wi-Fi can join
Use headphones. Answers go to listening_test/responses.csv.
"""
import csv
import json
import random
import sys
import uuid
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from flask import Flask, abort, redirect, render_template_string, request, url_for

from ftf.config import cli, load_config

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Folk listening study</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:760px;margin:24px auto;padding:0 16px;color:#222;line-height:1.5}
 h1{font-size:1.5rem} .clip{border:1px solid #ddd;border-radius:10px;padding:14px;margin:14px 0}
 .clip h3{margin:0 0 8px} audio{width:100%} label{margin-right:12px;white-space:nowrap}
 select,input[type=text],input[type=number]{font:inherit;padding:4px 6px}
 button{font:inherit;padding:10px 20px;border:0;border-radius:8px;background:#7a2e1f;color:#fff;cursor:pointer}
 .muted{color:#666;font-size:.9rem}
</style></head><body>{{ body|safe }}</body></html>"""

INTRO = """<h1>Indian folk music listening study</h1>
<p>You will hear about {{ n }} short clips (10 seconds each). For each one, tell us which folk tradition you think
it is, how authentic it sounds, and whether you think a human or an AI made it. There are no trick questions.
Please use headphones. It takes about {{ minutes }} minutes.</p>
<p class="muted">Your answers are used only for a student research project. Your name is kept private and
will not appear in any report.</p>
<form method="post" action="{{ url_for('start') }}">
 <p><label>Name <input type="text" name="name" required></label></p>
 <p><label>Role <select name="role" required>
   <option value="">choose</option><option>Music teacher</option><option>Folk musician</option>
   <option>Trained musician (other)</option><option>Listener</option></select></label></p>
 <p><label>Years of musical experience <input type="number" name="experience" min="0" max="80" required></label></p>
 <p><label><input type="checkbox" name="consent" required> I agree to take part.</label></p>
 <button>Start</button>
</form>"""

TEST = """<h1>Listen and answer</h1>
<p class="muted">Play each clip as many times as you like. All questions are required.</p>
<form method="post" action="{{ url_for('submit', lid=lid) }}">
{% for code in order %}
 <div class="clip"><h3>Clip {{ loop.index }} of {{ order|length }}</h3>
  <audio controls preload="none" src="{{ url_for('static', filename='clips/' + code + '.wav') }}"></audio>
  <p>Which tradition is this?
   <select name="form_{{ code }}" required><option value="">choose</option>
   {% for f in forms %}<option value="{{ f.id }}">{{ f.name }} ({{ f.region }})</option>{% endfor %}
   <option value="unsure">Not sure</option></select></p>
  <p>How authentic does it sound?
   {% for v in range(1, 6) %}<label><input type="radio" name="auth_{{ code }}" value="{{ v }}" required> {{ v }}</label>{% endfor %}
   <span class="muted">(1 = not at all, 5 = completely)</span></p>
  <p>Made by:
   <label><input type="radio" name="hai_{{ code }}" value="human" required> a human</label>
   <label><input type="radio" name="hai_{{ code }}" value="ai"> an AI</label>
   <label><input type="radio" name="hai_{{ code }}" value="unsure"> not sure</label></p>
 </div>
{% endfor %}
<button>Submit answers</button></form>"""

THANKS = "<h1>Thank you!</h1><p>Your answers are saved. You can close this page.</p>"


def make_app(lt_dir):
    lt_dir = Path(lt_dir)
    codes = pd.read_csv(lt_dir / "clips.csv", dtype=str)["code"].tolist()
    forms = json.loads((lt_dir / "forms.json").read_text(encoding="utf-8"))
    listeners_csv, responses_csv = lt_dir / "listeners.csv", lt_dir / "responses.csv"
    app = Flask(__name__, static_folder=str(lt_dir / "static"))

    def append(path, row):
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def order_for(lid):
        order = codes[:]
        random.Random(lid).shuffle(order)
        return order

    def page(template, **kw):
        return render_template_string(PAGE, body=render_template_string(template, **kw))

    @app.get("/")
    def intro():
        return page(INTRO, n=len(codes), minutes=max(5, len(codes) * 25 // 60))

    @app.post("/start")
    def start():
        lid = uuid.uuid4().hex[:8]
        append(listeners_csv, {"listener_id": lid, "name": request.form["name"], "role": request.form["role"],
                               "experience_years": request.form["experience"],
                               "started": datetime.now().isoformat(timespec="seconds")})
        return redirect(url_for("test", lid=lid))

    @app.get("/test/<lid>")
    def test(lid):
        return page(TEST, lid=lid, order=order_for(lid), forms=forms)

    @app.post("/submit/<lid>")
    def submit(lid):
        order = order_for(lid)
        if any(f"form_{c}" not in request.form for c in order):
            abort(400, "Some clips were not answered.")
        now = datetime.now().isoformat(timespec="seconds")
        for pos, code in enumerate(order, start=1):
            append(responses_csv, {"listener_id": lid, "code": code, "position": pos,
                                   "chosen_form": request.form[f"form_{code}"],
                                   "authenticity": request.form[f"auth_{code}"],
                                   "human_or_ai": request.form[f"hai_{code}"], "submitted": now})
        return page(THANKS)

    return app


def main():
    parser = cli(__doc__)
    parser.add_argument("--lan", action="store_true", help="listen on the local network")
    parser.add_argument("--port", type=int, default=5050)
    args = parser.parse_args()
    cfg = load_config(args.config)
    app = make_app(cfg["paths"]["listening"])
    app.run(host="0.0.0.0" if args.lan else "127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
