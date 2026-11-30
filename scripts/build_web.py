"""Assemble web/dist/index.html (+ weights.json) from the template, net.js and results/summary.json."""
import json
import os
import shutil
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    s = json.load(open(os.path.join(ROOT, "results/summary.json")))
    log = [json.loads(l) for l in open(os.path.join(ROOT, "runs/main/log.jsonl"))]
    final = s["learning_curve"][-1]
    vals = {
        "GAMES": f"{log[-1]['games']:,}",
        "HOURS": f"{log[-1]['secs'] / 3600:.1f}",
        "ACC_OUTCOME": pct(next(t for t in s["test_time_scaling"] if t["sims"] == 512)["outcome_preserving_acc"]),
        "ACC_UCT_OUTCOME": pct(s["baseline_uct_rollout_5000"]["outcome_preserving_acc"]),
        "ACC_POLICY": pct(final["policy_acc"]),
        "ACC_RANDOM": pct(s["baseline_random"]),
        "N_POS": f"{s['n_positions']:,}",
        "NET_JS": open(os.path.join(ROOT, "web/net.js")).read(),
    }
    html = open(os.path.join(ROOT, "web/template.html")).read()
    for k, v in vals.items():
        html = html.replace("{{" + k + "}}", v)
    assert "{{" not in html, "unfilled placeholder"
    os.makedirs(os.path.join(ROOT, "web/dist"), exist_ok=True)
    open(os.path.join(ROOT, "web/dist/index.html"), "w").write(html)
    shutil.copy(os.path.join(ROOT, "web/weights.json"), os.path.join(ROOT, "web/dist/weights.json"))
    print({k: v for k, v in vals.items() if k != "NET_JS"})


if __name__ == "__main__":
    main()
