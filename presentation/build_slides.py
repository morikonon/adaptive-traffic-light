"""Builds presentation/slides.pdf (16:9) from the saved figures and results. Needs Google Chrome."""
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
M = R["demands"]["rush_flip"]
q, a, f = M["Q-learning"], M["Actuated rule (tuned)"], M["Fixed-time (tuned)"]
G = json.load(open(os.path.join(ROOT, "results", "regime_feature.json")))["budgets"]
fig = lambda name: f"file://{ROOT}/figures/{name}"

slides = [
    f"""<div class="title"><h1>Adaptive Traffic Light Control<br>with Q-learning</h1>
    <p class="sub">CSCI3235 Reinforcement Learning · Endterm / Final project</p>
    <p>Suleimen Madi · Zhaxybayev Aibar · Tursynkhan Alikhan · Mukhamedali Daniyaruly</p></div>""",

    """<h2>Team and roles</h2><table class="res">
    <tr><th>Member</th><th>Responsible for</th><th>Presents</th></tr>
    <tr><td>Suleimen Madi</td><td>Problem formulation, MDP and environment, tests</td><td>1–4: Problem · MDP</td></tr>
    <tr><td>Mukhamedali Daniyaruly</td><td>Q-learning agent and training, experiment pipeline, live demo</td><td>5–11: Algorithm · results · learned policy · decision moment · live demo</td></tr>
    <tr><td>Zhaxybayev Aibar</td><td>Baselines, grid-search tuning, evaluation protocol</td><td>12–13: Demand flip · robustness and γ</td></tr>
    <tr><td>Tursynkhan Alikhan</td><td>Figures, generalisation and γ experiments, report and slides</td><td>14–16: Regime feature · limitations · questions</td></tr></table>
    <p class="note">All four members reviewed the whole project and can answer questions on any part</p>""",

    """<h2>Problem: when should the light switch?</h2>
    <div class="cols"><div><ul>
    <li>One four-way intersection, two phases: <b>N-S green</b> or <b>E-W green</b></li>
    <li>Every 2 s the controller decides: <b>keep</b> or <b>switch</b></li>
    <li>A switch costs <b>4 s of yellow</b> during which nobody moves</li>
    <li>Demand changes: N-S rush first, then E-W rush</li></ul>
    <h3>Why RL?</h3><ul>
    <li><b>Delayed effect</b>: a switch costs now and pays later</li>
    <li><b>Random</b> arrivals, <b>unknown</b> traffic model</li>
    <li>Real controllers need <b>manual tuning</b> → natural baselines</li></ul></div>
    <div style="flex:1.4"><img src="DEMO_FRAME"></div></div>""",

    """<h2>The MDP</h2><table>
    <tr><th>State</th><td>queue on green axis (9 bins) × queue on red axis (9) × phase (2) × yellow (2) × green time (5) = <b>1,620 states</b></td></tr>
    <tr><th>Actions</th><td>0 = keep, 1 = switch (ignored during yellow)</td></tr>
    <tr><th>Transitions</th><td>Arrivals: Bernoulli per lane per step, p = 0.40 (rush) / 0.15 (light), flips halfway<br>Green lane serves 1 car / step · switch → 2 steps yellow · queue cap 30</td></tr>
    <tr><th>Reward</th><td><b>r = − (cars waiting)</b> → return = − total waiting time within the episode</td></tr>
    <tr><th>Episode</th><td>360 steps = 12 min, <b>truncated</b> (time limit), not terminated → still bootstrap</td></tr></table>""",

    """<h2>Algorithm: tabular Q-learning</h2>
    <p class="formula">Q(s,a) ← Q(s,a) + α [ r + γ max<sub>a'</sub> Q(s',a') − Q(s,a) ]</p>
    <div class="cols"><div><ul>
    <li>Off-policy: learns the greedy policy while exploring ε-greedily</li>
    <li>α = 0.1 · <b>γ = 0.9</b> · ε: 1.0 → 0.05 over 1,500 episodes</li>
    <li>3,000 episodes (1.08 M steps) per seed, ~1 min on a CPU</li>
    <li>Hyperparameters chosen on <b>tuning episodes only</b></li></ul></div>
    <div><h3>Baselines (grid-tuned on the same tuning episodes)</h3><ul>
    <li><b>Random</b>: sanity check</li>
    <li><b>Fixed-time</b>: best of 841 splits → 20 s / 20 s</li>
    <li><b>Actuated rule</b>: switch if red queue − green queue ≥ 3 after 6 s min green (best of 176)</li></ul></div></div>
    <p class="note">10 training seeds · 100 held-out episodes, identical traffic for every controller</p>""",

    f"""<h2>Results on 100 held-out episodes</h2>
    <div class="cols"><div style="flex:1.1"><table class="res">
    <tr><th>Controller</th><th>Avg queue</th><th>Waiting / admitted car</th></tr>
    <tr><td>Random</td><td>{M['Random']['mean']['avg_queue']:.1f}</td><td>{M['Random']['mean']['avg_delay_s']:.0f} s</td></tr>
    <tr><td>Fixed-time (tuned)</td><td>{f['mean']['avg_queue']:.2f}</td><td>{f['mean']['avg_delay_s']:.1f} s</td></tr>
    <tr><td>Actuated rule (tuned)</td><td>{a['mean']['avg_queue']:.2f}</td><td>{a['mean']['avg_delay_s']:.1f} s</td></tr>
    <tr class="best"><td>Q-learning (10 seeds)</td><td>{q['mean']['avg_queue']:.2f} ± {q['seed_std']['avg_queue']:.2f}</td><td>{q['mean']['avg_delay_s']:.2f} ± {q['seed_std']['avg_delay_s']:.2f} s</td></tr></table></div>
    <div><ul><li><b>−56 %</b> delay vs fixed-time, <b>−9.6 %</b> vs actuated rule</li>
    <li>All 10 seeds beat the actuated rule</li>
    <li>Wins 94 / 100 paired episodes</li>
    <li>Same number of switches (43.4): the gain is <b>when</b> it switches</li>
    <li>~5.5 cars still queued at the 12-min cutoff; they count only the waiting observed so far</li></ul></div></div>""",

    f"""<h2>Delay and its spread over the 100 episodes</h2><img class="big" src="{fig('fig2_comparison.png')}">
    <p class="note">Error bar = std over 10 training seeds · boxes = spread over episodes (same traffic for every controller)</p>""",

    f"""<h2>Learning curve</h2><img class="big" src="{fig('fig1_learning_curve.png')}">
    <p class="note">Beats fixed-time after ~1,100 episodes and the actuated rule after ~1,700 · stable over 10 seeds afterwards</p>""",

    f"""<h2>What did the agent learn?</h2><img class="big" src="{fig('fig4_learned_policy.png')}">
    <p class="note">Keep green while the green lanes still have cars; switch once they are (almost) empty and the other side waits
    → close to <b>exhaustive service</b>, which avoids paying the 4 s yellow too early</p>""",

    f"""<h2>Decision moment: the rule switches, the agent keeps green</h2><img class="big" src="{fig('fig6_decision_moment.png')}">
    <p class="note">Switching costs 4 s of clearance in which nobody moves. The agent first serves the cars already on green,
    then pays the 4 s when fewer cars wait. In the live demo the Q-learning panel flags these moments.</p>""",

    f"""<h2>One episode: the demand flip</h2><img class="big" src="{fig('fig3_episode_timeline.png')}">""",

    f"""<h2>Robustness and the discount factor</h2><img class="big" src="{fig('fig5_robustness_gamma.png')}">
    <p class="note">Unseen demand: Q-learning still best, fixed plan fails on N-S heavy (23.0) ·
    γ = 0 is myopic (5.72), γ = 0.99 is too slow to learn in a table (14.1), γ = 0.9 → 4.98</p>""",

    f"""<h2>Follow-up: does knowing the demand regime help?</h2><img class="big" style="max-height:100mm" src="{fig('fig7_regime_feature.png')}">
    <p class="note">One extra state bit: before / after the flip (1,620 → 3,240 states) · 3,000 episodes:
    {G['3000']['base_mean']:.2f} vs {G['3000']['regime_mean']:.2f} ± {G['3000']['regime_std']:.2f} ·
    6,000 episodes: {G['6000']['base_mean']:.2f} vs {G['6000']['regime_mean']:.2f}<br>
    The bigger table learns more slowly and, with enough training, ties: the aliasing is real but costs little here</p>""",

    """<h2>Limitations and next steps</h2><div class="cols"><div><h3>Limitations</h3><ul>
    <li>Simplified simulator: 1 intersection, no turns or pedestrians</li>
    <li>Hand-made state bins; rare states poorly learned</li>
    <li>State hides the demand regime (partially observable); adding it did not help here</li>
    <li>Trained on one demand pattern</li>
    <li>Baselines only as good as their grid search</li></ul></div>
    <div><h3>Next steps</h3><ul>
    <li>SUMO microscopic simulator</li>
    <li>DQN / PPO on raw queues (no bins)</li>
    <li>Several intersections (multi-agent RL)</li>
    <li>Fairness term: penalise the longest wait</li></ul></div></div>""",

    """<div class="title"><h1>Live demo</h1><p class="sub"><code>python -m scripts.demo</code></p>
    <p>Same random traffic → fixed-time · actuated rule · Q-learning</p></div>""",
]

frame = os.path.join(HERE, "demo_frame.png")
from PIL import Image
im = Image.open(os.path.join(ROOT, "figures", "demo.gif")); im.seek(250); im.convert("RGB").save(frame)
# talk order: Madi 1-4, Mukhamedali 5-11 (live demo follows the decision moment), Aibar 12-13, Alikhan 14-16
demo = slides.pop(14)
slides.insert(10, demo)
slides.append("""<div class="title"><h1>Thank you</h1><p class="sub">Questions?</p>
    <p>github.com/morikonon/adaptive-traffic-light</p></div>""")
slides = [s.replace("DEMO_FRAME", f"file://{frame}") for s in slides]

CSS = """@page{size:338.7mm 190.5mm;margin:0}*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,Helvetica,Arial,sans-serif;color:#1b1b1b}
.s{width:338.7mm;height:190.5mm;padding:14mm 18mm;page-break-after:always;position:relative;overflow:hidden}
.s:after{content:attr(data-n);position:absolute;right:10mm;bottom:6mm;color:#999;font-size:11pt}
h1{font-size:50pt;margin:0 0 10px;color:#1f4e79}h2{font-size:34pt;margin:0 0 18px;color:#1f4e79;border-bottom:3px solid #1f77b4;padding-bottom:6px}
h3{font-size:22pt;margin:14px 0 8px}li,td,th,p{font-size:20pt;line-height:1.45}ul{margin:0;padding-left:24px}
.title{display:flex;flex-direction:column;justify-content:center;height:100%}.sub{font-size:26pt;color:#555}
.cols{display:flex;gap:14mm;align-items:center}.cols>div{flex:1}.cols img{width:100%}
img.big{display:block;margin:0 auto;max-height:118mm;max-width:100%}
table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccc;padding:9px 14px;text-align:left}th{background:#eef3f8;width:18%}
table.res th{width:auto}tr.best td{background:#e6f0fa;font-weight:bold}
.formula{font-size:28pt;text-align:center;background:#f4f7fb;padding:10px;border-radius:6px}.note{font-size:18pt;color:#333;text-align:center;margin-top:10px}
code{font-size:26pt}"""
html = "".join(f'<div class="s" data-n="{i + 1}">{s}</div>' for i, s in enumerate(slides))
html_path = os.path.join(HERE, "slides.html")
with open(html_path, "w") as fh:
    fh.write(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html}</body></html>")
subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                f"--print-to-pdf={os.path.join(HERE, 'slides.pdf')}", f"file://{html_path}"], check=True, stderr=subprocess.DEVNULL)
os.remove(html_path); os.remove(frame)
print("written presentation/slides.pdf")
