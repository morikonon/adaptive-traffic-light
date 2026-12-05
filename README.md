# Adaptive Traffic Light Control with Q-learning

**CSCI3235 Reinforcement Learning · Endterm project**
Mukhamedali Daniyaruly · 23B031269 · individual project

A traffic light at a four-way intersection learns, with tabular Q-learning, when to switch between
North-South and East-West green. The goal is to keep queues short. Demand changes during the episode:
North-South traffic is heavy first, then East-West traffic.
The learned controller is compared with three baselines on 100 held-out episodes:
a random controller, a **tuned fixed-time** signal and a **tuned queue-based actuated rule**.

| Controller | Avg queue (vehicles) | Avg delay per vehicle (s) |
|---|---|---|
| Random | 69.08 | 152.5 |
| Fixed-time (tuned) | 11.19 | 20.2 |
| Actuated rule (tuned) | 5.44 | 9.8 |
| **Q-learning (10 seeds)** | **4.91 ± 0.14** | **8.88 ± 0.26** |

![demo](demo/demo.gif)

## Setup

Tested with Python 3.12.2, numpy 2.0.2, gymnasium 1.4.0, matplotlib 3.9.2 and Pillow on macOS 15 (Apple M2, CPU only).
No GPU, internet or dataset is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python tests.py
python run_experiments.py
python make_figures.py
python demo.py
```

1. `tests.py` runs 8 sanity checks of the environment and agents (under 1 s).
2. `run_experiments.py` tunes the baselines, trains Q-learning on 10 seeds, runs the γ ablation and evaluates everything. It takes about 4 minutes on 8 CPU cores and writes `results/` and `models/`.
3. `make_figures.py` draws `figures/fig1–fig5` from the saved results (about 10 s).
4. `demo.py` opens the live demo: the same traffic hits the three controllers side by side.
   - `python demo.py --save demo/demo.gif` records it instead.
   - `--agent-seed k` shows the agent trained with seed k.
   - `--episode-seed n` changes the traffic.

The report is in `report/report.pdf`. To rebuild it, run `python report/build_report.py`; it needs Google Chrome for the PDF step.

## Files

| File | Content |
|---|---|
| `traffic_env.py` | The MDP as a Gymnasium environment: queues, arrivals, yellow time, reward |
| `agents.py` | State discretisation, Q-learning agent, fixed-time / actuated / random baselines, evaluation |
| `run_experiments.py` | Full experiment and all hyperparameters (`CONFIG`) |
| `make_figures.py` | Report figures |
| `demo.py` | Live visual demonstration |
| `tests.py` | Sanity checks |
| `results/results.json` | Every number in the report (per seed and per episode) |
| `results/results_table.md` | Main table |
| `results/baselines.json` | Tuned baseline parameters |
| `models/q_table_seed*.npy` | The 10 trained Q-tables |
| `demo/demo.gif` | Recorded demo (backup) |
| `results_log.txt` | Console output of the main run |
| `report/report.pdf` | Report (`report.md` is its source, `build_report.py` rebuilds it) |
| `presentation/slides.pdf` | Slides for the final defence (`build_slides.py` rebuilds them) |

## Reproducibility

- Training run k (k = 0…9) uses agent seed k and traffic seeds `10,000,000·(k+1) + episode`.
- Baselines and Q-learning hyperparameters were chosen on tuning episodes (seeds 1000–1029).
- Final numbers come from 100 held-out episodes (seeds 500000–500099). Every controller sees exactly the same traffic in each of them.
- Running `run_experiments.py` again reproduces `results/results.json` bit for bit.

## AI use

I used Claude Code (Anthropic) as a coding assistant. I provided the assignment and set the requirements (a simple, explainable algorithm, at least three seeds, reproducibility, the required report sections). It proposed the traffic-light topic, implemented the environment, agents and experiments, and drafted the report. I reviewed the results and asked for re-checks and corrections. All numbers come from the submitted code.

## Contribution

Individual project. Mukhamedali Daniyaruly is responsible for every part (problem, code, experiments, report, demo), with the AI assistance described above.
