# ML-ToT — course folder

Training of Trainers on Machine Learning (ITLML801) · Rwanda Polytechnic ·
14–18 December 2026 · JICA Rwanda QUEST Project

**Start here:** open `env/setup_guide.md` and follow it step by step.

**Day 5 project:** `project/README.md` shows how to run the three projects step by step.

```
ML-ToT
├── README.md           this file
├── env
│   ├── setup_guide.md      how to install everything (30–45 minutes)
│   ├── requirements.txt    the exact package versions
│   ├── requirements.in     the short list requirements.txt is generated from
│   ├── verify_env.ipynb    run this once to check your laptop
│   └── img                 screenshots used in the guide
├── data
│   ├── DATA_README.md      what the datasets are and where they come from
│   ├── student             student performance table (Days 1, 2, 4, 5)
│   ├── maize_leaves        800 maize-leaf photographs (Day 3)
│   ├── maize_leaves.csv    list of the photographs with their class
│   └── prepare_data.py     how the files were produced (not needed for the labs)
├── labs                Labs 1–8: notebooks and step-by-step guides
├── results             what the labs save: tuning log, best settings, final model, trained network (Labs 3 to 5)
├── service             the web service of Day 4: FastAPI programs, the saved model, tests (Labs 7 and 8)
├── apps                what uses the service: a page for teachers and a school register (Lab 8)
└── project             Day 5, the team project: the brief, the notebook every team starts from, the forms
```

Software: Python 3.11, TensorFlow 2.20.0 (Keras 3.15.1), scikit-learn 1.9.1,
pandas 3.1.1, FastAPI 0.163.1, Streamlit 1.67.0. The full list is in `env/requirements.txt`.

Trainer: Dr. Yi SUN, Kobe Institute of Computing · sun@kic.ac.jp
