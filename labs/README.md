# Labs

Each lab has a notebook and a step-by-step guide. Open the notebook in your editor (VS Code or Cursor) with the
kernel **dataanalysis (3.13.1)**, or in JupyterLab, and keep the guide next to it: the guide shows, for every
cell, why you run it and what it should print. All commands are for the trainer's Mac; `RUN_ON_MAC.md` has
them on one page.

| Lab | When | Notebook | Guide |
|---|---|---|---|
| 1 Dataset preparation | Day 1, 10:45 | `Lab1_dataset_preparation.ipynb` | `Lab1_guide.md` |
| 2 Model evaluation and model selection | Day 1, 13:30 | `Lab2_model_evaluation.ipynb` | `Lab2_guide.md` |
| 3 Hyperparameter tuning in pipelines | Day 2, 10:45 | `Lab3_hyperparameter_tuning.ipynb` | `Lab3_guide.md` |
| 4 Imbalanced data, the threshold and the final model | Day 2, 13:30 and 15:15 | `Lab4_imbalance_and_final_model.ipynb` | `Lab4_guide.md` |
| 5 Reading training results | Day 3, 10:45 | `Lab5_reading_training_results.ipynb` | `Lab5_guide.md` |
| 6 Interpreting and explaining predictions | Day 3, 13:30 | `Lab6_interpreting_predictions.ipynb` | `Lab6_guide.md` |
| 6b Repairing a shortcut: from a high score to a useful model | Day 3, extension of Lab 6 | `Lab6b_repairing_a_shortcut.ipynb` | `Lab6b_guide.md` |
| 7 Serving a model as a REST API | Day 4, 10:45 | `Lab7_serving_a_model.ipynb` | `Lab7_guide.md` |
| 8 A page for users, an existing application, and packaging | Day 4, 13:30 | `Lab8_using_the_service.ipynb` | `Lab8_guide.md` |
| 8b Operating a deployed model | Day 4, 15:15 | `Lab8b_operating_a_model.ipynb` | `Lab8b_guide.md` |
| 9 An image model on the web: your computer, a tunnel, and Colab | Day 4, extension | `Lab9_an_image_model_on_the_web.ipynb` | `Lab9_guide.md` |

Labs 7, 8, 8b and 9 are different from the others: about half of each happens outside the notebook, in terminal
windows and in the browser, with the programs of the folders `service` (Lab 7), `apps` (Lab 8), and
`leaf_page` and `colab` (Lab 9).
Those steps are described in the guides, so keep the guide open. Labs 7, 8b and 9 start and stop their own
service or page, so *Restart Kernel and Run All Cells* works there (stop anything already on port 8000 or 8010
first; set `LAB7_AUTOSTART` or `LAB9_AUTOSTART` to `"0"` to start them by hand instead). Lab 8 needs its own
terminals for the Streamlit page and the register, so run it cell by cell.

Lab 6b is listed above, but its notebook, guide and `results/lab6b_cnn.keras` are not in this folder. Lab 9 uses
`results/lab5_cnn.keras` in its place, so its numbers differ from the guide.

Labs 3 to 5 and 6b write their results into the folder `results`, next to `data` and `labs`. The files are
included ready-made, so a later lab does not depend on having finished an earlier one. Lab 7 writes the
saved model into `service/models`, and Lab 8 a file into `apps`; they are included ready-made too.
