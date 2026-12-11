# Notebooks

The final report notebook is [`Project_Notebook_Group7.ipynb`](../Project_Notebook_Group7.ipynb) in the repo root: the whole project in one file (code, outputs, glossary, links), runnable in Colab on a CPU. The APA report and a PDF of that notebook are in [`report/`](../report).

| Notebook | Where | What it does |
|---|---|---|
| `indofashion_full_pipeline.ipynb` | local | Data pipeline, SVM, SmallCNN, ResNet-50, tuning (E1 + E2) |
| `03_cnn_models.ipynb` | local | CNN training (E2) |
| `colab/04_modern_model_colab.ipynb` | Colab | EfficientNet-B0 training on the full data (E3) |
| `colab/05_results_colab.ipynb` | Colab | Final test run, comparison table, figures, error analysis, Grad-CAM (E3) |
| `local/04_modern_model_local.ipynb` | local | Same as the Colab 04, for checking the code on the committed sample |
| `local/05_results_local.ipynb` | local | Same as the Colab 05, run on whatever data/checkpoints are on this machine |

## Colab

Both Colab notebooks use `MyDrive/course6_team_project_files/`, which holds the team's checkpoints
(`small_cnn/`, `resnet50_stage2/`, ...). New outputs are saved there too.

Data: if `dataset_256.zip` is in that folder it is unzipped; otherwise the first run rebuilds the
dataset with the data pipeline (about an hour) and saves the zip there for later sessions.

Order: run `04_modern_model_colab` (GPU runtime), then `05_results_colab` once.

## Local

Checkpoints go in `results/` (not in git: `*.pt` is ignored). With only the small committed sample in
`data/dataset_256`, the local notebooks write to `results/_sample_check/` instead, so preview numbers
never mix with the real ones.
