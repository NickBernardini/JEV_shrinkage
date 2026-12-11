# E7: decision depth

**Question.** From which layer does a linear readout already decide as well as the whole model? A decision model can
then be cut after that layer, which shrinks it further (R_depth). How hard is the decision to learn from each layer
(MDL), and how many labelled examples does the shrinkage cost (label efficiency)?

**Method** (`run_layer_sweep.py`; definitions in `shrinklab/layers.py`, tests in `tests/test_layers.py` and
`tests/test_layer_sweep.py`). For every model of a ladder and every task, E1's items and prompts, the last-token
hidden state after every block (E1 used four depths):
* a logistic-regression probe at every block (C chosen on validation), on the GPU with `shrinklab/gpu_probe.py`
  (same objective as scikit-learn; self-check `python -m shrinklab.gpu_probe` passes on the Mac and the cluster);
* first sufficient layer l*: first block within 1 accuracy point of the last block on validation, confirmed on test
  by a non-inferiority test (5th percentile of the paired bootstrap difference ≥ −1 point); also by fixed-sequence
  testing on test alone (top down, stop at the first failure);
* size of the model cut after block l (embedding + l blocks + K-way head, `models.prefix_params`), R_depth;
* MDL online code length (Voita & Titov 2020) at up to 12 blocks (C chosen by cross-validation on the items already
  sent; probabilities mixed with a uniform code, weight 0.001);
* label-efficiency curves at the last block, l* and the best block: 8 … 4,096 and all 5,000 training items, 3 seeds.

**Run.** Cluster: `bash cluster/submit_e7_e9.sh depth` (one job per task and ladder, `cluster/e7_depth.sbatch`),
then copy `results_cluster/` back and run `python 04_experiments/E7_decision_depth/analyze_depth.py --results
04_experiments/E7_decision_depth/results_cluster --e1 04_experiments/E1_student_ladder/results_cluster`
(per ladder for the prompted references). Smoke test on the Mac: `run_layer_sweep.py --task boolq --models
EleutherAI/pythia-70m --n_train 600 --results /tmp/e7smoke`. Submitted 2026-11-24 (LAB_LOG).
