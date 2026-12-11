# E13: Shannon information across the two readouts (overnight, 29–30 Nov 2026)

Uses the E11/E12 models; no extra training (only linear probes).

1. **Answer bits**: usable information I_V = H_floor − CE (bits per decision; `shrinklab/info.py`, cross-fitted
   temperature; for untrained prompted models also a cross-fitted per-answer bias) for every model, regime and variant
   (`analyze_e13.py`, from the saved test scores).
2. **Per-layer answer bits and MDL** (`run_e13_probes.py layers`): E7's sweep (a probe after every block, C on
   validation, Voita–Titov online code) on the frozen base, DM full, LM full, DM l* and LM l*.
3. **Input bits**: E10's code length of the inputs' own text, measured inside the E11/E12 jobs right after each model
   is saved (`eqlib.measure_bits`), and for the pretrained model whole and cut in `run_base.py`. A DM backbone is
   measured with the pretrained final norm and output layer re-attached.
4. **Complementarity**: pooling the LM and the DM of the same regime (`info.complementarity`).
5. **Cross-task retention** (`run_e13_probes.py retention`): probes for every task's labels on each trained model's
   final hidden state, in usable bits, against the frozen model.

`analyze_e13.py` writes `analysis/` (tables, figures, `summary.md`) and copies the tables and figures to `06_results/`
under new names (`e11_*`, `e12_*`, `e13_*`).
