"""shrinklab: shared code for the JEV shrinkage study (9.520/6.7910, group 13).

Modules
  paths    folder layout
  params   model ladders and the output-head factor R_head
  curves   accuracy-vs-size curves, matched-accuracy shrink ratios, the law log10 R(u) = Delta + delta*logit(u)
  metrics  accuracy, log loss, Brier, ECE, temperature, AUROC (round-1 conventions)
  data     tasks in one format + prompt templates + input truncation (E3)
  models   loading models, parameter counts, prompted scoring, probe features, fine-tuning
"""

__version__ = "0.1.0"
