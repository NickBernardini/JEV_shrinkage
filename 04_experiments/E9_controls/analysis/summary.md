# E9 controls

Shrink ratios use the conservative convention (smaller of zero- and 5-shot, above the noise against both).

## 1. Instruction-tuned vs base prompting: ratios for E1's best Qwen2.5 decision models

| task | against base prompting | against instruction-tuned prompting |
|---|---|---|
| boolq | Qwen2.5-0.5B 5.72x (0.817), Qwen2.5-1.5B 3.29x (0.848), Qwen2.5-3B 1.25x (0.823), Qwen2.5-7B 1.47x (0.867) | Qwen2.5-0.5B 9.84x (0.817), Qwen2.5-3B 2.16x (0.823) |
| boolq_closed | Qwen2.5-1.5B 5.13x (0.675), Qwen2.5-3B 2.88x (0.660), Qwen2.5-7B 1.32x (0.690) | Qwen2.5-1.5B 6.76x (0.675), Qwen2.5-3B 3.72x (0.660), Qwen2.5-7B 1.73x (0.690) |
| mmlu | Qwen2.5-0.5B 1x (0.482), Qwen2.5-1.5B 0.82x (0.599), Qwen2.5-3B 0.435x (0.606), Qwen2.5-7B 0.451x (0.644), Qwen2.5-14B 0.299x (0.663) | Qwen2.5-0.5B 1.19x (0.482), Qwen2.5-1.5B 1.18x (0.599), Qwen2.5-3B 0.638x (0.606), Qwen2.5-7B 0.576x (0.644), Qwen2.5-14B 0.384x (0.663) |
| typed_all | Qwen2.5-0.5B >29.9x (0.688), Qwen2.5-1.5B >9.57x (0.783), Qwen2.5-3B >6.17x (0.728), Qwen2.5-7B >2.72x (0.744), Qwen2.5-14B >1.38x (0.759) | Qwen2.5-0.5B 28.6x (0.688), Qwen2.5-1.5B >9.57x (0.783), Qwen2.5-3B >6.17x (0.728), Qwen2.5-7B >2.72x (0.744), Qwen2.5-14B >1.38x (0.759) |
| typed_noul | Qwen2.5-1.5B >9.57x (0.843), Qwen2.5-7B >2.72x (0.847), Qwen2.5-14B >1.06x (0.828) | Qwen2.5-0.5B 29.4x (0.775), Qwen2.5-1.5B >9.57x (0.843), Qwen2.5-7B >2.72x (0.847), Qwen2.5-14B >1.06x (0.828) |

## 2. Generative fine-tuning (whole language model) vs E1's decision models (K-way head)

Accuracy and bits differences: generative minus decision, same base model and items (90% interval).

| ladder | task | model | acc gen | acc dec | difference | bits gen | bits dec | format bits prompted -> fine-tuned |
|---|---|---|---|---|---|---|---|---|
| pythia | ag_news | pythia-70m | 0.896 | 0.902 | -0.005 [-0.013, +0.002] | 1.578 | 1.595 | 8.90 -> 0.000 |
| pythia | ag_news | pythia-160m | 0.911 | 0.917 | -0.006 [-0.013, +0.001] | 1.634 | 1.647 | 5.19 -> 0.000 |
| pythia | ag_news | pythia-410m | 0.923 | 0.927 | -0.004 [-0.011, +0.003] | 1.662 | 1.678 | 5.20 -> 0.000 |
| pythia | ag_news | pythia-1b | 0.919 | 0.924 | -0.005 [-0.013, +0.003] | 1.659 | 1.677 | 5.01 -> 0.000 |
| pythia | ag_news | pythia-1.4b | 0.923 | 0.925 | -0.002 [-0.009, +0.005] | 1.664 | 1.685 | 4.09 -> 0.001 |
| pythia | anli | pythia-70m | 0.366 | 0.364 | +0.003 [-0.019, +0.022] | 0.026 | 0.026 | 8.62 -> 0.001 |
| pythia | anli | pythia-160m | 0.416 | 0.362 | +0.054 [+0.034, +0.074] | 0.061 | 0.027 | 5.26 -> 0.000 |
| pythia | anli | pythia-410m | 0.422 | 0.406 | +0.016 [-0.001, +0.033] | 0.075 | 0.058 | 6.64 -> 0.001 |
| pythia | anli | pythia-1b | 0.426 | 0.407 | +0.019 [+0.002, +0.037] | 0.076 | 0.070 | 4.02 -> 0.000 |
| pythia | anli | pythia-1.4b | 0.438 | 0.421 | +0.017 [+0.000, +0.033] | 0.083 | 0.083 | 5.22 -> 0.000 |
| pythia | boolq | pythia-70m | 0.650 | 0.643 | +0.007 [-0.011, +0.025] | 0.054 | 0.045 | 6.25 -> 0.000 |
| pythia | boolq | pythia-160m | 0.679 | 0.676 | +0.004 [-0.013, +0.020] | 0.094 | 0.094 | 3.76 -> 0.000 |
| pythia | boolq | pythia-410m | 0.776 | 0.754 | +0.021 [+0.008, +0.035] | 0.232 | 0.225 | 3.04 -> 0.000 |
| pythia | boolq | pythia-1b | 0.770 | 0.727 | +0.043 [+0.029, +0.058] | 0.243 | 0.181 | 3.11 -> 0.000 |
| pythia | boolq | pythia-1.4b | 0.790 | 0.781 | +0.009 [-0.003, +0.021] | 0.291 | 0.293 | 2.75 -> 0.000 |
| pythia | boolq_closed | pythia-70m | 0.624 | 0.635 | -0.011 [-0.025, +0.003] | 0.024 | 0.024 | 5.53 -> 0.000 |
| pythia | boolq_closed | pythia-160m | 0.626 | 0.617 | +0.010 [-0.007, +0.028] | 0.021 | 0.009 | 3.08 -> 0.000 |
| pythia | boolq_closed | pythia-410m | 0.613 | 0.643 | -0.030 [-0.046, -0.013] | 0.013 | 0.042 | 2.04 -> 0.000 |
| pythia | boolq_closed | pythia-1b | 0.629 | 0.623 | +0.007 [-0.011, +0.025] | 0.030 | 0.022 | 3.19 -> 0.000 |
| pythia | boolq_closed | pythia-1.4b | 0.638 | 0.634 | +0.004 [-0.013, +0.019] | 0.041 | 0.040 | 1.81 -> 0.000 |
| pythia | imdb | pythia-70m | 0.883 | 0.844 | +0.040 [+0.028, +0.051] | 0.593 | 0.492 | 13.90 -> 0.000 |
| pythia | imdb | pythia-160m | 0.906 | 0.904 | +0.002 [-0.007, +0.010] | 0.649 | 0.659 | 10.32 -> 0.000 |
| pythia | imdb | pythia-410m | 0.921 | 0.927 | -0.006 [-0.015, +0.001] | 0.692 | 0.727 | 7.19 -> 0.000 |
| pythia | imdb | pythia-1b | 0.937 | 0.939 | -0.002 [-0.009, +0.006] | 0.741 | 0.756 | 11.62 -> 0.000 |
| pythia | imdb | pythia-1.4b | 0.936 | 0.939 | -0.002 [-0.009, +0.005] | 0.748 | 0.765 | 7.18 -> 0.000 |
| pythia | mmlu | pythia-70m | 0.254 | 0.245 | +0.009 [-0.013, +0.029] | 0.004 | 0.003 | 5.15 -> 0.000 |
| pythia | mmlu | pythia-160m | 0.269 | 0.265 | +0.004 [-0.017, +0.024] | 0.006 | 0.004 | 4.20 -> 0.001 |
| pythia | mmlu | pythia-410m | 0.300 | 0.282 | +0.018 [-0.005, +0.041] | 0.019 | 0.010 | 0.78 -> 0.001 |
| pythia | mmlu | pythia-1b | 0.357 | 0.254 | +0.103 [+0.082, +0.126] | 0.061 | 0.005 | 0.29 -> 0.000 |
| pythia | mmlu | pythia-1.4b | 0.355 | 0.270 | +0.085 [+0.061, +0.110] | 0.091 | 0.006 | 0.25 -> 0.001 |
| pythia | typed_all | pythia-70m | 0.514 | 0.598 | -0.084 [-0.102, -0.066] | 0.027 | 0.196 | 5.09 -> 0.001 |
| pythia | typed_all | pythia-160m | 0.610 | 0.638 | -0.028 [-0.045, -0.011] | 0.233 | 0.265 | 5.38 -> 0.001 |
| pythia | typed_all | pythia-410m | 0.724 | 0.690 | +0.034 [+0.019, +0.048] | 0.506 | 0.380 | 1.53 -> 0.000 |
| pythia | typed_all | pythia-1b | 0.705 | 0.643 | +0.061 [+0.046, +0.079] | 0.513 | 0.293 | 0.87 -> 0.001 |
| pythia | typed_all | pythia-1.4b | 0.731 | 0.693 | +0.038 [+0.025, +0.051] | 0.551 | 0.435 | 0.69 -> 0.000 |
| pythia | typed_noul | pythia-70m | 0.693 | 0.727 | -0.033 [-0.065, -0.002] | 0.020 | 0.061 | 6.85 -> 0.000 |
| pythia | typed_noul | pythia-160m | 0.770 | 0.762 | +0.008 [-0.020, +0.035] | 0.164 | 0.132 | 3.53 -> 0.000 |
| pythia | typed_noul | pythia-410m | 0.810 | 0.745 | +0.065 [+0.037, +0.093] | 0.242 | 0.127 | 6.22 -> 0.000 |
| pythia | typed_noul | pythia-1b | 0.790 | 0.788 | +0.002 [-0.027, +0.030] | 0.220 | 0.183 | 3.49 -> 0.001 |
| pythia | typed_noul | pythia-1.4b | 0.765 | 0.780 | -0.015 [-0.043, +0.015] | 0.237 | 0.194 | 2.91 -> 0.001 |
| qwen | boolq | Qwen2.5-0.5B | 0.813 | 0.817 | -0.004 [-0.015, +0.008] | 0.326 | 0.337 | 0.83 -> 0.000 |
| qwen | boolq | Qwen2.5-1.5B | 0.845 | 0.848 | -0.003 [-0.013, +0.007] | 0.402 | 0.428 | 0.52 -> 0.000 |
| qwen | boolq_closed | Qwen2.5-0.5B | 0.643 | 0.648 | -0.005 [-0.021, +0.011] | 0.053 | 0.045 | 1.44 -> 0.000 |
| qwen | boolq_closed | Qwen2.5-1.5B | 0.683 | 0.675 | +0.008 [-0.009, +0.024] | 0.093 | 0.084 | 1.17 -> 0.000 |
| qwen | mmlu | Qwen2.5-0.5B | 0.491 | 0.482 | +0.009 [-0.005, +0.022] | 0.316 | 0.253 | 0.07 -> 0.000 |
| qwen | mmlu | Qwen2.5-1.5B | 0.620 | 0.599 | +0.021 [+0.006, +0.034] | 0.607 | 0.544 | 0.00 -> 0.000 |
| qwen | typed_all | Qwen2.5-0.5B | 0.714 | 0.688 | +0.026 [+0.013, +0.040] | 0.561 | 0.452 | 0.05 -> 0.000 |
| qwen | typed_all | Qwen2.5-1.5B | 0.791 | 0.783 | +0.007 [-0.004, +0.018] | 0.753 | 0.723 | 0.01 -> 0.000 |
| qwen | typed_noul | Qwen2.5-0.5B | 0.822 | 0.775 | +0.047 [+0.022, +0.073] | 0.295 | 0.199 | 1.14 -> 0.001 |
| qwen | typed_noul | Qwen2.5-1.5B | 0.840 | 0.843 | -0.003 [-0.025, +0.018] | 0.396 | 0.386 | 1.34 -> 0.001 |

Ratios (fine-tuned families only, sizes 70M-1.4B / 0.5B-1.5B):

| ladder | task | generative fine-tuning (size = whole model) | decision fine-tuning (K-way head) |
|---|---|---|---|
| pythia | ag_news | pythia-70m >168x (0.896), pythia-160m >73x (0.911), pythia-410m >29.2x (0.923), pythia-1b >11.7x (0.919), pythia-1.4b >8.37x (0.923) | pythia-70m >265x (0.902), pythia-160m >95.8x (0.917), pythia-410m >33.5x (0.927), pythia-1b >13x (0.924), pythia-1.4b >9.03x (0.925) |
| pythia | anli | pythia-160m >73x (0.416), pythia-410m >29.2x (0.422), pythia-1b >11.7x (0.426), pythia-1.4b >8.37x (0.438) | pythia-410m >33.5x (0.406), pythia-1b >13x (0.407), pythia-1.4b >9.03x (0.421) |
| pythia | boolq | pythia-410m >29.2x (0.776), pythia-1b >11.7x (0.770), pythia-1.4b >8.37x (0.790) | pythia-410m >33.5x (0.754), pythia-1b >13x (0.727), pythia-1.4b >9.03x (0.781) |
| pythia | boolq_closed | – | – |
| pythia | imdb | pythia-70m 67.7x (0.883), pythia-160m 37.8x (0.906), pythia-410m 23.8x (0.921) | pythia-70m 60.6x (0.844), pythia-160m 48.8x (0.904) |
| pythia | mmlu | pythia-1b >11.7x (0.357), pythia-1.4b >8.37x (0.355) | – |
| pythia | typed_all | pythia-70m >168x (0.514), pythia-160m >73x (0.610), pythia-410m >29.2x (0.724), pythia-1b >11.7x (0.705), pythia-1.4b >8.37x (0.731) | pythia-70m >265x (0.598), pythia-160m >95.8x (0.638), pythia-410m >33.5x (0.690), pythia-1b >13x (0.643), pythia-1.4b >9.03x (0.693) |
| pythia | typed_noul | pythia-160m >73x (0.770), pythia-410m >29.2x (0.810), pythia-1b >11.7x (0.790), pythia-1.4b >8.37x (0.765) | pythia-70m >265x (0.727), pythia-160m >95.8x (0.762), pythia-410m >33.5x (0.745), pythia-1b >13x (0.788), pythia-1.4b >9.03x (0.780) |
| qwen | boolq | Qwen2.5-0.5B 5.5x (0.813), Qwen2.5-1.5B 3.07x (0.845) | Qwen2.5-0.5B 5.72x (0.817), Qwen2.5-1.5B 3.29x (0.848) |
| qwen | boolq_closed | Qwen2.5-0.5B 12x (0.643), Qwen2.5-1.5B 5.61x (0.683) | Qwen2.5-0.5B 12.6x (0.648), Qwen2.5-1.5B 5.13x (0.675) |
| qwen | mmlu | Qwen2.5-0.5B 1x (0.491), Qwen2.5-1.5B 0.987x (0.620) | Qwen2.5-0.5B 1x (0.482), Qwen2.5-1.5B 0.82x (0.599) |
| qwen | typed_all | Qwen2.5-0.5B >29.9x (0.714), Qwen2.5-1.5B >9.57x (0.791) | Qwen2.5-0.5B >29.9x (0.688), Qwen2.5-1.5B >9.57x (0.783) |
| qwen | typed_noul | Qwen2.5-0.5B >29.9x (0.822), Qwen2.5-1.5B >9.57x (0.840) | Qwen2.5-1.5B >9.57x (0.843) |
