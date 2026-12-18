# One-Step SNR-Conditioned Video Swin Refinement for Time-Varying CSI Feedback

**Ziqi Peng**

A frame-wise joint source–channel codec transmits compressions of eight channel snapshots over a noisy link. At the receiver a Transformer estimates one residual correction for the entire sequence. Swin-2 and Swin-4 refer to the temporal window size. Both take eight frames.

## Check the reported results without training

Use Python 3.10 or newer. The summary reads the included CSV files and only needs NumPy.

```bash
python -m pip install "numpy>=1.24"
python summarize.py
```

The first part prints the five SNR points, group means and percentage reductions. The last part recomputes the paired estimates and 95% percentile intervals using 10,000 paired bootstrap samples with seed 2026. To inspect just the archived sweeps run `python summarize.py --sweeps-only`.

| Fourfold compression | Mean NMSE | Mean TCE |
| --- | ---: | ---: |
| CsiNet adaptation | 0.071825 | 63.12479 |
| CsiNet-Plus adaptation | 0.065430 | 51.19853 |
| SD-CsiNet adaptation | 0.110603 | 50.72908 |
| Coarse decoder | 0.067429 | 51.72759 |
| Global Transformer | 0.041795 | 3.23778 |
| Swin-2 | 0.038008 | 1.66090 |
| Swin-4 | 0.036995 | 1.53963 |

Each value averages the linear per-sequence ratios over the test set and then over 0, 5, 10, 15 and 20 dB. The reference coarse values come from the same run as Swin-2. Each subgroup evaluation samples feedback noise again. The controlled three-way ablation has its own retrained checkpoints. Compare its variants within that experiment.

## Inspect or rerun the models

From a fresh checkout, use an isolated Python environment. Install an appropriate PyTorch build for your hardware. The CPU smoke test checks model sizes, tensor shapes and equivalence of the two execution paths at zero guidance.

```bash
python -m pip install -r requirements.txt
python smoke.py
```

The repository includes the simulator, model definitions, training and evaluation scripts, and numerical results. The large CSI tensors and trained checkpoints are excluded. Generating the full data requires TensorFlow and Sionna PHY in addition to PyTorch. The fresh setup below follows [Sionna 1.2.2](https://pypi.org/project/sionna/1.2.2/) for Python 3.10–3.12. The archived dataset metadata reports TensorFlow 2.21.0, outside that release’s documented range. A regenerated simulation can differ from the archived realization. Allow at least 25 GB for both sequence and frame tensors, plus additional space for checkpoints. Full training is compute intensive. The summary and smoke test above require no simulation.

```bash
python -m pip install "sionna-no-rt==1.2.2" "tensorflow>=2.14,<2.20"
bash reproduce.sh data
bash reproduce.sh train
bash reproduce.sh validate
bash reproduce.sh test
bash reproduce.sh baselines
bash reproduce.sh ablate
bash reproduce.sh rates
bash reproduce.sh profile
```

Run in a fresh working directory. The stages create `data/processed/`, `checkpoints/` and `logs/`. The supplied `results/` stays separate. Re-running training can overwrite outputs in the working directories. Only load trusted local PyTorch checkpoints. The default training settings target CUDA. Profiling uses a single GPU and the paper reports measurements on an RTX 4090. Measurements and trained weights can vary across hardware and software versions.

- `data/` contains the TR 38.901 UMa/UMi generator and frame conversion. Partitioning precedes flattening. Normalization uses the training maximum and clips all splits to [-1, 1].
- `models/` includes the frame codec, two CsiNet variants, global Transformer and Video Swin refiner. The codeword dimension is the number of real channel uses. The inference gate takes a source-dependent score. The decoder and conditioned refiner receive the specified SNR.
- `benchmarks/` provides the SD-CsiNet adaptation, operation counts and timing. The SD-CsiNet implementation follows Yin et al., [Self-Information Domain-Based Neural CSI Compression With Feature Coupling](https://doi.org/10.1109/TVT.2023.3272560), with eight frames, the full antenna–frequency grid, a tanh output and sequence-level power normalization.
- `results/val_*` contains the two sequential sweeps. The first varies alpha at guidance 0.5 and the second varies guidance at alpha 0.9. Inference uses a zero input state at tau 0.5.
- `results/test_*` contains per-SNR and subgroup records. The CR8 and CR16 records include before/after errors. Their original refiner training histories are unavailable. The rates stage gives a fresh training recipe, so an exact checkpoint match at those rates is unverified.
- `results/complexity_results_autodl_gpu.csv` records loaded-checkpoint timings. `results/window_complexity.csv` is a separate architecture-only comparison using initialized weights.
- `paired.py` shares each coarse reconstruction across the three refiners on CPU at 10 dB. `results/paired_10db.csv` includes sequence-level scores and mask lengths. `results/paired_environment.json` lists software versions and checksums of the inputs. After the test stage use `python summarize.py --paired logs/paired_10db.csv` to replace only the paired portion of the summary with the new run.

## Method references

The architecture builds on [CsiNet](https://arxiv.org/abs/1712.08919), [CsiNet-Plus](https://doi.org/10.1109/TWC.2020.2968430), [Swin Transformer](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html) and [Video Swin Transformer](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Video_Swin_Transformer_CVPR_2022_paper.html). Simulation follows the channel families in [3GPP TR 38.901](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/16.01.00_60/tr_138901v160100p.pdf).
