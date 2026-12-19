# One-Step SNR-Conditioned Video-Swin Transformer for Compressed Feedback of Time-Varying CSI

**Ziqi Peng**

A frame-wise joint source–channel codec transmits eight CSI snapshots over a noisy feedback link. A Video-Swin Transformer predicts one residual correction for the entire sequence using the feedback SNR. Its local windows span two frames, four antenna positions and eight frequency positions on the latent grid.

## Paper results

Run the following command with Python 3.10 or newer to read the included results.

```bash
python -m pip install "numpy>=1.24"
python summarize.py --sweeps-only
```

| Paper method | Output label | Mean NMSE | Mean TCE |
| --- | --- | ---: | ---: |
| CsiNet | CsiNet | 0.071825 | 63.12479 |
| CsiNet-Plus | CsiNet-Plus | 0.065430 | 51.19853 |
| Transformer | Global | 0.041795 | 3.23778 |
| Video-Swin Transformer | Swin-2 | 0.038008 | 1.66090 |

Each value averages linear per-sequence ratios over the test set and then over 0, 5, 10, 15 and 20 dB at a compression ratio of four. The Video-Swin Transformer reduces mean NMSE by 9.06% and mean TCE by 48.70% relative to the Transformer.

- Table 1 uses [the simulation settings](results/meta_tr38901_seq.json).
- Tables 2 and 3 and Figure 3 use the five overall SNR rows for each of the four methods. The proposed model uses [these results](results/test_onestep_video_swin_tr38901_cr4_snrcond_repa05_g00_alpha09.csv).
- Table 4 follows the output labels `Unconditioned`, `Small step`, `Guided` and `Swin-2`, in that order.
- Table 5 and Figures 4 and 5 use the speed and scenario means. Scenario 0 denotes UMa and scenario 1 denotes UMi.

Additional experiments in this repository include the coarse decoder, SD-CsiNet, a four-frame attention window, other compression ratios, timing benchmarks and a paired test at 10 dB. Run `python summarize.py` to include the paired bootstrap estimates.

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

Run in a fresh working directory. The stages create `data/processed/`, `checkpoints/` and `logs/`. The supplied `results/` stays separate. Re-running training can overwrite outputs in the working directories. Only load trusted local PyTorch checkpoints. The default training settings target CUDA. The optional profiling results use a single RTX 4090. Measurements and trained weights can vary across hardware and software versions.

- `data/` contains the TR 38.901 UMa/UMi generator and frame conversion. Partitioning precedes flattening. Normalization uses the training maximum and clips all splits to [-1, 1].
- `models/` includes the frame codec, two CsiNet variants, global Transformer and Video Swin refiner. The codeword dimension is the number of real channel uses. The inference gate takes a source-dependent score. The decoder and conditioned refiner receive the specified SNR.
- `benchmarks/` provides the SD-CsiNet adaptation, operation counts and timing. The SD-CsiNet implementation follows Yin et al., [Self-Information Domain-Based Neural CSI Compression With Feature Coupling](https://doi.org/10.1109/TVT.2023.3272560), with eight frames, the full antenna–frequency grid, a tanh output and sequence-level power normalization.
- `results/val_*` contains the two sequential sweeps. The first varies alpha at guidance 0.5 and the second varies guidance at alpha 0.9. Inference uses a zero input state at tau 0.5.
- `results/test_*` contains per-SNR and subgroup results. The CR8 and CR16 files report NMSE and TCE before and after Swin-2 refinement at all five SNRs.
- `results/complexity_results_autodl_gpu.csv` records loaded-checkpoint timings. `results/window_complexity.csv` is a separate architecture-only comparison using initialized weights.
- `paired.py` shares each coarse reconstruction across the three refiners on CPU at 10 dB. `results/paired_10db.csv` includes sequence-level scores and mask lengths. `results/paired_environment.json` lists software versions and checksums of the inputs. After the test stage use `python summarize.py --paired logs/paired_10db.csv` to replace only the paired portion of the summary with the new run.

## Method references

The architecture builds on [CsiNet](https://arxiv.org/abs/1712.08919), [CsiNet-Plus](https://doi.org/10.1109/TWC.2020.2968430), [Swin Transformer](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html) and [Video Swin Transformer](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Video_Swin_Transformer_CVPR_2022_paper.html). Simulation follows the channel families in [3GPP TR 38.901](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/16.01.00_60/tr_138901v160100p.pdf).
