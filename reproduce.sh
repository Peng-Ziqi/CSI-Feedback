#!/usr/bin/env bash
# Run from a fresh clone. Every stage is explicit. Logs go to logs/, not results/.
set -euo pipefail
cd "$(dirname "$0")"
base=checkpoints/final_unified_tr38901_cr4.pt
prefix=checkpoints/onestep_video_swin_tr38901_cr4
w2=${prefix}_snrcond_repa05.pt
w4=${prefix}_snrcond_repa05_w4x4x8.pt
vit=${prefix}_vit_snrcond_repa05.pt
run_swin() {
    python test_onestep_video_swin_refiner.py --base-ckpt "$base" --refiner-ckpt "$w2" --use-snr-cond "$@"
}
case "${1:-}" in
    data)
        python data/prepare_dataset_tr38901_sionna.py --disable-pathloss --disable-shadow-fading --seed 42
        python data/flatten_tr38901_seq_to_frame.py
        ;;
    train)
        python train_final_unified_tr38901_frame.py --cr 4 --epochs 300
        python train_onestep_video_swin_refiner.py --base-ckpt "$base" --use-snr-cond --tag-suffix repa05
        python train_onestep_video_swin_refiner.py --base-ckpt "$base" --use-snr-cond --tag-suffix repa05 --window-size 4 4 8
        python train_onestep_vit_refiner.py --base-ckpt "$base" --use-snr-cond --tag-suffix repa05
        ;;
    validate)
        for a in 0.2 0.7 0.8 0.9 1.0; do
            run_swin --split val --alpha "$a" --guidance-scale 0.5 --out-csv "logs/val_alpha_sweep_all_snr_alpha$a.csv"
        done
        for g in 0.0 0.2 0.5 0.8 1.0; do
            run_swin --split val --alpha 0.9 --guidance-scale "$g" --out-csv "logs/val_guidance_sweep_alpha09_g$g.csv"
        done
        ;;
    test)
        run_swin --alpha 0.9 --out-csv logs/test_onestep_video_swin_tr38901_cr4_snrcond_repa05_g00_alpha09.csv
        python test_onestep_video_swin_refiner.py --use-snr-cond --base-ckpt "$base" --refiner-ckpt "$w4" --window-size 4 4 8 --alpha 0.9 --out-csv logs/test_onestep_video_swin_tr38901_cr4_snrcond_repa05_w4x4x8.csv
        python test_onestep_vit_refiner.py --base-ckpt "$base" --refiner-ckpt "$vit" --use-snr-cond --alpha 0.9 --out-csv logs/test_onestep_vit_tr38901_cr4_snrcond_repa05_alpha09_g00.csv
        python paired.py --out logs/paired_10db.csv
        ;;
    baselines)
        for model in csinet csinet_plus; do
            python train_csinet_tr38901_frame.py --model "$model"
            python test_sequence_csinet_tr38901.py --model "$model" --ckpt "checkpoints/${model}_awgn_tr38901_cr4.pt" --out-csv "logs/test_sequence_${model}_awgn_tr38901_cr4.csv"
        done
        python -m benchmarks.baselines.sd_csinet.train --batch-size 16
        python -m benchmarks.baselines.sd_csinet.test
        ;;
    ablate)
        python train_onestep_video_swin_refiner.py --base-ckpt "$base"
        python test_onestep_video_swin_refiner.py --base-ckpt "$base" --refiner-ckpt "${prefix}_nocond.pt" --alpha 0.2 --out-csv logs/test_onestep_video_swin_tr38901_cr4_nocond.csv
        run_swin --alpha 0.2 --out-csv logs/test_onestep_video_swin_tr38901_cr4_snrcond_repa05_guidance00.csv
        run_swin --alpha 0.9 --guidance-scale 0.5 --out-csv logs/test_onestep_video_swin_tr38901_cr4_snrcond_repa05_g05_alpha09.csv
        python train_video_swin_three_ablation.py --variant all
        python test_video_swin_three_ablation.py
        ;;
    rates)
        # A fresh training recipe for the additional compression factors.
        for cr in 8 16; do
            base="checkpoints/final_unified_tr38901_cr$cr.pt"
            w2="checkpoints/onestep_video_swin_tr38901_cr${cr}_snrcond_repa05.pt"
            python train_final_unified_tr38901_frame.py --cr "$cr" --epochs 300
            python train_onestep_video_swin_refiner.py --cr "$cr" --base-ckpt "$base" --use-snr-cond --tag-suffix repa05
            run_swin --cr "$cr" --alpha 0.9 --out-csv "logs/test_onestep_video_swin_tr38901_cr${cr}_snrcond_repa05_g00_alpha09.csv"
        done
        ;;
    profile)
        python -m benchmarks.complexity_analysis --load-checkpoints --measure-latency --out-csv logs/complexity_results.csv
        python -m benchmarks.window_ablation.benchmark_window_complexity --window-size 2 4 8 --window-size 4 4 8 --include-complete-pipeline --measure-latency --out-csv logs/window_complexity.csv
        ;;
    *)
        echo "Usage: bash reproduce.sh {data|train|validate|test|baselines|ablate|rates|profile}"
        exit 2
        ;;
esac
