python train.py \
    --gpu 7 \
    --pth_name FM_l1.pth

python inference.py \
    --pth_path ./model_pth/FM_l1.pth  \
    --save_path ./sr_signal_l1/ \
    --shots 10 \
    --batch_size 32 \
    --mode ptbxl --gpu 3

python evaluate.py \
    --gt_index ./dataset_index/test.txt \
    --pd_path ./sr_signal_t_pow2/ \
    --out_csv ./FM_tmp.csv

# new training config for trend and periodic
python train.py --gpu 2 --pth_name FM_l1_trend_k51.pth    --component trend    --component_kernel_size 51
python train.py --gpu 3 --pth_name FM_l1_periodic_k51.pth --component periodic --component_kernel_size 51

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_k51.pth    --component   trend \
    --pth_path_2 ./model_pth/FM_l1_periodic_k51.pth --component_2 periodic \
    --component_kernel_size 51 \
    --save_path ./sr_signal_l1_trend_periodic/ \
    --shots 10 \
    --batch_size 32 \
    --mode ptbxl --gpu 1

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_k51_best50.pth    --component   trend \
    --pth_path_2 ./model_pth/FM_l1_periodic_k51_best50.pth --component_2 periodic \
    --component_kernel_size 51 --num_steps 1 \
    --save_path ./sr_signal_trend_periodic_step1/ \
    --shots 10 --batch_size 32 --mode ptbxl --gpu 1


# ITFAlign (removed -- --use_itf no longer exists, code cleaned up; +0.05dB result kept for record only)
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py --gpu 2 --pth_name FM_l1_itf_trend.pth    --component trend    --component_kernel_size 51 --use_itf
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py --gpu 3 --pth_name FM_l1_itf_periodic.pth --component periodic --component_kernel_size 51 --use_itf

# python inference.py \
#     --pth_path   ./model_pth/FM_l1_itf_trend.pth    --component   trend \
#     --pth_path_2 ./model_pth/FM_l1_itf_periodic.pth --component_2 periodic \
#     --component_kernel_size 51 --use_itf \
#     --save_path ./sr_signal_l1_itf_trend_periodic/ \
#     --shots 1 --batch_size 32 --mode ptbxl --gpu 1

# python inference.py \
#     --pth_path   ./model_pth/FM_l1_itf_trend.pth    --component   trend \
#     --pth_path_2 ./model_pth/FM_l1_itf_periodic.pth --component_2 periodic \
#     --component_kernel_size 51 --use_itf --num_steps 1 \
#     --save_path ./sr_signal_l1_itf_trend_periodic/ \
#     --shots 10 --batch_size 32 --mode ptbxl --gpu 3

# sigma_min change
python train.py --gpu 4 --pth_name FM_l1_trend_sigma005.pth    --component trend    --component_kernel_size 51 --sigma_min 0.05
python train.py --gpu 5 --pth_name FM_l1_periodic_sigma02.pth --component periodic --component_kernel_size 51 --sigma_min 0.2

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_k51_best50.pth        --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_sigma02_best50.pth --component_2 periodic --sigma_min 0.2 \
    --component_kernel_size 51 --num_steps 1 \
    --save_path ./sr_signal_sigma_periodic00502/ --shots 10 --batch_size 32 --mode ptbxl --gpu 6

# color
python train.py --gpu 4 --pth_name FM_l1_trend_colored.pth    --component trend    --component_kernel_size 51 --sigma_min 0.05 --colored_noise
python train.py --gpu 6 --pth_name FM_l1_periodic03_colored.pth --component periodic --component_kernel_size 51 --sigma_min 0.3  --colored_noise

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_colored.pth    --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic03_colored.pth --component_2 periodic --sigma_min_2 0.3 \
    --component_kernel_size 51 --num_steps 1 --colored_noise \
    --save_path ./sr_signal_colored_noise03/ --shots 10 --batch_size 32 --mode ptbxl --gpu 6

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_colored.pth    --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_colored.pth --component_2 periodic --sigma_min_2 0.2 \
    --component_kernel_size 51 --num_steps 1 --colored_noise \
    --save_path ./sr_signal_colored_noise/ --shots 10 --batch_size 32 --mode test_clean --gpu 2

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_colored_best50.pth    --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic05_colored_best50.pth --component_2 periodic --sigma_min_2 0.5 \
    --component_kernel_size 51 --num_steps 1 --colored_noise \
    --save_path ./sr_signal_colored_noise/ --shots 10 --batch_size 32 --mode ptbxl --gpu 2

# next step
# 最極端版本：t=0 only
python train.py --gpu 6 --pth_name FM_l1_trend_t_zero.pth \
    --component trend --component_kernel_size 51 --sigma_min 0.05 --colored_noise \
    --time_dist zero

python train.py --gpu 4 --pth_name FM_l1_periodic_t_zero.pth \
    --component periodic --component_kernel_size 51 --sigma_min 0.2 --colored_noise \
    --time_dist zero

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_t_zero.pth   --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_t_zero.pth --component_2 periodic --sigma_min_2 0.2 \
    --component_kernel_size 51 --num_steps 1 --colored_noise \
    --save_path ./sr_signal_t_zero_test/ --shots 1 --batch_size 32 --mode ptbxl --gpu 3


# 軟性集中版本（γ=2，先測這個）
python train.py --gpu 4 --pth_name FM_l1_trend_t_pow2.pth \
    --component trend --component_kernel_size 51 --sigma_min 0.05 \
    --time_dist power --time_power_gamma 2

python train.py --gpu 3 --pth_name FM_l1_periodic_t_pow2.pth \
    --component periodic --component_kernel_size 51 --sigma_min 0.2  \
    --time_dist power --time_power_gamma 2

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_t_pow2.pth   --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_t_pow2.pth --component_2 periodic --sigma_min_2 0.2 \
    --component_kernel_size 51 --num_steps 1 \
    --save_path ./sr_signal_t_pow2/ --shots 1 --batch_size 32 --mode ptbxl --gpu 5

# ablation color (final edition)
python train.py --gpu 6 --pth_name FM_l1_trend_ablation_color.pth \
    --component trend --component_kernel_size 51 --sigma_min 0.05 \
    --time_dist zero

python train.py --gpu 5 --pth_name FM_l1_periodic_ablation_color.pth \
    --component periodic --component_kernel_size 51 --sigma_min 0.2 \
    --time_dist zero

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_ablation_color_best50.pth    --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_ablation_color_best50.pth --component_2 periodic --sigma_min_2 0.2 \
    --component_kernel_size 51 --num_steps 1 \
    --save_path ./sr_signal_ablation_color_best50/ --shots 1 --batch_size 32 --mode ptbxl --gpu 2

# ablation no trend period
python train.py --gpu 4 --pth_name FM_l1_none_t_zero.pth \
    --component none --sigma_min 0.2 \
    --time_dist zero

python inference.py \
    --pth_path ./model_pth/FM_l1_none_t_zero.pth --sigma_min 0.2 \
    --component none --num_steps 1 \
    --save_path ./sr_signal_none_t_zero/ --shots 1 --batch_size 32 --mode ptbxl --gpu 2


# ablation t uniform
python train.py --gpu 6 --pth_name FM_l1_trend_ablation_uniform.pth \
    --component trend --component_kernel_size 51 --sigma_min 0.05

python train.py --gpu 5 --pth_name FM_l1_periodic_ablation_uniform.pth \
    --component periodic --component_kernel_size 51 --sigma_min 0.2

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_ablation_uniform.pth    --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_ablation_uniform.pth --component_2 periodic --sigma_min_2 0.2 \
    --component_kernel_size 51 --num_steps 1 \
    --save_path ./sr_signal_ablation_uniform/ --shots 1 --batch_size 32 --mode ptbxl --gpu 2

# ablation t lognorm
python train.py --gpu 6 --pth_name FM_l1_trend_ablation_lognorm.pth \
    --component trend --component_kernel_size 51 --sigma_min 0.05 \
    --time_dist lognorm

python train.py --gpu 5 --pth_name FM_l1_periodic_ablation_lognorm.pth \
    --component periodic --component_kernel_size 51 --sigma_min 0.2 \
    --time_dist lognorm


python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_ablation_lognorm.pth    --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_ablation_lognorm.pth --component_2 periodic --sigma_min_2 0.2 \
    --component_kernel_size 51 --num_steps 1 \
    --save_path ./sr_signal_ablation_lognorm/ --shots 1 --batch_size 32 --mode ptbxl --gpu <n>

# γ=3 更集中 (skipped -- pow2 < zero monotonically, pow3 wouldn't beat zero either)
# python train.py --gpu <n> --pth_name FM_l1_periodic_t_pow3.pth \
#     --component periodic --component_kernel_size 51 --sigma_min 0.2 --colored_noise \
#     --time_dist power --time_power_gamma 3

# adaptive sigma (removed -- --sigma_adaptive no longer exists, code cleaned up; never actually run)
# python train.py --gpu 5 --pth_name FM_l1_periodic_sigma_adaptive.pth \
#     --component periodic --component_kernel_size 51 --sigma_min 0.2 --colored_noise \
#     --sigma_adaptive --sigma_adaptive_eref 0.1045 --sigma_adaptive_gamma 0.5 \
#     --sigma_adaptive_low 0.15 --sigma_adaptive_high 0.3


# draw the trajectories
python trajectory_curvature.py \
    --pth_path   ./model_pth/FM_l1_trend_k51.pth    --component   trend \
    --pth_path_2 ./model_pth/FM_l1_periodic_k51.pth --component_2 periodic \
    --component_kernel_size 51 \
    --n_examples 8 --pick snr_extremes \
    --out_dir ./curvature_out/trend_periodic \
    --mode ptbxl --gpu 1

# cpsc
python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_t_zero.pth   --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_t_zero.pth --component_2 periodic --sigma_min_2 0.2 \
    --component_kernel_size 51 --num_steps 1 --colored_noise \
    --save_path /data/member1/user_fanyi000/cpsc_sr/sr_signal_fm_cpsc_10/ --shots 10 --batch_size 32 --mode test_cpsc --gpu 7

python evaluate.py \
    --gt_index ./dataset_index/cpsc_test.txt \
    --pd_path /data/member1/user_fanyi000/cpsc_sr/sr_signal_fm_cpsc_10/ \
    --out_csv ./FM_cpsc_10.csv


# discriminative
python train_discriminative.py --gpu 3 --pth_name disc_trend.pth \
    --component trend --component_kernel_size 51

python train_discriminative.py --gpu 4 --pth_name disc_periodic.pth \
    --component periodic --component_kernel_size 51

python inference.py \
    --pth_path   ./model_pth/disc_trend_best50.pth    --component   trend \
    --pth_path_2 ./model_pth/disc_periodic_best50.pth --component_2 periodic \
    --component_kernel_size 51 --discriminative \
    --save_path ./sr_signal_discriminative/ --shots 1 --batch_size 32 --mode ptbxl --gpu <n>

# r = 4
python train.py --gpu 5 --pth_name FM_l1_trend_t_pow4.pth \
    --component trend --component_kernel_size 51 --sigma_min 0.05 \
    --time_dist power --time_power_gamma 4

python train.py --gpu 1 --pth_name FM_l1_periodic_t_pow4_new.pth \
    --component periodic --component_kernel_size 51 --sigma_min 0.2 \
    --time_dist power --time_power_gamma 4

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_t_pow4.pth    --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_t_pow4.pth --component_2 periodic --sigma_min_2 0.2 \
    --component_kernel_size 51 --num_steps 2 \
    --save_path ./sr_signal_t_pow4_test/ --shots 1 --batch_size 32 --mode ptbxl --gpu 5

python evaluate.py \
    --gt_index ./dataset_index/test.txt \
    --pd_path ./sr_signal_t_pow4_test/ \
    --out_csv ./FM_pow4.csv

# power schedule γ=4, no decomposition (single branch, whole signal)
python train.py --gpu 2 --pth_name FM_l1_none_t_pow4.pth \
    --component none --sigma_min 0.2 \
    --time_dist power --time_power_gamma 4

python inference.py \
    --pth_path ./model_pth/FM_l1_none_t_pow4_best50.pth --sigma_min 0.2 \
    --component none --num_steps 1 \
    --save_path ./sr_signal_none_t_pow4/ --shots 1 --batch_size 32 --mode ptbxl --gpu 2


# new
# mixture: 50% t=0 + 50% power γ=2
python train.py --gpu 2 --pth_name FM_l1_trend_mix_pow2.pth \
    --component trend --component_kernel_size 51 --sigma_min 0.05 \
    --time_dist mixture_power --time_power_gamma 2

python train.py --gpu 3 --pth_name FM_l1_periodic_mix_pow2.pth \
    --component periodic --component_kernel_size 51 --sigma_min 0.2 \
    --time_dist mixture_power --time_power_gamma 2

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_mix_pow2.pth    --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_mix_pow2.pth --component_2 periodic --sigma_min_2 0.2 \
    --component_kernel_size 51 --num_steps 1 \
    --save_path ./sr_signal_mix_pow2_1/ --shots 1 --batch_size 32 --mode ptbxl --gpu 0

python evaluate.py \
    --gt_index ./dataset_index/test.txt \
    --pd_path ./sr_signal_mix_pow2_1/ \
    --out_csv ./FM_mix_pow2_1.csv

# mixture: 50% t=0 + 50% power γ=4
python train.py --gpu 4 --pth_name FM_l1_trend_mix_pow4.pth \
    --component trend --component_kernel_size 51 --sigma_min 0.05 \
    --time_dist mixture_power --time_power_gamma 4

python train.py --gpu 5 --pth_name FM_l1_periodic_mix_pow4.pth \
    --component periodic --component_kernel_size 51 --sigma_min 0.2 \
    --time_dist mixture_power --time_power_gamma 4

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_mix_pow4.pth    --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_mix_pow4.pth --component_2 periodic --sigma_min_2 0.1 \
    --component_kernel_size 51 --num_steps 1 \
    --save_path ./sr_signal_mix_pow4_test/ --shots 1 --batch_size 32 --mode ptbxl --gpu 1

python evaluate.py \
    --gt_index ./dataset_index/test.txt \
    --pd_path ./sr_signal_mix_pow4_test/ \
    --out_csv ./FM_mix_pow4_test.csv

# no decomposition, mixture: 50% t=0 + 50% power γ=4
python train.py --gpu 7 --pth_name FM_l1_none_mix_pow2.pth \
    --component none --sigma_min 0.2 \
    --time_dist mixture_power --time_power_gamma 2

python inference.py \
    --pth_path ./model_pth/FM_l1_none_mix_pow2.pth --sigma_min 0.2 \
    --component none --num_steps 1 \
    --save_path ./sr_signal_none_mix_pow2/ --shots 1 --batch_size 32 --mode ptbxl --gpu <n>

python train.py --gpu 1 --pth_name FM_l1_none_mix_pow4.pth \
    --component none --sigma_min 0.2 \
    --time_dist mixture_power --time_power_gamma 4

python inference.py \
    --pth_path ./model_pth/FM_l1_none_mix_pow4.pth --sigma_min 0.2 \
    --component none --num_steps 1 \
    --save_path ./sr_signal_none_mix_pow4/ --shots 1 --batch_size 32 --mode ptbxl --gpu <n>

python evaluate.py \
    --gt_index ./dataset_index/test.txt \
    --pd_path ./sr_signal_none_mix_pow2/ \
    --out_csv ./FM_mix_none_pow2.csv

# ablation uniform
python train.py --gpu 3 --pth_name FM_l1_trend_mix_uniform.pth \
    --component trend --component_kernel_size 51 --sigma_min 0.05 \
    --time_dist mixture_uniform

python train.py --gpu 4 --pth_name FM_l1_periodic_mix_uniform.pth \
    --component periodic --component_kernel_size 51 --sigma_min 0.2 \
    --time_dist mixture_uniform

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_mix_uniform.pth    --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_mix_uniform.pth --component_2 periodic --sigma_min_2 0.2 \
    --component_kernel_size 51 --num_steps 1 \
    --save_path ./sr_signal_mix_uniform/ --shots 1 --batch_size 32 --mode ptbxl --gpu <n>

python evaluate.py \
    --gt_index ./dataset_index/test.txt \
    --pd_path ./sr_signal_mix_uniform/ \
    --out_csv ./FM_mix_uniform.csv


# mixture_uniform (50% t=0 + 50% uniform), no decomposition
python train.py --gpu 5 --pth_name FM_l1_none_mix_uniform.pth \
    --component none --sigma_min 0.2 \
    --time_dist mixture_uniform

python inference.py \
    --pth_path ./model_pth/FM_l1_none_mix_uniform.pth --sigma_min 0.2 \
    --component none --num_steps 1 \
    --save_path ./sr_signal_none_mix_uniform/ --shots 1 --batch_size 32 --mode ptbxl --gpu <n>

python evaluate.py \
    --gt_index ./dataset_index/test.txt \
    --pd_path ./sr_signal_none_mix_uniform/ \
    --out_csv ./FM_none_mix_uniform.csv

# plain uniform (no mixture, baseline t schedule), no decomposition
python train.py --gpu <n> --pth_name FM_l1_none_uniform.pth \
    --component none --sigma_min 0.2 \
    --time_dist uniform

python inference.py \
    --pth_path ./model_pth/FM_l1_none_uniform_best50.pth --sigma_min 0.2 \
    --component none --num_steps 1 \
    --save_path ./sr_signal_none_uniform/ --shots 1 --batch_size 32 --mode ptbxl --gpu <n>

python evaluate.py \
    --gt_index ./dataset_index/test.txt \
    --pd_path ./sr_signal_none_uniform/ \
    --out_csv ./FM_none_uniform.csv

# half
python train.py --gpu 5 --pth_name FM_l1_trend_mix_pow2_half.pth \
    --model half --component trend --component_kernel_size 51 --sigma_min 0.05 \
    --time_dist mixture_power --time_power_gamma 2

python train.py --gpu 6 --pth_name FM_l1_periodic_mix_pow2_half.pth \
    --model half --component periodic --component_kernel_size 51 --sigma_min 0.2 \
    --time_dist mixture_power --time_power_gamma 2

python inference.py --model half \
    --pth_path   ./model_pth/FM_l1_trend_mix_pow2_half.pth    --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_mix_pow2_half.pth --component_2 periodic --sigma_min_2 0.2 \
    --component_kernel_size 51 --num_steps 1 \
    --save_path ./sr_signal_mix_pow2_half/ --shots 1 --batch_size 32 --mode ptbxl --gpu 0

python evaluate.py \
    --gt_index ./dataset_index/test.txt \
    --pd_path ./sr_signal_mix_pow2_half/ \
    --out_csv ./FM_half.csv

# half 2
python train.py --gpu 2 --pth_name FM_trend_f40.pth --feats 40 \
    --component trend --component_kernel_size 51 --sigma_min 0.05 \
    --time_dist mixture_power --time_power_gamma 2

python train.py --gpu 1 --pth_name FM_periodic_f64.pth --feats 64 \
    --component periodic --component_kernel_size 51 --sigma_min 0.2 \
    --time_dist mixture_power --time_power_gamma 2

python inference.py \
    --pth_path   ./model_pth/FM_trend_f40.pth    --component   trend    --sigma_min 0.05 --feats 40 \
    --pth_path_2 ./model_pth/FM_periodic_f64.pth --component_2 periodic --sigma_min_2 0.2 --feats_2 64 \
    --component_kernel_size 51 --num_steps 1 \
    --save_path ./sr_signal_asym_40_64/ --shots 1 --batch_size 32 --mode ptbxl --gpu 0

python evaluate.py \
    --gt_index ./dataset_index/test.txt \
    --pd_path ./sr_signal_asym_40_64/ \
    --out_csv ./FM_half.csv

# lite
python train.py --gpu 5 --pth_name FM_trend_lite56.pth --model lite --feats 56 \
    --component trend --component_kernel_size 51 --sigma_min 0.05 \
    --time_dist mixture_power --time_power_gamma 2

python train.py --gpu 6 --pth_name FM_periodic_lite80.pth --model lite --feats 80 \
    --component periodic --component_kernel_size 51 --sigma_min 0.2 \
    --time_dist mixture_power --time_power_gamma 2

python inference.py --model lite \
    --pth_path   ./model_pth/FM_trend_lite56_best50.pth    --component   trend    --sigma_min 0.05 --feats 56 \
    --pth_path_2 ./model_pth/FM_periodic_lite80_best50.pth --component_2 periodic --sigma_min_2 0.2 --feats_2 80 \
    --component_kernel_size 51 --num_steps 1 \
    --save_path ./sr_signal_lite_56_80/ --shots 1 --batch_size 32 --mode ptbxl --gpu 0

python evaluate.py \
    --gt_index ./dataset_index/test.txt \
    --pd_path ./sr_signal_lite_56_80/ \
    --out_csv ./FM_half1.csv

# single 
python train.py --gpu 5 --pth_name FM_trend_single.pth --model single \
    --component trend --component_kernel_size 51 --sigma_min 0.05 \
    --time_dist mixture_power --time_power_gamma 2

python train.py --gpu 6 --pth_name FM_periodic_single.pth --model single \
    --component periodic --component_kernel_size 51 --sigma_min 0.2 \
    --time_dist mixture_power --time_power_gamma 2

python inference.py --model single \
    --pth_path   ./model_pth/FM_trend_single.pth    --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_periodic_single.pth --component_2 periodic --sigma_min_2 0.2 \
    --component_kernel_size 51 --num_steps 1 \
    --save_path ./sr_signal_single/ --shots 1 --batch_size 32 --mode ptbxl --gpu 0
