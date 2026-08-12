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
    --pd_path ./sr_signal_colored_noise/ \
    --out_csv ./FM.csv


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


# ITFAlign
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py --gpu 2 --pth_name FM_l1_itf_trend.pth    --component trend    --component_kernel_size 51 --use_itf
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train.py --gpu 3 --pth_name FM_l1_itf_periodic.pth --component periodic --component_kernel_size 51 --use_itf

python inference.py \
    --pth_path   ./model_pth/FM_l1_itf_trend.pth    --component   trend \
    --pth_path_2 ./model_pth/FM_l1_itf_periodic.pth --component_2 periodic \
    --component_kernel_size 51 --use_itf \
    --save_path ./sr_signal_l1_itf_trend_periodic/ \
    --shots 1 --batch_size 32 --mode ptbxl --gpu 1

python inference.py \
    --pth_path   ./model_pth/FM_l1_itf_trend.pth    --component   trend \
    --pth_path_2 ./model_pth/FM_l1_itf_periodic.pth --component_2 periodic \
    --component_kernel_size 51 --use_itf --num_steps 1 \
    --save_path ./sr_signal_l1_itf_trend_periodic/ \
    --shots 10 --batch_size 32 --mode ptbxl --gpu 3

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
python train.py --gpu 5 --pth_name FM_l1_periodic_colored.pth --component periodic --component_kernel_size 51 --sigma_min 0.2  --colored_noise

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_colored.pth    --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_colored.pth --component_2 periodic --sigma_min_2 0.2 \
    --component_kernel_size 51 --num_steps 1 --colored_noise \
    --save_path ./sr_signal_colored_noise/ --shots 10 --batch_size 32 --mode ptbxl --gpu 6

# noise kernel size
python train.py --gpu 3 --pth_name FM_l1_periodic_colored_k20.pth \
    --component periodic --component_kernel_size 51 --sigma_min 0.2 \
    --colored_noise --noise_kernel_size 20

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_colored.pth        --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_colored_k20.pth --component_2 periodic --sigma_min_2 0.2 \
    --noise_kernel_size_2 20 \
    --colored_noise --component_kernel_size 51 --num_steps 1 \
    --save_path ./sr_signal_colored_k20/ --shots 10 --batch_size 32 --mode ptbxl --gpu 6


# x0 added
# python train.py --gpu 5 --pth_name FM_x0_trend.pth    --component trend    --component_kernel_size 51 --parameterization x0
# python train.py --gpu 6 --pth_name FM_x0_periodic.pth --component periodic --component_kernel_size 51 --parameterization x0

# python inference.py \
#     --pth_path   ./model_pth/FM_x0_trend.pth    --component   trend    --parameterization x0 \
#     --pth_path_2 ./model_pth/FM_x0_periodic.pth --component_2 periodic \
#     --component_kernel_size 51 \
#     --save_path ./sr_signal_x0_trend_periodic/ \
#     --shots 1 --batch_size 32 --mode ptbxl --gpu 7

# python evaluate.py --pd_path ./sr_signal_x0_trend_periodic/ --out_csv ./FM_x0_trend_periodic.csv


# heun2 (not useful)
# python inference.py \
#     --pth_path ./model_pth/FM_l1.pth \
#     --save_path ./sr_signal_l1_heun2/ \
#     --shots 10 \
#     --batch_size 32 \
#     --mode ptbxl --gpu 1 \
#     --ode_method heun2

# self-correlation
# python inference.py \
#     --pth_path ./model_pth/FM_l1.pth \
#     --save_path ./sr_signal_l1_selfcorrect/ \
#     --shots 10 \
#     --batch_size 32 \
#     --mode ptbxl --gpu 1 \
#     --self_correct


# draw the trajectories
python trajectory_curvature.py \
    --pth_path   ./model_pth/FM_l1_trend_k51.pth    --component   trend \
    --pth_path_2 ./model_pth/FM_l1_periodic_k51.pth --component_2 periodic \
    --component_kernel_size 51 \
    --n_examples 8 --pick snr_extremes \
    --out_dir ./curvature_out/trend_periodic \
    --mode ptbxl --gpu 1
