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
    --pd_path ./sr_signal_l1_trend_periodic/ \
    --out_csv ./FM.csv


# new training config
python train.py --gpu 2 --pth_name FM_l1_trend_k51.pth    --component trend    --component_kernel_size 51
python train.py --gpu 3 --pth_name FM_l1_periodic_k51.pth --component periodic --component_kernel_size 51

python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_k51.pth    --component   trend \
    --pth_path_2 ./model_pth/FM_l1_periodic_k51.pth --component_2 periodic \
    --component_kernel_size 51 \
    --save_path ./sr_signal_l1_trend_periodic/ \
    --shots 1 \
    --batch_size 32 \
    --mode ptbxl --gpu 1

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