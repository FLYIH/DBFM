# traing for two branches
python train_resshift.py --gpu 5 --pth_name ResShift_trend_k51.pth    --component trend    --component_kernel_size 51
python train_resshift.py --gpu 6 --pth_name ResShift_periodic_k51.pth --component periodic --component_kernel_size 51

# merge inference
python inference_resshift.py \
    --pth_path   ./model_pth/ResShift_trend_k51.pth    --component   trend \
    --pth_path_2 ./model_pth/ResShift_periodic_k51.pth --component_2 periodic \
    --component_kernel_size 51 \
    --save_path ./sr_signal_resshift_trend_periodic/ \
    --shots 1 --batch_size 32 --mode ptbxl --gpu 7

# evaluation
python evaluate.py \
    --gt_index ./dataset_index/test.txt \
    --pd_path ./sr_signal_resshift_trend_periodic/ \
    --out_csv ./ResShift_trend_periodic.csv
