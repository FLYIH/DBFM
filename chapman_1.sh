python inference.py \
    --pth_path   ./model_pth/FM_l1_trend_mix_pow2.pth    --component   trend    --sigma_min 0.05 \
    --pth_path_2 ./model_pth/FM_l1_periodic_mix_pow2.pth  --component_2 periodic --sigma_min_2 0.2 \
    --component_kernel_size 51 --num_steps 1 \
    --save_path /data/member1/user_fanyi000/chapman_sr/sr_signal_mix_pow2_2/ --shots 1 --batch_size 32 --mode test_ecg --gpu 1

python evaluate_chapman.py --gt ./dataset_index/ecg_test.txt --pd /data/member1/user_fanyi000/chapman_sr/sr_signal_mix_pow2_2/ --out_csv ./fm_no_color_chapman12.csv
