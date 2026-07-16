python train.py \
    --gpu 2 \
    --pth_name FM.pth

python inference.py \
    --pth_path ./model_pth/FM1.pth  \
    --save_path ./sr_signal/ \
    --shots 1 \
    --batch_size 32 \
    --mode ptbxl --gpu 1

python evaluate.py \
    --gt_index ./dataset_index/test.txt \
    --pd_path ./sr_signal/ \
    --out_csv ./FM.csv