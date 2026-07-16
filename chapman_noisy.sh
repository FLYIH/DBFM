python inference.py --pth_path ./model_pth/DiSR-ECG-50.pth --save_path /data/member1/user_fanyi000/chapman_sr/sr_signal_diffusion_ecg_noisy/ --mode chapman --gpu 2
cd ..
cd ECG-Multi-Label
python test.py --sr_dir /data/member1/user_fanyi000/chapman_sr/sr_signal_diffusion_ecg_noisy --device cuda:2
cd ..
cd MSECG
python evaluate_chapman.py --gt ./dataset_index/ecg_test.txt --pd /data/member1/user_fanyi000/chapman_sr/sr_signal_diffusion_ecg_noisy/