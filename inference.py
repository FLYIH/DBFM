import os, argparse
import torch
import yaml
import numpy as np
from model.main_model import ResShift
from model.denoising_model_small import ConditionalModel
from utils.dataloader import test_dataset, get_dataset_filelist, ecg_test_dataset
from tqdm import tqdm
import wfdb
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = "config/base.yaml"
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    opt = config["train"]
    ### set network ###
    base_model = ConditionalModel(config['train']['feats']).to(device)
    model = ResShift(base_model, config, device)
    
    
    ### input model checkpoint file ###
    model.load_state_dict(torch.load(opt['pth_path']))
    model.cuda()
    model.eval()

    ### save_path ###
    save_path = './sr_signal/'

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    mode = opt['mode']
    test_indexes = get_dataset_filelist(opt, mode=mode)
    if mode == 'test':
        test_dataset_inst = test_dataset(test_indexes, opt)
    elif mode == 'test_ecg':
        test_dataset_inst = ecg_test_dataset(test_indexes, opt)
    test_loader = torch.utils.data.DataLoader(test_dataset_inst, batch_size=1, shuffle=False)

    shots = 10  # Number of shots for multi-shot ensemble
    for cond, _, name in tqdm(test_loader, desc='Inference', unit=' signal'):
        cond = cond.to(device)
        # Multi-shot
        if shots > 1:
            output = 0
            for _ in range(shots):
                output += model.denoising(cond)
            output /= shots
        else:
            output = model.denoising(cond)

        output = torch.transpose(output, 1, 2).to(torch.float64).cpu().detach().numpy().squeeze()
        np.save(os.path.join(save_path, name[0] + '_sr.npy'), output)
    print('Finish inference process.')
