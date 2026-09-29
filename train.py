### import library ###
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import os
import yaml
import argparse
from model.main_model import FlowMatching
from model.main_model import EMA
from utils.dataloader import get_loader, test_dataset, get_dataset_filelist
from utils.generate_index import generate
import numpy as np
from tqdm import tqdm
from torchinfo import summary
import matplotlib
import matplotlib.pyplot as plt
import math

############################################
def train(model, config, train_loader, device, valid_loader=None, valid_epoch_interval=5, foldername="", pth_name="FM1.pth", early_stop_epoch=50):
    optimizer = Adam(model.parameters(), lr=config["lr"])
    ema = EMA(0.99)
    ema.register(model)

    if foldername != "":
        output_path = os.path.join(foldername, pth_name)
        name, ext = os.path.splitext(pth_name)
        early_output_path = os.path.join(foldername, f"{name}_best{early_stop_epoch}{ext}")

    scheduler_type = config.get("scheduler", "cosine").lower()

    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=150, gamma=.1
    )
    
    alpha_target = config.get("alpha_target", 0.02) 
    warmup_epochs = config.get("warmup_epochs", 3)
    sched_mode    = config.get("curriculum_mode", "cosine")
    steps_per_epoch    = len(train_loader)
    total_warmup_steps = warmup_epochs * steps_per_epoch

    best_valid_loss = 1e10
    best_valid_loss_early = 1e10
    train_losses = []
    val_losses = []
    
    for epoch_no in range(config["epochs"]):
        avg_loss = 0
        model.train()
        
        with tqdm(train_loader) as it:
            for batch_no, (noisy_batch, clean_batch) in enumerate(it, start=1):
                clean_batch, noisy_batch = clean_batch.to(device), noisy_batch.to(device)
                
                optimizer.zero_grad()
                
                loss = model(clean_batch, noisy_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                avg_loss += loss.item()

                ema.update(model)

                it.set_postfix(
                    ordered_dict={
                        "avg_epoch_loss": avg_loss / batch_no,
                        "epoch": epoch_no,
                    },
                    refresh=True,
                )
            avg_epoch_train_loss = avg_loss / batch_no
            train_losses.append(avg_epoch_train_loss)
            lr_scheduler.step()
            
        if valid_loader is not None and (epoch_no + 1) % valid_epoch_interval == 0:
            model.eval()
            avg_loss_valid = 0
            with torch.no_grad():
                with tqdm(valid_loader) as it:
                    for batch_no, (noisy_batch, clean_batch, _) in enumerate(it, start=1):
                        clean_batch, noisy_batch = clean_batch.to(device), noisy_batch.to(device)
                       
                        loss = model(clean_batch, noisy_batch)
                    
                        avg_loss_valid += loss.item()
                        it.set_postfix(
                            ordered_dict={
                                "valid_avg_epoch_loss": avg_loss_valid / batch_no,
                                "epoch": epoch_no,
                            },
                            refresh=True,
                        )
            avg_val_loss = avg_loss_valid / batch_no
            val_losses.append(avg_val_loss)

            if best_valid_loss > avg_loss_valid/batch_no:
                best_valid_loss = avg_loss_valid/batch_no
                print("\n best loss is updated to ",avg_loss_valid / batch_no,"at", epoch_no,)

                if foldername != "":
                    torch.save(model.state_dict(), output_path)

            if epoch_no < early_stop_epoch and best_valid_loss_early > avg_loss_valid/batch_no:
                best_valid_loss_early = avg_loss_valid/batch_no
                print(f"\n best loss within first {early_stop_epoch} epochs is updated to ", avg_loss_valid / batch_no, "at", epoch_no,)

                if foldername != "":
                    torch.save(model.state_dict(), early_output_path)
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='small', choices=['small', 'half', 'lite', 'single'], help='backbone: "small" = denoising_model_small (default), "half" = denoising_model_half (~50%% params per branch), "lite" = denoising_model_lite (merge conv k=15->5, use with --feats)')
    parser.add_argument('--feats', type=int, default=None, help='channel width of the backbone (overrides config/base.yaml feats=80); use a multiple of 8')
    parser.add_argument('--gpu', type=str, default='5', help='CUDA_VISIBLE_DEVICES')
    parser.add_argument('--pth_name', type=str, default='FM1.pth', help='filename the trained checkpoint is saved as')
    parser.add_argument('--component', type=str, default=None, choices=['none', 'trend', 'periodic'], help='decompose x0/y0 before flow matching (overrides config/base.yaml)')
    parser.add_argument('--component_kernel_size', type=int, default=None, help='moving-average window (samples) for trend/periodic split (overrides config/base.yaml)')
    parser.add_argument('--sigma_min', type=float, default=None, help='noise scale added to y0 to form the flow source distribution X_0 (overrides config/base.yaml)')
    parser.add_argument('--colored_noise', action='store_true', help='shape source noise spectrum to match component (low-pass for trend, high-pass for periodic) instead of white noise')
    parser.add_argument('--time_dist', type=str, default=None, choices=[None, 'uniform', 'power', 'zero', 'lognorm', 'mixture_power', 'mixture_uniform'], help='training-time t distribution (overrides config/base.yaml); "power"/"zero" concentrate toward t=0 to match num_steps=1 inference; "lognorm" is SD3-style logit-normal sampling; "mixture_power" is 50%% exact t=0 + 50%% t=u^gamma; "mixture_uniform" is 50%% exact t=0 + 50%% t~Uniform(0,1)')
    parser.add_argument('--time_power_gamma', type=float, default=None, help='exponent for --time_dist power (t=u^gamma); higher = more concentrated toward t=0 (overrides config/base.yaml)')
    parser.add_argument('--lognorm_mean', type=float, default=None, help='mean of the underlying normal for --time_dist lognorm (overrides config/base.yaml)')
    parser.add_argument('--lognorm_std', type=float, default=None, help='std of the underlying normal for --time_dist lognorm (overrides config/base.yaml)')
    parser.add_argument('--epochs', type=int, default=None, help='overrides config/base.yaml epochs (400)')
    parser.add_argument('--batch_size', type=int, default=None, help='overrides config/base.yaml batch_size (16); reduce this if you hit CUDA OOM')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    path = "config/base.yaml"
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    if args.component is not None:
        config['diffusion']['component'] = args.component
    if args.component_kernel_size is not None:
        config['diffusion']['component_kernel_size'] = args.component_kernel_size
    if args.sigma_min is not None:
        config['diffusion']['sigma_min'] = args.sigma_min
    if args.colored_noise:
        config['diffusion']['colored_noise'] = True
    if args.time_dist is not None:
        config['diffusion']['time_dist'] = args.time_dist
    if args.time_power_gamma is not None:
        config['diffusion']['time_power_gamma'] = args.time_power_gamma
    if args.lognorm_mean is not None:
        config['diffusion']['lognorm_mean'] = args.lognorm_mean
    if args.lognorm_std is not None:
        config['diffusion']['lognorm_std'] = args.lognorm_std
    if args.feats is not None:
        config['train']['feats'] = args.feats
    if args.epochs is not None:
        config['train']['epochs'] = args.epochs
    if args.batch_size is not None:
        config['train']['batch_size'] = args.batch_size
    opt = config["train"]
    # ---- build models ----
    if args.model == 'half':
        from model.denoising_model_half import ConditionalModel
    elif args.model == 'lite':
        from model.denoising_model_lite import ConditionalModel
    elif args.model == 'single':
        from model.denoising_model_single import ConditionalModel
    else:
        from model.denoising_model_small import ConditionalModel
    base_model = ConditionalModel(config['train']['feats']).to(device)
    model = FlowMatching(base_model, config, device)

    # ---- summary ---- 
    x = torch.randn(1, 12, 5000).to(device)
    y = torch.randn(1, 12, 5000).to(device)

    summary(model, input_data=(x, y))

    best = 0
    params = model.parameters()

    if opt['regenerate_index']:
        generate(opt)
    mode = 'train'
    training_indexes, validation_indexes = get_dataset_filelist(opt, mode)

    train_loader = get_loader(training_indexes, opt)
    total_step = len(train_loader)

    valid_dataset = test_dataset(validation_indexes, opt, mode)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=opt['batch_size'], shuffle=False)

    print("#"*20, "Start Training", "#"*20)
    train(model, opt, train_loader, device,
          valid_loader=valid_loader, valid_epoch_interval=1, foldername=opt['train_save'], pth_name=args.pth_name)