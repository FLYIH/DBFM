### import library ###
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import os
import yaml
import argparse
from model.resshift import ResShift
from model.resshift import EMA
from model.denoising_model_small import ConditionalModel
from utils.dataloader import get_loader, test_dataset, get_dataset_filelist
from utils.generate_index import generate
import numpy as np
from tqdm import tqdm
from torchinfo import summary
import math

############################################
# Mirrors /home/fanyi000/DiSR-ECG/train.py's train() (same optimizer/EMA/
# lr_scheduler setup, same unused alpha_target/warmup_epochs/sched_mode reads
# kept for fidelity to the reference), plus two additions carried over from
# this repo's own train.py: --gpu/--pth_name are CLI args instead of a
# hardcoded GPU id + hardcoded output filename (so the trend and periodic
# branches don't overwrite each other's checkpoint), and an extra
# "<name>_best{early_stop_epoch}<ext>" checkpoint that tracks the best
# validation loss restricted to the first `early_stop_epoch` epochs.
def train(model, config, train_loader, device, valid_loader=None, valid_epoch_interval=5, foldername="", pth_name="ResShift1.pth", early_stop_epoch=50):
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
####################################################################################################################################

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, default='5', help='CUDA_VISIBLE_DEVICES')
    parser.add_argument('--pth_name', type=str, default='ResShift1.pth', help='filename the trained checkpoint is saved as')
    parser.add_argument('--component', type=str, default=None, choices=['none', 'trend', 'periodic'], help='decompose x0/y0 before resshift (overrides config/resshift.yaml)')
    parser.add_argument('--component_kernel_size', type=int, default=None, help='moving-average window (samples) for trend/periodic split (overrides config/resshift.yaml)')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    path = "config/resshift.yaml"
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    if args.component is not None:
        config['diffusion']['component'] = args.component
    if args.component_kernel_size is not None:
        config['diffusion']['component_kernel_size'] = args.component_kernel_size
    opt = config["train"]
    # ---- build models ----
    base_model = ConditionalModel(config['train']['feats']).to(device)
    model = ResShift(base_model, config, device)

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

    print("#"*20, "Start Training (ResShift)", "#"*20)
    train(model, opt, train_loader, device,
          valid_loader=valid_loader, valid_epoch_interval=1, foldername=opt['train_save'], pth_name=args.pth_name)
