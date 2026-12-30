import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator
from lion_pytorch import Lion
from tqdm import tqdm

from configs import CONFIG, EXP_UNet_cfg, UNet_cfg
from data_process.dataset import get_dataloader
from data_process.tools import get_context_device
from ddim.ddpm import DDPM
from model.phy_model import get_phy_radiomap_mix
from model.UNet import UNet, _load_state_dict


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a RadioLAM UNet diffusion expert.")
    parser.add_argument('--dataset-path', type=str, default=CONFIG.get('dataset_path', ''))
    parser.add_argument('--model-path', type=str, default=CONFIG['model_path'])
    parser.add_argument('--geo-type', type=str, default=CONFIG['Geographic_type'])
    parser.add_argument('--channel-num', type=str, default=CONFIG['channel_num'])
    parser.add_argument('--batch-size', type=int, default=CONFIG['batch_size'])
    parser.add_argument('--epochs', type=int, default=CONFIG['n_epochs'])
    parser.add_argument('--lr', type=float, default=CONFIG['scheduler_cfg']['lr'])
    parser.add_argument('--milestones', type=int, default=CONFIG['scheduler_cfg']['milestones'])
    parser.add_argument('--gamma', type=float, default=CONFIG['scheduler_cfg']['gamma'])
    parser.add_argument('--sparse-num', type=int, default=CONFIG['sparse_num'])
    parser.add_argument('--target-height', type=str, default=str(CONFIG['target_height']))
    parser.add_argument('--pretrain-weight', type=str, default=CONFIG['pretrain_weight_path'])
    parser.add_argument('--num-workers', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-fast', action='store_true',
                        help='Enable full Hata + free-space physics projection (slower).')
    return parser.parse_args()


def train(accelerator: Accelerator,
          ddpm: DDPM,
          net: nn.Module,
          dataset_type: str,
          scheduler_cfg: dict,
          target_height,
          geo_type: str,
          channel_num: str,
          batch_size: int = 32,
          n_epochs: int = 3000,
          device='cuda',
          ckpt_path: str = 'work_dirs/checkpoints',
          sparse_num: int = 50,
          dataset_path: str = '',
          num_workers=None,
          fast: bool = True):
    if accelerator.is_local_main_process:
        print(f'batch_size={batch_size}, geo_type={geo_type}, sparse_num={sparse_num}, fast={fast}')
        if ckpt_path:
            os.makedirs(ckpt_path, exist_ok=True)

    n_steps = ddpm.n_steps
    dataloader = get_dataloader(
        dataset_type,
        batch_size,
        'mix',
        sparse_num,
        channel_num=channel_num,
        Geographic_type=geo_type,
        num_workers=num_workers,
        dataset_path=dataset_path or None,
    )

    loss_fn = nn.MSELoss()
    optimizer = Lion(
        net.parameters(),
        lr=scheduler_cfg['lr'],
        weight_decay=1e-2,
        betas=(0.9, 0.99),
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=scheduler_cfg['milestones'],
        gamma=scheduler_cfg['gamma'],
    )

    net, optimizer, dataloader, scheduler = accelerator.prepare(
        net, optimizer, dataloader, scheduler
    )

    tic = time.time()
    best_loss = float('inf')

    for e in range(n_epochs):
        net.train()
        total_loss = 0.0
        total_samples = 0

        if accelerator.is_local_main_process:
            lr_now = optimizer.param_groups[0]['lr']
            print(f'Epoch {e + 1}/{n_epochs} | lr={lr_now:.3e}')

        for pc, sample_map, building, terrain, frequencies, env, radiomap in tqdm(
            dataloader, disable=not accelerator.is_local_main_process
        ):
            current_batch_size = radiomap.shape[0]
            sample_map = sample_map.to(device)
            building = building.to(device)
            terrain = terrain.to(device)
            radiomap = radiomap.to(device)

            if target_height == 'X':
                height_num = random.randint(0, 2)
            else:
                height_num = int(target_height)

            phy_radiomap = get_phy_radiomap_mix(
                pc, sample_map, building, env, height_num, fast=fast
            ).to(device)

            x = radiomap[:, height_num:height_num + 1]
            t = torch.randint(0, n_steps, (current_batch_size,), device=device)
            eps = torch.randn_like(x)
            x_t = ddpm.sample_forward(x, t, eps)

            context = (
                get_context_device(height_num, current_batch_size, 256, device=device)
                .repeat(1, 32)
                .view(current_batch_size, 1, 128, 128)
            )

            condition_with_noise = torch.cat(
                (x_t, phy_radiomap, context, building[:, height_num:height_num + 1] * 2 - 1, terrain * 2 - 1),
                dim=1,
            )
            eps_theta = net(condition_with_noise, t)

            loss = loss_fn(eps_theta, eps)

            optimizer.zero_grad()
            accelerator.backward(loss)
            optimizer.step()

            total_loss += loss.item() * current_batch_size
            total_samples += current_batch_size

        scheduler.step()

        stats = torch.tensor([total_loss, float(total_samples)], device=accelerator.device)
        reduced = accelerator.reduce(stats, reduction="sum")
        avg_loss = (reduced[0] / reduced[1].clamp_min(1.0)).item()

        if accelerator.is_local_main_process:
            toc = time.time()
            print(f'epoch {e + 1} loss: {avg_loss:.6f} elapsed {(toc - tic):.2f}s')

            unwrapped_model = accelerator.unwrap_model(net)
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_epoch = e + 1
                print(f"Saving best model at Epoch {best_epoch} with Loss: {best_loss:.5f}")
                torch.save(
                    unwrapped_model.state_dict(),
                    os.path.join(
                        ckpt_path,
                        f"DDIM_{geo_type}_{channel_num}E{best_epoch}H{target_height}S{sparse_num}L{best_loss:.5f}.pth",
                    ),
                )

            torch.save(unwrapped_model.state_dict(), os.path.join(ckpt_path, "model_last.pth"))

    accelerator.end_training()
    if accelerator.is_local_main_process:
        print('Done')


if __name__ == '__main__':
    if CONFIG['point_cloud_height'] != 'mix':
        raise ValueError("CONFIG['point_cloud_height'] must be 'mix'.")

    args = parse_args()
    seed_everything(args.seed)
    os.makedirs('work_dirs', exist_ok=True)

    n_steps = 1000
    accelerator = Accelerator()
    device = accelerator.device

    cfg = UNet_cfg if args.geo_type == 'urban' else EXP_UNet_cfg
    net = UNet(
        n_steps,
        cfg['img_shape'],
        cfg['channels'],
        cfg['pe_dim'],
        cfg.get('with_attn', False),
        cfg.get('norm_type', 'ln'),
    )
    ddpm = DDPM(device, n_steps)

    if args.pretrain_weight:
        net.load_state_dict(_load_state_dict(args.pretrain_weight, map_location='cpu'))

    scheduler_cfg = {
        'lr': args.lr,
        'milestones': args.milestones,
        'gamma': args.gamma,
    }
    target_height = args.target_height if args.target_height == 'X' else int(args.target_height)

    train(
        accelerator,
        ddpm,
        net,
        CONFIG['dataset_type'],
        scheduler_cfg,
        target_height,
        geo_type=args.geo_type,
        channel_num=args.channel_num,
        batch_size=args.batch_size,
        n_epochs=args.epochs,
        device=device,
        ckpt_path=args.model_path,
        sparse_num=args.sparse_num,
        dataset_path=args.dataset_path,
        num_workers=args.num_workers,
        fast=not args.no_fast,
    )
