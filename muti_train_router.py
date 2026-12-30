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

from configs import ROUTER_CONFIG
from data_process.dataset import get_dataloader
from data_process.tools import get_context_device
from model.UNet import Router, _load_state_dict


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the RadioLAM MoE Router network.")
    parser.add_argument('--dataset-path', type=str, default=ROUTER_CONFIG.get('dataset_path', ''))
    parser.add_argument('--model-path', type=str, default=ROUTER_CONFIG['model_path'])
    parser.add_argument('--geo-type', type=str, default=ROUTER_CONFIG['Geographic_type'])
    parser.add_argument('--channel-num', type=str, default=ROUTER_CONFIG['channel_num'])
    parser.add_argument('--gen-num', type=int, default=ROUTER_CONFIG['gen_num'])
    parser.add_argument('--batch-size', type=int, default=ROUTER_CONFIG['batch_size'])
    parser.add_argument('--epochs', type=int, default=ROUTER_CONFIG['n_epochs'])
    parser.add_argument('--lr', type=float, default=ROUTER_CONFIG['scheduler_cfg']['lr'])
    parser.add_argument('--milestones', type=int, default=ROUTER_CONFIG['scheduler_cfg']['milestones'])
    parser.add_argument('--gamma', type=float, default=ROUTER_CONFIG['scheduler_cfg']['gamma'])
    parser.add_argument('--pretrain-weight', type=str, default=ROUTER_CONFIG['pretrain_weight_path'])
    parser.add_argument('--urban-prob', type=float, default=0.5,
                        help='Probability of assigning the shared expert label during training.')
    parser.add_argument('--num-workers', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def train(accelerator: Accelerator,
          net: nn.Module,
          dataset_type: str,
          scheduler_cfg: dict,
          gen_num: int,
          geo_type: str,
          channel_num: str,
          batch_size: int = 128,
          n_epochs: int = 200,
          device='cuda',
          ckpt_path: str = 'work_dirs/checkpoints',
          dataset_path: str = '',
          urban_prob: float = 0.5,
          num_workers=None):
    if accelerator.is_local_main_process:
        print(f'batch_size={batch_size}, gen_num={gen_num}, geo_type={geo_type}')
        if ckpt_path:
            os.makedirs(ckpt_path, exist_ok=True)

    dataloader = get_dataloader(
        dataset_type,
        batch_size,
        'mix',
        50,
        channel_num=channel_num,
        Geographic_type=geo_type,
        num_workers=num_workers,
        dataset_path=dataset_path or None,
    )

    loss_fn = nn.NLLLoss()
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
            building = building.to(device)
            terrain = terrain.to(device)
            env = env.to(device)

            for height_num in range(3):
                if random.random() > urban_prob:
                    target = (env - 5).to(torch.long)
                else:
                    target = torch.full(
                        (current_batch_size,), gen_num - 1, dtype=torch.long, device=device
                    )

                context = (
                    get_context_device(height_num, current_batch_size, 256, device=device)
                    .repeat(1, 32)
                    .view(current_batch_size, 1, 128, 128)
                )

                condition = torch.cat(
                    (context, building[:, height_num:height_num + 1] * 2 - 1, terrain * 2 - 1),
                    dim=1,
                )
                out = net(condition)
                loss = loss_fn(torch.log(out.clamp_min(1e-12)), target)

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
                        f"ROUTER_{geo_type}_{channel_num}E{best_epoch}L{best_loss:.5f}.pth",
                    ),
                )

            torch.save(unwrapped_model.state_dict(), os.path.join(ckpt_path, "model_last.pth"))

    accelerator.end_training()
    if accelerator.is_local_main_process:
        print('Done')


if __name__ == '__main__':
    args = parse_args()
    seed_everything(args.seed)

    accelerator = Accelerator()
    device = accelerator.device

    net = Router(args.gen_num)
    if args.pretrain_weight:
        net.load_state_dict(_load_state_dict(args.pretrain_weight, map_location='cpu'))

    scheduler_cfg = {
        'lr': args.lr,
        'milestones': args.milestones,
        'gamma': args.gamma,
    }

    train(
        accelerator,
        net,
        ROUTER_CONFIG['dataset_type'],
        scheduler_cfg,
        gen_num=args.gen_num,
        geo_type=args.geo_type,
        channel_num=args.channel_num,
        batch_size=args.batch_size,
        n_epochs=args.epochs,
        device=device,
        ckpt_path=args.model_path,
        dataset_path=args.dataset_path,
        urban_prob=args.urban_prob,
        num_workers=args.num_workers,
    )
