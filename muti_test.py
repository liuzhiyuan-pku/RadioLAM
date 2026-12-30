import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator
from tqdm import tqdm

from configs import EXP_UNet_cfg, MoG_TEST_CONFIG, UNet_cfg
from data_process.dataset import GEOGRAPHIC_ITEMS, get_dataloader
from data_process.tools import get_context_device
from ddim.ddim import DDIM
from model.phy_model import get_phy_radiomap_mix
from model.UNet import MoG_infer

Geographic_items = GEOGRAPHIC_ITEMS


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate RadioLAM MoE inference with election & TTA.")
    parser.add_argument('--dataset-path', type=str, default=MoG_TEST_CONFIG.get('dataset_path', ''))
    parser.add_argument('--router-path', type=str, default=MoG_TEST_CONFIG['router_path'])
    parser.add_argument('--output-dir', type=str, default='work_dirs')
    parser.add_argument('--channel-num', type=str, default=MoG_TEST_CONFIG['channel_num'])
    parser.add_argument('--sparse-num', type=int, default=MoG_TEST_CONFIG['sparse_num'])
    parser.add_argument('--sample-num', type=int, default=MoG_TEST_CONFIG['sample_num'])
    parser.add_argument('--ddim-steps', type=int, default=MoG_TEST_CONFIG.get('ddim_steps', 10))
    parser.add_argument('--select-mode', type=str, default=MoG_TEST_CONFIG.get('select_mode', 'min'),
                        choices=['min', 'mean', 'topk'],
                        help="Election mode: 'min' (lowest sparse loss), 'mean' (average of all candidates), "
                             "or 'topk' (average of top-K candidates with lowest sparse loss).")
    parser.add_argument('--top-k', type=int, default=MoG_TEST_CONFIG.get('top_k', 16),
                        help="Number of top candidates to average when --select-mode is 'topk'.")
    parser.add_argument('--geo-types', type=str, default=','.join(Geographic_items['urban']),
                        help='Comma-separated geographic types to evaluate.')
    parser.add_argument('--heights', type=str, default='0,1,2',
                        help='Comma-separated target height indices in {0, 1, 2}.')
    parser.add_argument('--num-workers', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-fast', action='store_true',
                        help='Enable full Hata + free-space physics projection.')
    parser.add_argument('--preload-experts', action='store_true',
                        help='Keep all domain experts loaded in GPU memory for faster inference.')
    return parser.parse_args()


def elect_candidate(imgs_list: torch.Tensor,
                    sp_loss: torch.Tensor,
                    select_mode: str = 'min',
                    top_k: int = 16) -> torch.Tensor:
    if select_mode == 'min':
        best_idx = torch.argmin(sp_loss)
        selected = imgs_list[best_idx:best_idx + 1]
    elif select_mode == 'mean':
        selected = imgs_list.mean(dim=0, keepdim=True)
    elif select_mode == 'topk':
        k = max(1, min(top_k, imgs_list.shape[0]))
        top_indices = torch.topk(sp_loss, k=k, largest=False).indices
        selected = imgs_list[top_indices].mean(dim=0, keepdim=True)
    else:
        raise ValueError(
            f"Unsupported select_mode: {select_mode!r}. Expected 'min', 'mean', or 'topk'."
        )
    return (selected + 1.0) / 2.0


def get_image_evaluation(result_list: list, target_list: list, time_cost=0, if_return_str=True):
    from pytorch_msssim import ssim

    mse_loss_fn = nn.MSELoss()
    mae_loss_fn = nn.L1Loss()

    preds = torch.concat(result_list, dim=0).view(-1, 1, 128, 128)
    targets = torch.concat(target_list, dim=0).view(-1, 1, 128, 128)

    evaluation_val = {}
    evaluation_val['MAE'] = mae_loss_fn(preds, targets)
    evaluation_val['MSE'] = mse_loss_fn(preds, targets)
    evaluation_val['RMSE'] = torch.sqrt(evaluation_val['MSE'])
    evaluation_val['NMSE'] = evaluation_val['MSE'] / mse_loss_fn(torch.zeros_like(targets), targets).clamp_min(1e-12)
    evaluation_val['PSNR'] = 20 * torch.log10(1.0 / evaluation_val['RMSE'].clamp_min(1e-12))
    evaluation_val['SSIM'] = ssim(preds, targets, data_range=1, size_average=True)

    s = f'Test Dataset Size = {preds.shape[0]}\ntime elapsed = {time_cost:.2f}s'
    for k, v in evaluation_val.items():
        s += f'\n{k:>6} value = {v:.6}'

    if if_return_str:
        return s
    return s, evaluation_val


def test_imgs(ddim: DDIM,
              accelerator: Accelerator,
              net: nn.Module,
              dataset_type: str,
              Geographic_type: str,
              target_height: int,
              channel_num: str = 'f03',
              sample_num: int = 64,
              step: int = 10,
              device='cuda',
              sparse_num: int = 50,
              dataset_path: str = '',
              output_dir: str = 'work_dirs',
              num_workers=None,
              fast: bool = True,
              select_mode: str = 'min',
              top_k: int = 16):
    if accelerator.is_local_main_process:
        mode_desc = f'{select_mode}(k={top_k})' if select_mode == 'topk' else select_mode
        print(
            f'Evaluating {Geographic_type} | H={target_height} | '
            f'sample_num={sample_num}, sparse_num={sparse_num}, ddim_steps={step}, select={mode_desc}'
        )

    dataloader = get_dataloader(
        dataset_type,
        1,
        'mix',
        sparse_num,
        channel_num=channel_num,
        Geographic_type=Geographic_type,
        num_workers=num_workers,
        dataset_path=dataset_path or None,
        shuffle=False,
    )
    dataloader = accelerator.prepare(dataloader)

    sp_loss_fn = nn.MSELoss(reduction='none')
    sigma = 0.0
    MAX_R = 0.05
    sigma_m = 0.1

    net.eval()
    unwrapped_net = accelerator.unwrap_model(net)

    result_list = []
    target_list = []

    with torch.no_grad():
        tic = time.time()

        for pc, sample_map, building, terrain, frequencies, env, radiomap in tqdm(
            dataloader, disable=not accelerator.is_local_main_process
        ):
            sample_map = sample_map.to(device)
            building = building.to(device)
            terrain = terrain.to(device)
            radiomap = radiomap.to(device)

            height_num = target_height

            phy_radiomap_single = get_phy_radiomap_mix(
                pc, sample_map, building[0:1], env, height_num, fast=fast
            ).to(device)
            phy_radiomap = phy_radiomap_single.repeat(sample_num, 1, 1, 1)

            building_rep = building[:, height_num:height_num + 1].repeat(sample_num, 1, 1, 1)
            terrain_rep = terrain.repeat(sample_num, 1, 1, 1)

            context = (
                get_context_device(height_num, 1, 256, device=device)
                .repeat(sample_num, 32)
                .view(sample_num, 1, 128, 128)
            )

            x = (radiomap[:, height_num:height_num + 1] + 1.0) / 2.0
            cond = torch.cat(
                (phy_radiomap, context, building_rep * 2 - 1, terrain_rep * 2 - 1),
                dim=1,
            )

            unwrapped_net.sigma = sigma
            imgs_list = ddim.sample_backward(
                (sample_num, 1, 128, 128),
                net,
                cond,
                ddim_step=step,
                device=device,
                simple_var=False,
                print_tqdm=False,
            )
            imgs_list = imgs_list.clamp(-1.0, 1.0)

            # Election block: compare candidates against projected RSS samples on target plane
            mask_sparse_images = phy_radiomap == -1
            sp_loss = torch.sum(
                sp_loss_fn(
                    torch.masked_fill(imgs_list, mask_sparse_images, -1.0),
                    phy_radiomap,
                ).view(sample_num, -1),
                dim=1,
            )

            # Test-Time Adaptive (TTA) noise control
            if sample_num > 1:
                R_div = torch.var(sp_loss)
                if R_div > MAX_R:
                    sigma /= 2.0
                elif sigma < sigma_m:
                    sigma += 0.01
                sigma = min(sigma, sigma_m)

            imgs_MSE = elect_candidate(
                imgs_list, sp_loss, select_mode=select_mode, top_k=top_k
            )

            imgs_MSE = accelerator.gather_for_metrics(imgs_MSE)
            x = accelerator.gather_for_metrics(x)

            result_list.append(imgs_MSE.cpu())
            target_list.append(x.cpu())

    toc = time.time()
    if accelerator.is_local_main_process:
        print("---------------------------------------------")
        s = get_image_evaluation(result_list, target_list, time_cost=(toc - tic), if_return_str=True)
        print(s)
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f'{Geographic_type}_{channel_num}H{target_height}S{sparse_num}.txt')
        with open(out_path, 'w') as f:
            f.write(s)
        print('Done')


if __name__ == '__main__':
    args = parse_args()
    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    accelerator = Accelerator()
    device = accelerator.device
    n_steps = 1000

    weight_path = [p for _, p in MoG_TEST_CONFIG['weight_path']]
    gen_num = len(weight_path)

    net = MoG_infer(
        gen_num,
        n_steps,
        UNet_cfg,
        EXP_UNet_cfg,
        preload_experts=args.preload_experts,
    )
    net.load(args.router_path, weight_path[0], weight_path[1:])
    net = accelerator.prepare(net)

    ddim = DDIM(device, n_steps)

    geo_types = [g.strip() for g in args.geo_types.split(',') if g.strip()]
    heights = [int(h.strip()) for h in args.heights.split(',') if h.strip()]

    for Geographic_type in geo_types:
        for target_height in heights:
            test_imgs(
                ddim,
                accelerator,
                net,
                MoG_TEST_CONFIG['dataset_type'],
                Geographic_type,
                target_height,
                channel_num=args.channel_num,
                device=device,
                step=args.ddim_steps,
                sample_num=args.sample_num,
                sparse_num=args.sparse_num,
                dataset_path=args.dataset_path,
                output_dir=args.output_dir,
                num_workers=args.num_workers,
                fast=not args.no_fast,
                select_mode=args.select_mode,
                top_k=args.top_k,
            )
