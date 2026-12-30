import numpy as np
import torch
from tqdm import tqdm

from ddim.ddpm import DDPM


class DDIM(DDPM):

    def __init__(self,
                 device,
                 n_steps: int,
                 min_beta: float = 0.0001,
                 max_beta: float = 0.02):
        super().__init__(device, n_steps, min_beta, max_beta)

    def sample_backward(self,
                        img_or_shape,
                        net,
                        condition_without_noise,
                        device,
                        simple_var=False,
                        ddim_step=10,
                        eta=0,
                        save_video_path="",
                        print_tqdm=True):

        ts = torch.linspace(self.n_steps, 0, ddim_step + 1, device=device).to(torch.long)
        if isinstance(img_or_shape, torch.Tensor):
            x = img_or_shape.to(device)
        else:
            x = torch.randn(img_or_shape, device=device)

        batch_size = x.shape[0]
        video = [x.detach().cpu()] if save_video_path != "" else None

        step_iter = tqdm(
            range(1, ddim_step + 1),
            desc=f'DDIM sampling with eta {eta} simple_var {simple_var}',
            disable=not print_tqdm,
        )
        for i in step_iter:
            cur_t = int(ts[i - 1].item()) - 1
            prev_t = int(ts[i].item()) - 1

            ab_cur = self.alpha_bars[cur_t]
            ab_prev = self.alpha_bars[prev_t] if prev_t >= 0 else torch.tensor(1.0, device=device)

            t_tensor = torch.full((batch_size,), cur_t, dtype=torch.long, device=device)

            condition_with_noise = torch.cat((x, condition_without_noise), dim=1)
            eps = net(condition_with_noise, t_tensor)

            var = eta * (1.0 - ab_prev) / (1.0 - ab_cur) * (1.0 - ab_cur / ab_prev)
            first_term = torch.sqrt(ab_prev / ab_cur) * x
            second_term = (
                torch.sqrt(torch.clamp(1.0 - ab_prev - var, min=0.0))
                - torch.sqrt(ab_prev * (1.0 - ab_cur) / ab_cur)
            ) * eps

            if simple_var:
                third_term = torch.sqrt(torch.clamp(1.0 - ab_cur / ab_prev, min=0.0)) * torch.randn_like(x)
                x = first_term + second_term + third_term
            elif eta > 0:
                third_term = torch.sqrt(torch.clamp(var, min=0.0)) * torch.randn_like(x)
                x = first_term + second_term + third_term
            else:
                x = first_term + second_term

            if video is not None:
                video.append(x.detach().cpu())

        if video is not None:
            np.save(save_video_path, torch.stack(video).numpy())

        return x
