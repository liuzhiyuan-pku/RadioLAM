import torch
from tqdm import tqdm


class DDPM:

    def __init__(self,
                 device,
                 n_steps: int,
                 min_beta: float = 0.0001,
                 max_beta: float = 0.02):
        betas = torch.linspace(min_beta, max_beta, n_steps, device=device)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.n_steps = n_steps
        self.alphas = alphas
        self.alpha_bars = alpha_bars

    def sample_forward(self, x, t, eps=None):
        alpha_bar = self.alpha_bars[t].reshape(-1, 1, 1, 1)
        if eps is None:
            eps = torch.randn_like(x)
        res = eps * torch.sqrt(1.0 - alpha_bar) + torch.sqrt(alpha_bar) * x
        return res

    def sample_backward(self, img_or_shape, net, sparse_images, building_info_images, device, simple_var=True):
        if isinstance(img_or_shape, torch.Tensor):
            x = img_or_shape.to(device)
        else:
            x = torch.randn(img_or_shape, device=device)
        for t in tqdm(range(self.n_steps - 1, -1, -1), 'DDPM sampling'):
            x = self.sample_backward_step(x, t, net, sparse_images, building_info_images, simple_var)
        return x

    def sample_backward_step(self, x_t, t, net, sparse_images, building_info_images, simple_var=True):
        n = x_t.shape[0]
        t_tensor = torch.full((n,), t, dtype=torch.long, device=x_t.device)
        eps = net(x_t, t_tensor, sparse_images, building_info_images)

        if t == 0:
            noise = 0.0
        else:
            if simple_var:
                var = self.betas[t]
            else:
                var = (1.0 - self.alpha_bars[t - 1]) / (1.0 - self.alpha_bars[t]) * self.betas[t]
            noise = torch.randn_like(x_t) * torch.sqrt(var)

        mean = (
            x_t - (1.0 - self.alphas[t]) / torch.sqrt(1.0 - self.alpha_bars[t]) * eps
        ) / torch.sqrt(self.alphas[t])
        return mean + noise
