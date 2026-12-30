import math
import torch


env_classes_num = 11
Height_list = torch.tensor([15, 300, 2000], dtype=torch.float32)


def value_embedding(heightsteps, dim, max_period=3000):
    """Create sinusoidal timestep/height embeddings.

    Args:
        heightsteps: 1-D Tensor of N scalar values.
        dim: Output embedding dimension.
        max_period: Minimum frequency control.

    Returns:
        Tensor of shape [N, dim].
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=heightsteps.device)
        / half
    )
    args = heightsteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)

    return embedding


def get_context_device(height_num, batch_size, dim=64, device='cuda'):
    height = Height_list[height_num].to(device=device)
    height_vector = value_embedding(height.view(-1), dim * 2, 5000).repeat(batch_size, 1)
    return height_vector
