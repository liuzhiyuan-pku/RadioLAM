import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _load_state_dict(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


class PositionalEncoding(nn.Module):

    def __init__(self, max_seq_len: int, d_model: int):
        super().__init__()

        # Assume d_model is an even number for convenience
        assert d_model % 2 == 0

        i_seq = torch.linspace(0, max_seq_len - 1, max_seq_len)
        j_seq = torch.linspace(0, d_model - 2, d_model // 2)
        pos, two_i = torch.meshgrid(i_seq, j_seq, indexing='ij')
        pe_2i = torch.sin(pos / 10000**(two_i / d_model))
        pe_2i_1 = torch.cos(pos / 10000**(two_i / d_model))
        pe = torch.stack((pe_2i, pe_2i_1), 2).reshape(max_seq_len, d_model)

        self.embedding = nn.Embedding(max_seq_len, d_model)
        self.embedding.weight.data = pe
        self.embedding.requires_grad_(False)

    def forward(self, t):
        return self.embedding(t)


def create_norm(norm_type, shape):
    if norm_type == 'ln':
        return nn.LayerNorm(shape)
    elif norm_type == 'gn':
        return nn.GroupNorm(32, shape[0])
    raise ValueError(f"Unsupported norm_type: {norm_type!r}. Expected 'ln' or 'gn'.")


def create_activation(activation_type):
    if activation_type == 'relu':
        return nn.ReLU()
    elif activation_type == 'silu':
        return nn.SiLU()
    raise ValueError(
        f"Unsupported activation_type: {activation_type!r}. Expected 'relu' or 'silu'."
    )


class ResBlock(nn.Module):

    def __init__(self,
                 shape,
                 in_c,
                 out_c,
                 time_c,
                 norm_type='ln',
                 activation_type='silu'):
        super().__init__()
        self.norm1 = create_norm(norm_type, shape)
        self.norm2 = create_norm(norm_type, (out_c, *shape[1:]))
        self.conv1 = nn.Conv2d(in_c, out_c, 3, 1, 1)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1)
        self.time_layer = nn.Linear(time_c, out_c)
        self.activation = create_activation(activation_type)
        if in_c == out_c:
            self.residual_conv = nn.Identity()
        else:
            self.residual_conv = nn.Conv2d(in_c, out_c, 1)

    def forward(self, x, t):
        n = t.shape[0]
        out = self.activation(self.norm1(x))
        out = self.conv1(out)

        t = self.activation(t)
        t = self.time_layer(t).reshape(n, -1, 1, 1)
        out = out + t

        out = self.activation(self.norm2(out))
        out = self.conv2(out)
        out = out + self.residual_conv(x)
        return out


class SelfAttentionBlock(nn.Module):

    def __init__(self, shape, dim, norm_type='ln'):
        super().__init__()

        self.norm = create_norm(norm_type, shape)
        self.q = nn.Conv2d(dim, dim, 1)
        self.k = nn.Conv2d(dim, dim, 1)
        self.v = nn.Conv2d(dim, dim, 1)
        self.out = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        n, c, h, w = x.shape

        norm_x = self.norm(x)
        q = self.q(norm_x)
        k = self.k(norm_x)
        v = self.v(norm_x)

        if hasattr(F, 'scaled_dot_product_attention'):
            # (n, c, h, w) -> (n, 1, h*w, c)
            q_sdpa = q.reshape(n, c, h * w).transpose(1, 2).unsqueeze(1)
            k_sdpa = k.reshape(n, c, h * w).transpose(1, 2).unsqueeze(1)
            v_sdpa = v.reshape(n, c, h * w).transpose(1, 2).unsqueeze(1)
            res = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa)
            res = res.squeeze(1).transpose(1, 2).reshape(n, c, h, w)
        else:
            q = q.reshape(n, c, h * w).permute(0, 2, 1)
            k = k.reshape(n, c, h * w)
            qk = torch.bmm(q, k) / (c ** 0.5)
            qk = torch.softmax(qk, -1)
            qk = qk.permute(0, 2, 1)
            v = v.reshape(n, c, h * w)
            res = torch.bmm(v, qk).reshape(n, c, h, w)

        res = self.out(res)
        return x + res


class ResAttnBlock(nn.Module):

    def __init__(self,
                 shape,
                 in_c,
                 out_c,
                 time_c,
                 with_attn,
                 norm_type='ln',
                 activation_type='silu'):
        super().__init__()
        self.res_block = ResBlock(shape, in_c, out_c, time_c, norm_type,
                                  activation_type)
        if with_attn:
            self.attn_block = SelfAttentionBlock((out_c, shape[1], shape[2]),
                                                 out_c, norm_type)
        else:
            self.attn_block = nn.Identity()

    def forward(self, x, t):
        x = self.res_block(x, t)
        x = self.attn_block(x)
        return x


class ResAttnBlockMid(nn.Module):

    def __init__(self,
                 shape,
                 in_c,
                 out_c,
                 time_c,
                 with_attn,
                 norm_type='ln',
                 activation_type='silu'):
        super().__init__()
        self.res_block1 = ResBlock(shape, in_c, out_c, time_c, norm_type,
                                   activation_type)
        self.res_block2 = ResBlock((out_c, shape[1], shape[2]), out_c, out_c,
                                   time_c, norm_type, activation_type)
        if with_attn:
            self.attn_block = SelfAttentionBlock((out_c, shape[1], shape[2]),
                                                 out_c, norm_type)
        else:
            self.attn_block = nn.Identity()

    def forward(self, x, t):
        x = self.res_block1(x, t)
        x = self.attn_block(x)
        x = self.res_block2(x, t)
        return x


class UNet(nn.Module):

    def __init__(self,
                 n_steps,
                 img_shape,
                 channels=[10, 20, 40, 80],
                 pe_dim=10,
                 with_attns=False,
                 norm_type='ln',
                 activation_type='silu'):
        super().__init__()
        C, H, W = img_shape
        in_channels = C
        layers = len(channels)
        Hs = [H]
        Ws = [W]
        cH = H
        cW = W
        self.NUM_RES_BLOCK = 2
        for _ in range(layers - 1):
            cH //= 2
            cW //= 2
            Hs.append(cH)
            Ws.append(cW)
        if isinstance(with_attns, bool):
            with_attns = [with_attns] * layers

        self.pe = PositionalEncoding(n_steps, pe_dim)
        time_c = 4 * channels[0]
        self.pe_linears = nn.Sequential(nn.Linear(pe_dim, time_c),
                                        create_activation(activation_type),
                                        nn.Linear(time_c, time_c))
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        prev_channel = channels[0]
        for channel, cH, cW, with_attn in zip(channels[0:-1], Hs[0:-1],
                                              Ws[0:-1], with_attns[0:-1]):
            encoder_layer = nn.ModuleList()
            for index in range(self.NUM_RES_BLOCK):
                if index == 0:
                    modules = ResAttnBlock(
                        (prev_channel, cH, cW), prev_channel, channel, time_c,
                        with_attn, norm_type, activation_type)
                else:
                    modules = ResAttnBlock((channel, cH, cW), channel, channel,
                                           time_c, with_attn, norm_type,
                                           activation_type)
                encoder_layer.append(modules)
            self.encoders.append(encoder_layer)
            self.downs.append(nn.Conv2d(channel, channel, 2, 2))
            prev_channel = channel

        cH = Hs[-1]
        cW = Ws[-1]
        channel = channels[-1]
        self.mid = ResAttnBlockMid((prev_channel, cH, cW), prev_channel,
                                   channel, time_c, with_attns[-1], norm_type,
                                   activation_type)

        prev_channel = channel
        for channel, cH, cW, with_attn in zip(channels[-2::-1], Hs[-2::-1],
                                              Ws[-2::-1], with_attns[-2::-1]):
            self.ups.append(nn.ConvTranspose2d(prev_channel, channel, 2, 2))

            decoder_layer = nn.ModuleList()
            for _ in range(self.NUM_RES_BLOCK):
                modules = ResAttnBlock((2 * channel, cH, cW), 2 * channel,
                                       channel, time_c, with_attn, norm_type,
                                       activation_type)
                decoder_layer.append(modules)

            self.decoders.append(decoder_layer)
            prev_channel = channel

        self.conv_in = nn.Conv2d(in_channels, channels[0], 3, 1, 1)
        self.conv_out = nn.Conv2d(prev_channel, 1, 3, 1, 1)
        self.activation = create_activation(activation_type)

    def forward(self, x, t):
        t = self.pe(t)
        pe = self.pe_linears(t)

        x = self.conv_in(x)

        encoder_outs = []
        for encoder, down in zip(self.encoders, self.downs):
            tmp_outs = []
            for index in range(self.NUM_RES_BLOCK):
                x = encoder[index](x, pe)
                tmp_outs.append(x)
            tmp_outs = list(reversed(tmp_outs))
            encoder_outs.append(tmp_outs)
            x = down(x)
        x = self.mid(x, pe)
        for decoder, up, encoder_out in zip(self.decoders, self.ups,
                                            encoder_outs[::-1]):
            x = up(x)

            # Pad if input H/W is not even (F.pad order: left, right, top, bottom)
            pad_h = encoder_out[0].shape[2] - x.shape[2]
            pad_w = encoder_out[0].shape[3] - x.shape[3]
            if pad_h != 0 or pad_w != 0:
                x = F.pad(x, (pad_w // 2, pad_w - pad_w // 2,
                              pad_h // 2, pad_h - pad_h // 2))

            for index in range(self.NUM_RES_BLOCK):
                c_encoder_out = encoder_out[index]
                x = torch.cat((c_encoder_out, x), dim=1)
                x = decoder[index](x, pe)
        x = self.conv_out(self.activation(x))
        return x


class Router(nn.Module):
    def __init__(self, gen_num):
        super().__init__()
        try:
            self.net = models.resnet34(weights=None)
        except TypeError:
            self.net = models.resnet34(pretrained=False)
        self.net.fc = nn.Linear(512, gen_num)
        self.fn = nn.Softmax(dim=1)

    def forward(self, c):
        x = self.net(c)
        x = self.fn(x)
        return x


class MoG_FT(nn.Module):
    def __init__(self, gen_num, n_steps, shared_cfg, router_cfg, router_path, weight_path):
        super().__init__()
        self.gen_num = gen_num
        self.RGen_path_list = None

        self.Router = Router(gen_num)
        if router_path:
            self.Router.load_state_dict(_load_state_dict(router_path, map_location='cpu'))

        self.GEN_list = []
        self.Tag_list = []
        for tag, path in weight_path[1:]:
            self.Tag_list.append(tag)
            RGen = UNet(
                n_steps,
                router_cfg['img_shape'],
                router_cfg['channels'],
                router_cfg['pe_dim'],
                router_cfg.get('with_attn', False),
                router_cfg.get('norm_type', 'ln'),
            )
            if path:
                RGen.load_state_dict(_load_state_dict(path, map_location='cpu'))
            setattr(self, 'RGen_' + tag.replace('.', '_'), RGen)
            self.GEN_list.append(RGen)

        SGen = UNet(
            n_steps,
            shared_cfg['img_shape'],
            shared_cfg['channels'],
            shared_cfg['pe_dim'],
            shared_cfg.get('with_attn', False),
            shared_cfg.get('norm_type', 'ln'),
        )
        if weight_path[0][1]:
            SGen.load_state_dict(_load_state_dict(weight_path[0][1], map_location='cpu'))
        self.SGen = SGen

        self.GEN_list.append(SGen)
        self.Tag_list.append(weight_path[0][0])

    def save_model(self, accelerator, ckpt_path, ch, best_epoch, target_height, sparse_num, best_loss):
        if ckpt_path:
            os.makedirs(ckpt_path, exist_ok=True)
        for tag, net in zip(self.Tag_list, self.GEN_list):
            unwrapped_model = accelerator.unwrap_model(net)
            torch.save(
                unwrapped_model.state_dict(),
                os.path.join(
                    ckpt_path,
                    f"FT_{tag}_{ch}E{best_epoch}H{target_height}S{sparse_num}L{best_loss:.5f}.pth",
                ),
            )

        unwrapped_router = accelerator.unwrap_model(self.Router)
        torch.save(
            unwrapped_router.state_dict(),
            os.path.join(
                ckpt_path,
                f"FT_Router_{ch}E{best_epoch}H{target_height}S{sparse_num}L{best_loss:.5f}.pth",
            ),
        )

    def forward(self, x, t):
        w = self.Router(x[:, 2:])
        w0 = w[:, -1].unsqueeze(1)
        wi = w[:, :-1]
        w_cfg = (wi / (w0 + wi + 1e-8)).view(-1, self.gen_num - 1, 1, 1)

        eps0 = self.GEN_list[-1](x, t)

        eps_list = []
        for gen in self.GEN_list[:-1]:
            eps_list.append(gen(x, t) - eps0)
        eps = eps0 + torch.mean(torch.cat(eps_list, dim=1) * w_cfg, dim=1, keepdim=True)

        return eps


class MoG_infer(nn.Module):
    def __init__(self, gen_num, n_steps, shared_cfg, router_cfg, preload_experts=False):
        super().__init__()
        self.gen_num = gen_num
        self.R_index = -1
        self.RGen_path_list = None
        self.sigma = 0.0
        self.preload_experts = preload_experts
        self._expert_sd_cache = {}
        self._router_cfg = router_cfg
        self._n_steps = n_steps

        self.Router = Router(gen_num)

        self.SGen = UNet(
            n_steps,
            shared_cfg['img_shape'],
            shared_cfg['channels'],
            shared_cfg['pe_dim'],
            shared_cfg.get('with_attn', False),
            shared_cfg.get('norm_type', 'ln'),
        )

        if preload_experts:
            self.RGen = None
            self.RGens = nn.ModuleList([
                UNet(
                    n_steps,
                    router_cfg['img_shape'],
                    router_cfg['channels'],
                    router_cfg['pe_dim'],
                    router_cfg.get('with_attn', False),
                    router_cfg.get('norm_type', 'ln'),
                )
                for _ in range(gen_num - 1)
            ])
        else:
            self.RGen = UNet(
                n_steps,
                router_cfg['img_shape'],
                router_cfg['channels'],
                router_cfg['pe_dim'],
                router_cfg.get('with_attn', False),
                router_cfg.get('norm_type', 'ln'),
            )
            self.RGens = None

    def load(self, Router_path, SGen_path, RGen_path_list):
        self.Router.load_state_dict(_load_state_dict(Router_path, map_location='cpu'))
        self.SGen.load_state_dict(_load_state_dict(SGen_path, map_location='cpu'))
        self.RGen_path_list = list(RGen_path_list)
        self.R_index = -1
        self._expert_sd_cache.clear()
        if self.preload_experts and self.RGens is not None:
            for net, path in zip(self.RGens, self.RGen_path_list):
                net.load_state_dict(_load_state_dict(path, map_location='cpu'))

    def _get_expert(self, idx: int, device):
        if self.preload_experts and self.RGens is not None:
            return self.RGens[idx]

        if self.R_index != idx:
            if idx not in self._expert_sd_cache:
                self._expert_sd_cache[idx] = _load_state_dict(
                    self.RGen_path_list[idx], map_location='cpu'
                )
            self.RGen.load_state_dict(self._expert_sd_cache[idx])
            self.RGen.to(device)
            self.R_index = idx
        return self.RGen

    def forward(self, x, t):
        batch_size = x.shape[0]
        w = self.Router(x[:1, 2:]).view(-1)
        i = int(torch.argmax(w[:-1]).item())
        wi = w[i]
        w_cfg = wi / (w[-1] + wi + 1e-8)
        if self.sigma > 0:
            w_cfg = w_cfg + torch.randn((batch_size, 1, 1, 1), device=x.device, dtype=x.dtype) * self.sigma

        expert = self._get_expert(i, x.device)

        eps0 = self.SGen(x, t)
        eps_expert = expert(x, t)

        eps = eps0 + w_cfg * (eps_expert - eps0)
        return eps
