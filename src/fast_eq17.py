"""Fast reverse process exactly as printed in the paper (eq. 17, N = 0):

    x_s = sqrt(abar_s) * (x_t - sqrt(1 - abar_t) * z_hat) / sqrt(abar_t)
          + sqrt(1 - abar_s) * z_hat

The released code (simpleDiffusion.fast_sample) uses abar_s / abar_t
WITHOUT the square roots. Near t = 0 both agree; at large t the released
update over-amplifies the signal, which is why it fails at strong noise.

Everything else is kept as in the authors' p_fast_sample_loop: the same
sub-chain (utils.networkHelper.ddim_t_seq = paper eqs. 19-20) and the same
final DDPM step from x_1 to x_0.
"""
import torch
from Mariana_Core.NoiseAttenuation.diffusion_model.utils.networkHelper import ddim_t_seq


def _ab(model, i, device):
    return model.alphas_cumprod.to(device)[int(i)]


@torch.no_grad()
def fast_step_eq17(model, x, t, s):
    dev = x.device
    ab_t, ab_s = _ab(model, t, dev), _ab(model, s, dev)
    z_hat = model.denoise_model(x, torch.full((1,), int(t), device=dev, dtype=torch.long))
    x0_hat = (x - torch.sqrt(1 - ab_t) * z_hat) / torch.sqrt(ab_t)
    return torch.sqrt(ab_s) * x0_hat + torch.sqrt(1 - ab_s) * z_hat


@torch.no_grad()
def final_step(model, x):
    """x_1 -> x_0, identical to the i == 0 branch of the authors' loop."""
    dev = x.device
    t0 = torch.full((1,), 0, device=dev, dtype=torch.long)
    beta0 = model.betas.to(dev)[0]
    s1m0 = torch.sqrt(1 - model.alphas_cumprod.to(dev)[0])
    rec0 = model.sqrt_recip_alphas.to(dev)[0]
    return rec0 * (x - beta0 * model.denoise_model(x, t0) / s1m0)


@torch.no_grad()
def p_fast_sample_loop_eq17(model, img, t):
    t_seq = ddim_t_seq(int(t))
    for i in reversed(range(len(t_seq))):
        if i > 0:
            img = fast_step_eq17(model, img, t_seq[i], t_seq[i - 1])
        else:
            img = final_step(model, img)
    return img
