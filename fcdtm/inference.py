"""Optional PyTorch bridge for the study's frozen U-Net."""
import numpy as np
import torch
from .metric import sample_indices


@torch.inference_mode()
def extract(model, image, valid, seed):
    """Return sampled pre-head features, probability, prediction, flat indices."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[1:] != np.shape(valid):
        raise ValueError("Expected image [C,H,W] and validity mask [H,W]")
    ix = sample_indices(np.asarray(valid, bool) & np.isfinite(image).all(0), seed)
    x = torch.as_tensor(np.nan_to_num(image), device=model.outc.weight.device)
    features = []
    hook = model.outc.register_forward_pre_hook(lambda module, args: features.append(args[0]))
    try:
        logits = model.eval()(x[None])[0]
    finally:
        hook.remove()
    z = features[0][0].flatten(1).T
    p = logits.softmax(0)[1].flatten()
    pred = (logits[1] > logits[0]).flatten()
    return tuple(v.cpu().numpy()[ix] for v in (z, p, pred)) + (ix,)


def head_parameters(model):
    """Preserve the original float32 contrasts before projection."""
    w = model.outc.weight.detach().flatten(1).cpu().numpy()
    b = model.outc.bias.detach().cpu().numpy()
    if w.shape[0] != 2 or model.outc.kernel_size != (1, 1):
        raise ValueError("Expected a 1x1 binary head")
    return w, b
