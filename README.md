# FCDTM · Transferability across regions and sensors

**Feature Space Based Cross-Domain Transferability Metric (FCDTM) for Evaluating Deep Learning Based Remote Sensing Classification Models Across Regions and Sensors**

Tuo Zhang, Shanxin Guo, Yang Li, Zhaolin Li, Jingwen Wang, Jinsong Chen, Pan Chen, Shichen Xiong and Jinyuan Yu

[Use cases](#when-to-use-fcdtm) · [Quick start](#quick-start) · [Definition](#definition) · [Frozen U-Net](#frozen-u-net) · [Reading scores](#how-to-read-the-scores) · [Citation](#citation)

**Which image batches should you inspect first when a land-cover model moves to a new region or sensor?** FCDTM ranks batches by the risk of a drop in foreground F1. It uses a labeled source reference and predictions from a frozen binary segmentation model. You can score new imagery before any target annotations are available.

## Why use FCDTM?

- **No target labels or fine-tuning.** Extract source features once per model and class, then reuse them with the same source mask for each target batch.
- **Focus on the class you care about.** When mapping water, for example, confident predictions over large areas of dry land can dominate a whole-image average. FCDTM concentrates the comparison on likely water pixels.
- **Use the model’s own decision rule.** The final segmentation layer supplies a signed weight for each feature channel. A change in a channel that strongly separates foreground from background can have more influence on the score than an equally large change in a weakly weighted channel.
- **Run on existing features.** If you already have pre-head features, predictions and head parameters, the scoring step requires only NumPy.

## When to use FCDTM

| Application | What to compare | How to use the ranking |
|---|---|---|
| Cross-region mapping | A water model trained in one region and applied to tiles from another region using the same sensor | Inspect high-risk tiles first for confusion with shadows or dark surfaces. |
| Cross-sensor mapping | A model trained on Sentinel-2 and applied to Landsat-8 imagery of the same area | After aligning the input bands and preprocessing, prioritize batches for review where the score is high. |
| Quality control with a limited labeling budget | Comparable batches from a single deployment | Review high-risk batches and a random sample of the remaining batches to check for missed errors. |

**Best-supported use.** In the study, FCDTM was particularly useful for ranking batches within a transfer task when source F1 was moderate or high. Across all 42 tasks, SoftPL achieved an aggregated within-task Spearman correlation of 0.479 with observed F1 drop. Ranking entire transfer tasks was more sensitive to the mix of source models.

**Requirements.** Use the same frozen model and foreground definition for the source and target inputs of each comparison. You need access to the features immediately before the binary output head, its weights and bias, and a labeled source reference containing foreground pixels. Prediction masks alone are insufficient. The study evaluated binary U-Nets. Other architectures require separate validation.

## Quick start

Python 3.10+ and NumPy are sufficient for scoring precomputed features. Run these commands in the directory containing `pyproject.toml`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest -v
```

A minimal numerical example uses two feature channels. The numbers are illustrative and do not represent satellite observations.

```python
from fcdtm import score

scores = score(
    source_z=[[2, 4], [0, 0]],
    source_y=[1, 0],
    target_z=[[4, 4], [2, 8]],
    probability=[0.75, 0.25],
    weight=[[1, 0], [0, 1]],
    bias=[1, 0],
)
print(scores)  # {'HardPL': 11.0, 'SoftPL': 6.0}
```

| Argument | Shape | Meaning |
|---|---|---|
| `source_z` | N × D | Source features immediately before the output convolution |
| `source_y` | N | Source annotations encoded as 0 (background) or 1 (foreground) |
| `target_z` | M × D | Features from the same layer of the same frozen model |
| `probability` | M | Foreground softmax probabilities in target row order |
| `weight`, `bias` | 2 × D, 2 | Binary output head, background first |
| `prediction` | M, optional | Hard predictions from the model logits, never a target reference mask |

## Definition

Let $z_i$ be a pre-head feature vector and $p_i$ the predicted foreground probability. The source mean $\mu_S$ is computed over labeled foreground pixels only. The target mean is

$$
\mu_T = \frac{\sum_i q_i z_i}{\sum_i q_i}, \qquad
q_i = \begin{cases}
\mathbf{1}[\ell_{i,1} > \ell_{i,0}] & \text{HardPL}, \\
p_i & \text{SoftPL}.
\end{cases}
$$

The signed score projects relative feature changes onto contrasts from the segmentation head.

$$
\mathrm{FCDTM}=\sum_{j=1}^{D}
\frac{\mu_{T,j}-\mu_{S,j}}{g_\epsilon(\mu_{S,j})}
\left[\alpha(w_{0,j}-w_{1,j})+(b_0-b_1)\right].
$$

The default $\alpha=10$ scales only the weight contrast. The bias difference is applied in every channel. The guard $g_\epsilon(a)$ returns $10^{-6}$ if $|a|<10^{-6}$ and returns $a$ otherwise. Channels near zero may still have a large influence.

- **HardPL** uses a strict positive foreground logit margin. Without an explicit prediction, the implementation uses $p_i>0.5$. An empty predicted foreground returns `NaN`.
- **SoftPL** gives every pixel its predicted probability as weight. A zero total probability returns `NaN`.
- An empty source foreground is an input error. Never replace an undefined score with zero.

## Frozen U-Net

Install the optional model dependency with `python -m pip install -e ".[model]"`. Supply your own compatible state dictionary and preprocessed images. The model expects four reflectance bands in blue, green, red and near-infrared order. Match preprocessing to the checkpoint.

```python
import numpy as np
import torch
from fcdtm import score
from fcdtm.unet import UNet
from fcdtm.inference import extract, head_parameters

model = UNet(n_classes=2, in_channels=4)
model.load_state_dict(torch.load("weights.pt", map_location="cpu", weights_only=True))
model.eval()
w, b = head_parameters(model)

def prepare_source(source):
    # Each source item is (image_CHW, valid_HW, binary_mask_HW, seed).
    zs, ys = [], []
    for image, valid, mask, seed in source:
        z, _, _, ix = extract(model, image, valid, seed)
        zs.append(z)
        ys.append(np.asarray(mask).ravel()[ix])
    return np.concatenate(zs), np.concatenate(ys)


def transfer_score(reference, target):
    # Each target item is (image_CHW, valid_HW, seed).
    zt, pt, ht = [], [], []
    for image, valid, seed in target:
        z, p, h, _ = extract(model, image, valid, seed)
        zt.append(z)
        pt.append(p)
        ht.append(h)
    return score(*reference, np.concatenate(zt),
                 np.concatenate(pt), w, b, prediction=np.concatenate(ht))
```

## How to read the scores

Choose one variant for a comparison and keep the source reference, batch size and preprocessing consistent. Pool the target pixels in each batch before scoring it. A larger score indicates a greater expected drop relative to **that model’s source F1**.

| Variant | When to use it | What to check |
|---|---|---|
| **SoftPL** | A practical starting point for batch review, especially when foreground boundaries are uncertain | Check the total foreground probability. With very little support, the mean may be driven by background pixels. |
| **HardPL** | When you want the comparison to reflect only pixels classified as foreground | Check the predicted foreground count. An empty mask gives `NaN` and a very small mask can make the score unstable. |

For example, use the function above to generate a review queue. Keep batches with undefined scores on a separate list for inspection.

```python
# source is a reusable list. batches maps each batch ID to its target images.
reference = prepare_source(source)
risk = {key: transfer_score(reference, images)["SoftPL"]
        for key, images in batches.items()}
review_first = sorted((key for key in risk if np.isfinite(risk[key])),
                      key=risk.get, reverse=True)
check_separately = [key for key in risk if not np.isfinite(risk[key])]
```

**Interpret the order, not the magnitude.** A score of 0.2 does not mean a 20-point F1 drop. A negative score does not guarantee an improvement. When comparing source models with different starting F1 values, the smallest expected drop need not yield the highest target F1. Use independent target annotations to measure actual performance when they become available.

## Repository guide

| File | Purpose |
|---|---|
| [metric.py](fcdtm/metric.py) | Feature aggregation, numerical guard and head-weighted scoring |
| [unet.py](fcdtm/unet.py) | Binary U-Net used by the study |
| [inference.py](fcdtm/inference.py) | Frozen feature extraction and sampling |
| [test_metric.py](test_metric.py) | Deterministic arithmetic and edge-case tests |

## Citation

Please cite the accompanying manuscript when referring to this implementation. The bibliographic entry below identifies the manuscript without assigning a publication date or DOI.

```bibtex
@unpublished{zhang_fcdtm,
  author = {Zhang, Tuo and Guo, Shanxin and Li, Yang and Li, Zhaolin and
            Wang, Jingwen and Chen, Jinsong and Chen, Pan and Xiong, Shichen and Yu, Jinyuan},
  title = {Feature Space Based Cross-Domain Transferability Metric ({FCDTM}) for Evaluating Deep Learning Based Remote Sensing Classification Models Across Regions and Sensors},
  note = {Manuscript}
}
```

