# Literature Study — Deep Learning Architectures for Hyperspectral Unmixing

**Scope:** architectures that map an HSI to per-pixel abundance maps (encoder) and reconstruct
the HSI from those abundances via a *lightweight* decoder, in the spirit of the linear mixing
model (LMM) already used in this repo's `snlsr.py`, `inr.py` and `daem.py` (a shared 1×1-conv
"endmember" layer decoding abundances back to radiance).

---

## 1. The dominant paradigm: autoencoder unmixing

Almost all modern deep unmixing methods share one skeleton, regardless of how fancy the encoder
gets:

```
HSI (B,C,H,W) --[Encoder]--> Abundances a (B,K,H,W) --[Decoder]--> reconstructed HSI (B,C,H,W)
```

- **Encoder**: extracts spatial-spectral features and regresses per-pixel abundances for `K`
  endmembers.
- **Decoder**: implements the mixing model. For the LMM this is *exactly* a single linear layer
  (a 1×1 conv with no bias, no activation) whose weight matrix `W ∈ R^{C×K}` **is** the
  endmember matrix — this is the "lightweight decoder" you're after, and it's already what
  `SNLSR.endmember` and the `UnmixingINRNet` family do in this repo.
- Training is **self-supervised**: the loss compares the reconstructed HSI to the input HSI
  (plus regularizers on `a` and `W`), so no abundance ground truth is needed — same pattern this
  repo already uses for `RCAMUnsupervisedFusionNetwork` / `SNLSR` / `UnsupervisedUnmixingINRNet`.

Two constraints are almost universally imposed to make abundances physically interpretable:
- **ANC** (abundance non-negativity): `ReLU`/`Softplus`/`abs` on the encoder's last layer.
- **ASC** (abundance sum-to-one): `softmax` over the `K` channel, or an explicit normalization.
  Softmax is now the de facto standard because it's differentiable and enforces both ANC+ASC at
  once.

This is why the *encoder* is where basically all recent research effort goes — the decoder stays
a thin, near-linear layer in the overwhelming majority of papers, including SOTA ones. That's
good news for a "lightweight decoder" requirement: it's not a tradeoff you have to fight for,
it's the default.

**Key overview reference:** Rasti et al., *"Image Processing and Machine Learning for
Hyperspectral Unmixing: An Overview and the HySUPP Python Package,"* IEEE TGRS 2024
([arXiv:2308.09375](https://arxiv.org/pdf/2308.09375)) — also ships an open-source
[benchmark toolbox](https://github.com/BehnoodRasti/HySUPP) with 20 methods (6 supervised, 6
semi-supervised, 8 unsupervised/blind autoencoder-type), and reports **blind autoencoder
methods beating supervised/semi-supervised ones** on abundance RMSE across their benchmarks —
useful both as a literature map and as a drop-in evaluation harness if you want to benchmark a
candidate architecture against established baselines instead of reimplementing them all.

---

## 2. Encoder architecture families (roughly chronological / by inductive bias)

### 2.1 Plain CNN autoencoders (the baseline family)
Early and still-common designs (CNNAEU, DAEN, uDAS-style) use a stack of Conv2d + BN + LeakyReLU
blocks ending in a softmax abundance head, with a linear decoder. Cheap, fast, easy to train, but
purely local receptive field — they miss long-range spatial correlation between same-material
pixels that are spatially far apart, and are sensitive to spectral variability of endmembers.
This is roughly the architectural ancestor of `DAEM` and the encoder half of `SNLSR` in this repo.

### 2.2 Geometry/volume-regularized autoencoders — best for **no-pure-pixel scenes**
- **MiSiCNet** (Rasti et al., *"Substitution-Free Blind Unmixing... Minimum Simplex
  Convolutional Network,"* IGARSS 2022,
  [PDF](https://visielab.uantwerpen.be/sites/default/files/misicnet_igarss2022.pdf),
  [code](https://github.com/BehnoodRasti/MiSiCNet)) adds a minimum-simplex-volume regularizer
  on the decoder weights (the endmember matrix) on top of a spatial CNN encoder. This directly
  addresses the classic weakness of pure-CNN unmixing: without a geometric prior, the decoder can
  converge to non-physical endmembers when the scene has no pure pixels. **Practically relevant
  to you**: this regularizer is ~10 lines of extra loss term on top of an existing linear decoder
  — cheap to bolt onto `SNLSR`'s or a new encoder's endmember layer.

### 2.3 Cascaded / cycle-consistency autoencoders
- **CyCU-Net** (Gao et al., IEEE TGRS 2021, [IEEE](https://ieeexplore.ieee.org/document/9383423/))
  chains two autoencoders in a cycle (unmix → remix → unmix again) and adds an abundance-cycle
  loss on top of spectral reconstruction. Improves robustness to spectral variability at the cost
  of 2× the parameters/compute of a single AE — a real tension with a "lightweight" goal.

### 2.4 Endmember-guided autoencoders
- **EGU-Net** (Hong, Yokoya et al.) uses a second, weight-shared "pure-pixel" autoencoder branch
  trained on automatically extracted or partially-known pure spectra to guide/regularize the main
  unmixing branch's decoder. Good when you have (even approximate) prior endmember spectra
  available; adds a training-time-only branch that can be dropped at inference, keeping the
  deployed decoder linear and light.

### 2.5 Attention / Transformer encoders — current mainstream for accuracy
Since ~2022 the dominant trend is replacing/augmenting the CNN encoder with self-attention to
capture long-range spatial and spectral dependencies, while **keeping the linear decoder
unchanged**:
- Deep Trans-Unmixing (Transformer autoencoder for unmixing, 2022,
  [arXiv:2203.17076](https://arxiv.org/pdf/2203.17076)) — one of the first pure-transformer
  unmixing encoders.
- **MCT-Net** — multi-scale convolutional-transformer hybrid encoder (2024).
- **SSTNT** — Transformer-in-Transformer with spatial-spectral similarity guidance, *Photonics*
  2024 ([DOI](https://doi.org/10.3390/photonics13030276)) — inner transformer does
  lightweight linear attention over pixel-level local features, outer transformer handles
  patch-level context.
- **Spatial-Channel Multiscale Transformer Network** ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12299682/),
  2025) and **TCCU-Net** (Transformer+CNN collaborative unmixing) both explicitly target the gap
  that most transformer-unmixing papers model *either* spatial *or* spectral (channel) attention
  but not both jointly — worth reading if you want a joint spatial-spectral attention block design.
- **CResDAE** — deep residual autoencoder + channel attention, *Remote Sensing* 2025
  ([DOI](https://doi.org/10.3390/rs17213622)) — a simpler, cheaper attention variant (channel-SE
  style rather than full self-attention), reported to beat both classical and several deep
  baselines; good reference if full multi-head attention is too heavy for your compute budget.

**Tradeoff to flag**: full self-attention is O(N²) in the number of pixels/tokens, which is the
opposite of "lightweight" at inference over large HSI cubes. This is precisely the problem the
next family was built to solve.

### 2.6 Mamba / state-space-model encoders — most promising direction for *lightweight + accurate*
2025 saw a fast pivot toward Mamba (S6/SSM) encoders as a linear-complexity alternative to
transformer self-attention, explicitly motivated by unmixing needing long-range spectral/spatial
context **without** quadratic cost:
- **UNMamba** — cascaded spatial-spectral Mamba blocks for blind unmixing, IEEE GRSL 2025
  ([code](https://github.com/Preston-Dong/UNMamba),
  [paper](https://www.researchgate.net/publication/389329987_UNMamba_Cascaded_Spatial-Spectral_Mamba_for_Blind_Hyperspectral_Unmixing)).
- **MBUNet** — integrates spatial/spectral/local/global information via SSM blocks
  ([abstract](https://ui.adsabs.harvard.edu/abs/2025IJSTA..1822798Z/abstract)).
- Mamba-based spatial-spectral fusion network, *J. King Saud Univ. CIS* 2025
  ([link](https://link.springer.com/article/10.1007/s44443-025-00033-2)).

If the constraint is genuinely "lightweight decoder **and** an efficient encoder for a large HSI
cube," a Mamba-block encoder is the most directly relevant recent direction: linear-time
sequence modeling over spectral bands and/or spatial tokens, reported to match or beat
transformer-based unmixing accuracy at lower FLOPs. This would slot into this repo's model
family the same way `MossFuse`/`SNLSR` slot in — worth prototyping before a full transformer.

### 2.7 Graph-based autoencoders
Multistage graph autoencoders with global-local features (*Int. J. Remote Sensing*, 2025,
[DOI](https://www.tandfonline.com/doi/full/10.1080/01431161.2025.2491801)) build a pixel-similarity
graph and use GCN layers in the encoder to propagate information between spectrally-similar but
spatially-distant pixels — a non-local alternative to attention. Heavier to build (graph
construction cost) and less mature/benchmarked than transformer or Mamba variants; lower priority
unless non-local structure is a proven bottleneck for your data.

### 2.8 Physics-informed / algorithm-unrolling networks
Instead of a black-box CNN/Transformer encoder, these unroll a classical iterative solver
(ADMM, plug-and-play priors) into a fixed number of network layers, keeping every layer
interpretable as one optimization step:
- **Unrolling Plug-and-Play Network for HU**, 2024 ([arXiv:2409.04719](https://arxiv.org/html/2409.04719)).
- ADMM-based unmixing networks ([IEEE](https://ieeexplore.ieee.org/document/9414555/),
  [UCL PDF](https://discovery.ucl.ac.uk/id/eprint/10140134/1/TGRS__final_files.pdf)).
- Physics-constrained autoencoders supporting **linear, bilinear, and post-nonlinear** mixing
  models simultaneously, applied to Raman spectroscopy, *PNAS* 2024
  ([DOI](https://www.pnas.org/doi/10.1073/pnas.2407439121)) — the clearest example in the
  literature of swapping the *decoder's mixing equation* (not just the encoder) while keeping it
  cheap; relevant if you ever need a nonlinear (bilinear) decoder instead of pure LMM.
- Unfolding-inspired unmixing network, 2020 ([arXiv:2005.10856](https://arxiv.org/pdf/2005.10856)) —
  older but the foundational unrolling-for-unmixing reference.

These tend to have very few parameters (few unrolled layers, often weight-tied) and strong
interpretability guarantees, at the cost of more careful derivation work and typically flat
performance vs. attention-based encoders on standard benchmarks. Good if interpretability /
provable convergence matters more than squeezing out the last dB of accuracy.

### 2.9 Nonlinear-mixing autoencoders
If the LMM assumption is too restrictive for your scenes (multiple scattering, canopy/understory
mixtures): 3D-CNN autoencoders for additive nonlinear models
([IEEE](https://ieeexplore.ieee.org/document/9503107/)) and a 2024 global spatial-spectral
fused autoencoder for nonlinear unmixing (*Remote Sensing*,
[DOI](https://doi.org/10.3390/rs16173149), dual-stream CNN encoder for spectral + local spatial
features) extend the decoder with a small additive nonlinear term on top of the linear mixture.
Decoder stays cheap (linear term + a small nonlinear correction head), so this is a reasonable
upgrade path later without abandoning the lightweight-decoder constraint.

### 2.10 Diffusion-regularized unmixing
**URDM** (Unmixing Regularized by Diffusion Models,
[link](https://www.researchgate.net/publication/398396198_URDM_Hyperspectral_Unmixing_Regularized_by_Diffusion_Models))
uses a pretrained diffusion prior to regularize abundance maps during optimization/inference.
Interesting for accuracy but adds a heavy diffusion model into the pipeline — directly conflicts
with a lightweight-decoder/fast-inference goal; mention for completeness, not recommended here.

---

## 3. Decoder design details (the part you specifically asked about)

Across nearly every paper above, the decoder is one of:
1. **Pure linear** (`nn.Linear(K, C, bias=False)` or 1×1 `Conv2d`): weight matrix = endmember
   matrix `M`. This is what `SNLSR.endmember` already does. Cheapest, most interpretable, and
   still what most SOTA papers use even when the encoder is a full transformer or Mamba stack —
   confirms that a linear decoder is not an accuracy bottleneck.
2. **Linear + per-endmember scaling factor** to absorb illumination/spectral-variability effects
   (used in endmember-variability-aware papers, e.g. SSAF-Net) — still one extra scalar per
   endmember, negligible cost.
3. **Linear + small additive nonlinear correction** (Section 2.9) for non-LMM scenes — a couple
   of extra 1×1 conv layers on top of the linear term, still cheap relative to the encoder.
4. **Non-negativity + volume/sparsity regularization directly on decoder weights** (MiSiCNet-style
   minimum-volume, or a simplex/orthogonality penalty) — a loss-side addition, zero extra decoder
   parameters/compute.

**Practical recipe synthesized from the literature** for a lightweight decoder:
- `Linear`/1×1-conv, no bias, no activation, weights initialized from a pure-pixel/endmember
  extraction heuristic (VCA, or the `endmember_init_method="quantiles"` approach already used in
  `UnsupervisedUnmixingINRNetV3` in this repo) rather than random init — consistently reported to
  speed convergence and avoid degenerate endmembers.
- Encoder ends in `softmax` (ASC+ANC in one op).
- Loss = spectral reconstruction (MSE or SAD, often both) + a light sparsity term on abundances
  (L1 or entropy) + optionally a minimum-volume term on decoder weights (MiSiCNet) if the scene
  may lack pure pixels.

---

## 4. Recommendation for this repo

Given what's already implemented here (`SNLSR`'s shared 1×1-conv endmember decoder, `DAEM`,
the `UnmixingINRNet` family with VCA-like quantile endmember init), the literature converges on
the same shape you're already using — the decoder isn't where the open research questions are.
The leverage is in the **encoder**:

- **Best accuracy/robustness for a modest compute budget**: a CNN backbone with a lightweight
  channel-attention block (CResDAE-style, or the `CBAMBlock`/`SpectralAttention` already in this
  repo's `snlsr.py`) plus a MiSiCNet-style minimum-volume penalty on the decoder — cheap to add,
  directly targets the "no pure pixels" failure mode, and reuses code you already have.
- **Best accuracy if you can afford more compute**: a spatial-spectral Transformer or
  Transformer-in-Transformer encoder (SSTNT-style) — but note the O(N²) cost is a real tension
  with "lightweight," so this is a poor fit if you need fast full-cube inference.
- **Best accuracy-per-FLOP for large cubes (most likely fit for "lightweight")**: a Mamba/SSM
  encoder (UNMamba-style) — linear-time long-range modeling, reported competitive with
  transformer encoders, and the closest thing in the current literature to "transformer-quality
  unmixing without the transformer cost."
- Keep the decoder exactly as it is in `SNLSR`/`UnmixingINRNet` (linear, softmax-constrained
  abundances) — no paper in this space beats that design on the decoder side; all the
  architectural novelty budget goes to the encoder.
- Since your end goal is HSI-MSI **fusion**, also worth a direct look: **SMILE** (super-resolution
  guided multi-task unmixing, [arXiv:2509.11093](https://arxiv.org/pdf/2509.11093)) and the CVPR
  2026 poster on unmixing-based abundance fusion for unregistered HSI super-resolution
  ([link](https://cvpr.thecvf.com/virtual/2026/poster/40224)) — both are 2025/2026 papers doing
  exactly your combination (unmixing as the shared latent space for HSI-MSI fusion), and are the
  most directly comparable prior work to `SNLSR`/`DAEM` in this repo.

---

## 5. Reference list

| Ref | Venue/Year | Link |
|---|---|---|
| HySUPP overview + toolbox | IEEE TGRS 2024 | [arXiv:2308.09375](https://arxiv.org/pdf/2308.09375) / [code](https://github.com/BehnoodRasti/HySUPP) |
| MiSiCNet | IGARSS 2022 | [PDF](https://visielab.uantwerpen.be/sites/default/files/misicnet_igarss2022.pdf) / [code](https://github.com/BehnoodRasti/MiSiCNet) |
| CyCU-Net | IEEE TGRS 2021 | [IEEE](https://ieeexplore.ieee.org/document/9383423/) |
| Deep Trans-Unmixing | 2022 | [arXiv:2203.17076](https://arxiv.org/pdf/2203.17076) |
| SSTNT | Photonics 2024 | [DOI](https://doi.org/10.3390/photonics13030276) |
| Spatial-Channel Multiscale Transformer Net | 2025 | [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12299682/) |
| CResDAE | Remote Sensing 2025 | [DOI](https://doi.org/10.3390/rs17213622) |
| UNMamba | IEEE GRSL 2025 | [code](https://github.com/Preston-Dong/UNMamba) |
| MBUNet | 2025 | [abstract](https://ui.adsabs.harvard.edu/abs/2025IJSTA..1822798Z/abstract) |
| Multistage graph autoencoder | Int. J. Remote Sensing 2025 | [DOI](https://www.tandfonline.com/doi/full/10.1080/01431161.2025.2491801) |
| Unrolling PnP Network | 2024 | [arXiv:2409.04719](https://arxiv.org/html/2409.04719) |
| ADMM-based unmixing network | 2021 | [IEEE](https://ieeexplore.ieee.org/document/9414555/) |
| Physics-constrained AE (Raman, linear/bilinear/post-nonlinear) | PNAS 2024 | [DOI](https://www.pnas.org/doi/10.1073/pnas.2407439121) |
| 3D-CNN additive nonlinear unmixing | IEEE TGRS 2021 | [IEEE](https://ieeexplore.ieee.org/document/9503107/) |
| Global spatial-spectral fused AE (nonlinear) | Remote Sensing 2024 | [DOI](https://doi.org/10.3390/rs16173149) |
| URDM (diffusion-regularized) | 2025 | [link](https://www.researchgate.net/publication/398396198_URDM_Hyperspectral_Unmixing_Regularized_by_Diffusion_Models) |
| SMILE (unmixing-guided fusion) | 2025 | [arXiv:2509.11093](https://arxiv.org/pdf/2509.11093) |
| Unmixing-based abundance fusion for unregistered HSI-SR | CVPR 2026 | [poster](https://cvpr.thecvf.com/virtual/2026/poster/40224) |
| Autoencoder-based HU with number-of-endmembers estimation | Sensors 2025 | [DOI](https://www.mdpi.com/1424-8220/25/8/2592) |
