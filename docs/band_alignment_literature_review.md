# Literature Study — Learning-Based Correction of Band Misalignment (Smile/Keystone) in Hyperspectral Imaging

**Scope:** learning-based methods for correcting *geometric* misalignment between HSI bands
(chromatic aberration / mosaic-position offsets — the "smile & keystone" family of optical
distortions) or between an HSI and an auxiliary HR image, that are (a) differentiable, (b)
integrable as a module inside a larger fusion/SR network rather than a standalone offline
preprocessing tool, and (c) train from data the pipeline already has (no extra ground truth).
This is the direct backdrop for `BandAlignmentModel` (`notebooks/26_band_alignment.ipynb`,
`notebooks/27_band_alignment_selfsupervised.ipynb`) and its eventual integration into `snlsr.py`.

---

## 1. Problem framing and terminology

What this project calls "band-to-band misalignment" has an established name in the imaging-
spectrometer literature: **smile** and **keystone** distortion.

- **Keystone**: optical magnification changes with wavelength, producing a *spatial* shift
  between the same scene point as imaged at different wavelengths — exactly the effect
  `BandAlignmentModel` targets.
- **Smile**: a *spectral* shift (the recorded center wavelength drifts across the spatial/
  across-track dimension) — a distinct, complementary effect not modeled by the current module.

Both arise from dispersive-optics/mosaic-sensor geometry, are strongest at the spectral extremes,
and vary smoothly with wavelength — the physical justification behind parameterizing
`BandAlignmentModel`'s correction as a low-degree polynomial in wavelength rather than 164 free
per-band values. Reference description: [Specim, "Smile and keystone"](https://www.specim.com/smile-and-keystone/);
academic treatment in [Neville et al., "Preprocessing of hyperspectral imagery with consideration
of smile and keystone properties"](https://www.researchgate.net/publication/253205974_Preprocessing_of_hyperspectral_imagery_with_consideration_of_smile_and_keystone_properties).

---

## 2. Classical (non-learning) baselines — brief

Included for context; none of these are differentiable or trainable end-to-end with a downstream
task, which is the property this project actually needs.

- **Phase-correlation + cubic-spline correction**: detect the per-band spatial/spectral shift via
  phase correlation against a reference band, then resample with a spline (Neville et al., above).
  This is essentially a non-learned, per-image version of what `BandAlignmentModel` does, but
  fitted per capture rather than as a shared sensor calibration, and without wavelength-smoothness
  regularization.
- **Clustering-based curved-line detection**: [Yokoya & Iwasaki-style, and more recently a
  K-means-inspired clustering algorithm to trace curved spectral lines and quantify smile/keystone
  ("Accurately Measuring Hyperspectral Imaging Distortion in Grating Spectrographs Using a
  Clustering Algorithm," arXiv:2208.10610)](https://arxiv.org/abs/2208.10610) — a *measurement*
  tool rather than a correction one, but useful if you want an independent, non-learned estimate
  of the true per-band shift to validate what `BandAlignmentModel` converges to.
- **CRISM/MRO spectral smile correction**: mission-specific empirical look-up-table correction —
  illustrates that even spaceborne, heavily-engineered spectrometers still need a *post-hoc*,
  data-driven (if not learned) correction for this exact effect, which supports treating it as a
  calibration problem rather than something optics alone will solve.

---

## 3. Learned, differentiable calibration layers — the closest direct analog

The most structurally relevant match found: work on **trainable spatial-spectral sensitivity
correction for push-broom hyperspectral sensors**, aimed at industrial sorting/classification
pipelines. Unlike classical calibration (precomputed correction coefficients from a uniformly-
illuminated reference target), the correction is implemented as **neural network layers whose
parameters are jointly optimized with the downstream task model** (a 3D CNN and, separately, a
spatial-spectral transformer) during training — no separate calibration pass. Three
parameterizations are compared: a free learnable correction-coefficient matrix, **a partial
polynomial approximation of it**, and a vector-factorized (low-rank) version. The paper reports
that large smile/keystone distortion measurably hurts downstream classification robustness and
transferability, and that the jointly-learned correction improves on precomputed coefficients.

This validates the core design choice in `BandAlignmentModel` from two angles at once: (1) folding
geometric calibration into the network and training it jointly with the task loss, rather than as
a separate registration step, is an established pattern here, not a one-off hack; and (2) a
**low-degree polynomial reparameterization of the per-band correction** (their "partial polynomial
approximation," our wavelength-polynomial `coeffs_dx`/`coeffs_dy`/`coeffs_log_scale`) is
independently used for exactly the same reason — collapsing hundreds of band-wise degrees of
freedom into a handful of well-conditioned ones.

*(Note: this summary is assembled from multiple literature-search snippets describing the same
line of work; I was not able to pin down a single confirmed title/author/venue for it in this
pass — worth a targeted follow-up search by paper title if you want the exact citation before
referencing it formally, e.g. in a paper of your own.)*

---

## 4. Misalignment-aware learned pansharpening (adjacent problem, directly reusable mechanisms)

These target HSI/MSI-vs-PAN cross-sensor misalignment rather than intra-cube band-to-band
misalignment, but the *mechanisms* — explicit offset estimation vs. implicit attention-based
tolerance — transfer directly to the band-alignment problem, and are the closest thing in the
literature to what `26_band_alignment.ipynb`'s PAN-guided variant and `27`'s self-supervised
variant are doing.

- **Shift-Invariant Unsupervised Pansharpening Based on Diffusion Model** (Xie, Ji, Ye, Liu, Feng,
  Liu, Zhao, *Remote Sensing* 18(1):27, 2025, [doi:10.3390/rs18010027](https://doi.org/10.3390/rs18010027)).
  Introduces a **Translation Error Estimation Module (TEM)** plus an explicit loss term to handle
  subpixel spatial offset between PAN and MS before diffusion-based detail injection. This is the
  closest published match to the *global/coarse learned-offset* design recommended earlier in this
  project (an explicit, small, regularized geometric-offset submodule sitting in front of fusion,
  trained end-to-end on the same unsupervised objective) — good evidence that an explicit
  geometric correction submodule, rather than asking the fusion network to absorb misalignment
  implicitly, is a validated, current (2025) approach for exactly this class of problem.
- **PAN-Crafter: Learning Modality-Consistent Alignment for PAN-Sharpening** (Do et al., ICCV 2025,
  [arXiv:2505.23367](https://arxiv.org/abs/2505.23367), [code](https://github.com/KAIST-VICLab/PAN-Crafter)).
  Takes the opposite design philosophy: no explicit warp/offset field at all. **Cross-Modality
  Alignment-Aware Attention (CM3A)** bidirectionally aligns MS and PAN features *implicitly*
  through attention, while **Modality-Adaptive Reconstruction (MARs)** trains a single network to
  reconstruct both HRMS and PAN jointly, using PAN as auxiliary self-supervision (structurally
  similar to how this project's `msi_loss_degradation` already uses PAN as a self-supervision
  signal). Reports large efficiency gains over explicit-alignment baselines. Useful as a
  contrasting design point: if a static per-band affine calibration (Tier 1) turns out
  insufficient and you're tempted toward a heavier learned solution, an attention-based implicit
  approach is a documented alternative to a deformable/flow-based one, with a different
  cost/interpretability trade-off (you lose the inspectable `dx`/`dy`/`scale` curves).
- General pattern referenced across this sub-area as **"coregistration-at-loss"**: treat
  registration as part of what the network's loss backpropagates through, rather than a frozen
  preprocessing step — the same principle already underlying this project's PSF/SRF
  degradation-consistency loss in `snlsr.py`.

---

## 5. Registration-free / blind fusion — an alternative philosophy

Rather than correcting misalignment, these learn a fusion process that's *robust to not knowing*
the true observation model (which implicitly includes uncorrected registration error).

- **DBIN — Deep Blind Hyperspectral Image Fusion** (Wang et al., ICCV 2019,
  [code/paper](https://github.com/wwhappylife/Deep-Blind-Hyperspectral-Image-Fusion)) and its
  extension **EDBIN** (TNNLS 2021). An iterative network that jointly estimates the observation
  model (blur/downsampling/spectral-response, and implicitly registration quality) *and* performs
  fusion, alternating between the two rather than assuming either is known upfront.

Worth knowing about, but a weaker fit for this project than Section 4's approaches: it folds
misalignment tolerance into the fusion network's capacity rather than producing an explicit,
inspectable per-band correction — you lose exactly the kind of diagnostic (`dx`/`dy` vs.
wavelength plots) that made it possible to sanity-check `BandAlignmentModel` in isolation.

---

## 6. Self-supervised dense registration networks (general technique, for a possible Tier 2)

If a static per-band affine (Tier 1) proves insufficient and a **low-rank dense offset field**
(Tier 2, as discussed for this project) is needed, the general recipe is well established outside
the HSI literature: **Unsupervised Multistep Deformable Registration of Remote Sensing Imagery
Based on Deep Learning** ([*Remote Sensing* 13(7):1294, 2021](https://doi.org/10.3390/rs13071294))
regresses a dense deformation field with a fully convolutional network trained purely on image
similarity plus a smoothness regularizer on the field — no labeled correspondences — and warps
with a differentiable spatial-transformer-style layer, multistep/coarse-to-fine for large
deformations. Directly transferable recipe if/when Tier 1's smooth per-band affine needs a
residual dense correction on top.

---

## 7. Structural analog: joint correction + unmixing (closest architectural parallel to SNLSR)

**Deep Learning-Based Correction and Unmixing of Hyperspectral Images for Brain Tumor Surgery**
(*iScience*, 2024, [arXiv:2402.03761](https://arxiv.org/abs/2402.03761),
[iScience](https://www.cell.com/iscience/fulltext/S2589-0042(24)02498-2)). Different application
domain (fluorescence-guided surgery, not remote sensing), but the *architectural shape* is close
to this repo's `SNLSR`: a correction submodule that compensates for per-acquisition
optical/geometric nuisance effects is learned **jointly with** an unmixing stage, rather than as
independent preprocessing. Both a fully supervised variant (trained against known PpIX
concentration labels) and a semi-supervised variant are reported, both outperforming a classical
(non-learned) correction+unmixing pipeline, with the semi-supervised version generalizing better
to unseen (human) data — a relevant data point given this project's own unsupervised/self-
supervised training regime. Worth a closer read specifically for how they structure the loss that
couples correction and unmixing, since that's precisely the coupling `BandAlignmentModel` will
need once it's wired into `SNLSR.forward`, upstream of `spdn`.

---

## 8. Deformable-conv cross-modal alignment (different task, transferable mechanism)

**CoMiX: Cross-Modal Fusion with Deformable Convolutions for HSI-X Semantic Segmentation**
([arXiv:2411.09023](https://arxiv.org/abs/2411.09023)). Semantic segmentation, not SR/
pansharpening, but demonstrates deformable convolution as the alignment mechanism between HSI and
a second modality at the feature level, learned end-to-end from the task loss with no explicit
registration supervision. Relevant mainly as evidence for the earlier point that per-channel
deformable convolution is a heavier, content-conditioned alternative to a shared geometric warp —
appropriate if misalignment turns out to be feature/content-dependent rather than a fixed sensor
property, which Section 3 and this project's own physical reasoning suggest is *not* the case
here.

---

## 9. Gap and positioning

Most of the learning-based literature on "misalignment in hyperspectral fusion" targets
**cross-sensor** misalignment (HSI/MSI vs. PAN — Section 4), where both classical and learned
solutions are numerous and current (2025 publications). Very little targets **intra-cube
band-to-band** misalignment (smile/keystone) with a differentiable module trained jointly inside
a downstream super-resolution/fusion/unmixing network the way this project is attempting —
Section 3's push-broom calibration-layer work is the closest match, but stops at classification,
never reaching pansharpening/SR or unmixing. Combining (a) a smooth, low-parameter,
wavelength-conditioned geometric calibration (Section 3's pattern, already implemented in
`BandAlignmentModel`) with (b) a self-supervised, PAN-free training signal derived from the HSI's
own cross-band structure (the long-baseline edge-NCC approach in
`27_band_alignment_selfsupervised.ipynb`) appears to be a genuinely underexplored combination —
worth keeping in mind if this becomes a contribution in its own right, not just an internal
preprocessing fix.

---

## 10. How this maps back onto the current code

| Concept here | Closest in this repo |
|---|---|
| Wavelength-smooth polynomial per-band correction, jointly trained (§3) | `BandAlignmentModel.coeffs_dx/dy/log_scale` (`degradation.py`-style calibration module) |
| Explicit small offset-estimation submodule feeding a fusion network (§4, TEM) | The PAN-based training loop in `26_band_alignment.ipynb`, and the earlier proposal to warp `msi` once before `SNLSR`'s stage loop |
| Coregistration folded into the unsupervised loss rather than a separate step (§4, §7) | `SNLSR.loss`'s existing PSF/SRF degradation-consistency terms — the natural place to add a band-alignment consistency term |
| Attention-based implicit alignment as an alternative if explicit warps underfit (§4, PAN-Crafter) | Not yet tried here; a fallback if Tier 1/2 affine/offset-field warps prove insufficient |
| Dense low-rank residual field on top of a static calibration (§6) | The "Tier 2" extension discussed but not yet implemented |
| Correction module learned jointly with unmixing, not as preprocessing (§7) | Where `BandAlignmentModel` is headed: inserted before `SNLSR.spdn`, trained jointly with the rest of the pipeline |
