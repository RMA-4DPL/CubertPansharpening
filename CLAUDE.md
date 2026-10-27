# cubert_pansharp

## Visualising hyperspectral images

To turn an HSI (Cubert X20, 164 bands from 350 nm in 4 nm steps) into a plottable RGB image, always use the colour
system from `src/cubert_pansharp/preprocessing/fcc.py`:

```python
from cubert_pansharp.preprocessing.fcc import color_system_cubert_x20

color_system = color_system_cubert_x20()
rgb = color_system.spec_to_rgb(hsi[0].permute(1, 2, 0).cpu().numpy())  # (1, C, H, W) tensor -> (H, W, 3) in [0, 1]
plt.imshow(rgb)
```

`spec_to_rgb` expects a numpy array of shape (H, W, 164). It normalises, exposes and white-balances each image on its
own, so colours are comparable within an image, not in absolute terms between images. Do not hand-roll band
picking or the SRF-based helpers of `preprocessing/hsi.py` (`hsi_to_rgb`, `cubert_x20_srf`) for display.
