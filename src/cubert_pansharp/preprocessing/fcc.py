# copied from https://github.com/hdspgroup/spec2rgb/blob/main/spec2rgb.py

import numpy as np

def g(x, alpha, mu, sigma1, sigma2):
    sigma = (x < mu)*sigma1 + (x >= mu)*sigma2
    return alpha*np.exp((x-mu)**2 / (-2*(sigma**2)))


def component_x(x): return g(x, 1.056, 5998, 379, 310) + \
    g(x, 0.362, 4420, 160, 267) + g(x, -0.065, 5011, 204, 262)


def component_y(x): return g(x, 0.821, 5688, 469, 405) + \
    g(x, 0.286, 5309, 163, 311)


def component_z(x): return g(x, 1.217, 4370, 118, 360) + \
    g(x, 0.681, 4590, 260, 138)


def xyz_from_xy(x, y):
    """Return the vector (x, y, 1-x-y)."""
    return np.array((x, y, 1-x-y))


ILUMINANT = {
    'D65': xyz_from_xy(0.3127, 0.3291),
    'E':  xyz_from_xy(1/3, 1/3),
}

COLOR_SPACE = {
    'sRGB': (xyz_from_xy(0.64, 0.33),
             xyz_from_xy(0.30, 0.60),
             xyz_from_xy(0.15, 0.06),
             ILUMINANT['D65']),

    'AdobeRGB': (xyz_from_xy(0.64, 0.33),
                 xyz_from_xy(0.21, 0.71),
                 xyz_from_xy(0.15, 0.06),
                 ILUMINANT['D65']),

    'AppleRGB': (xyz_from_xy(0.625, 0.34),
                 xyz_from_xy(0.28, 0.595),
                 xyz_from_xy(0.155, 0.07),
                 ILUMINANT['D65']),

    'UHDTV': (xyz_from_xy(0.708, 0.292),
              xyz_from_xy(0.170, 0.797),
              xyz_from_xy(0.131, 0.046),
              ILUMINANT['D65']),

    'CIERGB': (xyz_from_xy(0.7347, 0.2653),
               xyz_from_xy(0.2738, 0.7174),
               xyz_from_xy(0.1666, 0.0089),
               ILUMINANT['E']),
}


class ColorSystem:

    def __init__(self, start=380, end=750, num=100, cs='sRGB'):

        # Chromaticities
        bands = np.linspace(start=start, stop=end, num=num)*10

        self.cmf = np.array([component_x(bands),
                             component_y(bands),
                             component_z(bands)])

        self.red, self.green, self.blue, self.white = COLOR_SPACE[cs]

        # The chromaticity matrix (rgb -> xyz) and its inverse
        self.M = np.vstack((self.red, self.green, self.blue)).T
        self.MI = np.linalg.inv(self.M)

        # White scaling array
        self.wscale = self.MI.dot(self.white)

        # xyz -> rgb transformation matrix
        self.A = self.MI / self.wscale[:, np.newaxis]

  
    def get_transform_matrix(self):

        XYZ = self.cmf
        RGB = XYZ.T @ self.A.T
        RGB = RGB / np.sum(RGB, axis=0, keepdims=True)
        return RGB

    def spec_to_rgb(self, spec, normalize='global', exposure=0.5, contrast=1.4,
                    clip_percentile=99.0, wb_method='gray', wb_percentile=99.5, eps=1e-8):
        """Convert a spectrum to an rgb value.

        normalize: 'global' (default) or 'per_pixel'
        exposure: linear exposure multiplier
        contrast: simple contrast multiplier around mean
        clip_percentile: percentile used to scale bright values
        wb_method: 'matrix' (normalize by equal-energy response), 'percentile' (per-channel percentile),
                   or 'gray' (gray-world)
        wb_percentile: percentile used when wb_method == 'percentile'
        """
        spec = np.asarray(spec, dtype=np.float32)
        bands_expected = self.cmf.shape[1]

        if spec.ndim != 3 or spec.shape[-1] != bands_expected:
            raise ValueError(f"Spectral data must be HxWx{bands_expected} (or {bands_expected}xHxW). got {spec.shape}")

        # Normalization
        if normalize == 'per_pixel':
            spec = spec / (np.max(spec, axis=-1, keepdims=True) + 1e-12)
        else:
            maxv = np.max(spec)
            if maxv > 0:
                spec = spec / maxv

        M = self.get_transform_matrix()  # shape (bands, 3)

        # linear RGB (H,W,3)
        rgb = np.tensordot(spec, M, axes=([-1], [0]))
        rgb = np.clip(rgb, 0.0, None)  # remove negative energy

        # Exposure / tone scale using a high-percentile to avoid outlier blowup
        flat = rgb.reshape(-1, 3)
        if flat.size == 0:
            return rgb
        scale_val = np.percentile(flat, clip_percentile)
        if scale_val <= 0:
            scale_val = np.max(flat) if np.max(flat) > 0 else 1.0
        rgb_lin = (rgb / (scale_val + 1e-12)) * exposure

        # Simple contrast around image mean luminance
        lum = 0.2126 * rgb_lin[..., 0] + 0.7152 * rgb_lin[..., 1] + 0.0722 * rgb_lin[..., 2]
        mean_lum = np.mean(lum)
        rgb_lin = (rgb_lin - mean_lum) * contrast + mean_lum

        # White balance options (linear domain)
        if wb_method == 'matrix':
            # equal-energy spectrum -> matrix column sums
            ones = np.ones(bands_expected, dtype=np.float32)
            wb = ones @ M  # shape (3,)
            rgb_lin = rgb_lin / (wb + eps)
        elif wb_method == 'percentile':
            wb = np.percentile(flat, wb_percentile, axis=0)
            rgb_lin = rgb_lin / (wb + eps)
        elif wb_method == 'gray':
            mean_channels = np.mean(flat, axis=0)
            gain = np.mean(mean_channels) / (mean_channels + eps)
            rgb_lin = rgb_lin * gain
        else:
            raise ValueError("wb_method must be one of: 'matrix','percentile','gray'")

        # sRGB transfer (linear -> display)
        a = 0.055
        threshold = 0.0031308
        rgb_s = np.where(rgb_lin <= threshold,
                         12.92 * rgb_lin,
                         (1 + a) * np.power(np.clip(rgb_lin, 0, None), 1.0/2.4) - a)

        rgb_s = np.clip(rgb_s, 0.0, 1.0)
        return rgb_s

def color_system_cubert_x20() -> ColorSystem:
    return ColorSystem(
        start=350, end=1002, num=164, cs='sRGB'
    )
