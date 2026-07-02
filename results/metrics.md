# Model comparison with supervised and unsupervised metrics

## Wald protocol full at X4

These metrics are obtained from a dataset on which the LR-HSI and PAN images where artificially derived from the original HSI images. This first evaluation is similar to most litterature research and is different than real word applications.

The PSF was set with handpicked paramters and the SRF is the same as the one evaluated in the real dataset.

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | ----------- | ------ |
| DAEM      | 27.4017   | 0.8732   | 0.1695    | 0.2655   | 0.1487   | 0.6294   |
| BICUBIC   | 32.2781   | 0.8638   | 0.0542    | 0.1699   |**0.0313**| 0.8048   |
| MOSSFUSE  | 34.0109   | 0.9394   | 0.0505    | 0.0674   | 0.0407   | 0.8945   |
| HYSURE    |**37.9306**| 0.9403   |**0.04782**| 0.08197  | 0.01945  | 0.9002   |
| RCAM      | 36.1932   |**0.9434**| 0.0590    |**0.0647**| 0.0344   |**0.9030**|

## Wald protocol full at X2

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | -------- | -------- |
| DAEM      | 27.4029   | 0.8739   | 0.1698    | 0.2592   | 0.1632   | 0.6239   |
| BICUBIC   | 36.5390   | 0.9359   | 0.0379    | 0.0511   | 0.0161   | 0.9336   |
| RCAM      | 37.8021   | 0.9616   | 0.0499    | 0.0465   | 0.0271   | 0.9276   |
