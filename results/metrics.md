# Model comparison with supervised and unsupervised metrics

We have two datasets: the UniBwM aerial and Storkowa aerial 2026 datasets. The models were trained on a train split of the UniBwM dataset (upper 70% of the survey area), and evaluated on the test split of the UniBwM (lower 30%) and Storkow dataset (subsampled randomly at 10%).

## Wald protocol measures

These metrics are obtained from a dataset on which the LR-HSI and PAN images where artificially derived from the original HSI images. This first evaluation is similar to most litterature research and is different than real word applications.

The PSF was set with handpicked paramters and the SRF is the same as the one evaluated in the real dataset.

## Wald protocol full at X4 - UniBwM Test Split

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | ----------- | ------ |
| DAEM      | 27.4017   | 0.8732   | 0.1695    | 0.2655   | 0.1487   | 0.6294   |
| BICUBIC   | 32.2781   | 0.8638   | 0.0542    | 0.1699   |**0.0313**| 0.8048   |
| GS        | 36.4143   | 0.9302   | 0.0559    | 0.0848   | 0.0278   | 0.8900   | 
| HYSURE    |**37.9306**| 0.9403   |**0.04782**| 0.08197  | 0.01945  | 0.9002   |
| RCAM      | 36.1932   |**0.9434**| 0.0590    | 0.0647   | 0.0344   | 0.9030   |
| MOSSFUSE  | 34.0109   | 0.9394   | 0.0505    | 0.0674   | 0.0407   | 0.8945   |
| INR       | 36.9419   | 0.9418   | 0.0492    |**0.0519**| 0.0314   |**0.9182**|

## Wald protocol full at X2 - UniBwM Test Split

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | -------- | -------- |
| DAEM      | 27.4029   | 0.8739   | 0.1698    | 0.2592   | 0.1632   | 0.6239   |
| BICUBIC   | 36.5390   | 0.9359   | 0.0379    | 0.0511   |**0.0161**| 0.9336   |
| HYSURE    | 40.5810   | 0.9676   | 0.0353    | 0.0380   | 0.0162   |**0.9464**|
| RCAM      | 37.8021   | 0.9616   | 0.0499    | 0.0465   | 0.0271   | 0.9276   |
| MOSSFUSE  |**40.7830**|**0.9754**|**0.0338** |**0.0374**| 0.0305   | 0.9332   |
| INR       |

## Wald protocol full at X4 - Trained on UniBwM, validated on Storkow

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | ----------- | -------- |
| DAEM      | 22.4928   | 0.8172   | 0.2443    | 0.2496   | 0.1360      | 0.6507   |
| BICUBIC   | 33.0233   | 0.8835   | 0.0592    | 0.1680   | 0.0300      | 0.8071   |
| HYSURE    |**39.6014**|**0.9516**|**0.0542** |**0.0616**|**0.0196**   |**0.9202**|
| RCAM      | 27.8677   | 0.8982   | 0.1480    | 0.1230   | 0.0781      | 0.8090   |
| MOSSFUSE  | 30.4784   | 0.8950   | 0.0893    | 0.0963   | 0.0613      | 0.8493   |
| INR       | 28.4224   | 0.9250   | 0.1561    | 0.0660   | 0.0457      | 0.8914   | 


## Wald protocol full at X4 - Trained on Storkow, validated on Storkow

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | ----------- | -------- |
| DAEM      | 26.1777   | 0.8662   | 0.2205    | 0.2550   | 0.0940      | 0.6759   |
| BICUBIC   | 33.0233   | 0.8835   | 0.0593    | 0.1680   | 0.0300      | 0.8071   |
| GS        | 36.8037   | 0.9411   | 0.0633    | 0.0534   | 0.0232      | 0.9247   |
| HYSURE    | 39.5921   | 0.9515   | 0.0542    | 0.0618   | 0.0197      | 0.9198   |
| RCAM      | 40.0726   | 0.9557   | 0.0541    | 0.0475   | 0.0279      | 0.9259   |
| MOSSFUSE  | 34.1523   | 0.9459   | 0.0548    | 0.0480   | 0.0341      | 0.9196   | 
| INR       | 37.0790   | 0.9406   | 0.0585    | 0.0509   | 0.0385      | 0.9126   |

## Wald protocol full at X2 - Trained on Storkow, validated on Storkow
