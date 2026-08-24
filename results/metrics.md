# Model comparison with supervised and unsupervised metrics

We have two datasets: the UniBwM aerial and Storkowa aerial 2026 datasets. The models were trained on a train split of the UniBwM dataset (upper 70% of the survey area), and evaluated on the test split of the UniBwM (lower 30%) and Storkow dataset (subsampled randomly at 10%).

## Wald protocol measures

These metrics are obtained from a dataset on which the LR-HSI and PAN images where artificially derived from the original HSI images. This first evaluation is similar to most litterature research and is different than real word applications.

The PSF was set with handpicked paramters and the SRF is the same as the one evaluated in the real dataset.

### Wald protocol full at X4 - UniBwM Test Split

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | ----------- | ------ |
| DAEM      | 27.4017   | 0.8732   | 0.1695    | 0.2655   | 0.1487   | 0.6294   |
| BICUBIC   | 32.2781   | 0.8638   | 0.0542    | 0.1699   |**0.0313**| 0.8048   |
| GS        | 36.4143   | 0.9302   | 0.0559    | 0.0848   | 0.0278   | 0.8900   | 
| HYSURE    |**37.9306**| 0.9403   |**0.04782**| 0.0819   | 0.01945  | 0.9002   |
| RCAM      | 36.1932   |**0.9434**| 0.0590    | 0.0647   | 0.0344   | 0.9030   |
| MOSSFUSE  | 34.0109   | 0.9394   | 0.0505    | 0.0674   | 0.0407   | 0.8945   |
| INR       | 33.6582   | 0.9232   | 0.0697    | 0.1041   | 0.0886   | 0.8183   |

### Wald protocol full at X2 - UniBwM Test Split

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | -------- | -------- |
| DAEM      | 27.4029   | 0.8739   | 0.1698    | 0.2592   | 0.1632   | 0.6239   |
| BICUBIC   | 36.5390   | 0.9359   | 0.0379    | 0.0511   |**0.0161**| 0.9336   |
| GS        | 39.9140   | 0.9636   | 0.0388    | 0.0594   | 0.0268   | 0.9157   |
| HYSURE    | 40.5810   | 0.9676   | 0.0353    | 0.0380   | 0.0162   |**0.9464**|
| RCAM      | 37.8021   | 0.9616   | 0.0499    | 0.0465   | 0.0271   | 0.9276   |
| MOSSFUSE  |**40.7830**|**0.9754**|**0.0338** |**0.0374**| 0.0305   | 0.9332   |
| INR       | 33.5074   | 0.9302   | 0.0680    | 0.12130  | inf      | 0.7632   |

### Wald protocol full at X4 - Storkow Test Split

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | ----------- | -------- |
| DAEM      | 23.9882   | 0.8676   | 0.2779    | 0.2936   | 0.1458      | 0.6041   |
| BICUBIC   | 33.8534   | 0.9088   | 0.0550    | 0.1659   | 0.0267      | 0.8119   |
| GS        | 37.6422   | 0.9579   | 0.0595    |**0.0513**| 0.0213      |**0.9286**|
| HYSURE    |**40.6582**| 0.9666   | 0.0507    | 0.0567   |**0.0185**   | 0.9259   |
| RCAM      | 38.8425   | 0.9608   | 0.0684    | 0.0549   | 0.0474      | 0.9004   |
| MOSSFUSE  | 37.1138   |**0.9666**|**0.0496** | 0.0515   | 0.0323      | 0.9179   |
| INR       | 35.2846   | 0.9500   | 0.0791    | 0.0604   | inf         | 0.8783   |

### Wald protocol full at X2 - Storkow Test Split

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | -------- | -------- |
| DAEM      | 23.9917   | 0.8680   | 0.2775    | 0.2933   | 0.1512   | 0.6004   |
| BICUBIC   | 39.1521   | 0.9628   |**0.0376** | 0.0544   | 0.0172   | 0.9293   |
| GS        | 39.9456   | 0.9773   | 0.0413    | 0.0400   | 0.0168   | 0.9439   |
| HYSURE    | 43.3787   | 0.9797   | 0.0393    |**0.0291**|**0.0122**|**0.9590**|
| RCAM      | 41.8644   | 0.9786   | 0.0508    | 0.0399   | 0.0294   | 0.9319   |
| MOSSFUSE  |**43.7762**|**0.9822**| 0.0399    | 0.0381   | 0.0263   | 0.9366   |
| INR       | 35.3054   | 0.9520   | 0.0778    | 0.0513   | 0.0736   | 0.8791   |

## Wald protocol with real auxiliary image

### Wald protocol partial at X4 - UniBwM Test Split

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | -------- | -------- |

 
### Wald protocol partial at X2 - UniBwM Test Split

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | -------- | -------- |

### Wald protocol partial at X4 - Storkow Test Split


| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | -------- | -------- |
| DAEM      | 21.4781   | 0.7753   | 0.3163    | 0.3353   | 0.1570   | 0.5622   |
| BICUBIC   | 33.8534   | 0.9088   | 0.0550    | 0.2245   |**0.0267**| 0.7549   |
| GS        | 32.9052   | 0.9202   | 0.0641    | 0.1186   | 0.0402   | 0.8464   |
| HYSURE    |**37.4309**|**0.9385**|**0.0529** | 0.1125   | 0.0333   | 0.8582   |
| RCAM      | 29.4217   | 0.9117   | 0.0751    |**0.0887**| 0.0392   |**0.8757**|
| MOSSFUSE  | 31.3939   | 0.8836   | 0.1487    | 0.2108   | 0.1295   | 0.6878   |
| INR       | 28.5711   | 0.8984   | 0.1064    | 0.1196   | 0.0613   | 0.8267   |


### Wald protocol partial at X2 - Storkow Test Split

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | -------- | -------- |


## Genuine super-resolution

### Genuine super-resolution - UniBWM Test Split

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | -------- | -------- |

### Genuine super-resolution - Storkow Test Split

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | -------- | -------- |



## Generalization study

### Wald protocol full at X4 - Trained on UniBwM, validated on Storkow

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | ----------- | -------- |
| MOSSFUSE  | 30.2580   | 0.9042   | 0.0930    | 0.1049   | 0.0694      | 0.8340   |
| DAEM      | 23.5269   | 0.8476   | 0.2744    | 0.2565   | 0.1434      | 0.6388   |
| BICUBIC   | 33.8534   | 0.9088   | 0.0550    | 0.1659   | 0.0267      | 0.8119   |
| GS        | 37.6422   | 0.9579   | 0.0595    |**0.0513**| 0.0213      |**0.9286**|
| RCAM      | 30.2741   | 0.9296   | 0.1346    | 0.0997   | 0.0716      | 0.8361   |
| HYSURE    |**40.6533**|**0.9666**|**0.0506** | 0.0567   |**0.0184**   | 0.9260   |
| INR       | 34.1710   | 0.9455   | 0.0791    | 0.0514   | err         | 0.8424   |

### Wald protocol partial at X4 - Trained on UniBwM, validated on Storkow

### Genuine super-resolution - Trained on UniBwM, validated on Storkow

