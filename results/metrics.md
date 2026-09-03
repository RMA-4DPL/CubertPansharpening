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

| Model | PSNR (PAN) [dB] $(\uparrow)$ | PSNR (HSI) [dB] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM [rad] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$ | Inference [ms] $(\downarrow)$ |
| -------- | ----------- | ----------- | ---------- | ---------- | ---------- | ---------- | ---------- | --------- |
| DAEM     | 29.6990     | 23.9116     | 0.9407     | 0.1723     | 0.3497     | 0.1503     | 0.5619     | 28.42     |
| BICUBIC  | 22.0191     | 35.4137     | 0.6440     | 0.0316     | 0.2315     | **0.0314** | 0.7463     | **0.65**  |
| GS       | 24.6643     | 31.8785     | 0.9405     | 0.0353     | 0.2651     | 0.0675     | 0.7031     | 1840.59   |
| HYSURE   | 23.6484     | **41.0373** | 0.9396     | **0.0252** | 0.2169     | 0.0534     | 0.7500     | 366612.10 |
| RCAM     | **64.2137** | 26.0029     | **0.9998** | 0.0553     | 0.2033     | 0.0531     | 0.7547     | 54.33     |
| MOSSFUSE | 58.5272     | 32.9329     | 0.9996     | 0.0990     | **0.1160** | 0.0601     | **0.8341** | 106.75    |
| INR      | 31.6371     | 27.5736     | 0.9388     | 0.0912     | 0.2403     | 0.1522     | 0.6686     | 71426.03  |


### Wald protocol partial at X2 - UniBwM Test Split

| Model | PSNR (PAN) [dB] $(\uparrow)$ | PSNR (HSI) [dB] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM [rad] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$ | Inference [ms] $(\downarrow)$ |
| -------- | ----------- | ----------- | ---------- | ---------- | ---------- | ---------- | ---------- | --------- |
| DAEM     | 29.4230     | 23.9070     | 0.9382     | 0.1723     | 0.3543     | 0.1511     | 0.5673     | 30.74     |
| BICUBIC  | 22.5840     | 38.9776     | 0.7276     | 0.0241     | **0.1002** | **0.0161** | **0.8853** | **0.66**  |
| GS       | 24.6458     | 32.3064     | 0.9404     | 0.0274     | 0.2777     | 0.0770     | 0.6891     | 1796.24   |
| HYSURE   | 23.4966     | **41.6805** | 0.9336     | **0.0222** | 0.2056     | 0.0440     | 0.7846     | 218978.03 |
| RCAM     | **62.9353** | 30.4983     | **0.9997** | 0.0728     | 0.1689     | 0.0484     | 0.7944     | 51.70     |
| MOSSFUSE | 55.6898     | 33.0207     | 0.9990     | 0.0955     | 0.1807     | 0.0939     | 0.7464     | 117.10    |
| INR      | 31.4241     | 27.7126     | 0.9340     | 0.0956     | 0.2044     | inf        | 0.6540     | 71345.34  |

### Wald protocol partial at X4 - Storkow Test Split

| Model | PSNR (PAN) [dB] $(\uparrow)$ | PSNR (HSI) [dB] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM [rad] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$ | Inference [ms] $(\downarrow)$ |
| -------- | ----------- | ----------- | ---------- | ---------- | ---------- | ---------- | ---------- | --------- |
| DAEM     | 32.1857     | 21.8456     | 0.9787     | 0.3140     | 0.3353     | 0.1570     | 0.5622     | 25.55     |
| BICUBIC  | 17.1243     | 36.2880     | 0.4943     | 0.0350     | 0.2245     | **0.0267** | 0.7549     | **0.63**  |
| GS       | 18.1758     | 34.7171     | 0.7333     | 0.0433     | 0.1186     | 0.0402     | 0.8464     | 1785.37   |
| HYSURE   | 17.8643     | **43.5091** | 0.7230     | **0.0315** | 0.1136     | 0.0334     | 0.8571     | 212135.31 |
| RCAM     | **67.8551** | 30.3926     | **1.0000** | 0.0611     | **0.0887** | 0.0392     | **0.8757** | 52.45     |
| MOSSFUSE | 62.9675     | 34.9767     | 0.9998     | 0.1128     | 0.2108     | 0.1295     | 0.6878     | 103.45    |
| INR      | 29.4053     | 29.3702     | 0.9644     | 0.0937     | 0.1192     | 0.0617     | 0.8268     | 70270.37  |


### Wald protocol partial at X2 - Storkow Test Split

| Model | PSNR (PAN) [dB] $(\uparrow)$ | PSNR (HSI) [dB] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM [rad] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$ | Inference [ms] $(\downarrow)$ |
| -------- | ----------- | ----------- | ---------- | ---------- | ---------- | ---------- | ---------- | --------- |
| DAEM     | 32.2270     | 21.8284     | 0.9791     | 0.3149     | 0.3505     | 0.1629     | 0.5453     | 27.93     |
| BICUBIC  | 17.4126     | 40.6577     | 0.5599     | **0.0262** | 0.0943     | **0.0172** | **0.8901** | **0.65**  |
| GS       | 18.1871     | 35.1606     | 0.7347     | 0.0338     | 0.1303     | 0.0443     | 0.8315     | 1779.25   |
| HYSURE   | 17.8483     | **44.5064** | 0.7216     | 0.0264     | 0.0981     | 0.0253     | 0.8793     | 216535.66 |
| RCAM     | **67.9776** | 30.7880     | **0.9999** | 0.0573     | 0.0909     | 0.0332     | 0.8790     | 47.10     |
| MOSSFUSE | 61.1592     | 36.0559     | 0.9998     | 0.1005     | **0.0821** | 0.0570     | 0.8657     | 103.23    |
| INR      | 29.6958     | 29.3374     | 0.9647     | 0.0943     | 0.1291     | 0.0771     | 0.8036     | 71333.73  |

<!-- 
| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | -------- | -------- |
| DAEM      | 23.4262   | 0.8188   | 0.1825    | 0.3525   | 0.1505   | 0.5622   |
| BICUBIC   | 32.2781   | 0.8639   | 0.0543    | 0.2315   |**0.0314**| 0.7463   |
| GS        | 29.9486   | 0.8791   | 0.0586    | 0.2651   | 0.0675   | 0.7031   |
| HYSURE    |**34.6410**|**0.8991**|**0.0505** | 0.2196   | 0.0535   | 0.7526   |
| RCAM      | 25.1881   | 0.8596   | 0.0729    | 0.2033   | 0.0531   | 0.7547   |
| MOSSFUSE  | 29.9582   | 0.8988   | 0.1177    |**0.1160**| 0.0601   |**0.8341**|
| INR       | 26.5011   | 0.8457   | 0.1048    | 0.2403   | 0.1522   | 0.6686   |

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | -------- | -------- |
| DAEM      | 23.4187   | 0.8187   | 0.1824    | 0.3658   | 0.1511   | 0.5621   |
| BICUBIC   |**36.5390**|**0.9359**|**0.0379** |**0.1002**|**0.0161**|**0.8853**|
| GS        | 30.6501   | 0.9061   | 0.0419    | 0.2777   | 0.0770   | 0.6891   |
| HYSURE    | 36.1659   | 0.9190   | 0.0401    | 0.2122   | 0.0440   | 0.7905   |
| RCAM      | 29.1671   | 0.9063   | 0.0842    | 0.1689   | 0.0484   | 0.7944   |
| MOSSFUSE  | 27.9416   | 0.8186   | 0.1327    | 0.1807   | 0.0939   | 0.7464   |
| INR       | 26.6192   | 0.8485   | 0.1083    | 0.2044   | inf      | 0.6540   |


| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | -------- | -------- |
| DAEM      | 21.4781   | 0.7753   | 0.3163    | 0.3353   | 0.1570   | 0.5622   |
| BICUBIC   | 33.8534   | 0.9088   | 0.0550    | 0.2245   |**0.0267**| 0.7549   |
| GS        | 32.9052   | 0.9202   | 0.0641    | 0.1186   | 0.0402   | 0.8464   |
| HYSURE    |**37.4309**|**0.9385**|**0.0529** | 0.1125   | 0.0333   | 0.8582   |
| RCAM      | 29.4217   | 0.9117   | 0.0751    |**0.0887**| 0.0392   |**0.8757**|
| MOSSFUSE  | 31.3939   | 0.8836   | 0.1487    | 0.2108   | 0.1295   | 0.6878   |
| INR       | 28.5711   | 0.8984   | 0.1064    | 0.1196   | 0.0613   | 0.8267   |
 -->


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

| Model     | PSNR \[dB\] $(\uparrow)$ | SSIM $(\uparrow)$ | SAM \[rad\] $(\downarrow)$ | $D_s (\downarrow)$ | $D_\lambda (\downarrow)$ | QNR $(\uparrow)$|
| --------- | --------- | -------- | --------- | -------- | -------- | -------- |
| DAEM      | 19.2506   | 0.6856   | 0.2981    | 0.2940   | 0.1145   | 0.6270   |
| BICUBIC   | 33.8534   | 0.9088   | 0.0550    | 0.2245   |**0.0267**| 0.7549   |
| GS        | 32.9052   | 0.9202   | 0.0641    | 0.1186   | 0.0402   | 0.8464   |
| HYSURE    |**37.4338**|**0.9385**|**0.0529** | 0.1129   | 0.0335   |**0.8577**|
| RCAM      | 20.4336   | 0.7617   | 0.1099    | 0.1939   | 0.0604   | 0.7588   |
| MOSSFUSE  | 26.0194   | 0.8980   | 0.3055    |**0.1068**| 0.0810   | 0.8216   |
| INR       | 23.4798   | 0.8003   | 0.1154    | 0.1771   | inf      | 0.5663   |

### Genuine super-resolution - Trained on UniBwM, validated on Storkow

