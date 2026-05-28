# Super-Resolution for Cubert X20

Repository for the super-resolution of the Cubert X20 camera. This repository contains various experiments but also a full pipeline for data inference.

## How to use it

A docker environment is defined and a few scripts were put into disposition to easily preprocess, train and perform full inference over a dataset.

While a model can technically be reused for different datasets, its generalization over different environments and conditions cannot be guaranteed. It is therefore recommended to retrain a new model for every different dataset/environment. About at least ~100 images are necessary for decent training.

### Run the docker environment

Please build and run a docker container using the `Dockerfile` and `docker-compose.yml` files.

```bash
cd CubertPansharpening
docker build -t cubert_pansharp_dev .
docker compose up
```

Once the container is running, a shell should be accessible. The repository is copied under the `/repo/` folder.

Note: Do not forget to adjust the docker-compose.yml file to mount the right volume :))) The volume should have access to the raw hyperspectral `.mat` files from the Cubert x20 camera and the `.png` files from the panchromatic camera.

### Preprocessing

First, the dataset needs to be processed in order to be trainable:
- The values of the hyperspectral camera and the panchromatic camera need to be normalized between 0 and 1. The min/max values are registered later in order to return back to original values at the end of the pipeline.
- The panchromatic images needs to be spatially aligned to the hyperspectral images, therefore dense image registration will be applied using [RoMA](https://parskatt.github.io/RoMa/)
- The panchromatic image needs to be resized (downsampled) to the target image resolution. By default, this pipeline will double the original resolution of $410 \times 410$ to $820 \times 820$.
- Preprocessed Hyperpsectral and Panchromatic images are packed and saved into a single `.mat` file for every instance.  

Note: the number of hyperspectral and panchronmatic images need to be the same and have the same number (for example "Auto_012_0001_raw.mat" will be matched with "Auto_012_pan.png"). Make sure you preemptively removed image pairs you don't want to include in training before running the preprocessing script (for example take-off and landing images).

Run the following script.

```bash
python3 scripts/prepare_dataset_cubertx20.py <input_hyperspectral_folder> <input_panchromatic_folder> <output_data_folder>
```

### PSF and SRF Estimation

Optionally, once the dataset is ready, the spectral response function (SRF) and the point spread function (PSF) can be evaluated. These parameters model the relationship between a high-resolution hyperspectral image and the panchromatic image (through SRF) and the low-resolution hyperspectral image (through PSF). The PSF and SRF can technically be used between different dataset/environments, but it is also recommended to retrain them between every dataset. 

In order to estimate the PSF/SRF, an high-resolution hyperspectral image is not necessary. We train those parameters using gradient descent from the following relation:

$PSF(\text{panchromatic}) = SRF(\text{low-res hyperspectral})$


Run the following script.

```bash
python3 scripts/estimate_psf_srf.py <input_data_folder> <output_psf_srf_folder>
```

The PSF and SRF parameters will be saved in the specified output folder and used in the next training step.

### Training super-resolution

Once the parameters are estimated, the super-resolution model can be trained. The training scripts uses Hydra and OmegaConf for its configuration, therefore a .yaml file needs to be written and put in the `config/` folder. The `config/default_super_resolution.yaml` file should work out of the box, but you need to change in it the following information:
- The path to the srf model under fields `model.srf_model_path` and `model.psf_model_path`. The `<output_psf_srf_folder>/best_srf_model_psnr.pth` and `<output_psf_srf_folder>/best_psf_model_ssim.pth` are recommended.
- The path to the data directory `data.root_path` and to the train and validation split files generated in the preprocessing step (`data.train_splits` and `data.val_splits`).

If memory issues occur, the batch size `training.batch_size` field can be tuned.

By default, weight and biases reporting is enabled, but can be turned off with the `wandb.enable` field.

```bash
python3 scripts/train_super_resolution.py --config-name default_super_resolution
```

Alternatively, fields can be overwritten in the command line:
```bash
python3 scripts/train_super_resolution.py --config-name default_super_resolution model.srf_model_path=<srf_model_path> model.psf_model_path=<psf_model_path> data.root_path=<data_folder> data.train_splits=<train_splits.txt> data.val_splits=<val_splits.txt> training.batch_size=4 wandb.enable=False
```

### Inference

Once the model is trained, the entire dataset can be super-resolved using the `scripts/super_resolution_inference.py` file.

Simply run the following command line:
```bash
python3 scripts/super_resolution_inference.py <input_data_folder> <input_model_folder>/model_final.pth <output_data_folder>
```

## Current limitations

By default, this model performs training on all the hyperspectral bands of the Cubert X20 (164). Training requires therefore a enormous amount of VRAM. This problem needs to be tackled later on, as it makes it almost impossible to achieve more than x2 super-resolution.
