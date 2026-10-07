# Subjective and Objective Quality Assessment for 3D Gaussian Splatting: From An Immersive Perspective

Processing on 3D Gaussian splatting (3DGS) representations, especially compression, introduces distortions that degrade perceived quality and compromise user experience. 
In this paper, to quantify the perceptual impact of the distortions, we propose a quality assessment (QA) method for 3DGS based on the immersive characteristics of such 3D representations, thereby quantifying the perceptual impact of the distortions. Specifically, we first construct a novel 3DGS QA database, namely IGSQA, to faithfully reflect the user perceptual quality in real-world immersive 3DGS applications. Unlike previous databases that rely on 2D experimental environments to access 3DGS models, IGSQA establishes an immersive assessment environment to enable free-view observation of these 3D representations. This approach can eliminate the view-selection biases inherent in previous databases and provide authentic immersive experiences that faithfully replicate practical 3DGS applications. Leveraging insights from the IGSQA database, we propose GSQA-Net, the first objective quality assessment method specifically designed for 3DGS representations. GSQA-Net employs a dual-stream architecture that synergistically explores distortion characteristics from both the 2D observation space and the 3D modeling space. The 2D stream identifies distortions present in rendered views to effectively capture appearance degradation within 3DGS representations. Concurrently, the 3D stream assesses the structural integrity of 3DGS representations in the modeling space. Extensive experiments demonstrate that GSQA-Net achieves superior performance on both the IGSQA and other public 3DGS databases. 



## IGSQA Dataset 

[Download](https://huggingface.co/datasets/cindy1024/IGSQA)

IGSQA is an immersive subjective quality assessment database specifically designed for 3D Gaussian Splatting (3DGS) representations. IGSQA is built upon an immersive mixed-reality environment (utilizing the Apple Vision Pro) to enable free-view observation. The database contains 72 carefully curated 3DGS stimuli derived from 8 diverse high-quality scenes. These stimuli feature various degrees of geometric and appearance distortions introduced by the original 3DGS and two compression paradigms (Compact3D and RDO-Gaussian).

### Dataset Overview

- **Number of scenes**: 8 scenes selected from NeRF-Synthetic, Mip-NeRF 360, and the Tanks&Temples datasets (`bonsai`, `chair`, `counter`, `drums`, `ficus`, `hotdog`, `lego`, `train`)

<p align="center">
  <img src="assets/scenes.jpeg" alt="scenes" width="500" />
</p>

- **Samples per scene**: 9 samples in total, including 1 sample rendered by the original 3DGS and 8 samples generated using two compression methods (Compact3D and RDO-Gaussian).
- **Subjective score file**: `scores.csv`, where the column `MOS` denotes the Mean Opinion Score and the column `SOS` denotes the standard deviation of subjective scores, computed according to ITU-R Rec. BT.500-15.
- **Images and camera data**: The `images` directory contains official camera parameters for all scenes and the corresponding images rendered from those camera viewpoints.

  ​           
## GSQA-Net

### Environment

GSQA-Net requires Python 3.8 or newer, PyTorch, torchvision, pyiqa,
Open3D, and MinkowskiEngine. Install PyTorch and torchvision for the CUDA
version available on the machine, then install MinkowskiEngine against that
same toolchain. The remaining Python dependencies are listed in
`requirements.txt`.

```bash
python -m pip install -r requirements.txt
```

MinkowskiEngine is intentionally not installed by `requirements.txt` because
its installation is specific to the PyTorch, CUDA, compiler, and operating
system combination.

### Data and checkpoints

Each configuration uses one dataset: `config/I-GSQA.yaml` defaults to
`path/to/I-GSQA`, while `config/GSQA.yaml` defaults to
`path/to/GSQA`. The selected dataset path can be changed without
editing YAML:

```bash
python train.py --config=config/I-GSQA.yaml \
  --dataset.root=/path/to/I-GSQA
```

Hybrid training requires a trained stage-one image model. Set
`training.image_model_path` to that checkpoint. Existing checkpoints retain
their original state-dict key layout and are loaded strictly.

### Training and evaluation

Train the image branch first:

```bash
python train_2d.py --config=config/I-GSQA.yaml
```

Train the hybrid model:

```bash
python train.py --config=config/I-GSQA.yaml --training.image_model_path=/path/to/2d_checkpoint.pth
```

Evaluate the best hybrid checkpoint in the configured experiment directory:

```bash
python test.py --config=config/I-GSQA.yaml \
  --training.image_model_path=/path/to/2d_checkpoint.pth \
  --training.save_directory=/path/to/outputs \
  --training.experiment_name=exp \
  --dataset.split_file=/path/to/split_file.json \
  --training.seed=<integer>
```

### Reproducibility

Pass the same integer to training and evaluation with `--training.seed=<integer>`,
or set `training.seed` in the YAML file. When `training.seed` is left as `null`,
each run draws a different seed from the current time.

If `dataset.split_file` is `null`, training writes the scene split and the
sampled views to:

```text
{dataset.root}/data_split/seed_{seed}_images_{num_images}.json
```

`{seed}` is the integer above, and `{num_images}` is `dataset.num_images` from
the selected configuration. An existing file at that path is loaded and is not
regenerated. Evaluation must pass that same file:

```bash
--dataset.split_file={dataset.root}/data_split/seed_{seed}_images_{num_images}.json
```

To choose the output path instead, pass the same `--dataset.split_file` to both
`train.py` and `test.py`. Training creates the file when that path does not
yet exist.


# License

The code and documentation in this repository are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
The full text is in `LICENSE`.

The IGSQA dataset is distributed separately and is not covered by this
repository license.

# Citation

If you use this dataset or this method in research, please cite:

```bibtex
To be updated
```

# Contact

Xinju Wu, Email: xinjuwu2-c@my.cityu.edu.hk
