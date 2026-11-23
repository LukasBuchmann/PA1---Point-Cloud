# Deep Learning for tree segmentation in Forest using UAV based LIDAR Data

## Table of Contents
- [Project Description](#project-description)
- [Software Requirements](#software-requirements)
- [Setup Instructions](#setup-instructions)
- [Experiments](#experiments)
  - [Experiment 1 – PointNet Small](#experiment-1--pointnet-small)
  - [Experiment 2 – Pretrain & Fine-tune](#experiment-2--pretrain--fine-tune)
- [Model Training](#model-training)
- [Project Structure (Excerpt)](#project-structure-excerpt)
- [Contact Information](#contact-information)



## Project Description

This project investigates the use of deep learning models for the **semantic segmentation of individual tree parts from UAV-based LiDAR point clouds**, using the high-quality **FOR-Instance** dataset and synthetic data.  
The project addresses key research questions in forest monitoring by evaluating the capability of modern deep learning approaches to generalize to various forest types and data sources.


## Software Requirements

### Local Environment

To run the project locally, you need the following software and libraries:

- 🐍 **[Miniconda / Anaconda](https://docs.conda.io/en/latest/)** – for managing environments
- 🔢 **Python ≥ 3.10**
- 🧠 **TensorFlow 2.15**
- 📦 **laspy** – for reading and writing `.las` point cloud files
- 📈 **matplotlib** – for data visualization

### HPC Cluster Environment

To run this project on the ZHAW HPC cluster, the following setup is required:

#### Required Modules (load via SLURM job script)
- `USS/2022`
- `gcc/9.4.0-pe5.34`
- `lsfm-init-miniconda/1.0.0`

A slurm script that can be used to set up the environment on the HPC can be found here. [environment/tensor_flow_env.sh](https://github.com/LukasBuchmann/PA1---Point-Cloud/blob/main/environment/tensor_flow_env.sh)


## Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/LukasBuchmann/PA1---Point-Cloud
cd PA1---Point-Cloud
```

### 2. Create the local Environment

Install all requirements using the provided YAML file:
```bash
conda env create -f environment/environment.tf2.yml
conda activate PA1_tensorflow
```

### 2. Generate UAV Forest Plots
Use the repository [UAV_Forest_Stand_Generator](https://github.zhaw.ch/duerieti/UAV_Forest_Stand_Generator) to generate realistic forest plots.

Store the generated plots in the [GENERATED_PLOTS/](https://github.com/LukasBuchmann/PA1---Point-Cloud/tree/main/GENERATED_PLOTS) directory.

⚠️ Sample plots are already included in the [GENERATED_PLOTS/](https://github.com/LukasBuchmann/PA1---Point-Cloud/tree/main/GENERATED_PLOTS) directory for immediate use. (Note that for decent results more plots have to be generated)

### 3. Download FOR-Instance Dataset
Download the FOR-Instance dataset from:
📎 [https://doi.org/10.5281/zenodo.10038856](https://zenodo.org/records/8287792)

Extract and store the dataset inside the FOR_INSTANCE_DATASET/ folder. In the FOR_INSTANCE_DATASET folder there is a `data_split_metadata.txt` file. Switch the CSV `data_split_metadata.csv` found in the downloaded Dataset with this text file. 

## Experiments

### Experiment 1 – PointNet Small
Run the Jupyter notebook:
```bash
jupyter notebook Experiment_1/point_net_small.ipynb
```
Supporting modules:
- [Experiment_1/experiment_1_modules/PointNetSmall.py](https://github.com/LukasBuchmann/PA1---Point-Cloud/blob/main/Experiment_1/experiment_1_modules/PointNetSmall.py)
- [Experiment_1/experiment_1_modules/augmentation.py](https://github.com/LukasBuchmann/PA1---Point-Cloud/blob/main/Experiment_1/experiment_1_modules/augmentation.py)
- [Experiment_1/experiment_1_modules/file_loading.py](https://github.com/LukasBuchmann/PA1---Point-Cloud/blob/main/Experiment_1/experiment_1_modules/file_loading.py)
- [Experiment_1/experiment_1_modules/processing.py](https://github.com/LukasBuchmann/PA1---Point-Cloud/blob/main/Experiment_1/experiment_1_modules/processing.py)

Output directory:
[Experiment_1/output/](https://github.com/LukasBuchmann/PA1---Point-Cloud/tree/main/Experiment_1/output)

### Experiment 2 – Pretrain & Fine-tune
Run the complete pipeline with:
```bash
python Experiment_2/pretrain_and_finetune.py
```
For running on the HPC a slurm script [`train_model_gpu.sh`](https://github.com/LukasBuchmann/PA1---Point-Cloud/blob/main/Experiment_2/train_model_gpu.sh) is provided.

Output directories:
- Pretrained: [Experiment_2/output_pretrained/](https://github.com/LukasBuchmann/PA1---Point-Cloud/tree/main/Experiment_2/output_pretrained)
- Fine-tuned: [Experiment_2/output_fine_tune/](https://github.com/LukasBuchmann/PA1---Point-Cloud/tree/main/Experiment_2/output_fine_tune)

## Code organisation
Code for processing, augmentation, visualization and the model architectures can be found in the package `model_training`.
Code unique to eperiment 1 is found in the package `experiment_1_modules`.


Additional training and visualization scripts are located in model_training/.

## Project Structure (Excerpt)
PA1---Point-Cloud/  
├── Experiment_1/  
│       ├── point_net_small.ipynb  
│       ├── experiment_1_modules/  
│       │       ├── PointNetSmall.py  
│       │       ├── augmentation.py  
│       │       ├── file_loading.py  
│       │       └── processing.py  
│       └── output/  
├── Experiment_2/  
│       ├── pretrain_and_finetune.py  
│       ├── train_model_gpu.sh  
│       ├── output_fine_tune/  
│       └── output_pretrained/  
├── FOR_INSTANCE_DATASET/  
├── GENERATED_PLOTS/  
├── environment/  
│       ├── environment.tf2.yml  
│       └── tensor_flow_env.sh  
├── model_training/  
│       ├── PointNetModel.py  
│       ├── PointNetSmall.py  
│       ├── PreTrainedModel.py  
│       ├── augmentation_tf.py  
│       ├── processing_tf.py  
│       ├── visualisation.py  
│       └── model_training_orchestration.py  
├── PM/Protocols/  
└── depreciated/  


## Contact Information

### Authors
Lukas Buchmann – buchmluk@students.zhaw.ch  
Etienne Dürig – duerieti@students.zhaw.ch  
Claudio Wismer – wismecla@students.zhaw.ch
