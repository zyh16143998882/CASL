# CASL: Curvature-Augmented Self-supervised Learning for 3D Anomaly Detection

This repository provides the official implementation of [**CASL: Curvature-Augmented Self-supervised Learning for 3D Anomaly Detection**](https://arxiv.org/abs/2511.12909) at AAAI 2026.




## 1. Introduction

Deep learning-based 3D anomaly detection methods have demonstrated significant potential in industrial manufacturing. However, many approaches are specifically designed for anomaly detection tasks, which limits their generalizability to other 3D understanding tasks. In contrast, self-supervised point cloud models aim for general-purpose representation learning, yet our investigation reveals that these classical models are suboptimal at anomaly detection under the unified fine-tuning paradigm. This motivates us to develop a more generalizable 3D model that can effectively detect anomalies without relying on task-specific designs. Interestingly, we find that using only the curvature of each point as its anomaly score already outperforms several classical self-supervised and dedicated anomaly detection models, highlighting the critical role of curvature in 3D anomaly detection. In this paper, we propose a Curvature-Augmented Self-supervised Learning (CASL) framework based on a reconstruction paradigm. Built upon the classical U-Net architecture, our approach introduces multi-scale curvature prompts to guide the decoder in predicting the spatial coordinates of each point. Without relying on any dedicated anomaly detection mechanisms, it achieves leading detection performance through straightforward anomaly classification fine-tuning. Moreover, the learned representations generalize well to standard 3D understanding tasks such as point cloud classification. 

![img.png](figure/framework.png)

In the following, we will guide you how to use this repository step by step. 🤗

## 2. Preparation
```bash
git clone https://github.com/zyh16143998882/CASL.git
cd CASL/
```
### 2.1 Requirements

```bash
conda create -y -n casl python=3.8
conda activate casl

pip install torch==1.13.0+cu117 torchvision==0.14.0+cu117 torchaudio==0.13.0 --extra-index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt

conda install openblas-devel -c anaconda
git clone https://github.com/NVIDIA/MinkowskiEngine.git
cd MinkowskiEngine/
python setup.py install --blas_include_dirs=${CONDA_PREFIX}/include --blas=openblas
```

### 2.2 Download the point cloud datasets and organize them properly
Before running the code, we need to make sure that everything needed is ready. 
First, the working directory is expected to be organized as below:

<details><summary>click to expand 👈</summary>

```
CASL/
├── data/
│   ├── Anomaly-ShapeNet-v2/ 
│   │   └── dataset/
│   │       ├── new_obj
│   │       ├── new_pcd
│   │       ├── obj
│   │       └──pcd
│   ├── Real3D/ # ModelNet Few-shot
│   │   ├── Real3D-AD-PCD/
│   │       ├── airplane
│   │       ├── ...
│   │       └── toffees
│   │   ├── Real3D-AD-PLY/
│   │       ├── airplane
│   │       ├── ...
│   │       └── toffees
```
</details>

Here we have also collected the download links of required datasets for you:
- Real3D-AD: [[link](https://github.com/M-3LAB/Real3D-AD)].
- Anomaly-ShapeNet: [[link](https://github.com/Chopper-233/Anomaly-ShapeNet)].



## 3. Pre-training

You can start the pre-training of the CASL model from scratch by using the following commands:
```
cd casl_pretrain
CUDA_VISIBLE_DEVICES=5 python train.py --logpath ./log/pretrain/
```

Or you can directly fine-tune using our pre-trained model. The link of our model is [here](https://cloud.tsinghua.edu.cn/d/28bd5735c7e34eddb4c9/).



### 4. Fine-tuning

Set Dataset Path:

```
cd casl_ft/
ln -s ../data .
```

Real3d-AD 

```
cd casl_ft/sh
bash real.sh  
```

Anomaly-ShapeNet
```
cd casl_ft/sh
bash shape.sh  
```

## 5. Validate with checkpoints

You can reproduce our results in the following way: 

1) Download the following ckpts to the "casl_ft/checkpoints" folder; 

2) Run "real_test.sh"
```
cd casl_ft/sh
bash real_test.sh  
```

| Dataset        | Category           | O-AUROC     | P-AUROC       | Checkpoints Download                                                                                     |
|--------------|-------------------|----------------------|------------|----------------------------------------------------------------------------------------------------------|
| Real3DAD    | Airplane      | 0.808                 | 0.842     | [ckpts](https://cloud.tsinghua.edu.cn/d/02ba7a27307142f5bb08/)          |
| Real3DAD    | Car      | 0.799                 | 0.905     | [ckpts](https://cloud.tsinghua.edu.cn/d/c7ecd072dad34971800b/)          |
| Real3DAD    | Candybar      | 0.848                | 0.932      | [ckpts](https://cloud.tsinghua.edu.cn/d/c50946157769481cb719/)          |
| Real3DAD    | Chicken       | 0.657                 | 0.713     | [ckpts](https://cloud.tsinghua.edu.cn/d/19c15931d77544d18b4d/)          |
| Real3DAD    | Diamond      | 0.976                  | 0.988     | [ckpts](https://cloud.tsinghua.edu.cn/d/ca7f6737a44c42fe971b/)          |
| Real3DAD    | Duck      | 0.836                 | 0.895     | [ckpts](https://cloud.tsinghua.edu.cn/d/d8cc76c430eb4701902a/)          |
| Real3DAD    | Fish      | 0.935                 | 0.935     | [ckpts](https://cloud.tsinghua.edu.cn/d/375ba7b0aa6747a69191/)          |
| Real3DAD    | Gemstone      | 0.769                 | 0.916     | [ckpts](https://cloud.tsinghua.edu.cn/d/aef786d44cc1426ea373/)          |
| Real3DAD    | Seahorse      | 0.643                  | 0.814      | [ckpts](https://cloud.tsinghua.edu.cn/d/911ed3254c3648f88f5c/)          |
| Real3DAD    | Shell       | 0.791                 | 0.873     | [ckpts](https://cloud.tsinghua.edu.cn/d/778ff9c9222f416ebd88/)          |
| Real3DAD    | Starfish      | 0.893                 | 0.839      | [ckpts](https://cloud.tsinghua.edu.cn/d/cb98ff1cc226473388d5/)          |
| Real3DAD    | Toffees      | 0.924                 | 0.937    | [ckpts](https://cloud.tsinghua.edu.cn/d/faf7b10bb024491597e6/)          |




## 6. Bibliography

If you find this code useful or use the toolkit in your work, please consider citing:

```
@article{zha2025casl,
  title={CASL: Curvature-Augmented Self-supervised Learning for 3D Anomaly Detection},
  author={Zha, Yaohua and Yuerong, Xue and Fan, Chunlin and Wang, Yuansong and Dai, Tao and Chen, Ke and Xia, Shu-Tao},
  journal={arXiv preprint arXiv:2511.12909},
  year={2025}
}
```

## 7. Acknowledgements

Our codes are built upon [PO3AD](https://github.com/yjnanan/PO3AD), [Real3D-AD](https://github.com/M-3LAB/Real3D-AD), [Anomaly-ShapeNet](https://github.com/Chopper-233/Anomaly-ShapeNet). Thanks for their efforts.

## 8. Contact
If you have any question, you can raise an issue or email Yaohua Zha (zyh1614399882@gmail.com).