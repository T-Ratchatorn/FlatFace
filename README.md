# FLATFACE

This repository contains reproduction code for the research paper titled **"FlatFace: Improve Face Recognition by Sharpness-Aware Minimization"**.  
FlatFace is a training framework that improves margin-based face recognition (FR) models by incorporating Sharpness-Aware Minimization (SAM) and Adaptive Adversarial Cross-Entropy (AACE) loss to enhance generalization and robustness.

The framework is designed to be modular and compatible with popular FR heads such as ArcFace and AdaFace, enabling improved open-set performance without modifying the core margin-based formulation.

The paper has been accepted and presented at Electronic Imaging 2026 (EI2026)
Project Page: [https://www.vip.sc.e.titech.ac.jp/proj/AACE/AACE.html  ](https://www.vip.sc.eng.isct.ac.jp/proj/AACE/)

## Training
Use one of these commands to train a model.  

Standard training:
```bash
python train_SAM.py --config_path <CONFIG_PATH>
```
```bash
python train_ACESAM.py --config_path <CONFIG_PATH>
```

DDP training:
```bash
python DDP_train_SAM.py --config_path <CONFIG_PATH>
```
```bash
python DDP_train_ACESAM.py --config_path <CONFIG_PATH>
```

## Testing
Use one of these commands to train a model.
```bash
test.py --model_path <MODEL_PATH> --model_arch <MODEL_ARCH> --val_data_dir <VAL_PATH>
```

## Citation
Tanapat Ratchatorn and Masayuki Tanaka, **“FlatFace: Improve Face Recognition by Sharpness-Aware Minimization”**, Electronic Imaging (EI), March, 2026.
```bash
@INPROCEEDINGS{10647582,
  author={Ratchatorn, Tanapat and Tanaka, Masayuki},
  booktitle={2026 Electronic Imaging (EI)}, 
  title={FlatFace: Improve Face Recognition by Sharpness-Aware Minimization}, 
  year={2026}}
```
