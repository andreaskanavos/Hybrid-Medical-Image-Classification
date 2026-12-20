# Hybrid and Ensemble Deep Learning Architectures for Medical Image Classification

Research code accompanying a manuscript intended for submission to the *International Journal on Artificial Intelligence Tools* (IJAIT), World Scientific, special issue **Artificial Intelligence and Data Mining for Humanistic Data: Generative, Multimodal, and Human-Centered Approaches**.

## Authors

Vivek Kumar Prasad, Krinal Kasodiya, Madhuri Bhavsar, Biswaranjan Acharya, Vassilis C. Gerogiannis, and Andreas Kanavos.

## Overview

This research compares conventional convolutional, hybrid recurrent-convolutional, and feature-level ensemble architectures on two independent medical imaging classification tasks: binary pneumonia classification from chest radiographs and five-grade diabetic retinopathy classification from retinal fundus photographs. The notebooks implement the complete experimental workflow, including integrity checks, dataset partitioning, training, checkpoint selection, evaluation, and figure generation. The code is intended for research, not clinical use.

## Notebooks and datasets

| Classification task | Notebook | Kaggle dataset |
| --- | --- | --- |
| Pneumonia | [IJAIT_Pneumonia_Nine_Models.ipynb](notebooks/IJAIT_Pneumonia_Nine_Models.ipynb) | [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) |
| Diabetic retinopathy | [IJAIT_Retinopathy_Nine_Models.ipynb](notebooks/IJAIT_Retinopathy_Nine_Models.ipynb) | [Diabetic Retinopathy 2015 Data Colored Resized](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-2015-data-colored-resized) |

Obtain the datasets directly from Kaggle under their applicable terms. Images, image-level predictions, and model weights are not distributed in this repository.

## Architectures

- CNN
- ResNet (basic-block residual network)
- VGG16
- Inception (Inception-inspired multi-branch CNN)
- DenseNet121
- EfficientNetB0
- CNN–LSTM
- CNN–GRU
- Feature-level ensemble (ResNet50, VGG16, and Inception-inspired backbone)

The nine architectures are implemented independently for each task, with task-specific sigmoid or softmax classification heads.

## Experimental protocol

| Setting | Pneumonia | Diabetic retinopathy |
| --- | --- | --- |
| Input | 64 × 64 RGB | 64 × 64 RGB |
| Classes | 2 | 5 |
| Optimizer | Adam | Adam |
| Learning rate | 0.001 | 0.001 |
| Batch size | 32 | 32 |
| Epochs | 200 | 200 |
| Loss | Binary cross-entropy | Sparse categorical cross-entropy |
| Random seed | 42 | 42 |
| Pretrained weights / augmentation | None | None |
| Checkpoint selection | Maximum validation accuracy | Maximum validation accuracy |

Pneumonia uses the source test split and a stratified, filename-grouped development split, with exact duplicate checks. Filename groups are patient/study proxies, not verified patient identifiers. Retinopathy uses a stratified patient-grouped split of the labeled 2015 dataset, approximately 64% training, 16% validation and 20% internal held-out test after duplicate checks. Exact partition sizes are exported by the notebooks. The retinopathy experiment does not use the original competition's unlabeled test images.

## Evaluation

- Accuracy, balanced accuracy, macro precision, macro recall, macro F1-score and Matthews correlation coefficient (MCC).
- ROC-AUC, precision-recall AUC, average precision, cross-entropy, class-specific sensitivity and specificity, confusion matrices and learning curves.
- Retinopathy-specific ordinal metrics: quadratic weighted kappa, mean absolute grade error and within-one-grade accuracy.
- Computational efficiency: parameters, estimated affine-operation FLOPs, elapsed fit time and synchronized batch-one inference latency.
- Grouped bootstrap 95% confidence intervals, conditional on the trained models and held-out sample. A single training seed does not characterize training-run variability.

## Running on Kaggle

1. Download the corresponding notebook and import it into a new Kaggle notebook.
2. Add the exact dataset linked above as an input.
3. Enable a GPU accelerator.
4. Keep `SMOKE_TEST_ONLY = False` to train; use `True` to perform the initial checks without training. Model forward-pass checks are performed in either mode.
5. Select **Save Version → Save & Run All**.
6. Download the generated results archive from the notebook output once all nine models and held-out evaluation complete.

The default configurations train 1,800 model-epochs per dataset. For session limits, use `MODELS_TO_RUN` and preserve the full working results directory as a private input for subsequent sessions, specifying `RESTORE_DIR`. The pneumonia notebook restores completed models; an interrupted model must restart. The retinopathy notebook saves full model and optimizer state every 25 completed epochs; use `MAX_CHUNKS_PER_MODEL` to bound work in a session. Keep the experiment protocol, dataset, software versions, and seeds unchanged when restoring. Training is not guaranteed to be bitwise deterministic across sessions or hardware.

The environment uses Python, TensorFlow/Keras, NumPy, pandas, scikit-learn and Matplotlib. The notebooks log runtime versions and device information and bind restored results to the saved protocol and split fingerprint. Use Kaggle's compatible TensorFlow GPU environment.

## Output

Each notebook exports the split manifest, experiment protocol, model training histories, validation summaries, held-out test metrics, per-class results, computational efficiency, bootstrap intervals, and publication-quality PDF/PNG figures. The final archive excludes model weights; retain the full working directory privately for continuation. Do not redistribute raw data or image-level predictions without checking dataset terms.

## Citation

Please cite this repository and the associated manuscript using its final bibliographic details when available.
