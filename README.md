# UT-MOF

Cross-modal pretraining and finetuning for MOF property prediction.

Paper: *Data-driven targeted design to synthesis prediction of MOFs for pre-combustion carbon capture via cross-modal learning*

![Graphical_abstract](Graphical_abstract.png)

---

## Installation

    conda env create -f environment.yml
    conda activate UT-MOF

## Pretraining

    cd UT-MOF_pretraining
    python pretrain_SSL.py

## Finetuning

    cd UT-MOF_finetuning
    # Edit config_ft_transformer.yaml first
    python finetune_transformer.py