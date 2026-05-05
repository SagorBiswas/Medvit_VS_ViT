
  1. train_from_scratch.py — Train MedViT_base from scratch

  cd paper_codes/
  python train_from_scratch.py --device cuda:1
  python train_from_scratch.py --device cuda:0 --data_flag pathmnist --epochs 100 --batch_size 16

  2. finetune_pretrained.py — Fine-tune from ImageNet pretrained weights

  cd paper_codes/
  python finetune_pretrained.py --device cuda:0
  python finetune_pretrained.py --device cuda:1 --data_flag bloodmnist --epochs 20



  Both scripts:
  - Accept --device cuda:0, --device cuda:1, --device cpu, etc.
  - Use the same transforms/evaluation as the original notebook (resize 224, AugMix, MedMNIST Evaluator for AUC/ACC)
  - Default to retinamnist (matching the notebook) — changeable via --data_flag
  - Save checkpoint_best.pth, checkpoint_latest.pth, and log.json
  - Run final test evaluation using the best checkpoint after training

  The fine-tune script loads all backbone weights from the ImageNet checkpoint and skips the classification head (proj_head) since it's
  1000-class vs the MedMNIST class count — that head gets randomly initialized and learned during fine-tuning.





3. Fine-tune pretrained MedViT_base (ImageNet-1K) on MedMNIST datasets.

    python medmnist_medvit_finetuning.py --data_flag retinamnist --device cuda:0
    python medmnist_medvit_finetuning.py --data_flag pathmnist --device cuda:1 --epochs 20
    python medmnist_medvit_finetuning.py --data_flag chestmnist --device cuda:0 --batch_size 32




4. Fine-tune pretrained MedViT_base (ImageNet-1K) on real-world medical datasets.

    python finetune_pretrained.py --dataset isic --device cuda:0
    python finetune_pretrained.py --dataset oasis --device cuda:1
    python finetune_pretrained.py --dataset kits19 --device cuda:0 --epochs 30
    python finetune_pretrained.py --dataset mimic_cxr --device cuda:1




5. Fine-tune pretrained MedViT_base (ImageNet-1K) on real-world medical datasets.

    python finetune_pretrained.py --dataset isic --device cuda:0
    python finetune_pretrained.py --dataset oasis --device cuda:1
    python finetune_pretrained.py --dataset kits19 --device cuda:0 --epochs 30
    python finetune_pretrained.py --dataset mimic_cxr --device cuda:1



6. Train MedViT_base from scratch on MedMNIST datasets.

    python train_from_scratch.py --device cuda:0
    python train_from_scratch.py --device cuda:1 --data_flag pathmnist --epochs 50 --batch_size 32
    python train_from_scratch.py --device cpu --data_flag bloodmnist



7. Train MedViT_base from scratch on MedMNIST datasets.

    cd /home/sagor/academic/BioAI_project/paper_codes

    python train_from_scratch.py --device cuda:0 --data_flag pathmnist --epochs 100 --batch_size 32
    python train_from_scratch.py --device cuda:1 --data_flag octmnist --epochs 100 --batch_size 32


    python train_from_scratch.py --device cuda:0 --data_flag tissuemnist --epochs 100 --batch_size 32
    python train_from_scratch.py --device cuda:1 --data_flag chestmnist --epochs 100 --batch_size 32


    python train_from_scratch.py --device cuda:0 --data_flag pneumoniamnist --epochs 100 --batch_size 16
    python train_from_scratch.py --device cuda:1 --data_flag dermamnist --epochs 100 --batch_size 16
    python train_from_scratch.py --device cuda:2 --data_flag retinamnist --epochs 100 --batch_size 16
    python train_from_scratch.py --device cuda:3 --data_flag breastmnist --epochs 100 --batch_size 16

    python train_from_scratch.py --device cuda:0 --data_flag bloodmnist --epochs 100 --batch_size 16
    python train_from_scratch.py --device cuda:1 --data_flag organamnist --epochs 100 --batch_size 16
    python train_from_scratch.py --device cuda:2 --data_flag organcmnist --epochs 100 --batch_size 16
    python train_from_scratch.py --device cuda:3 --data_flag organsmnist --epochs 100 --batch_size 16




8. Fine-tune pretrained ViT-Base/16 (ImageNet-1K) on real-world medical datasets.

    python vit_finetune_pretrained.py --dataset isic --device cuda:0
    python vit_finetune_pretrained.py --dataset oasis --device cuda:1
    python vit_finetune_pretrained.py --dataset kits19 --device cuda:0 --epochs 30
    python vit_finetune_pretrained.py --dataset mimic_cxr --device cuda:1



