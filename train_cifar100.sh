#!/bin/bash
# Training script for FSDM on CIFAR100 with ViT encoder, FiLM conditioning, MEAN aggregation
# Run this in tmux: tmux new -s fsdm && bash train_cifar100.sh

cd /workspace/few-shot-diffusion-models

CUDA_VISIBLE_DEVICES=0 python3 main.py \
  --data_dir /workspace/few-shot-diffusion-models/data \
  --model vfsddpm \
  --dataset cifar100 \
  --image_size 32 \
  --in_channels 3 \
  --num_channels 64 \
  --context_channels 256 \
  --dropout 0.2 \
  --num_res_blocks 2 \
  --learn_sigma True \
  --diffusion_steps 1000 \
  --noise_schedule linear \
  --lr 1e-4 \
  --batch_size 16 \
  --batch_size_eval 32 \
  --ema_rate 0.995 \
  --patch_size 8 \
  --encoder_mode vit \
  --sample_size 5 \
  --mode_conditioning film \
  --pool mean \
  --mode_context deterministic \
  --log_interval 1000 \
  --save_interval 10000
