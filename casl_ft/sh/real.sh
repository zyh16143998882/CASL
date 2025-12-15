#!/bin/bash


cd ..
dataset="Real3D"
for category in airplane candybar car chicken diamond duck fish gemstone seahorse shell starfish toffees
do
  CUDA_VISIBLE_DEVICES=4 python train.py --logpath ./log/${dataset}/${category}/ --dataset ${dataset} --category ${category} --batch_size 8 --checkpoint_name ../casl_pretrain/log/pretrain/000000299.pth
done