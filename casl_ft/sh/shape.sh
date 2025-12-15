#!/bin/bash


cd ..
dataset="AnomalyShapeNet"
for category in cap0 cap3 helmet3 cup0 bowl4 vase3 headset1 eraser0 vase8 cap4 vase2 vase4 helmet0 bucket1 bottle3 vase0 bottle0 tap1 bowl0 bucket0 vase5 vase1 vase9 ashtray0 bottle1 tap0 phone cup1 vase7 helmet2 cap5 shelf0 bowl5 bowl3 helmet1 bowl1 headset0 bag0 bowl2 jar
do
  CUDA_VISIBLE_DEVICES=4 python train.py --logpath ./log/${dataset}/${category}/ --dataset ${dataset} --category ${category} --checkpoint_name ../casl_pretrain/log/pretrain/000000299.pth --batch_size 16
done