#!/bin/bash

cd ..

dataset="Real3D"
output_file="real_auc_results.csv"

echo "mean_auc_roc,airplane,candybar,car,chicken,diamond,duck,fish,gemstone,seahorse,shell,starfish,toffees" > "$output_file"

# 类别列表
categories=(airplane candybar car chicken diamond duck fish gemstone seahorse shell starfish toffees)

echo "==== Evaluating ===="

auc_list=()
csv_line=""  # 初始化当前行

for category in "${categories[@]}"
do
  echo "  Evaluating $category..."

  auc_roc=$(CUDA_VISIBLE_DEVICES=0 python eval.py \
    --logpath ./checkpoints/${dataset}/${category}/ \
    --dataset ${dataset} \
    --category ${category} \
    --gpu_id 0 \
    --checkpoint_name checkpoint_best.pth | tail -n 1)

  echo "    $category AUC-ROC: $auc_roc"
  auc_list+=("$auc_roc")
  
  csv_line+=",$auc_roc"
done

mean=$(printf "%s\n" "${auc_list[@]}" | awk '{sum+=$1} END {printf "%.6f", sum/NR}')

csv_line="${mean}${csv_line}" 
echo "$csv_line" >> "$output_file"