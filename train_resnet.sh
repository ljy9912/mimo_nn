#!/bin/bash

# Run ResNet-18 CIFAR-10 experiments across 3 seeds
# angle_tan=0.84 corresponds to initial half-apex angle ~40 deg (tan(40 deg) ≈ 0.84)
for act_fun in "ReLU" "PReLU" "LeakyReLU" "soc_2dim_leaky" "soc" "soc_2dim"; do
    for angle_tan in "0.84"; do
        for seed in {1..3}; do
            work_dir="./work_dirs/resnet18_${act_fun}_angle_tan_${angle_tan}_seed_${seed}"
            command="python main_resnet.py --work_dir \"${work_dir}\" --seed ${seed} --act_fun \"${act_fun}\" --angle_tan ${angle_tan}"
            echo "Executing: ${command}"
            eval ${command}
        done
    done
done
