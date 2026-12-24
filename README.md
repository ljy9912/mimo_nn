# Code for MIMO Activation Function (GeMU)

Code for the GeMU (second-order cone projection) activation module, multivariate function fitting (FNN), and ResNet on CIFAR-10 experiments from the paper **"From ReLU to GeMU: Activation functions in the lens of cone projection"** (arXiv:2309.17194).

## Requirements
The code is written in Python, and users can install the required packages via `requirements.txt`:
```bash
pip install -r requirements.txt
```

## Running Experiments
### Multivariate Function Fitting via FNN
The main code is in `main_multivariate_function.py`.
For the experiments in the paper, you can run:
```bash
./train_multivariate_function.sh
```

For a single training process, first generate the dataset by running:
```bash
python data_generation.py --work_dir "./work_dirs" --fun "soc_2dim" --seed 0
```
The parameters and the corresponding options are:
- `work_dir`: Directory where the generated dataset is saved. For example, if `work_dir` is `"./work_dirs"`, the dataset is stored under `"./work_dirs/data/xxx.pt"`.
- `fun`: Target function to be approximated. Options: `ReLU`, `LeakyReLU`, `soc_2dim` (projection onto the 2-dimensional cone with half-apex angle $\pi/3$).
- `seed`: Random seed for the experiment.

Then run the training script:
```bash
python main_multivariate_function.py --work_dir "./work_dirs" --act_fun "ReLU" --Dataset "soc_2dim" --seed 0
```
The parameters and the corresponding options are:
- `work_dir`: Directory to read the dataset and store results. Make sure the dataset exists under `"{work_dir}/data/xxx.pt"`.
- `act_fun`: Activation function used by the FNN. Options: `ReLU`, `LeakyReLU`, `PReLU`, `soc_2dim` (learnable projection onto the 2-dimensional cone, initialized with $\tan(50^\circ) \approx 1.19$).
- `Dataset`: Target function dataset (`ReLU`, `LeakyReLU`, `soc_2dim`).

### ResNet on CIFAR-10
The main code is in `main_resnet.py`.
For the experiments in the paper, you can run:
```bash
./train_resnet.sh
```

For a single training process, run:
```bash
# For cone projection (initial half-apex angle ~40 deg, tan(40 deg) ≈ 0.84)
python main_resnet.py --work_dir "./work_dirs" --act_fun "soc_2dim" --angle_tan 0.84 --seed 0
# For other activation functions
python main_resnet.py --work_dir "./work_dirs" --act_fun "ReLU" --seed 0
```
The parameters and the corresponding options are:
- `work_dir`: Directory to store checkpoints, metrics, and TensorBoard logs.
- `act_fun`: Activation function used by ResNet-18. Options: `ReLU`, `LeakyReLU`, `PReLU`, `soc_2dim` (2-dimensional cone projection along channels), `soc_2dim_leaky` (leaky 2-dimensional cone projection along channels), `soc` (3-dimensional cone projection along channels).
- `angle_tan`: Initial tangent value of the cone's half-apex angle (default `0.84`, corresponding to $\tan(40^\circ) \approx 0.84$). Only used for `soc_2dim`, `soc_2dim_leaky`, and `soc`.

## Acknowledgements
The ResNet implementation on CIFAR-10 is adapted from [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar).

