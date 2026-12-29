Oja's Plasticity Rule Overcomes Challenges of Training Neural Networks Under Biological Constraints
======================================

![Python](https://img.shields.io/badge/Python-3.9.18-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2.0-EE4C2C?logo=pytorch&logoColor=white)
[![License](https://img.shields.io/badge/License-CC%20BY%204.0-blue)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2408.08408-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2408.08408)

This repository contains a PyTorch implementation of the recurrent neural network (RNN) experiments described in our [paper](https://arxiv.org/abs/2408.08408). We study whether Oja's rule helps an RNN remember a handwritten digit after the image disappears.

We train the same network using backpropagation through time (BPTT) alone and in combination with Oja's rule (BPTT + Oja). In the latter case, Oja's rule applies only to the recurrent weights.

The code for the feedforward network experiments is available in the [Oja-Plasticity-Feedforward repository](https://github.com/NeuralDynamicsAndComputing/Oja-Plasticity-Feedforward).

## Getting Started

### Dependencies

The following packages and their respective versions were used during the development of this implementation.

* Python (3.9.18)
* PyTorch (2.2.0)
* TorchVision (0.17.0)
* NumPy (1.26.3)

### Data

On the first run, `main.py` downloads MNIST to `data/MNIST/`. On each trial, the network receives one 28 × 28 image for `T0` time steps. The input is zero for the remaining `T - T0` steps. The network predicts the digit at the final time step.

## Run

Run the following commands from the repository root. Both examples train a 64-unit RNN on one image at a time for 18,000 updates. Each trial lasts 50 time steps, with 5 steps of image presentation followed by 45 steps of delay.

**BPTT**

```bash
python3 main.py --task mnist --hh_dim 64 --T 50 --T0 5 \
    --batch_size 1 --n_train 18000 --lr 3e-4 --reg 0 \
    --seed 1 --gpu_mode 0 --store_Whh 1 --test_name bptt
```

**BPTT + Oja**

```bash
python3 main.py --task mnist --hh_dim 64 --T 50 --T0 5 \
    --batch_size 1 --n_train 18000 --lr 1.5e-4 --reg 5e-4 --oja_mode 1 \
    --seed 1 --gpu_mode 0 --store_Whh 1 --test_name bptt_oja
```

The following arguments control the delayed MNIST task.

```text
  --task            Learning task (default: mnist)
  --hh_dim          Number of recurrent units (default: 100)
  --rnn_activation  Recurrent activation, tanh or relu (default: tanh)
  --T               Total time steps per trial (default: 20)
  --T0              Time steps with the image visible (default: 5)
  --batch_size      Training samples per update (default: 1)
  --n_train         Training updates per epoch (default: 10000)
  --n_epochs        Number of training epochs (default: 1)
  --n_test          Samples in the fixed test batch (default: 100)
  --lr              Adam learning rate (default: 0.3)
  --reg             Oja coefficient, zero for BPTT alone (default: 0.001)
  --oja_mode        Oja update variant (default: 1)
  --seed            Random seed (default: 0)
  --gpu_mode        Use an available GPU (1) or the CPU (0) (default: 1)
  --res             Root directory for results (default: results)
  --test_name       Subdirectory for the run (default: ./test_mnist)
  --store_Whh       Save recurrent weights (default: 0)
  --hidden_stats    Log hidden state norms and distances (default: 0)
```

The examples save each run in a separate directory under `results/bptt/` or `results/bptt_oja/`.

* `args.txt` records the run settings.
* `loss.txt` and `acc.txt` record loss and accuracy on the same test batch after each update.
* `model.pth` contains the trained model weights.
* With `--store_Whh 1`, the script saves the initial recurrent weights in `hh_weights_00000.npy` and a new snapshot every 100 updates.

## Citation

If you use this code in your research, please cite our [preprint](https://arxiv.org/abs/2408.08408).

```bibtex
@article{shervani2024oja,
  title   = {{Oja's} plasticity rule overcomes several challenges of training neural networks under biological constraints},
  author  = {Navid Shervani-Tabar and Marzieh Alireza Mirhoseini and Robert Rosenbaum},
  journal = {arXiv preprint arXiv:2408.08408},
  year    = {2024}
}
```

## Questions

For questions about the paper or the code, please [open an issue](https://github.com/nshervt/Oja-Plasticity-RNN/issues).
