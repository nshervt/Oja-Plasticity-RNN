Oja's Plasticity Rule Overcomes Challenges of Training Neural Networks Under Biological Constraints
======================================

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
