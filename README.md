Oja's Plasticity Rule Overcomes Challenges of Training Neural Networks Under Biological Constraints
======================================

This repository contains a PyTorch implementation of the recurrent neural network (RNN) experiments described in our [paper](https://arxiv.org/abs/2408.08408). We study whether Oja's rule helps an RNN remember a handwritten digit after the image disappears.

We train the same network using backpropagation through time (BPTT) alone and in combination with Oja's rule (BPTT + Oja). In the latter case, Oja's rule applies only to the recurrent weights.

The code for the feedforward network experiments is available in the [Oja-Plasticity-Feedforward repository](https://github.com/NeuralDynamicsAndComputing/Oja-Plasticity-Feedforward).

