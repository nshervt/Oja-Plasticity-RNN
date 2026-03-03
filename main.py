"""
PyTorch implementation of Oja's rule in recurrent neural networks (v1.0)

Author: Navid Shervani-Tabar
Date : March 3, 2026, 10:16:17
"""

import os
import torch
import datetime
import argparse
import numpy as np

from torch import nn
from random import randrange
from torch.utils.data import DataLoader

from utils import stats, log
from Dataset import AdditionDataset, CopyingDataset

from torchvision import datasets, transforms


class MyRNN(nn.Module):
    """
        Recurrent layer.
    """
    def __init__(self, alph, input_size, hidden_size, activation='tanh'):
        """
            Initialize recurrent layer.

        :param alph: (float) Weight on the new pre-activation. The previous
            state has weight 1 - alph.
        :param input_size: (int) Number of input features per time step.
        :param hidden_size: (int) Number of recurrent units.
        :param activation: (str) Activation function ('tanh' or 'relu').
        """
        super(MyRNN, self).__init__()

        # -- recurrent layer
        self.alph = alph
        self.alph_1 = 1. - alph
        self.hidden_size = hidden_size
        self.U = nn.Linear(input_size, hidden_size, bias=False)
        self.W = nn.Linear(hidden_size, hidden_size, bias=False)

        # -- activation function
        if activation == 'relu':
            self.g = nn.ReLU()
        elif activation == 'tanh':
            self.g = nn.Tanh()

    def recurrence(self, inp, hidden):
        """
            Recurrence function.
        """
        # -- pre-activations
        pre_activation = self.W(self.g(hidden)) + inp

        # -- recurrent update
        return self.alph_1 * hidden + self.alph * pre_activation

    def forward(self, x, hidden=None):
        """
            Process input sequence.

        :param x: (torch.Tensor) Inputs of shape (batch, time, input_size).
        :param hidden: (torch.Tensor, optional) Initial state of shape
            (batch, hidden_size). Defaults to zeros.
        :return: torch.Tensor: Hidden pre-activations of shape
            (batch, time, hidden_size).
        """
        # -- initialize hidden state h_0
        if hidden is None:
            hidden = torch.zeros(x.size(0), self.hidden_size, device=x.device)

        # -- process input sequence
        x = self.U(x)
        output = []
        for i in range(x.size(1)):
            hidden = self.recurrence(x[:, i, :], hidden)
            output.append(hidden)

        return torch.stack(output, 1)


class MyModel(nn.Module):
    """
        Recurrent network model.
    """
    def __init__(self, input_dim, hidden_size, output_dim, rnn_activation):
        """
            Initialize RNN model.

        :param input_dim: (int) Number of input features per time step.
        :param hidden_size: (int) Number of recurrent units.
        :param output_dim: (int) Number of output units.
        :param rnn_activation: (str) Recurrent activation ('tanh' or 'relu').
        """
        super(MyModel, self).__init__()
        self.hidden_size = hidden_size

        # -- recurrent layer
        self.rnn1 = MyRNN(1., input_dim, hidden_size, activation=rnn_activation)

        # -- output layer params
        self.fc1 = nn.Linear(hidden_size, output_dim)

    def forward(self, x, hidden=None, return_hidden=False):
        """
            Compute final prediction.

        :param x: (torch.Tensor) Inputs of shape (batch, time, input_dim).
        :param hidden: (torch.Tensor, optional) Initial state of shape
            (batch, hidden_size). Defaults to zeros.
        :param return_hidden: (bool) Include the full hidden state sequence.
        :return: Predictions of shape (batch, output_dim), optionally paired
            with hidden pre-activations of shape (batch, time, hidden_size).
        """
        # -- recurrent layer
        x = self.rnn1(x, hidden=hidden)

        # -- output layer
        if return_hidden:
            return self.fc1(self.rnn1.g(x[:, -1, :])), x
        else:
            return self.fc1(self.rnn1.g(x[:, -1, :]))


def parse_args():
    """
        Parse input arguments
    """
    desc = "PyTorch implementation."
    parser = argparse.ArgumentParser(description=desc)

    # -- model params
    parser.add_argument('--alph', type=float, default=0.2, help='.')
    parser.add_argument('--hh_dim', type=int, default=100, help='.')
    parser.add_argument('--rnn_activation', type=str, default='tanh', help='.')

    # -- data params
    parser.add_argument('--T', type=int, default=20, help='Sequence length.')
    parser.add_argument('--T0', type=int, default=5, help='Delay onset.')
    parser.add_argument('--fps', type=int, default=300, help='.')

    # -- training params
    parser.add_argument('--batch_size', type=int, default=1, help='.')
    parser.add_argument('--n_epochs', type=int, default=1, help='.')
    parser.add_argument('--n_test', type=int, default=100, help='.')
    parser.add_argument('--n_train', type=int, default=10000, help='.')
    parser.add_argument('--task', type=str, default='mnist', help='.')
    parser.add_argument('--oja_mode', type=int, default=1, help='.')

    # -- processor params
    parser.add_argument('--gpu_mode', type=int, default=1, help='.')
    parser.add_argument('--seed', type=int, default=0, help='.')

    # -- optimizer params
    parser.add_argument('--reg', type=float, default=0.001, help='.')
    parser.add_argument('--lr', type=float, default=0.3, help='.')

    # -- log params
    parser.add_argument('--res', type=str, default='results', help='Result directory.')
    parser.add_argument('--test_name', type=str, default='./test_mnist', help='.')
    parser.add_argument('--store_Whh', type=int, default=0, help='.')
    parser.add_argument('--hidden_stats', type=int, default=0, help='.')

    args = parser.parse_args()

    # -- storage settings
    s_dir = os.getcwd()
    args.res_dir = os.path.join(s_dir, args.res, args.test_name,
                                datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S_') + str(randrange(40)))
    os.makedirs(args.res_dir)

    # -- processor settings
    if bool(args.gpu_mode) and torch.backends.mps.is_available():
        args.device = torch.device('mps')
    elif bool(args.gpu_mode) and torch.cuda.is_available():
        args.device = torch.device('cuda')
    else:
        args.device = torch.device('cpu')

    # -- store settings
    with open(args.res_dir + '/args.txt', 'w') as fp:
        for item in vars(args).items():
            fp.write("{} : {}\n".format(item[0], item[1]))
    args.store_Whh = bool(args.store_Whh)
    args.hidden_stats = bool(args.hidden_stats)

    return args


def main():
    """
        Train and evaluate.

    Load the dataset, initialize the RNN, train the model, and log evaluation
    metrics.
    """
    # -- parse input arguments
    args = parse_args()

    # -- set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # -- load data
    if args.task == 'mnist':
        train_dataset = datasets.MNIST('./data/MNIST', train=True, transform=transforms.ToTensor(), download=True)
        test_dataset = datasets.MNIST('./data/MNIST', train=False, transform=transforms.ToTensor(), download=True)
        train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
        test_loader = DataLoader(dataset=test_dataset, batch_size=args.n_test, shuffle=True)
        test_sequence, test_target = next(iter(test_loader))
        test_sequence, test_target = test_sequence.to(args.device), test_target.to(args.device)
        test_sequence = test_sequence.reshape(-1, 1, 28 * 28).expand(-1, args.T, -1).clone()
        test_sequence[:, args.T0:, :] = 0
        loss_func = nn.CrossEntropyLoss()
        output_dim = 10
    if args.task == 'adding':
        train_dataset = AdditionDataset(N=args.n_train, T=args.T, device=args.device)
        test_dataset = AdditionDataset(N=args.n_test, T=args.T, device=args.device)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
        test_loader = DataLoader(test_dataset, batch_size=args.n_test, shuffle=True)
        test_sequence, test_target = next(iter(test_loader))
        test_sequence, test_target = test_sequence.to(args.device), test_target.to(args.device)
        loss_func = torch.nn.MSELoss()
        output_dim = 1
        # print('Baseline loss is: {:.6f}'.format(
        #     loss_func(torch.ones(self.Test_dataset[:][1].shape), self.Test_dataset[:][1])))
    elif args.task == 'seqMNIST':
        train_dataset = datasets.MNIST('./data/MNIST', train=True, transform=transforms.ToTensor(), download=False)
        test_dataset = datasets.MNIST('./data/MNIST', train=False, transform=transforms.ToTensor(), download=False)
        train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
        test_loader = DataLoader(dataset=test_dataset, batch_size=args.n_test, shuffle=True)
        test_sequence, test_target = next(iter(test_loader))
        test_sequence, test_target = test_sequence.to(args.device), test_target.to(args.device)
        test_sequence = test_sequence.reshape(-1, 28 * 28, 1)
        loss_func = torch.nn.CrossEntropyLoss()
        output_dim = 10
    elif args.task == 'copying':

        # fixme: still needs some revision of categories and loss (8 class?)
        train_dataset = CopyingDataset(N=args.n_train, T=args.T, device=args.device)
        test_dataset = CopyingDataset(N=args.n_test, T=args.T, device=args.device)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(dataset=test_dataset, batch_size=args.n_test, shuffle=True)
        test_sequence, test_target = next(iter(test_loader))
        test_sequence, test_target = test_sequence.to(args.device), test_target.to(args.device)

        loss_func = torch.nn.CrossEntropyLoss()

    # -- model params
    model = MyModel(input_dim=test_sequence.size(2), hidden_size=args.hh_dim, output_dim=output_dim,
                    rnn_activation=args.rnn_activation).to(args.device)

    # -- optimization params
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    # -- store hidden weight connectivity
    if args.store_Whh:
        np.save(f'{args.res_dir}/hh_weights_00000.npy', model.rnn1.W.weight.cpu().detach().numpy())

    # -- train
    for epoch in range(args.n_epochs):
        model.train()
        for i, (sequence, target) in enumerate(train_loader):

            # -- preprocess data
            target = target.to(args.device)
            if args.task == 'mnist':
                sequence = sequence.reshape(-1, 1, 28 * 28).expand(-1, args.T, -1).clone().to(args.device)
                sequence[:, args.T0:, :] = 0
            elif args.task == 'seqMNIST':
                sequence = sequence.reshape(-1, 28 * 28, 1).to(args.device)

            # -- forward pass
            prediction, hidden = model(sequence, return_hidden=True)

            # -- loss
            loss = loss_func(prediction, target)

            # -- update weights
            optim.zero_grad()
            loss.backward()

            # -- implement Oja's term
            if args.reg > 0:

                for j in range(hidden.size(1) - 1):
                    if args.oja_mode == 1:
                        # -- y = torch.matmul(model.rnn1.g(hidden[:, j, :]), model.rnn1.W.weight)
                        y = torch.matmul(model.rnn1.g(hidden[:, j, :]), model.rnn1.W.weight)
                        model.rnn1.W.weight.data += args.reg * (torch.matmul(y.T, hidden[:, j, :]) -
                                torch.matmul(torch.matmul(y.T, y), model.rnn1.W.weight.data))
                    elif args.oja_mode == 2:
                        # -- y = hidden[:, j+1, :]
                        model.rnn1.W.weight.data += args.reg * (torch.matmul(hidden[:, j+1, :].T, hidden[:, j, :]) -
                                torch.matmul(torch.matmul(hidden[:, j+1, :].T, hidden[:, j+1, :]),
                                    model.rnn1.W.weight.data))

            optim.step()

            # -- evaluate
            model.eval()
            loss_, acc = stats(model, loss_func, test_sequence, test_target, args.res_dir, args.hidden_stats)

            # -- log
            if (i + 1) % 100 == 0:
                print(f'Iteration: {i + 1}, Loss: {loss_:.6f}, accuracy: {acc:.6f}')

            # -- store stats
            log([loss_], f'{args.res_dir}/loss.txt')
            log([acc], f'{args.res_dir}/acc.txt')
            if args.store_Whh and (i + 1) % 100 == 0:
                np.save(f'{args.res_dir}/hh_weights_{i + 1:05}.npy', model.rnn1.W.weight.cpu().detach().numpy())

            # -- store the trained model
            if i + 1 == args.n_train:
                torch.save(model.state_dict(), f'{args.res_dir}/model.pth')
                break


if __name__ == '__main__':
    main()

