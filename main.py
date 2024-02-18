import os
import torch
import datetime
import argparse
import numpy as np

from torch import nn
from random import randrange
from torch.utils.data import DataLoader, RandomSampler

from utils import stats, log
from Dataset import DMTSDataset, DataProcess


class CTRNN(nn.Module):
    def __init__(self, input_size, hidden_size, alph=1., hh_init=None):
        super(CTRNN, self).__init__()

        # -- input layers
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5, stride=2, padding=1, bias=False)
        self.conv2 = nn.Conv2d(6, 12, kernel_size=3, stride=2, padding=1, bias=False)

        self.bn1 = nn.BatchNorm2d(6)
        self.bn2 = nn.BatchNorm2d(12)
        self.mxpl = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()

        # -- recurrent layer
        self.alph = alph
        self.hidden_size = hidden_size
        self.U = nn.Linear(input_size, hidden_size, bias=False)
        self.W = nn.Linear(hidden_size, hidden_size, bias=False)
        self.g = nn.Tanh()  # todo: change to nn.Tanh()
        if hh_init == 'orth':
            nn.init.orthogonal_(self.W.weight.data)

        # -- output layer params
        self.fc1 = nn.Linear(hidden_size, 2, bias=False)

    def recurrence_(self, input, hidden):
        """
            Recurrence function
        """
        # -- pre-activations
        pre_activation = self.U(input) + self.W(hidden)

        # -- eligibility trace
        # fixme: this may not be correct. Should :var: hidden be from
        #  previous sequence or previous iteration at the same sequence?
        return (1 - self.alph) * hidden + self.g(self.alph * pre_activation)

    def recurrence(self, input, hidden):
        """
            Recurrence function
        """
        # -- pre-activations
        pre_activation = self.W(self.g(hidden)) + self.U(input)

        # -- eligibility trace
        # fixme: this may not be correct. Should :var: hidden be from
        #  previous sequence or previous iteration at the same sequence?
        return (1 - self.alph) * hidden + self.alph * pre_activation

    def forward(self, x, hidden=None):

        # -- conv2d layers
        batch_size, seq_len, height, width, channels = x.size()
        x = x.permute(0, 1, 4, 2, 3).view(-1, channels, height, width).float()

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.mxpl(x)

        x = x.reshape(x.size(0), -1)
        x = x.view(batch_size, seq_len, x.size(1))

        # -- recurrent layer
        if hidden is None:
            # -- set h_0
            hidden = torch.zeros(x.size(0), self.hidden_size).to(x.device)

        output = []
        for i in range(x.size(1)):
            hidden = self.recurrence(x[:, i, :], hidden)
            output.append(hidden)
        x = torch.stack(output, 1)

        # -- output layer
        return self.fc1(self.g(x))  # fixme, only return test period outputs? (with one frame delay(?))


class MyModel(nn.Module):
    def __init__(self, input_size, hidden_size, hh_init='orth'):
        super(MyModel, self).__init__()

        # -- input layers
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5, stride=2, padding=1, bias=False)
        self.conv2 = nn.Conv2d(6, 12, kernel_size=3, stride=2, padding=1, bias=False)

        self.bn1 = nn.BatchNorm2d(6)
        self.bn2 = nn.BatchNorm2d(12)
        self.mxpl = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()

        # -- recurrent layer
        self.rnn1 = nn.RNN(input_size=input_size, hidden_size=hidden_size, nonlinearity='tanh', batch_first=True,
                           num_layers=1, bias=False)
        if hh_init == 'orth':
            nn.init.orthogonal_(self.rnn1.weight_hh_l0.data)

        # -- output layer
        self.fc1 = nn.Linear(hidden_size, 2, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):

        # -- input layers
        if True:
            batch_size, seq_len, height, width, channels = x.size()
            x = x.permute(0, 1, 4, 2, 3).view(-1, channels, height, width).float()

            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.conv2(x)
            x = self.bn2(x)
            x = self.relu(x)
            x = self.mxpl(x)

            x = x.reshape(x.size(0), -1)
            x = x.view(batch_size, seq_len, x.size(1))

        else:
            x = x.view(x.size(0), x.size(1), -1).float()

        # -- reccurent layer
        # x = x + torch.normal(mean=0, std=0.01, size=x.size(), device=x.device)
        x, _ = self.rnn1(x)

        # -- output layer
        return self.fc1(x)  # fixme, only return test period outputs? (with one frame delay(?))


class MyLoss(nn.Module):
    def __init__(self, hidden_grid_dim, reg):
        super(MyLoss, self).__init__()

        # -- loss params
        self.loss_task = nn.MSELoss()
        self.reg = reg

        # -- Euclidean distances between neurons
        grid = torch.cartesian_prod(*[torch.arange(hidden_grid_dim[i]).float() for i in range(3)])
        self.dist_mat = torch.cdist(grid, grid, p=2)

    def forward(self, decision, target, W, periods):

        # # -- compute communicability matrix fixme: temp commented out to run the code with mps.
        # W_abs = abs(W)
        # degree_matrix_ = torch.diag(W_abs.sum(dim=1) ** (-0.5))
        # W_norm = torch.matmul(torch.matmul(degree_matrix_, W_abs), degree_matrix_)
        # C = torch.matrix_exp(W_norm).fill_diagonal_(0.)

        # -- compute prediction loss
        loss_weights = {'delay': 1., 'stimulus': 1., 'test': 3.}
        loss = 0.
        idx = 0
        for period in periods:
            loss += loss_weights[period['name']] * self.loss_task(decision[:, idx:idx+period['duration'], :],
                                                                  target[:, idx:idx+period['duration'], :])
            idx += period['duration']

        # -- compute spatially regularized loss
        return loss #+ self.reg * (W_abs * self.dist_mat * C).norm(p=1)


def parse_args():
    """
        Parse input arguments
    """
    desc = "Pytorch implementation."
    parser = argparse.ArgumentParser(description=desc)

    # -- model params
    parser.add_argument('--alph', type=float, default=1.0, help='.')

    # -- data params
    parser.add_argument('--n_seq', type=int, default=3, help='.')

    # -- training params
    parser.add_argument('--batch_size', type=int, default=20, help='.')
    parser.add_argument('--n_batch', type=int, default=20, help='.')
    parser.add_argument('--n_epochs', type=int, default=40, help='.')
    parser.add_argument('--n_test', type=int, default=100, help='.')

    # -- processor params
    parser.add_argument('--gpu_mode', type=int, default=1, help='.')
    parser.add_argument('--seed', type=int, default=0, help='.')

    # -- optimizer params
    parser.add_argument('--reg', type=float, default=0.1, help='.')
    parser.add_argument('--lr', type=float, default=0.005, help='.')

    # -- log params
    parser.add_argument('--test_name', type=str, default='vanilla', help='.')

    args = parser.parse_args()

    # -- create results directory  # todo: take to check_args function
    args.res_dir = f'./results/{args.test_name}/' \
                   f'{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}_{str(randrange(40))}'
    if not os.path.exists(args.res_dir):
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

    return args


def main():

    # -- parse input arguments
    args = parse_args()

    # -- set seed
    torch.manual_seed(args.seed)

    # -- data params
    data_process = DataProcess(args.n_seq, args.batch_size, device=args.device)

    # -- load data
    dataset = DMTSDataset()
    train_sampler = RandomSampler(dataset, replacement=True, num_samples=args.n_seq*args.batch_size*args.n_batch)
    train_loader = DataLoader(dataset, sampler=train_sampler, batch_size=args.n_seq*args.batch_size)
    test_sampler = RandomSampler(dataset, replacement=True, num_samples=args.n_test)
    test_loader = DataLoader(dataset, sampler=test_sampler, batch_size=args.n_test)
    test_trial, test_target = next(iter(test_loader))
    test_trial, test_target = test_trial.to(args.device), test_target.to(dtype=torch.float32, device=args.device)

    # -- model params
    model = CTRNN(input_size=1200, hidden_size=64, alph=args.alph).to(args.device)  # todo: pass data_process to model constructor
    test_duration = next((period['duration'] for period in dataset.periods if period['name'] == 'test'), None)

    # -- optimization params
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    # todo: pass data_process to loss_func constructor
    # todo: pass periods to loss_func constructor
    loss_func = MyLoss(hidden_grid_dim=(5, 5, 4), reg=args.reg)

    # -- store hidden weight connectivity

    # -- train
    model.train()
    for epoch in range(args.n_epochs):
        for i, (trial, target) in enumerate(train_loader):

            # -- decision
            trial, target = data_process(trial, target)  # todo: take to model.forward
            decision = model(trial)

            # -- loss
            decision, target = data_process.reversed(decision, target)  # todo: take to loss_func.forward
            loss = loss_func(decision, target, model.W.weight, dataset.periods)

            # -- update weights
            optim.zero_grad()
            loss.backward()
            optim.step()

            print(f'Epoch: {epoch}, Batch: {i + 1}, Loss: {loss.item():.6f}')

        # -- log
        loss_, acc = stats(model, loss_func, test_trial, test_target, dataset.periods, args.res_dir, epoch)
        print(f'Epoch: {epoch}, Loss: {loss_:.6f}, accuracy: {acc:.6f}')

        # -- store stats
        log([loss_], f'{args.res_dir}/loss.txt')
        log([acc], f'{args.res_dir}/acc.txt')


if __name__ == '__main__':
    main()
