import os
import torch
import datetime
import numpy as np

from torch import nn
from random import randrange
from torch.utils.data import DataLoader, RandomSampler

from utils import stats, log
from Dataset import DMTSDataset, DataProcess


class MyModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(MyModel, self).__init__()
        # self.gaussian_noise = nn.GaussianNoise(0.05)  # find pytorch equivalent of this.
        self.rnn1 = nn.RNN(input_size=25600, hidden_size=hidden_size, nonlinearity='relu', batch_first=True)
        # todo: try adding orth initializer to RNN layer later. Doesn't seem to have it natively in pytorch.

        self.fc1 = nn.Linear(100, 2)

        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.relu = nn.ReLU()
        self.mxpl = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(16)

    def forward(self, x):

        # x = self.gaussian_noise(x)
        # todo: why noise is necessary?
        #  + torch.normal(mean=0, std=self.noise*torch.ones(self.hidden_size)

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
            x = x.view(batch_size, seq_len, x.size(1))  # todo: check if this is correct

        else:
            x = x.view(x.size(0), x.size(1), -1).float()

        x, _ = self.rnn1(x)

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

    def forward(self, logits, label, W, periods):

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
            loss += loss_weights[period['name']] * self.loss_task(logits[:, idx:idx+period['duration'], :],
                                                                  label[:, idx:idx+period['duration'], :])
            idx += period['duration']

        # -- compute spatially regularized loss
        return loss #+ self.reg * (W_abs * self.dist_mat * C).norm(p=1)


def main():

    # -- set seed
    torch.manual_seed(0)  # todo: pass seed # as arg

    # -- log params
    test_dir = 'vanilla'  # 'vanilla', 'se'
    res_dir = f'./results/{test_dir}/{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}_{str(randrange(40))}'

    # -- processor params
    gpu_mode = False  # todo: pass as arg
    if gpu_mode and torch.backends.mps.is_available():
        device = torch.device('mps')
    elif gpu_mode and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    # -- create results directory  # todo: take to check_args function
    if not os.path.exists(res_dir):
        os.makedirs(res_dir)

    # -- data params
    n_seq = 10  # todo: pass as arg
    batch_size = 10  # todo: pass as arg
    n_batch = 100  # todo: pass as arg
    n_test = 100  # todo: pass as arg
    data_process = DataProcess(n_seq, batch_size, device=device)

    # -- load data
    dataset = DMTSDataset()
    train_sampler = RandomSampler(dataset, replacement=True, num_samples=n_seq*batch_size*n_batch)
    train_loader = DataLoader(dataset, sampler=train_sampler, batch_size=n_seq*batch_size)
    test_sampler = RandomSampler(dataset, replacement=True, num_samples=n_test)
    test_loader = DataLoader(dataset, sampler=test_sampler, batch_size=n_test)
    test_trial, test_label = next(iter(test_loader))
    test_trial, test_label = test_trial.to(device), test_label.to(dtype=torch.float32, device=device)

    # -- model params
    model = MyModel(input_size=19200, hidden_size=100).to(device)  # todo: pass data_process to model constructor
    test_duration = next((period['duration'] for period in dataset.periods if period['name'] == 'test'), None)

    # -- optimization params
    reg = 0.1  # todo: pass as arg
    lr = 0.001  # todo: pass as arg
    n_epochs = 20  # todo: pass as arg
    optim = torch.optim.Adam(model.parameters(), lr=lr)

    # todo: pass data_process to loss_func constructor
    # todo: pass periods to loss_func constructor
    loss_func = MyLoss(hidden_grid_dim=(5, 5, 4), reg=reg)

    # -- store hidden weight connectivity
    np.save(f'{res_dir}/hh_weights_0.npy', model.rnn1.weight_hh_l0.cpu().detach().numpy())

    # -- train
    model.train()
    for epoch in range(n_epochs):
        for i, (trial, label) in enumerate(train_loader):

            # -- decision
            trial, label = data_process(trial, label)  # todo: take to model.forward
            decision = model(trial)

            # -- loss
            decision, label = data_process.reversed(decision, label)  # todo: take to loss_func.forward
            loss = loss_func(decision, label, model.rnn1.weight_hh_l0, dataset.periods)

            # -- update weights
            optim.zero_grad()
            loss.backward()
            optim.step()

            print(f'Epoch: {epoch}, Batch: {i + 1}, Loss: {loss.item():.6f}')

        # -- log
        loss_, acc = stats(model, loss_func, test_trial, test_label, dataset.periods, res_dir, epoch)
        print(f'Epoch: {epoch}, Loss: {loss_:.6f}, accuracy: {acc:.6f}')

        # -- store stats
        log([loss_], f'{res_dir}/loss.txt')
        log([acc], f'{res_dir}/acc.txt')
        np.save(f'{res_dir}/hh_weights_{epoch+1}.npy', model.rnn1.weight_hh_l0.cpu().detach().numpy())


if __name__ == '__main__':
    main()
