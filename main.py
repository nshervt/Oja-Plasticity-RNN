import os
import torch
import datetime
import argparse
import numpy as np

from torch import nn
from random import randrange
from torch.utils.data import DataLoader, RandomSampler, Subset

from utils import stats, log, accuracy
from Dataset import DMTSDataset, DataProcess


class MyRNN(nn.Module):
    def __init__(self, alph, input_size, hidden_size, hh_init=None, activation='tanh'):
        super(MyRNN, self).__init__()

        # -- recurrent layer
        self.alph = alph
        self.alph_1 = 1. - alph
        self.hidden_size = hidden_size
        self.U = nn.Linear(input_size, hidden_size, bias=False)
        self.W = nn.Linear(hidden_size, hidden_size, bias=False)
        if activation == 'relu':
            self.g = nn.ReLU()
        elif activation == 'tanh':
            self.g = nn.Tanh() 

        if hh_init == 'orth':
            nn.init.orthogonal_(self.W.weight.data)

    def recurrence(self, inp, hidden):
        """
            Recurrence function
        """
        # -- pre-activations
        pre_activation = self.W(self.g(hidden)) + inp

        # -- eligibility trace
        return self.alph_1 * hidden + self.alph * pre_activation

    def forward(self, x, hidden=None):
        if hidden is None:
            # -- set h_0
            hidden = torch.zeros(x.size(0), self.hidden_size, device=x.device)

        x = self.U(x)
        output = []
        for i in range(x.size(1)):
            hidden = self.recurrence(x[:, i, :], hidden)
            output.append(hidden)

        return torch.stack(output, 1)


class MyModel(nn.Module):
    def __init__(self, input_size, hidden_size, alph=1., hh_init=None, rnn_activation='tanh'):
        super(MyModel, self).__init__()

        # -- input layers
        self.conv1 = nn.Conv2d(3, 4, kernel_size=5, stride=2, padding=1, bias=False)
        self.conv2 = nn.Conv2d(4, 5, kernel_size=3, stride=2, padding=1, bias=False)

        self.bn1 = nn.BatchNorm2d(4)
        self.bn2 = nn.BatchNorm2d(5)
        self.mxpl = nn.MaxPool2d(kernel_size=3, stride=3)
        self.relu = nn.ReLU()

        # -- recurrent layer
        self.rnn = MyRNN(alph, input_size, hidden_size, hh_init, rnn_activation)
        # self.rnn = torch.compile(self.rnn)

        # -- output layer params
        self.fc1 = nn.Linear(hidden_size, 2, bias=False)

    def forward(self, x, hidden=None, return_hidden=False):

        # -- conv2d layers
        batch_size, seq_len, channels, height, width = x.size()
        x = x.view(-1, channels, height, width)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.mxpl(x)

        # -- recurrent layer
        x = x.reshape(x.size(0), -1)
        x = x.view(batch_size, seq_len, x.size(1))
        x = self.rnn(x, hidden)

        # -- output layer
        if return_hidden:
            return self.fc1(self.rnn.g(x)), x
        else:
            return self.fc1(self.rnn.g(x))


class MyLoss(nn.Module):
    def __init__(self, hidden_grid_dim, reg, device):
        super(MyLoss, self).__init__()

        # -- loss params
        self.loss_task = nn.MSELoss()
        self.reg = reg

        # -- Euclidean distances between neurons
        grid = torch.cartesian_prod(*[torch.arange(hidden_grid_dim[i], device=device).float()
                                      for i in range(len(hidden_grid_dim))])
        self.dist_mat = torch.cdist(grid, grid, p=2)

    def forward(self, decision, target, W, periods):

        # -- compute communicability matrix fixme: temp commented out to run the code with mps.
        W_abs = abs(W)
        degree_matrix_ = torch.diag(W_abs.sum(dim=1) ** (-0.5))
        W_norm = torch.matmul(torch.matmul(degree_matrix_, W_abs), degree_matrix_)
        C = torch.matrix_exp(W_norm).fill_diagonal_(0.)

        # -- compute prediction loss
        loss_weights = {'fixation': 1., 'delay': 1., 'stimulus': 1., 'test': 3.}
        loss = 0.
        idx = 0
        for period in periods:
            loss += loss_weights[period['name']] * self.loss_task(decision[:, idx:idx+period['duration'], :],
                                                                  target[:, idx:idx+period['duration'], :])
            idx += period['duration']

        # -- compute spatially regularized loss
        return loss + self.reg * (W_abs * self.dist_mat * C).norm(p=1)


def parse_args():
    """
        Parse input arguments
    """
    desc = "Pytorch implementation."
    parser = argparse.ArgumentParser(description=desc)

    # -- model params
    parser.add_argument('--alph', type=float, default=0.2, help='.')
    parser.add_argument('--hh_dim', type=int, default=64, help='.')
    parser.add_argument('--rnn_activation', type=str, default='tanh', help='.')

    # -- data params
    parser.add_argument('--n_seq', type=int, default=1, help='.')
    parser.add_argument('--fps', type=int, default=300, help='.')

    # -- training params
    parser.add_argument('--batch_size', type=int, default=7, help='.')
    parser.add_argument('--n_batch', type=int, default=12, help='.')
    parser.add_argument('--n_epochs', type=int, default=10000, help='.')
    parser.add_argument('--n_test', type=int, default=100, help='.')

    # -- processor params
    parser.add_argument('--gpu_mode', type=int, default=1, help='.')
    parser.add_argument('--seed', type=int, default=0, help='.')

    # -- optimizer params
    parser.add_argument('--reg', type=float, default=0.1, help='.')
    parser.add_argument('--lr', type=float, default=0.00003, help='.')

    # -- log params
    parser.add_argument('--test_name', type=str, default='', help='.')
    parser.add_argument('--store_Whh', type=int, default=1, help='.')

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
    args.store_Whh = bool(args.store_Whh)

    return args


def main():

    # -- parse input arguments
    args = parse_args()

    # -- set seed
    torch.manual_seed(args.seed)

    # -- data params
    data_process = DataProcess(args.n_seq, args.batch_size, device=args.device)
    t_delays = [1., 1.41, 2., 2.83, 4.]

    # -- model params
    model = MyModel(input_size=180, hidden_size=args.hh_dim, alph=args.alph, hh_init='orth', 
                    rnn_activation=args.rnn_activation).to(args.device)

    # -- optimization params
    hidden_width = int(np.sqrt(args.hh_dim))
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_func = MyLoss(hidden_grid_dim=(hidden_width, hidden_width), reg=args.reg, device=args.device)

    # -- store hidden weight connectivity
    if args.store_Whh:
        np.save(f'{args.res_dir}/hh_weights_00000.npy', model.rnn.W.weight.cpu().detach().numpy())

    # -- train
    for epoch in range(args.n_epochs):

        for i_delay, delay in enumerate(t_delays):

            # print(f'Training for delay : {delay * 1000}ms . . . ')

            # -- load data
            dataset = DMTSDataset(fps=args.fps, distract=True, t_delay=delay, t_distract=0.25)
            train_sampler = RandomSampler(dataset, replacement=True, num_samples=args.n_seq*args.batch_size*args.n_batch)
            train_loader = DataLoader(dataset, sampler=train_sampler, batch_size=args.n_seq*args.batch_size, pin_memory=True)
            test_sampler = RandomSampler(dataset, replacement=True, num_samples=args.n_test)
            test_loader = DataLoader(dataset, sampler=test_sampler, batch_size=args.n_test, pin_memory=True)
            test_trial, test_target = next(iter(test_loader))
            test_trial, test_target = test_trial.to(args.device), test_target.to(args.device)

            # idx = i_epoch * args.n_epochs + epoch + 1
            model.train()
            for i, (trial, target) in enumerate(train_loader):

                # -- decision
                trial, target = data_process(trial, target)  # todo: take to model.forward
                decision = model(trial)

                # -- loss
                decision, target = data_process.reversed(decision, target)  # todo: take to loss_func.forward
                loss = loss_func(decision, target, model.rnn.W.weight, dataset.periods)

                # -- update weights
                optim.zero_grad()
                loss.backward()
                optim.step()

            # -- log
            if (epoch + 1) % 2 == 0:
                model.eval()
                loss_, acc = stats(model, loss_func, test_trial, test_target, args.res_dir, dataset.periods, epoch + 1)
                print(f'Epoch: {epoch + 1}, Loss: {loss_:.6f}, accuracy: {acc:.6f}')

                # -- store stats
                log([loss_], f'{args.res_dir}/loss.txt')
                log([acc], f'{args.res_dir}/acc.txt')
                if args.store_Whh:
                    np.save(f'{args.res_dir}/hh_weights_{epoch + 1:05}.npy', model.rnn.W.weight.cpu().detach().numpy())

    # -- store the trained model
    torch.save(model.state_dict(), f'{args.res_dir}/model.pth')

    # -- store hidden state
    model.eval()
    for i_epoch, delay in enumerate(t_delays):

        # -- load task conditions  # fixme: get task conditions from dataset?
        dataset = DMTSDataset(fps=args.fps, distract=True, t_delay=delay, t_distract=0.25)
        task_conditions = DataLoader(Subset(dataset, [i * 14 for i in range(8)]), batch_size=1)

        # -- evaluate model
        for i, (trial, target) in enumerate(task_conditions):
            with torch.no_grad():
                decision, hidden_state = model(trial.to(args.device), return_hidden=True)
            acc = accuracy(decision[:, -1, :].cpu(), target[:, -1, :].cpu(), args.res_dir, f'sample_{i}')
            print(f'Accuracy: {acc:.6f}')

            # -- store hidden state
            np.save(f'{args.res_dir}/hidden_state_delay_{int(delay * 1000)}ms_{i}.npy',
                    hidden_state.squeeze(0).detach().cpu().numpy())
            np.save(f'{args.res_dir}/hidden_state_g_delay_{int(delay * 1000)}ms_{i}.npy',
                    model.rnn.g(hidden_state).squeeze(0).detach().cpu().numpy())


if __name__ == '__main__':
    main()
