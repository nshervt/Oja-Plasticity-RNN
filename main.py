import torch

from torch import nn
from torch.utils.data import DataLoader

from Dataset import MazeDataset
from utils import accuracy, stats


class MyModel(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(MyModel, self).__init__()
        # self.gaussian_noise = nn.GaussianNoise(0.05)  # find pytorch equivalent of this.
        self.rnn1 = nn.RNN(input_size=input_size, hidden_size=hidden_size, nonlinearity='relu', batch_first=True,
                                 bidirectional=False)
        # todo: try adding orth initializer to RNN layer later. Doesn't seem to have it natively in pytorch.

        self.fc1 = nn.Linear(100, 4)

    def forward(self, x):
        # x = self.gaussian_noise(x)  # todo: why noise is necessary?
        x, _ = self.rnn1(x)

        return self.fc1(x[:, -1, :])


class MyLoss(nn.Module):
    def __init__(self, hidden_grid_dim):
        super(MyLoss, self).__init__()

        self.reg = 0.1  # todo: pass as arg

        # -- performance loss
        self.loss_task = nn.CrossEntropyLoss()

        # -- 3D grid of neurons
        grid = torch.cartesian_prod(*[torch.arange(hidden_grid_dim[i]).float() for i in range(3)])

        # -- Euclidean distances between neurons
        self.dist_mat = torch.cdist(grid, grid, p=2)

    def forward(self, logits, label, W):

        # -- compute communicability matrix
        W_abs = abs(W)
        degree_matrix_ = torch.diag(W_abs.sum(dim=1) ** (-0.5))
        W_norm = torch.matmul(torch.matmul(degree_matrix_, W_abs), degree_matrix_)
        C = torch.matrix_exp(W_norm).fill_diagonal_(0.)

        return self.loss_task(logits, label) + self.reg * (W_abs * self.dist_mat * C).norm(p=1)


def main():

    # -- set seed
    torch.manual_seed(0)

    # -- load data
    train_dataset = MazeDataset(n_data=5120, train=True)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_dataset = MazeDataset(n_data=200, train=False)
    # test_loader = DataLoader(test_dataset, batch_size=200, shuffle=True)
    test_trial, test_label = test_dataset[:]

    # -- model params
    model = MyModel(input_size=8, hidden_size=100)
    # todo: weight init: orth

    # -- optimization params
    optim = torch.optim.Adam(model.parameters(), lr=0.001)  # todo: check lr in the paper
    loss_func = MyLoss(hidden_grid_dim=(5, 5, 4))

    # -- train
    model.train()
    for epoch in range(100):  # todo: epoch as arg
        for i, (trial, label) in enumerate(train_loader):
            # -- decision
            logits = model(trial)
            loss = loss_func(logits, label, model.rnn1.weight_hh_l0)

            # -- update weights
            optim.zero_grad()
            loss.backward()
            optim.step()

            # -- stats
            loss_, acc = stats(model, loss_func, test_trial, test_label)

            # --log
            if i % 10 == 0:  # todo: change to test stats
                print(f'Epoch: {epoch}, Batch: {i}, Loss: {loss.item():.6f}, accuracy: {accuracy(logits, label):.6f}, '
                      f'test loss: {loss_:.6f}, test accuracy: {acc:.6f}')


if __name__ == '__main__':
    main()
