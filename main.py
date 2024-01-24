import torch

from torch import nn
from torch.utils.data import DataLoader

from Dataset import MazeDataset
from utils import accuracy, stats


class MyModel(nn.Module):
    def __init__(self, input_size):
        super(MyModel, self).__init__()
        # self.gaussian_noise = nn.GaussianNoise(0.05)  # find pytorch equivalent of this.
        self.rnn1 = nn.RNN(input_size=input_size, hidden_size=100, nonlinearity='relu', batch_first=True,
                                 bidirectional=False)
        # todo: try adding orth initializer to RNN layer later. Doesn't seem to have it natively in pytorch.

        self.fc1 = nn.Linear(100, 4)

    def forward(self, x):
        # x = self.gaussian_noise(x)  # todo: why noise is necessary?
        x, _ = self.rnn1(x)

        return self.fc1(x[:, -1, :])


def main():

    # -- load data
    train_dataset = MazeDataset(n_data=5120, train=True)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_dataset = MazeDataset(n_data=200, train=False)
    # test_loader = DataLoader(test_dataset, batch_size=200, shuffle=True)
    test_trial, test_label = test_dataset[:]

    # -- model params
    model = MyModel(input_size=8)
    # todo: weight init: orth

    # -- optimization params
    optim = torch.optim.Adam(model.parameters(), lr=0.001)  # todo: check lr in the paper
    loss_func = nn.CrossEntropyLoss()

    # -- train
    model.train()
    for epoch in range(100):  # todo: epoch as arg
        for i, (trial, label) in enumerate(train_loader):
            # -- decision
            logits = model(trial)
            loss = loss_func(logits, label)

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
