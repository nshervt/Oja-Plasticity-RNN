import torch
import numpy as np

from main import MyModel
from utils import accuracy
from Dataset import DMTSDataset_old

from torch.utils.data import DataLoader, Subset

# params
fps = 300
t_delays = [1., 1.41, 2., 2.83, 4.]
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # todo: add mps later

# Load the state dictionary
res_dir = './results/test_2/2024-03-11_16-10-42_30/'  # 2024-03-11_16-07-56_9, reg: 2024-03-11_16-10-42_30
state_dict = torch.load(f'{res_dir}/model.pth', map_location=torch.device('cpu'))

# Initialize your model
model = MyModel(input_size=180, hidden_size=225, alph=0.033, hh_init='orth', rnn_activation='relu')

# Load the state dictionary into the model
model.load_state_dict(state_dict)

# Optionally, set the model to evaluation mode
model.eval()
for i_epoch, delay in enumerate(t_delays):

    # -- load task conditions  # fixme: get task conditions from dataset?
    dataset = DMTSDataset_old(fps=fps, distract=True, t_delay=delay, t_distract=0.25, p_distract=1., p_distractor_a=0.5)
    task_conditions = DataLoader(Subset(dataset, [i * 14 for i in range(8)]), batch_size=1)

    # -- evaluate model
    firing_rates, firing_rates_g = [], []
    for i, (trial, target) in enumerate(task_conditions):
        with torch.no_grad():
            decision, hidden_state = model(trial.to(device), return_hidden=True)
        acc = accuracy(decision[:, -1, :].cpu(), target[:, -1, :].cpu(), res_dir,
                       f'sample_{i_epoch * len(t_delays) + i}')
        print(f'Accuracy: {acc:.6f}')

        # -- store hidden state
        if acc == 1.0:  # todo: remove
            firing_rates.append(hidden_state.squeeze(0).detach().cpu().numpy())
            firing_rates_g.append(model.rnn.g(hidden_state).squeeze(0).detach().cpu().numpy())

    # -- store hidden state
    np.save(f'{res_dir}/hidden_state_delay_{int(delay * 1000)}ms.npy', firing_rates)
    np.save(f'{res_dir}/hidden_state_g_delay_{int(delay * 1000)}ms.npy', firing_rates_g)

    # # -- store hidden state
    # np.save(f'{args.res_dir}/hidden_state_delay_{int(delay * 1000)}ms_{i}.npy',
    #         hidden_state.squeeze(0).detach().cpu().numpy())
    # np.save(f'{args.res_dir}/hidden_state_g_delay_{int(delay * 1000)}ms_{i}.npy',
    #         model.rnn.g(hidden_state).squeeze(0).detach().cpu().numpy())