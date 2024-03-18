import torch
import numpy as np

from main import MyModel
from Dataset import DMTSDataset
from utils import accuracy, my_collate_fn

from torch.utils.data import DataLoader, Subset

# -- params
fps = 300
t_delays = [1., 1.41, 2., 2.83, 4.]
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # todo: add mps later

# -- load state dictionary
res_dir = './results/test_4/2024-03-17_11-20-48_6/'  # 2024-03-11_16-07-56_9, reg: 2024-03-11_16-10-42_30
state_dict = torch.load(f'{res_dir}/model.pth', map_location=torch.device('cpu'))

# -- load model
model = MyModel(input_size=180, hidden_size=225, alph=0.033, hh_init='orth', rnn_activation='relu')
model.load_state_dict(state_dict)

# -- load task conditions  # fixme: get task conditions from dataset?
dataset = DMTSDataset(fps=fps, distract=True, t_distract=0.25, p_distract=1., p_distractor_a=0.5)
sample_idx = [i * 14 for i in range(40)]
task_conditions = DataLoader(Subset(dataset, sample_idx), batch_size=1, collate_fn=my_collate_fn)

# -- evaluate model
model.eval()
firing_rates, firing_rates_g = [], []
for i, (trial, target, lengths) in enumerate(task_conditions):

    with torch.no_grad():
        decision, hidden_state = model(trial.to(device), return_hidden=True)
    acc = accuracy(decision, target, torch.tensor(lengths), res_dir, f'sample_{i}')
    print(f'Accuracy: {acc:.6f}')

    # -- store hidden state
    firing_rates.append(hidden_state.squeeze(0).detach().cpu().numpy())
    firing_rates_g.append(model.rnn.g(hidden_state).squeeze(0).detach().cpu().numpy())

    if i % 8 == 7:
        # -- store hidden state
        np.save(f'{res_dir}/hidden_state_delay_{int(t_delays[i // 8] * 1000)}ms.npy', firing_rates)
        np.save(f'{res_dir}/hidden_state_g_delay_{int(t_delays[i // 8] * 1000)}ms.npy', firing_rates_g)
        firing_rates, firing_rates_g = [], []
