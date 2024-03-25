import os
import torch
import numpy as np

from main import MyModel
from Dataset import DMTSDataset
from utils import accuracy, my_collate_fn

from torch.utils.data import DataLoader, Subset

# -- set seed
np.random.seed(0)
torch.manual_seed(0)


def pre_proces_tamal():

    # -- params
    fps = 340
    n_session = 12
    n_trial = 60
    t_delays = [1., 1.41, 2., 2.83, 4.]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # todo: add mps later

    # -- load state dictionary
    res_dir = './results/test_11/2024-03-19_06-31-24_8/'  # 2024-03-11_16-07-56_9, reg: 2024-03-11_16-10-42_30
    state_dict = torch.load(f'{res_dir}/model.pth', map_location=torch.device('cpu'))

    # -- load model
    model = MyModel(input_size=125, hidden_size=225, alph=0.033, hh_init='orth', rnn_activation='relu')
    model.load_state_dict(state_dict)

    # -- load data
    dataset = DMTSDataset(fps=fps, distract=True, t_distract=0.25, post_process=True)
    # sample_idx = [i for i in range(80)]  # todo: do 1-80 for sanity check (that if model is properly traiend).

    # -- generate 12 sessions
    model.eval()
    sessions = {}  # sessions = {T: [] for T in range(1, n_session)}
    for i in range(n_session):
        sample_idx = np.random.choice(dataset.__len__(), n_trial, replace=False)
        session_data = DataLoader(Subset(dataset, sample_idx), batch_size=1, collate_fn=my_collate_fn)

        sessions[i] = []
        for j, (trial, target, lengths) in enumerate(session_data):
            with torch.no_grad():
                decision, hidden_state = model(trial.to(device), return_hidden=True)

            # -- sanity check
            acc = accuracy(decision, target, torch.tensor(lengths), res_dir, f'sample_{i}')
            print(f'Accuracy: {acc:.6f}')

            # -- store hidden state
            if acc == 1:
                sessions[i].append(hidden_state.squeeze(0).detach().cpu().numpy())

    # -- since firing rate for all trials is the same, std is zero across and can't be used to z-score
    mean_vec = np.mean(sessions[0][0][:150], axis=0)
    # std_vec = np.std(sessions[0][0][:150], axis=0)  # fixme: remove

    # -- center firing rates
    for session in sessions.values():
        for trial in session:
            trial -= mean_vec
            # trial /= std_vec + 1.5  # fixme: remove

    # -- soft-normalization
    trial_avgs = {i: [] for i in range(n_session)}
    for i, session in enumerate(sessions.values()):  # fixme
        # -- separate conditions by length
        task_conditions = {l: [] for l in [750, 873, 1050, 1299, 1650]}
        for trial in session:
            task_conditions[len(trial)].append(trial)

        # -- trial averages
        trial_avgs[i] = [np.mean(np.stack(cond), axis=0) for cond in task_conditions.values()]

        # -- soft-normalization
        tmp = np.concatenate(trial_avgs[i])
        max_val, min_val = np.max(tmp, axis=0), np.min(tmp, axis=0)
        trial_avgs[i] = [mat / (max_val - min_val + .5) for mat in trial_avgs[i]]  # fixme: do sanity check
        # trial_avgs[i] = [mat / (np.max(mat, axis=0) - np.min(mat, axis=0) + 0.5) for mat in trial_avgs[i]]  # fixme: do sanity check

    # -- store trial averages
    np.save(f'{res_dir}/trial_avgs_15.npy', trial_avgs)


def pre_proces_no_trial_avg(res_dir):
    # -- params
    fps = 300
    n_session = 12
    n_trial = 60
    t_delays = [1., 1.41, 2., 2.83, 4.]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # todo: add mps later

    # -- load model
    model = MyModel(input_size=125, hidden_size=225, alph=0.033, hh_init='orth', rnn_activation='relu')
    state_dict = torch.load(f'{res_dir}/model.pth', map_location=torch.device('cpu'))
    model.load_state_dict(state_dict)

    # -- load data
    dataset = DMTSDataset(fps=fps, distract=True, t_distract=0.25, post_process=True)
    sample_idx = [i for i in range(80)]  # todo: do 1-80 for sanity check (that if model is properly traiend).
    session_data = DataLoader(Subset(dataset, sample_idx), batch_size=1, collate_fn=my_collate_fn)

    # -- generate 12 sessions
    model.eval()
    session = []
    for i, (trial, target, lengths) in enumerate(session_data):
        with torch.no_grad():
            decision, hidden_state = model(trial.to(device), return_hidden=True)

        # -- sanity check
        acc = accuracy(decision, target, torch.tensor(lengths), res_dir, f'sample_{i}')
        print(f'Accuracy: {acc:.6f}')

        # -- store hidden state
        if acc == 1:
            session.append(hidden_state.squeeze(0).detach().cpu().numpy())

    # -- since firing rate for all trials is the same, std is zero across and can't be used to z-score
    mean_vec = np.mean(session[0][:150], axis=0)
    # std_vec = np.std(sessions[0][0][:150], axis=0)  # fixme: remove

    # -- center firing rates
    # for trial in session:
    #     trial -= mean_vec
    #     # trial /= std_vec + 1.5  # fixme: remove

    # -- soft-normalization
    tmp = np.concatenate(session)
    max_val, min_val = np.max(tmp, axis=0), np.min(tmp, axis=0)
    session = [trial / (max_val - min_val + 0.5) for trial in session]

    # -- separate conditions by length
    task_conditions = {l: [] for l in [750, 873, 1050, 1299, 1650]}
    for trial in session:
        task_conditions[len(trial)].append(trial)

    # -- store trial averages
    np.save(f'{res_dir}/task_conditions.npy', task_conditions)

# get all directories in results './results/test_11/'
for test_name in ['test_12']:
    res_dirs = [f'./results/{test_name}/{d}' for d in os.listdir(f'./results/{test_name}/')
                if os.path.isdir(f'./results/{test_name}/{d}')]

    for res_dir in res_dirs:
        try:
            pre_proces_no_trial_avg(res_dir)
        except:
            pass