import torch
import numpy as np
import random
from evaluation import create_reset

MAX_EPISODE_LEN = 1000


class SubTrajectory(torch.utils.data.Dataset):
    def __init__(
        self,
        trajectories,
        sampling_ind,
        transform=None,
    ):

        super(SubTrajectory, self).__init__()
        self.sampling_ind = sampling_ind
        self.trajs = trajectories
        self.transform = transform

    def __getitem__(self, index):
        """
        Args:
            index (int): Index
        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        traj = self.trajs[self.sampling_ind[index]]
        if self.transform:
            return self.transform(traj)
        else:
            return traj

    def __len__(self):
        return len(self.sampling_ind)


class TransformSamplingSubTraj:
    def __init__(
        self,
        max_len,
        state_dim,
        act_dim,
        state_mean,
        state_std,
        reward_scale,
        action_range,
        eval_rtg,
        V_flag=False,
    ):
        super().__init__()
        self.max_len = max_len
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.state_mean = state_mean
        self.state_std = state_std
        self.reward_scale = reward_scale
        self.eval_rtg=eval_rtg
        self.V_flag = V_flag

        # For some datasets there are actions with values 1.0/-1.0 which is problematic
        # for the SquahsedNormal distribution. The inversed tanh transformation will
        # produce NAN when computing the log-likelihood. We clamp them to be within
        # the user defined action range.
        self.action_range = action_range

    def __call__(self, traj):
        si = random.randint(0, traj["rewards"].shape[0] - 1)

        # get sequences from dataset
        ss = traj["observations"][si : si + self.max_len].reshape(-1, self.state_dim)
        aa = traj["actions"][si : si + self.max_len].reshape(-1, self.act_dim)
        rr = traj["rewards"][si : si + self.max_len].reshape(-1, 1)
        if "terminals" in traj:
            dd = traj["terminals"][si : si + self.max_len]  # .reshape(-1)
        else:
            dd = traj["dones"][si : si + self.max_len]  # .reshape(-1)

        nsns = traj['next_observations'][si : si + self.max_len].reshape(-1, self.state_dim)


        # get the total length of a trajectory
        tlen = ss.shape[0]
        timesteps = np.arange(si, si + tlen)  # .reshape(-1)
        ordering = np.arange(tlen)
        ordering[timesteps >= MAX_EPISODE_LEN] = -1
        ordering[ordering == -1] = ordering.max()
        timesteps[timesteps >= MAX_EPISODE_LEN] = MAX_EPISODE_LEN - 1  # padding cutoff

        # rtg = compute_rtg(self.eval_rtg, traj["rewards"])[si : si + tlen + 1].reshape(
        #     -1, 1
        # )
        rtg = discount_cumsum(traj["rewards"][si:], gamma=1.0)[: tlen + 1].reshape(
            -1, 1
        )
        if rtg.shape[0] <= tlen:
            rtg = np.concatenate([rtg, np.zeros((1, 1))])

        # padding and state + reward normalization
        act_len = aa.shape[0]
        if tlen != act_len:
            raise ValueError

        ss = np.concatenate([np.zeros((self.max_len - tlen, self.state_dim)), ss])
        ss = (ss - self.state_mean) / self.state_std

        nsns = np.concatenate([np.zeros((self.max_len - tlen, self.state_dim)), nsns])
        nsns = (nsns - self.state_mean) / self.state_std


        aa = np.concatenate([np.zeros((self.max_len - tlen, self.act_dim)), aa])
        rr = np.concatenate([np.zeros((self.max_len - tlen, 1)), rr])
        dd = np.concatenate([np.ones((self.max_len - tlen)) * 2, dd])
        rtg = (
            np.concatenate([np.zeros((self.max_len - tlen, 1)), rtg])
            * self.reward_scale
        )
        timesteps = np.concatenate([np.zeros((self.max_len - tlen)), timesteps])
        ordering = np.concatenate([np.zeros((self.max_len - tlen)), ordering])
        padding_mask = np.concatenate([np.zeros(self.max_len - tlen), np.ones(tlen)])

        ss = torch.from_numpy(ss).to(dtype=torch.float32)
        nsns = torch.from_numpy(nsns).to(dtype=torch.float32)
        aa = torch.from_numpy(aa).to(dtype=torch.float32).clamp(*self.action_range)
        rr = torch.from_numpy(rr).to(dtype=torch.float32)  * self.reward_scale
        dd = torch.from_numpy(dd).to(dtype=torch.long)
        rtg = torch.from_numpy(rtg).to(dtype=torch.float32)
        timesteps = torch.from_numpy(timesteps).to(dtype=torch.long)
        ordering = torch.from_numpy(ordering).to(dtype=torch.long)
        padding_mask = torch.from_numpy(padding_mask)

        if 'target' not in traj.keys():
            return ss, aa, nsns, rr, dd, rtg, timesteps, ordering, padding_mask
        else:
            V_target = traj["target"][si : si + self.max_len].reshape(-1, 1)
            V_target = np.concatenate([np.zeros((self.max_len - tlen, 1)), V_target])
            V_target = torch.from_numpy(V_target).to(dtype=torch.float32)  * self.reward_scale
            return ss, aa, nsns, rr, dd, rtg, timesteps, ordering, padding_mask, 0, V_target



def create_dataloader(
    trajectories,
    num_iters,
    batch_size,
    max_len,
    rtg,
    state_dim,
    act_dim,
    state_mean,
    state_std,
    reward_scale,
    action_range,
    num_workers=24,
):
    # total number of subt-rajectories you need to sample
    sample_size = batch_size * num_iters
    sampling_ind = sample_trajs(trajectories, sample_size)
    transform = TransformSamplingSubTraj(
        max_len=max_len,
        state_dim=state_dim,
        act_dim=act_dim,
        state_mean=state_mean,
        state_std=state_std,
        reward_scale=reward_scale,
        action_range=action_range,
        eval_rtg=rtg,
    )

    subset = SubTrajectory(trajectories, sampling_ind=sampling_ind, transform=transform)

    return torch.utils.data.DataLoader(
        subset, batch_size=batch_size, shuffle=True, drop_last=True
    )


class RLTrajectory(torch.utils.data.Dataset):
    def __init__(
        self,
        trajectories,
        transform=None,
    ):

        super(RLTrajectory, self).__init__()
        self.trajs = trajectories
        self.transform = transform

    def __getitem__(self, index):
        """
        Args:
            index (int): Index
        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        traj = self.trajs[index]
        if self.transform:
            traj =  self.transform(traj)
        return traj

    def __len__(self):
        return len(self.trajs)


class GRPOTransformSamplingSubTraj:
    def __init__(
        self,
        max_len,
        state_dim,
        act_dim,
        state_mean,
        state_std,
        action_range
    ):
        super().__init__()
        self.max_len = max_len
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.state_mean = state_mean
        self.state_std = state_std

        # For some datasets there are actions with values 1.0/-1.0 which is problematic
        # for the SquahsedNormal distribution. The inversed tanh transformation will
        # produce NAN when computing the log-likelihood. We clamp them to be within
        # the user defined action range.
        self.action_range = action_range

    def __call__(self, traj):

        ss = traj["states"].reshape(-1, self.state_dim)
        aa = traj["actions"].reshape(-1, self.act_dim)
        rr = traj["rewards"].reshape(-1, 1)
        rtg = traj["target_return"].reshape(-1, 1)
        atj = traj["atj"]
        padding_mask = traj["padding_mask"]
        old_probs = traj["old_prob"]

        if "terminals" in traj:
            dd = traj["terminals"]  # .reshape(-1)
        else:
            dd = traj["dones"]  # .reshape(-1)

        # get the total length of a trajectory
        tlen = ss.shape[0]
        timesteps = traj["timesteps"]  # .reshape(-1)
        ordering = np.arange(tlen)
        ordering[timesteps >= MAX_EPISODE_LEN] = -1
        if len(ordering[ordering == -1]) > 0:
            ordering[ordering == -1] = ordering.max()
        if len(timesteps[timesteps >= MAX_EPISODE_LEN]) > 0:
            timesteps[timesteps >= MAX_EPISODE_LEN] = MAX_EPISODE_LEN - 1  # padding cutoff

        if rtg.shape[0] <= tlen:
            rtg = np.concatenate([rtg, np.zeros((1, 1))])

        # padding and state + reward normalization
        act_len = aa.shape[0]
        if tlen != act_len:
            raise ValueError

        if self.max_len > tlen:

            ss = np.concatenate([np.zeros((self.max_len - tlen, self.state_dim)), ss])
            ss = (ss - self.state_mean) / self.state_std

            aa = np.concatenate([np.zeros((self.max_len - tlen, self.act_dim)), aa])
            rr = np.concatenate([np.zeros((self.max_len - tlen, 1)), rr])
            dd = np.concatenate([np.ones((self.max_len - tlen)) * 2, dd])
            rtg = (
                np.concatenate([np.zeros((self.max_len - tlen, 1)), rtg])
            )
            timesteps = np.concatenate([np.zeros((self.max_len - tlen)), timesteps])
            ordering = np.concatenate([np.zeros((self.max_len - tlen)), ordering])
            padding_mask = np.concatenate([np.zeros(self.max_len - tlen), padding_mask])

        else:
            ss = ss[:self.max_len, :]
            ss = (ss - self.state_mean) / self.state_std

            aa = aa[:self.max_len, :]
            rr = rr[:self.max_len, :]
            dd = dd[:self.max_len]
            rtg = rtg[:self.max_len + 1, :]
            timesteps = timesteps[:self.max_len]
            ordering = ordering[:self.max_len]
            padding_mask = padding_mask[:self.max_len]
            # print("else: ", atg.shape)


        ss = torch.from_numpy(ss).to(dtype=torch.float32)
        aa = torch.from_numpy(aa).to(dtype=torch.float32).clamp(*self.action_range)
        rr = torch.from_numpy(rr).to(dtype=torch.float32)
        dd = torch.from_numpy(dd).to(dtype=torch.long)
        rtg = torch.from_numpy(rtg).to(dtype=torch.float32)
        atj = torch.from_numpy(atj).to(dtype=torch.float32)
        timesteps = torch.from_numpy(timesteps).to(dtype=torch.long)
        ordering = torch.from_numpy(ordering).to(dtype=torch.long)
        padding_mask = torch.from_numpy(padding_mask)
        # print(padding_mask.shape)


        return ss, aa, rr, dd, rtg, atj, old_probs, timesteps, ordering, padding_mask

class PPOTransformSamplingSubTraj:
    def __init__(
        self,
        max_len,
        state_dim,
        act_dim,
        state_mean,
        state_std,
        action_range,
        eval_length,
    ):
        super().__init__()
        self.max_len = max_len
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.state_mean = state_mean
        self.state_std = state_std
        self.eval_length = eval_length

        # For some datasets there are actions with values 1.0/-1.0 which is problematic
        # for the SquahsedNormal distribution. The inversed tanh transformation will
        # produce NAN when computing the log-likelihood. We clamp them to be within
        # the user defined action range.
        self.action_range = action_range

    def __call__(self, traj):
        si = random.randint(0, traj["rewards"].shape[0] - 1)

        # get sequences from dataset
        ss = traj["observations"][si : si + self.max_len + self.eval_length].reshape(-1, self.state_dim)
        aa = traj["actions"][si : si + self.max_len + self.eval_length].reshape(-1, self.act_dim)
        rr = traj["rewards"][si : si + self.max_len + self.eval_length].reshape(-1, 1)
        if "terminals" in traj:
            dd = traj["terminals"][si : si + self.max_len + self.eval_length]  # .reshape(-1)
        else:
            dd = traj["dones"][si : si + self.max_len + self.eval_length]  # .reshape(-1)
        nsns = traj['next_observations'][si : si + self.max_len + self.eval_length].reshape(-1, self.state_dim)
        V = traj['old_V'][si :si + self.max_len + self.eval_length].reshape(-1, 1)
        VV = traj['target'][si :si + self.max_len + self.eval_length].reshape(-1, 1)
        # gae = traj['gae'][si :si + self.max_len + self.eval_length].reshape(-1, 1)

        old_log = traj["old_prob"].reshape(-1)
        new_log = traj["new_prob"].reshape(-1)

        # per-step ratio
        step_ratio_log = new_log - old_log           # shape: [T]

        # prefix cumulative sum to form W_t
        prefix_log_weight = np.cumsum(step_ratio_log, axis=0)

        # final importance weight W_t
        W = np.exp(prefix_log_weight)[si : si + self.max_len + self.eval_length].reshape(-1, 1)

        old_probs = traj["old_prob"][si : si + self.max_len + self.eval_length].reshape(-1)

        # get the total length of a trajectory
        tlen = ss.shape[0]
        timesteps = np.arange(si, si + tlen)  # .reshape(-1)
        ordering = np.arange(tlen)
        ordering[timesteps >= MAX_EPISODE_LEN] = -1
        ordering[ordering == -1] = ordering.max()
        timesteps[timesteps >= MAX_EPISODE_LEN] = MAX_EPISODE_LEN - 1  # padding cutoff

        rtg = traj["target_return"][si : si + self.max_len  + self.eval_length].reshape(-1, 1)

        if rtg.shape[0] <= tlen:
            rtg = np.concatenate([rtg, np.zeros((1, 1))])


        # padding and state + reward normalization
        act_len = aa.shape[0]
        if tlen != act_len:
            raise ValueError

        ss = np.concatenate([np.zeros((self.max_len  + self.eval_length - tlen, self.state_dim)), ss])
        ss = (ss - self.state_mean) / self.state_std

        nsns = np.concatenate([np.zeros((self.max_len + self.eval_length - tlen, self.state_dim)), nsns])
        nsns = (nsns - self.state_mean) / self.state_std

        V = np.concatenate([np.zeros((self.max_len + self.eval_length - tlen, 1)), V])
        VV = np.concatenate([np.zeros((self.max_len + self.eval_length - tlen, 1)), VV])
        # gae = np.concatenate([np.zeros((self.max_len + self.eval_length - tlen, 1)), gae])

        aa = np.concatenate([np.zeros((self.max_len + self.eval_length - tlen, self.act_dim)), aa])
        rr = np.concatenate([np.zeros((self.max_len + self.eval_length - tlen, 1)), rr])
        old_probs = np.concatenate([np.zeros((self.max_len +self.eval_length - tlen)), old_probs])
        W = np.concatenate([np.zeros((self.max_len +self.eval_length - tlen, 1)), W])
        dd = np.concatenate([np.ones((self.max_len + self.eval_length - tlen)) * 2, dd])
        rtg = (
            np.concatenate([np.zeros((self.max_len + self.eval_length - tlen, 1)), rtg])
        )
        timesteps = np.concatenate([np.zeros((self.max_len + self.eval_length - tlen)), timesteps])
        ordering = np.concatenate([np.zeros((self.max_len + self.eval_length - tlen)), ordering])
        padding_mask = np.concatenate([np.zeros(self.max_len + self.eval_length - tlen), np.ones(tlen)])

        ss = torch.from_numpy(ss).to(dtype=torch.float32)
        aa = torch.from_numpy(aa).to(dtype=torch.float32).clamp(*self.action_range)

        nsns = torch.from_numpy(nsns).to(dtype=torch.float32)

        rr = torch.from_numpy(rr).to(dtype=torch.float32)
        dd = torch.from_numpy(dd).to(dtype=torch.long)
        rtg = torch.from_numpy(rtg).to(dtype=torch.float32)
        old_probs = torch.from_numpy(old_probs).to(dtype=torch.float32)
        W = torch.from_numpy(W).to(dtype=torch.float32)
        timesteps = torch.from_numpy(timesteps).to(dtype=torch.long)
        ordering = torch.from_numpy(ordering).to(dtype=torch.long)
        padding_mask = torch.from_numpy(padding_mask)
        V = torch.from_numpy(V).to(dtype=torch.float32)
        VV = torch.from_numpy(VV).to(dtype=torch.float32)
        # gae = torch.from_numpy(gae).to(dtype=torch.float32)

        return [ss, aa, nsns, rr, dd, rtg, timesteps, ordering, padding_mask, old_probs, W, V, VV]


class ResetTransformSamplingSubTraj:
    def __init__(
        self,
        max_len,
        state_dim,
        act_dim,
        state_mean,
        state_std,
        action_range,
    ):
        super().__init__()
        self.max_len = max_len
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.state_mean = state_mean
        self.state_std = state_std

        # For some datasets there are actions with values 1.0/-1.0 which is problematic
        # for the SquahsedNormal distribution. The inversed tanh transformation will
        # produce NAN when computing the log-likelihood. We clamp them to be within
        # the user defined action range.
        self.action_range = action_range

    def __call__(self, traj):

        # get sequences from dataset
        ss = traj["observations"].reshape(-1, self.state_dim)
        aa = traj["actions"].reshape(-1, self.act_dim)
        rr = traj["rewards"].reshape(-1, 1)
        if "terminals" in traj:
            dd = traj["terminals"]  # .reshape(-1)
        else:
            dd = traj["dones"]  # .reshape(-1)

        tlen = ss.shape[0]
        rtg = traj["target_return"].reshape(-1, 1)
        states_record = traj["states_record"]
        timesteps = np.arange(tlen)
        action_std = traj["action_std"].reshape(-1, 1)

        if rtg.shape[0] <= tlen:
            rtg = np.concatenate([rtg, np.zeros((1, 1))])


        act_len = aa.shape[0]
        if tlen != act_len:
            raise ValueError

        ss = np.concatenate([ss, np.zeros((self.max_len - tlen, self.state_dim))])

        aa = np.concatenate([aa, np.zeros((self.max_len - tlen, self.act_dim))])
        rr = np.concatenate([rr, np.zeros((self.max_len - tlen, 1))])
        dd = np.concatenate([dd, np.ones((self.max_len - tlen)) * 2])
        rtg = (
            np.concatenate([rtg, np.zeros((self.max_len - tlen, 1))])
        )
        action_std = np.concatenate([action_std, np.zeros((self.max_len - tlen, 1))])
        padding_mask = np.concatenate([np.ones(tlen), np.zeros(self.max_len - tlen)])
        timesteps = np.concatenate([timesteps, np.zeros((self.max_len - tlen))])

        ss = torch.from_numpy(ss).to(dtype=torch.float32)
        aa = torch.from_numpy(aa).to(dtype=torch.float32).clamp(*self.action_range)

        action_std = torch.from_numpy(action_std).to(dtype=torch.float32)
        timesteps = torch.from_numpy(timesteps).to(dtype=torch.int)

        rr = torch.from_numpy(rr).to(dtype=torch.float32)
        dd = torch.from_numpy(dd).to(dtype=torch.long)
        rtg = torch.from_numpy(rtg).to(dtype=torch.float32)
        padding_mask = torch.from_numpy(padding_mask)
        return [ss, aa, rr, dd, rtg, padding_mask, timesteps, action_std, states_record, tlen]


def create_dataloader_grpo(
    trajectories,
    batch_size,
    max_len,
    state_dim,
    act_dim,
    state_mean,
    state_std,
    action_range,
    drop_last=True,
    num_workers=24,
):



    transform = GRPOTransformSamplingSubTraj(
            max_len=max_len,
            state_dim=state_dim,
            act_dim=act_dim,
            state_mean=state_mean,
            state_std=state_std,
            action_range=action_range
    )



    dataset = RLTrajectory(trajectories, transform=transform)

    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        drop_last=drop_last,
    )


def create_dataloader_ppo(
    trajectories,
    batch_size,
    num_iters,
    max_len,
    state_dim,
    act_dim,
    state_mean,
    state_std,
    action_range,
    eval_length,
    num_workers=24,
):

    sample_size = batch_size * num_iters
    sample_ind = sample_trajs(trajectories, sample_size)

    transform = PPOTransformSamplingSubTraj(
            max_len=max_len,
            state_dim=state_dim,
            act_dim=act_dim,
            state_mean=state_mean,
            state_std=state_std,
            action_range=action_range,
            eval_length=eval_length
    )



    dataset = SubTrajectory(trajectories, sampling_ind=sample_ind, transform=transform)

    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        drop_last=True,
    )


def get_trajs4reset(
    trajectories,
    batch_size,
    num_iters,
    max_len,
    state_dim,
    act_dim,
    state_mean,
    state_std,
    action_range,
    num_workers=24,
):

    sample_size = batch_size * num_iters
    sample_ind = sample_trajs(trajectories, sample_size)
    # sample_ind = np.arange(24)
    sampled_num = np.zeros(len(trajectories))
    target_goal = None

    for idx in range(len(sample_ind)):
        choice = sample_ind[idx]
        sampled_num[choice] += 1
        if len(trajectories[choice]["observations"]) < (len(trajectories[choice]["sampled"]) + sampled_num[choice] * 4):
            while True:
                new_ind = sample_trajs(trajectories, 1)[0]
                if len(trajectories[new_ind]["observations"]) >= (len(trajectories[new_ind]["sampled"]) + (sampled_num[new_ind] + 1) * 4):
                    sampled_num[new_ind] += 1
                    sample_ind[idx] = new_ind
                    break

    for idx in sample_ind:
        if trajectories[idx]["target_goal"] is None:
            target_goal = None
            break
        else:
            if target_goal is None:
                target_goal = []
            target_goal.append(trajectories[idx]["target_goal"])
                    
    transform = ResetTransformSamplingSubTraj(
            max_len=max_len,
            state_dim=state_dim,
            act_dim=act_dim,
            state_mean=state_mean,
            state_std=state_std,
            action_range=action_range,
    )

    trajs = []
    
    for ind in sample_ind:
        traj = transform(trajectories[ind])
        trajs.append(traj)

    (
        states, 
        actions, 
        rewards, 
        dones,
        target_return,
        padding_mask,
        timesteps,
        action_std,
        states_record,
        episode_length
    ) = map(list, zip(*trajs))
    states = torch.stack(states)
    actions = torch.stack(actions)
    rewards = torch.stack(rewards)
    dones = torch.stack(dones)
    target_return = torch.stack(target_return)
    padding_mask = torch.stack(padding_mask)
    action_std = torch.stack(action_std)
    timesteps = torch.stack(timesteps)
    trajs = (
        states, 
        actions, 
        rewards, 
        dones,
        target_return,
        padding_mask,
        timesteps,
        action_std,
        states_record,
        episode_length,
        
    )
    return trajs, sample_ind, target_goal
    

def compute_reward_mnstd(x):
    mean = np.mean(x)
    std = np.std(x)
    return mean, std


def discount_cumsum(x, gamma):
    ret = np.zeros_like(x)
    ret[-1] = x[-1]
    for t in reversed(range(x.shape[0] - 1)):
        ret[t] = x[t] + gamma * ret[t + 1]
    return ret


def compute_rtg(g, x):
    rtg = np.zeros_like(x)
    rtg[0] = g
    for t in range(1, x.shape[0]):
        rtg[t] = rtg[t-1] - x[t-1]
    return rtg


def sample_trajs(trajectories, sample_size):

    traj_lens = np.array([len(traj["observations"]) for traj in trajectories])
    p_sample = traj_lens / np.sum(traj_lens)

    inds = np.random.choice(
        np.arange(len(trajectories)),
        size=sample_size,
        replace=True,
        p=p_sample,
    )
    return inds
