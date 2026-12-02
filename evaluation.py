import copy
import random

import numpy as np
import torch
import gym
from gym import Wrapper


MAX_EPISODE_LEN = 1000


def create_vec_eval_episodes_fn(
    algo,
    vec_env,
    eval_rtg,
    state_dim,
    act_dim,
    state_mean,
    state_std,
    device,
    use_mean=True,
    reward_scale=0.001,
):
    def eval_episodes_fn(model):
        target_return = [eval_rtg * reward_scale] * vec_env.num_envs
        returns, lengths, _ = real_vec_evaluate_episode_rtg(
            algo,
            vec_env,
            state_dim,
            act_dim,
            model,
            max_ep_len=MAX_EPISODE_LEN,
            reward_scale=reward_scale,
            target_return=target_return,
            mode="normal",
            state_mean=state_mean,
            state_std=state_std,
            device=device,
            use_mean=use_mean,
        )

        suffix = "_gm" if use_mean else ""
        return {
            f"evaluation/return_mean{suffix}": np.mean(returns),
            f"evaluation/return_std{suffix}": np.std(returns),
            f"evaluation/length_mean{suffix}": np.mean(lengths),
            f"evaluation/length_std{suffix}": np.std(lengths),
        }

    return eval_episodes_fn


def record_env(ss, envs):
    for idx, env in enumerate(envs.envs):
        ss[idx].append([env.sim.get_state()])


@torch.no_grad()
def vec_evaluate_episode_rtg(
    algo,
    vec_env,
    state_dim,
    act_dim,
    model,
    env_name,
    discount,
    target_return: list,
    eval_length,
    num_paralell,
    subtraj_len=5,
    sample_num=8,
    sample_length=64,
    max_ep_len=1000,
    reward_scale=0.001,
    state_mean=0.0,
    state_std=1.0,
    device="cuda",
    mode="normal",
    use_mean=False,
):
    assert len(target_return) == int(vec_env.num_envs / num_paralell)

    model.eval()
    model.to(device=device)

    state_mean = torch.from_numpy(state_mean).to(device=device)
    state_std = torch.from_numpy(state_std).to(device=device)

    num_envs = int(vec_env.num_envs / num_paralell)
    state = vec_env.reset()
    state = state[:num_envs]

    target_goal = None

    if "antmaze" in env_name:
        target_goal=[vec_env_.target_goal for vec_env_ in vec_env.envs]

    states_record = [[] for _ in range(num_envs)]
    record_env(states_record, vec_env)
    unfinished_record = []

    action_std = []

    # we keep all the histories on the device
    # note that the latest action and reward will be "padding"
    states = (
        torch.from_numpy(state)
        .reshape(num_envs, state_dim)
        .to(device=device, dtype=torch.float32)
    ).reshape(num_envs, -1, state_dim)
    next_states = torch.zeros(0, device=device, dtype=torch.float32)

    actions = torch.zeros(0, device=device, dtype=torch.float32)
    rewards = torch.zeros(0, device=device, dtype=torch.float32)
    log_probs = torch.zeros(0, device=device, dtype=torch.float32)

    ep_return = target_return
    target_return = torch.tensor(ep_return, device=device, dtype=torch.float32).reshape(
        num_envs, -1, 1
    )
    timesteps = torch.tensor([0] * num_envs, device=device, dtype=torch.long).reshape(
        num_envs, -1
    )

    # episode_return, episode_length = 0.0, 0
    episode_return = np.zeros((num_envs, 1)).astype(float)
    episode_length = np.full(num_envs, np.inf)


    unfinished = np.ones(num_envs).astype(bool)
    unfinished_record.append(np.copy(unfinished))
    layer_past = None
    reward_std = []
    for t in range(max_ep_len):
        # add padding

        actions = torch.cat(
            [
                actions,
                torch.zeros((num_envs, act_dim), device=device).reshape(
                    num_envs, -1, act_dim
                ),
            ],
            dim=1,
        )

        rewards = torch.cat(
            [
                rewards,
                torch.zeros((num_envs, 1), device=device).reshape(num_envs, -1, 1),
            ],
            dim=1,
        )

        log_probs = torch.cat(
            [
                log_probs,
                torch.zeros((num_envs, 1), device=device).reshape(num_envs, -1, 1),
            ],
            dim=1,
        )

        state_pred, action_dist, reward_pred, _ = model.get_predictions(
            (states.to(dtype=torch.float32) - state_mean) / state_std,
            actions.to(dtype=torch.float32),
            rewards.to(dtype=torch.float32),
            target_return.to(dtype=torch.float32),
            timesteps.to(dtype=torch.long),
            num_envs=num_envs,
            use_cache=False,
            layer_past=layer_past
        )

        std = action_dist.std[:, -1].sum(axis=-1)
        action_std.append(std)
        # the return action is a SquashNormal distribution

        action = action_dist.sample().reshape(num_envs, -1, act_dim)#[:, -1]

        if use_mean:
            action = action_dist.mean.reshape(num_envs, -1, act_dim)#[:, -1]


        action = action.clamp(*model.action_range)
        log_prob = action_dist.log_likelihood(action)[:, -1].detach().cpu().numpy()
        action = action[:, -1]

        state, reward, done, _ = vec_env.step(np.tile(action.detach().cpu().numpy(), (num_paralell, 1)))


        state = state[:num_envs]
        reward = reward[:num_envs]
        done = done[:num_envs]
        # eval_env.step() will execute the action for all the sub-envs, for those where
        # the episodes have terminated, the envs will be reset. Hence we use
        # "unfinished" to track whether the first episode we roll out for each sub-env is
        # finished. In contrast, "done" only relates to the current episode
        record_env(states_record, vec_env)

        episode_return[unfinished] += reward[unfinished].reshape(-1, 1)

        actions[:, -1] = action
        next_state = _['terminal_observation'] if ('terminal_observation' in _) else state

        state = (
            torch.from_numpy(state).to(device=device).reshape(num_envs, -1, state_dim)
        )
        states = torch.cat([states, state], dim=1)

        next_state = (
            torch.from_numpy(next_state).to(device=device).reshape(num_envs, -1, state_dim)
        )
        next_states = torch.cat([next_states.float(), next_state.float()], dim=1)

        reward = torch.from_numpy(reward).to(device=device).reshape(num_envs, 1)
        rewards[:, -1] = reward

        log_prob = torch.from_numpy(log_prob).to(device=device).reshape(num_envs, 1)
        log_probs[:, -1] = log_prob

        if mode != "delayed":
            pred_return = target_return[:, -1] - (reward * reward_scale)
        else:
            pred_return = target_return[:, -1]
        target_return = torch.cat(
            [target_return, pred_return.reshape(num_envs, -1, 1)], dim=1
        )

        timesteps = torch.cat(
            [
                timesteps,
                torch.ones((num_envs, 1), device=device, dtype=torch.long).reshape(
                    num_envs, 1
                )
                * (t + 1),
            ],
            dim=1,
        )


        if t == max_ep_len - 1:
            done = np.ones(done.shape).astype(bool)

        if np.any(done):
            ind = np.where(done)[0]
            unfinished[ind] = False
            episode_length[ind] = np.minimum(episode_length[ind], t + 1)

        unfinished_record.append(np.copy(unfinished))

        if not np.any(unfinished):
            break

    trajectories = []
    action_std = torch.stack(action_std).T

    for ii in range(num_envs):
        ep_len = episode_length[ii].astype(int)
        terminals = np.zeros(ep_len)
        terminals[-1] = 1
        traj = {
            "next_observations": next_states[ii].detach().cpu().numpy()[:ep_len],
            "observations": states[ii].detach().cpu().numpy()[:ep_len],
            "actions": actions[ii].detach().cpu().numpy()[:ep_len],
            "rewards": rewards[ii].detach().cpu().numpy()[:ep_len],
            "terminals": terminals,
            "return": torch.sum(rewards[ii]).detach().cpu().numpy(),
            "target_return": target_return[ii].detach().cpu().numpy()[:ep_len],
            "old_prob": log_probs[ii].detach().cpu().numpy()[:ep_len],
            "states_record": states_record[ii],
            "action_std": action_std[ii].detach().cpu().numpy()[:ep_len],
            "sampled": [],
            "target_goal": target_goal[ii] if target_goal is not None else None
        }
        trajectories.append(traj)


    print(episode_return.reshape(num_envs), episode_length.reshape(num_envs))
    return (
        episode_return.reshape(num_envs),
        episode_length.reshape(num_envs),
        trajectories
        )


@torch.no_grad()
def get_reset(
    trajs,
    vec_env,
    model,
    state_std,
    state_mean,
    discount,
    reward_scale,
    eval_length,
    max_ep_len,
    sample_num,
    sample_length,
    subtraj_len,
    device,
    sample_ind,
    buffer,
    clip,
    mode,
    target_goal
):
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
    ) = trajs
    states = states.to(device)
    actions = actions.to(device)
    rewards = rewards.to(device)
    target_return = target_return.to(device)
    timesteps = timesteps.to(device)
    padding_mask = padding_mask.to(device)
    
    state_mean = torch.from_numpy(state_mean).to(device=device)
    state_std = torch.from_numpy(state_std).to(device=device)

    state_dim = vec_env.observation_space.shape[0]
    act_dim = vec_env.action_space.shape[0]
    num_envs = vec_env.num_envs

    reset_steps = []
    reset_std = action_std.squeeze()

    for i in range(num_envs):
        trajectory_std = reset_std[i][:episode_length[i]]
        trajectory_std = torch.softmax(torch.ones_like(trajectory_std), dim=0)
        trajectory_std[buffer.trajectories[sample_ind[i]]["sampled"]] = 0
        indices = torch.multinomial(trajectory_std, num_samples=4, replacement=False)
        random_steps = torch.sort(indices, descending=False)[0].detach().cpu().numpy()
        for item in random_steps:
            num = int(item)
            if num not in buffer.trajectories[sample_ind[i]]["sampled"]:
                buffer.trajectories[sample_ind[i]]["sampled"].append(num)
        print(buffer.trajectories[sample_ind[i]]["sampled"])
        reset_steps.append(random_steps)
    reset_steps = np.stack(reset_steps)

    reset_trajectories = create_reset(
                    eval_length=eval_length,
                    envs=vec_env,
                    max_len=max_ep_len,
                    states_record=states_record,
                    reset_steps=reset_steps,
                    act_dim=act_dim,
                    model=model,
                    discount=discount,
                    state_dim=state_dim,
                    state_mean=state_mean,
                    state_std=state_std,
                    actions=actions,
                    states=states,
                    rewards=rewards,
                    reward_scale=reward_scale,
                    timesteps=timesteps,
                    target_return=target_return,
                    sample_num=sample_num,
                    sample_length=sample_length,
                    subtraj_len=subtraj_len,
                    device=device,
                    clip=clip,
                    mode=mode,
                    target_goal=target_goal
                )
    
    return reset_trajectories


@torch.no_grad()
def reward_reshape(rewards, unfinished_record, gamma=0.99):
    discounted_reward = torch.zeros_like(rewards)
    discounted_reward[:, -1] = rewards[:, -1]
    for i in reversed(range(rewards.shape[1] - 1)):
        discounted_reward[:, i] = gamma * discounted_reward[:, i+1] + rewards[:, i]

    values = discounted_reward.squeeze(-1)  # [24, 1000]
    sorted_indices = torch.argsort(values, dim=0)  # [24, 1000]
    rankings = torch.zeros_like(values, dtype=torch.float32)
    batch_size, time_steps = values.shape
    rank_values = torch.arange(1, batch_size + 1, dtype=torch.float32, device=values.device).unsqueeze(1).expand(-1, time_steps)
    rankings.scatter_(0, sorted_indices, rank_values)
    rankings = rankings.unsqueeze(-1)
    return rankings
    

@torch.no_grad()
def create_reset(
        states_record,
        reset_steps,
        eval_length,
        act_dim,
        state_dim,
        model,
        discount,
        state_mean,
        state_std,
        actions,
        states,
        rewards,
        reward_scale,
        timesteps,
        target_return,
        envs,
        max_len,
        sample_num,
        sample_length,
        subtraj_len,
        device,
        clip,
        mode,
        target_goal=None,
        use_mean=False
):
    envs.reset()
    num_envs = envs.num_envs
    reset_rewards = []
    reset_actions = []
    reset_states = []
    reset_reward = []
    reset_probs = []
    reset_rtg = []
    reset_timesteps = []
    reset_mask = []
    ori_actions = torch.tensor(actions)
    ori_states = torch.tensor(states)
    ori_rewards = torch.tensor(rewards)
    ori_target_return = torch.tensor(target_return)
    ori_timesteps = torch.tensor(timesteps)

    print(reset_steps.shape)
    for ii in range(reset_steps.shape[1]):
        tstep = reset_steps[:, ii]
        print("^^^^^^^^^^^^^^^^^^^^", tstep)
        grpo_rewards = []

        for iii in range(sample_num):
            for i in range(num_envs):
                envs.envs[i].sim.set_state(states_record[i][tstep[i]][0])
                envs.envs[i].sim.forward()
                envs.envs[i]._elapsed_steps = tstep[i]
                if target_goal is not None:
                    envs.envs[i].set_target_goal(target_goal[i])

        
            actions = tensor_index(torch.clone(ori_actions), tstep, 3, eval_length)[:, :-1]
            states = tensor_index(torch.clone(ori_states), tstep, 3, eval_length)
            rewards = tensor_index(torch.clone(ori_rewards), tstep, 3, eval_length)[:, :-1]
            target_return = tensor_index(torch.clone(ori_target_return), tstep, 2, eval_length)
            timesteps = tensor_index(torch.clone(ori_timesteps), tstep, 2, eval_length)
            unfinished = np.ones(num_envs).astype(bool)
            log_probs = []
            cal_log_probs = []
            padding_mask = None
            count_reward = None
            past_key_values = None


            for idx in range(sample_length):

                actions = torch.cat(
                    [
                        actions,
                        torch.zeros((num_envs, act_dim), device=device).reshape(
                            num_envs, -1, act_dim
                        ),
                    ],
                    dim=1,
                )

                rewards = torch.cat(
                    [
                        rewards,
                        torch.zeros((num_envs, 1), device=device).reshape(num_envs, -1, 1),
                    ],
                    dim=1,
                )

                with torch.no_grad():
                    state_pred, action_dist, reward_pred, _ = model.get_predictions(
                        (states.to(dtype=torch.float32) - state_mean) / state_std,
                        actions.to(dtype=torch.float32),
                        rewards.to(dtype=torch.float32),
                        target_return.to(dtype=torch.float32),
                        timesteps.to(dtype=torch.long),
                        num_envs=num_envs,
                        use_cache=False,
                        layer_past=past_key_values
                    )


                action = action_dist.sample()#.reshape(num_envs, -1, act_dim)[:, -1]
                action = action.clamp(*model.action_range)
                if idx < subtraj_len:
                    log_probs.append(action_dist.log_likelihood(action)[:, -1] * torch.from_numpy(unfinished).to(device))
                    cal_log_probs.append(action_dist.log_likelihood(action)[:, -1] * torch.from_numpy(unfinished).to(device))


                action = action.reshape(num_envs, -1, act_dim)[:, -1]

                if use_mean or idx >= subtraj_len:

                    action = action_dist.mean.reshape(num_envs, -1, act_dim)[:, -1]

                    action = action.clamp(*model.action_range)

                state, reward, done, _ = envs.step(action.detach().cpu().numpy())

                state = (
                    torch.from_numpy(state).to(device=device).reshape(num_envs, -1, state_dim)
                )
                states = torch.cat([states, state], dim=1)
                reward = torch.from_numpy(reward).to(device=device).reshape(num_envs, 1)
                reward[np.logical_not(unfinished).tolist()] = 0
                state[np.logical_not(unfinished).tolist()] = 0
                action[np.logical_not(unfinished).tolist()] = 0
                rewards[:, -1] = reward
                actions[:, -1] = action


                if count_reward is None:
                    count_reward = reward.detach().cpu().numpy()

                else:
                    if idx < subtraj_len:
                        count_reward = count_reward + (reward.detach().cpu().numpy())
                    else:
                        count_reward = count_reward + ((discount ** (idx - subtraj_len)) * reward.detach().cpu().numpy())

                if mode != "delayed":
                    pred_return = target_return[:, -1] - (reward * reward_scale)
                else:
                    pred_return = target_return[:, -1]
                target_return = torch.cat(
                    [target_return, pred_return.reshape(num_envs, -1, 1)], dim=1
                )
                timesteps = torch.cat(
                    [
                        timesteps,
                        torch.ones((num_envs, 1), device=device, dtype=torch.long).reshape(
                            num_envs, 1
                        )
                        *((torch.from_numpy(tstep).to(device) + idx) + 1)
                    ],
                    dim=1,
                )

                if idx < subtraj_len:
                    mask = np.zeros([num_envs, 1])
                    mask[unfinished] = 1
                    if padding_mask is None:
                        padding_mask = mask
                    else:
                        padding_mask = np.concatenate([padding_mask, mask], axis=1)

                if idx == subtraj_len - 1:
                    log_probs = torch.stack(log_probs, dim=1)
                    reset_states.append(states[:, -(subtraj_len + 1)-(eval_length - 1):-1 ])
                    reset_actions.append(actions[:, -(subtraj_len)-(eval_length - 1):])
                    reset_reward.append(rewards[:, -(subtraj_len)-(eval_length - 1):])
                    reset_rtg.append(target_return[:, -(subtraj_len + 1)-(eval_length - 1):-1])
                    reset_timesteps.append(timesteps[:, -(subtraj_len + 1)-(eval_length - 1):-1])
                    reset_mask.append(np.concatenate([np.ones((num_envs, min(actions.shape[1] - subtraj_len, eval_length - 1))), padding_mask], axis=1))
                    reset_probs.append(log_probs)

                if np.any(done):
                    ind = np.where(done)[0]
                    unfinished[ind] = False

                if not np.any(unfinished):
                    break
            
            count_reward = count_reward.reshape(num_envs, -1)

            grpo_rewards.append(count_reward)


        grpo_rewards = torch.from_numpy(np.stack(grpo_rewards).reshape(sample_num, num_envs))
        print(print(grpo_rewards[:, :2].T))
        grpo_rewards_mean = grpo_rewards.mean(dim=0, keepdim=True)
        grpo_rewards_std = grpo_rewards.std(dim=0, keepdim=True)
        grpo_rewards = (grpo_rewards - grpo_rewards_mean)
        no_std_idx = torch.abs(grpo_rewards) < clip
        no_std=grpo_rewards[no_std_idx]
        grpo_rewards = grpo_rewards / (grpo_rewards_std + 1e-8)
        grpo_rewards[no_std_idx] = 0
        print(grpo_rewards[:, :2].T)
        reset_rewards.append(grpo_rewards.reshape(-1, 1))


    print(clip)
    actions = ori_actions
    states = ori_states
    rewards = ori_rewards
    target_return = ori_target_return
    timesteps = ori_timesteps

    reset_actions = torch.stack(reset_actions).detach().cpu().numpy() # [total_samples, traj_num, num_envs, action_dim]
    reset_states = torch.stack(reset_states).detach().cpu().numpy()
    reset_reward = torch.stack(reset_reward).detach().cpu().numpy()
    reset_rtg = torch.stack(reset_rtg).detach().cpu().numpy()
    reset_timesteps = torch.stack(reset_timesteps).detach().cpu().numpy()
    reset_mask = np.stack(reset_mask)
    reset_probs = torch.stack(reset_probs).detach().cpu().numpy()
    reset_rewards = torch.stack(reset_rewards).reshape(-1, 1).detach().cpu().numpy()  # [total_samples, traj_num, num_envs, 1]

    trajectories = []
    for ii in range(reset_actions.shape[0]):
        for iii in range(reset_actions.shape[1]):
            if reset_rewards[iii + ii * reset_actions.shape[1]] == 0:
                continue
            length = reset_actions[ii, iii].shape[0]
            traj = {
                "actions": reset_actions[ii, iii],
                "states": reset_states[ii, iii],
                "rewards": reset_reward[ii, iii],
                "target_return": reset_rtg[ii, iii],
                "timesteps": reset_timesteps[ii, iii],
                "terminals": np.zeros(length),
                "atj": reset_rewards[iii + ii * reset_actions.shape[1]],
                "padding_mask": reset_mask[ii, iii],
                "old_prob": reset_probs[ii, iii]
            }
            trajectories.append(traj)

    print(len(trajectories))
    return trajectories


import d4rl
import gym
from gym import Wrapper


def discount_cumsum(x, gamma):
    x = x.squeeze()
    ret = torch.zeros_like(x)
    ret[:, -1] = x[:, -1]
    for t in reversed(range(x.shape[1] - 1)):
        ret[:, t] = x[:, t] + gamma * ret[:, t + 1]
    return ret


def tensor_index(tensor, index, dimension, eval_context):
    max_len = eval_context
    indexed = []
    if dimension == 3:
        for idx in range(len(tensor)):
            tensor_idx = tensor[idx]
            tensor_idx = tensor_idx[:index[idx]+1, :]
            if tensor_idx.shape[0] > max_len:
                max_len = tensor_idx.shape[0]
            indexed.append(tensor_idx)

        for idx in range(len(indexed)):
            if indexed[idx].shape[0] < max_len:
                indexed[idx] = torch.cat(
                    [torch.zeros((max_len - indexed[idx].shape[0], indexed[idx].shape[1])).to(tensor.device),
                     indexed[idx]
                     ]
                )


    if dimension == 2:
        for idx in range(len(tensor)):
            tensor_idx = tensor[idx]
            tensor_idx = tensor_idx[:index[idx]+1]
            if tensor_idx.shape[0] > max_len:
                max_len = tensor_idx.shape[0]
            indexed.append(tensor_idx)

        for idx in range(len(indexed)):
            if indexed[idx].shape[0] < max_len:
                if len(indexed[idx].shape) == 2:
                    indexed[idx] = torch.cat(
                        [torch.zeros((max_len - indexed[idx].shape[0]), 1).to(tensor.device),
                         indexed[idx]
                         ]
                    )
                else:
                    indexed[idx] = torch.cat(
                        [torch.zeros((max_len - indexed[idx].shape[0])).to(tensor.device),
                         indexed[idx]
                         ]
                    )

    indexed = torch.stack(indexed).to(tensor.device)
    return indexed




@torch.no_grad()
def real_vec_evaluate_episode_rtg(
    algo,
    vec_env,
    state_dim,
    act_dim,
    model,
    target_return: list,
    max_ep_len=1000,
    reward_scale=0.001,
    state_mean=0.0,
    state_std=1.0,
    device="cuda",
    mode="normal",
    use_mean=False,
):
    assert len(target_return) == vec_env.num_envs

    model.eval()
    model.to(device=device)

    state_mean = torch.from_numpy(state_mean).to(device=device)
    state_std = torch.from_numpy(state_std).to(device=device)

    num_envs = vec_env.num_envs
    state = vec_env.reset()

    # we keep all the histories on the device
    # note that the latest action and reward will be "padding"
    states = (
        torch.from_numpy(state)
        .reshape(num_envs, state_dim)
        .to(device=device, dtype=torch.float32)
    ).reshape(num_envs, -1, state_dim)

    actions = torch.zeros(0, device=device, dtype=torch.float32)
    rewards = torch.zeros(0, device=device, dtype=torch.float32)
    log_probs = torch.zeros(0, device=device, dtype=torch.float32)

    ep_return = target_return
    target_return = torch.tensor(ep_return, device=device, dtype=torch.float32).reshape(
        num_envs, -1, 1
    )
    timesteps = torch.tensor([0] * num_envs, device=device, dtype=torch.long).reshape(
        num_envs, -1
    )

    # episode_return, episode_length = 0.0, 0
    episode_return = np.zeros((num_envs, 1)).astype(float)
    episode_length = np.full(num_envs, np.inf)

    unfinished = np.ones(num_envs).astype(bool)
    frames = []
    layer_past = None
    for t in range(max_ep_len):

        # add padding
        actions = torch.cat(
            [
                actions,
                torch.zeros((num_envs, act_dim), device=device).reshape(
                    num_envs, -1, act_dim
                ),
            ],
            dim=1,
        )

        log_probs = torch.cat(
            [
                rewards,
                torch.zeros((num_envs, 1), device=device).reshape(num_envs, -1, 1),
            ],
            dim=1,
        )

        rewards = torch.cat(
            [
                rewards,
                torch.zeros((num_envs, 1), device=device).reshape(num_envs, -1, 1),
            ],
            dim=1,
        )

        state_pred, action_dist, reward_pred, _ = model.get_predictions(
            (states.to(dtype=torch.float32) - state_mean) / state_std,
            actions.to(dtype=torch.float32),
            rewards.to(dtype=torch.float32),
            target_return.to(dtype=torch.float32),
            timesteps.to(dtype=torch.long),
            num_envs=num_envs,
            use_cache=False,
            layer_past=layer_past
        )
        state_pred = state_pred.detach().cpu().numpy().reshape(num_envs, -1)
        reward_pred = reward_pred.detach().cpu().numpy().reshape(num_envs)

        # the return action is a SquashNormal distribution

        action = action_dist.sample().reshape(num_envs, -1, act_dim)

        log_prob = action_dist.log_prob(action)
        action = action[:, -1]
        log_prob = log_prob[:, -1].sum(axis=-1)

        if use_mean:
            action = action_dist.mean.reshape(num_envs, -1, act_dim)[:, -1]
        action = action.clamp(*model.action_range)

        state, reward, done, _ = vec_env.step(action.detach().cpu().numpy())
        # frame = vec_env.render()
        # frames.append(frame)

        # eval_env.step() will execute the action for all the sub-envs, for those where
        # the episodes have terminated, the envs will be reset. Hence we use
        # "unfinished" to track whether the first episode we roll out for each sub-env is
        # finished. In contrast, "done" only relates to the current episode
        episode_return[unfinished] += reward[unfinished].reshape(-1, 1)

        actions[:, -1] = action
        state = (
            torch.from_numpy(state).to(device=device).reshape(num_envs, -1, state_dim)
        )
        states = torch.cat([states, state], dim=1)
        reward = torch.from_numpy(reward).to(device=device).reshape(num_envs, 1)
        rewards[:, -1] = reward
        log_prob = log_prob.to(device=device).reshape(num_envs, 1)
        log_probs[:, -1] = log_prob

        if mode != "delayed":
            pred_return = target_return[:, -1] - (reward * reward_scale)
        else:
            pred_return = target_return[:, -1]
        target_return = torch.cat(
            [target_return, pred_return.reshape(num_envs, -1, 1)], dim=1
        )

        timesteps = torch.cat(
            [
                timesteps,
                torch.ones((num_envs, 1), device=device, dtype=torch.long).reshape(
                    num_envs, 1
                )
                * (t + 1),
            ],
            dim=1,
        )


        if t == max_ep_len - 1:
            done = np.ones(done.shape).astype(bool)

        if np.any(done):
            ind = np.where(done)[0]
            unfinished[ind] = False
            episode_length[ind] = np.minimum(episode_length[ind], t + 1)

        if not np.any(unfinished):
            break


    trajectories = []
    for ii in range(num_envs):
        ep_len = episode_length[ii].astype(int)
        terminals = np.zeros(ep_len)
        terminals[-1] = 1
        traj = {
            "observations": states[ii].detach().cpu().numpy()[:ep_len],
            "actions": actions[ii].detach().cpu().numpy()[:ep_len],
            "rewards": rewards[ii].detach().cpu().numpy()[:ep_len],
            "log_probs": log_probs[ii].detach().cpu().numpy()[:ep_len],
            "terminals": terminals,
            "return": torch.sum(rewards[ii][:ep_len]).detach().cpu().numpy()
        }
        trajectories.append(traj)
        print(traj["return"])

    return (
        episode_return.reshape(num_envs),
        episode_length.reshape(num_envs),
        trajectories,
    )