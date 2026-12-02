import copy
import numpy as np
import torch
import time

from torch.utils.tensorboard import SummaryWriter

from decision_transformer.models.decision_transformer import SquashedNormal

import torch
from collections import defaultdict

class SequenceTrainer:
    def __init__(
            self,
            algo,
            model,
            optimizer,
            log_temperature_optimizer,
            state_mean,
            state_std,
            critic,
            gamma,
            critic_optimizer=None,
            eval_length=5,
            subtraj_length=20,
            scheduler=None,
            device="cuda",

    ):
        self.algo = algo
        self.model = model
        self.optimizer = optimizer
        self.log_temperature_optimizer = log_temperature_optimizer
        self.eval_length = eval_length
        self.subtraj_length = subtraj_length
        self.scheduler = scheduler
        self.device = device
        self.start_time = time.time()
        self.entro_reg = 0.01
        self.tau=0.005
        self.critic = critic
        self.critic_target = copy.deepcopy(self.critic).to(device)
        self.model_target = copy.deepcopy(self.model).to(device)
        self.gamma = gamma
        self.critic_optimizer = critic_optimizer
        self.state_mean = state_mean
        self.state_std = state_std
        self.lam = 0.95
        self.reward_scale = 0.001

    def train_iteration(
            self,
            loss_fn,
            dataloader,
            eval_fns,
            evaluate,
            logger
    ):

        losses, nlls, entropies = [], [], []
        logs = dict()
        train_start = time.time()

        steps = 0
        writer = (
            SummaryWriter(logger.log_path)
        )

        self.model.train()
        for iii, trajs in enumerate(dataloader):
            print(iii)
            loss, nll, entropy = self.train_step_stochastic(loss_fn, trajs)
            losses.append(loss)
            nlls.append(nll)
            entropies.append(entropy)

        logs["time/training"] = time.time() - train_start
        logs["training/train_loss_mean"] = np.mean(losses)
        logs["training/train_loss_std"] = np.std(losses)
        logs["training/nll"] = nlls[-1]
        logs["training/entropy"] = entropies[-1]
        logs["training/temp_value"] = self.model.temperature().detach().cpu().item()

        return logs

    def train_step_stochastic(self, loss_fn, trajs):
        (
            states,
            actions,
            nsns,
            rewards,
            dones,
            rtg,
            timesteps,
            ordering,
            padding_mask,
        ) = trajs

        states = states.to(self.device)
        actions = actions.to(self.device)
        nsns = nsns.to(self.device)
        rewards = rewards.to(self.device)
        dones = dones.to(self.device)
        rtg = rtg.to(self.device)
        timesteps = timesteps.to(self.device)
        ordering = ordering.to(self.device)
        padding_mask = padding_mask.to(self.device)

        action_target = torch.clone(actions)

        logs = dict()


        if self.algo == "PPO":
            # critic only
            self.V_critic_step_noTDlambda(trajs, logs)  # you should not use RTG here because it is scaled

        _, action_preds, _, _ = self.model.forward(
            states,
            actions,
            rewards,
            rtg[:, :-1],
            timesteps,
            ordering,
            padding_mask=padding_mask,
        )


        loss, nll, entropy = loss_fn(
            action_preds,  # a_hat_dist
            action_target,
            # log_probs,
            # entropies,
            padding_mask,
            self.model.temperature().detach(),  # no gradient taken here
        )
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.20)
        self.optimizer.step()


        self.log_temperature_optimizer.zero_grad()
        temperature_loss = (
            self.model.temperature() * (entropy - self.model.target_entropy).detach()
        )
        temperature_loss.backward()
        self.log_temperature_optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        return (
            loss.detach().cpu().item(),
            nll.detach().cpu().item(),
            entropy.detach().cpu().item(),
        )


    def update_TD_lambda_by_buffer(self, online_buffer, ignore_exist=False):
        t0 = time.time()
        for i in range(len(online_buffer.trajectories)):
            if ignore_exist and 'target' in online_buffer.trajectories[i]: continue

            states = online_buffer.trajectories[i]["observations"]
            rewards = online_buffer.trajectories[i]['rewards'] * self.reward_scale

            states = torch.from_numpy((states - self.state_mean) / (self.state_std + 1e-8)).to(self.device).float()

            actions = torch.from_numpy(online_buffer.trajectories[i]['actions']).to(
                self.device).float()

            timesteps = torch.tensor([i for i in range(online_buffer.trajectories[i]['actions'].shape[0])]).to(
                self.device)
            dones = torch.from_numpy(online_buffer.trajectories[i]['terminals']).to(self.device) if 'terminals' in \
                                                                                                    online_buffer.trajectories[
                                                                                                        i] else torch.from_numpy(
                online_buffer.trajectories[i]['dones']).to(self.device)

            if self.critic.time_aware == 0:
                V = self.critic(states, None)
            else:
                V = self.critic(states, None, timesteps)

            NS = torch.from_numpy((online_buffer.trajectories[i]['next_observations'][-1] - self.state_mean) / (
                        self.state_std + 1e-8)).to(self.device).float()

            def process_segment(reward, value, lam, NS):
                disc_return = np.zeros(reward.shape[0])
                gae = 0
                gamma = self.gamma
                for t in reversed(range(reward.shape[0])):
                    d = dones[t].item()  # (t == reward.shape[0] - 1) #???
                    if d:
                        delta = reward[t] - value[t]
                    else:
                        if t + 1 >= reward.shape[0]:
                            VV = self.critic(NS,
                                             None).detach().cpu().numpy()  # action is never used for the methods that uses TD_lambda
                        else:
                            VV = value[t + 1]
                        delta = reward[t] + gamma * VV - value[t]
                    # print("delta:", delta, "gae:", gae, "d:", d, "lam:", lam)
                    gae = delta + gamma * lam * (1 - d) * gae
                    disc_return[t] = gae + value[t]
                return disc_return

            online_buffer.trajectories[i]['old_V'] = V.detach().cpu().numpy()
            online_buffer.trajectories[i]['target'] = process_segment(rewards, V.detach().cpu().numpy(), self.lam, NS)
            t1 = time.time()
        print("update buffer time:", t1 - t0)

        print("updated!")


    def ppo_update_log_likelihood_by_buffer(self, online_buffer, ignore_exist=False):
        t0 = time.time()
        for i in range(0, len(online_buffer.trajectories), 32):
            states = []
            rewards = []
            actions = []
            padding_mask = []
            rtg = []
            timesteps = []
            for ii in range(i, min(len(online_buffer.trajectories), i+32)):
                states0 = torch.from_numpy((online_buffer.trajectories[ii]["observations"] - self.state_mean) / (self.state_std + 1e-8)).to(self.device).float()
                rewards0 = online_buffer.trajectories[ii]['rewards'] * self.reward_scale
                actions0 = torch.from_numpy(online_buffer.trajectories[ii]['actions']).to(self.device).float()
                padding_mask0 = torch.ones(states0.shape[0]).to(self.device)
                rtg0 = torch.from_numpy(online_buffer.trajectories[ii]['target_return']).to(self.device)*self.reward_scale
                timesteps0 = torch.tensor([i for i in range(online_buffer.trajectories[ii]['actions'].shape[0])]).to(self.device)
                tlen = states0.shape[0]
                max_len = 1000

                if tlen < max_len:
                    pad_len = max_len - tlen

                    states0 = torch.cat([
                        torch.zeros((pad_len, states0.shape[1]), device=self.device),
                        states0
                    ], dim=0)

                    actions0 = torch.cat([
                        torch.zeros((pad_len, actions0.shape[1]), device=self.device),
                        actions0
                    ], dim=0)


                    rewards0 = np.concatenate([np.zeros((pad_len, 1)), rewards0])

                    rtg0 = torch.cat([
                        torch.zeros((pad_len), device=self.device),
                        rtg0
                    ], dim=0)

                    timesteps0 = torch.cat([
                        torch.zeros(pad_len, device=self.device),
                        timesteps0
                    ], dim=0)

                    padding_mask0 = torch.cat([
                        torch.zeros(pad_len, device=self.device),
                        torch.ones(tlen, device=self.device)
                    ], dim=0)

                states.append(states0)
                rewards.append(rewards0)
                actions.append(actions0)
                padding_mask.append(padding_mask0)
                rtg.append(rtg0)
                timesteps.append(timesteps0)


            states = torch.stack(states)
            actions = torch.stack(actions)
            padding_mask = torch.stack(padding_mask)
            rtg = torch.stack(rtg)
            rewards = np.stack(rewards)
            timesteps = torch.stack(timesteps)
            log_probs = []
            layer_past = None
            if len(states.shape) < 3:
                states=states.unsqueeze(0)
                actions=actions.unsqueeze(0)
                rewards=rewards[np.newaxis, :]
                rtg=rtg.unsqueeze(0)[:, :-1]
                timesteps=timesteps.unsqueeze(0)
                padding_mask=padding_mask.unsqueeze(0)
            with torch.no_grad():
                for ii in range(self.eval_length, actions.shape[1] + 1):
                    _, action_preds, _, _ = self.model.get_predictions(
                        states[:, :ii],
                        actions[:, :ii],
                        rewards[:, :ii],
                        rtg[:, :-1][:, :ii],
                        timesteps[:, :ii],
                        padding_mask=padding_mask[:, :ii],
                        num_envs = states.shape[0],
                        use_cache=False,
                        layer_past=layer_past
                    )
                    lp = (action_preds.log_likelihood(torch.cat([torch.zeros_like(actions)[:, :self.eval_length-1],
                                                                            actions[:, ii - 1].unsqueeze(1)], dim=1))[:, -1]) * padding_mask[:, ii-1]

                    log_probs.append(lp)
            log_probs_token = torch.stack(log_probs, dim=1)
            for idx, ii in enumerate(range(i, min(len(online_buffer.trajectories), i+32))):
                if ignore_exist and 'new_prob' in online_buffer.trajectories[ii]: continue
                online_buffer.trajectories[ii]['new_prob'] = log_probs_token[idx][-online_buffer.trajectories[ii]['actions'].shape[0]:].squeeze().detach().cpu().numpy()
        print("updated!")


    def update_log_likelihood_by_buffer(self, online_buffer, ignore_exist=False):
        t0 = time.time()
        for i in range(0, len(online_buffer.trajectories), 256):
            states = []
            rewards = []
            actions = []
            padding_mask = []
            rtg = []
            timesteps = []
            for ii in range(i, min(len(online_buffer.trajectories), i+256)):
                states.append(torch.from_numpy((online_buffer.trajectories[ii]["states"] - self.state_mean) / (self.state_std + 1e-8)).to(self.device).float())
                rewards.append(online_buffer.trajectories[ii]['rewards'] * self.reward_scale)
                actions.append(torch.from_numpy(online_buffer.trajectories[ii]['actions']).to(self.device).float())
                padding_mask.append(torch.from_numpy(online_buffer.trajectories[ii]['padding_mask']).to(self.device))
                rtg.append(torch.from_numpy(online_buffer.trajectories[ii]['target_return']).to(self.device)*self.reward_scale)
                timesteps.append(torch.tensor([i for i in range(online_buffer.trajectories[i]['actions'].shape[0])]).to(self.device))


            states = torch.stack(states)
            actions = torch.stack(actions)
            padding_mask = torch.stack(padding_mask)
            rtg = torch.stack(rtg)
            rewards = np.stack(rewards)
            timesteps = torch.stack(timesteps)

            log_probs = []
            layer_past = None
            if len(states.shape) < 3:
                states=states.unsqueeze(0)
                actions=actions.unsqueeze(0)
                rewards=rewards[np.newaxis, :]
                rtg=rtg.unsqueeze(0)[:, :-1]
                timesteps=timesteps.unsqueeze(0)
                padding_mask=padding_mask.unsqueeze(0)
            with torch.no_grad():
                for ii in range(self.eval_length, actions.shape[1] + 1):
                    _, action_preds, _, _ = self.model.get_predictions(
                        states[:, :ii],
                        actions[:, :ii],
                        rewards[:, :ii],
                        rtg[:, :-1][:, :ii],
                        timesteps[:, :ii],
                        padding_mask=padding_mask[:, :ii],
                        num_envs = states.shape[0],
                        use_cache=False,
                        layer_past=layer_past
                    )
                    lp = (action_preds.log_likelihood(torch.cat([torch.zeros_like(actions)[:, :self.eval_length-1],
                                                                            actions[:, ii - 1].unsqueeze(1)], dim=1))[:, -1]) * padding_mask[:, ii-1]

                    log_probs.append(lp)
            log_probs_token = torch.stack(log_probs, dim=1)
            for idx, ii in enumerate(range(i, min(len(online_buffer.trajectories), i+256))):
                if ignore_exist and 'old_prob' in online_buffer.trajectories[ii]: continue
                online_buffer.trajectories[ii]['old_prob'] = log_probs_token[idx].squeeze()
        print("updated!")


    def V_critic_step_noTDlambda(self, trajs, logs):
        for i in range(len(trajs)):
            trajs[i] = trajs[i].to(self.device)
        (
            states,
            actions,
            next_states,
            rewards,
            dones,
            rtg,
            timesteps,
            ordering,
            padding_mask,
        ) = trajs
        if self.critic.time_aware == 0:
            V = self.critic(states, None)
            next_V = self.critic(next_states, None)
        else:
            V = self.critic(states, None, timesteps)
            next_V = self.critic(next_states, None)
        # shape: BS * K * 1
        # print(V.shape, rtg[:, :-1, :].shape)
        # critic_loss = ((V - rtg[:, :-1, :]) ** 2).mean()# note rtg is scaled and no gamma so it should not be used here
        assert V.shape == rewards.shape and rewards.shape == next_V.shape and next_V.shape == V.shape, "Error!"
        # print(V.shape, next_V.shape, rewards.shape, dones.shape)
        # exit(0)
        critic_loss = ((V - (rewards + (1 - dones.unsqueeze(-1)) * next_V)) ** 2).mean()
        print(critic_loss)
        # print(V[:2].reshape(-1), rewards[:2].reshape(-1), critic_loss)
        if logs is not None:
            logs["training/V_mean"] = V.mean().item()
            logs["training/V_std"] = V.std().item()
            logs["training/critic_MSE_loss"] = critic_loss
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

    def compute_old_probs(self, reset_buffer):
        state_mean = np.array(self.state_mean)
        state_std = np.array(self.state_std)
        states = []
        rewards = []
        actions = []
        rtg = []
        padding_mask = []
        idx = []
        for i in range(len(reset_buffer.trajectories)):
            if "old_prob" in reset_buffer.trajectories[i].keys():
                continue
            states.append(torch.from_numpy((reset_buffer.trajectories[i]["states"] - state_mean) / (state_std + 1e-8)))
            rewards.append(torch.from_numpy(reset_buffer.trajectories[i]['rewards']))
            actions.append(torch.from_numpy(reset_buffer.trajectories[i]['actions']))
            rtg.append(torch.from_numpy(reset_buffer.trajectories[i]['target_return']))
            padding_mask.append(torch.from_numpy(reset_buffer.trajectories[i]['padding_mask']))
            idx.append(i)

        states = torch.stack(states).to(device=self.device, dtype=torch.float32)
        rewards = torch.stack(rewards).to(device=self.device, dtype=torch.float32)
        actions = torch.stack(actions).to(device=self.device, dtype=torch.float32)
        rtg = torch.stack(rtg).to(device=self.device, dtype=torch.float32)
        padding_mask = torch.stack(padding_mask).to(device=self.device)
        with  torch.no_grad():
            _, action_preds, _, _ = self.model.forward(
            states,
            actions,
            rewards,
            rtg,
            None,
            None,
            padding_mask=padding_mask,
            )

        log_probs = action_preds.log_likelihood(actions)
        log_probs = log_probs[:, self.eval_length-1:]
        for ii, i in enumerate(idx):
            reset_buffer.trajectories[i]['old_prob'] = log_probs[ii]


    def GRPO_train_iteration(
        self,
        loss_fn,
        dataloader,
        ref_model,
        old_model,
        buffer
    ):

        # self.update_log_likelihood_by_buffer(buffer, ignore_exist=True)

        losses, nlls, entropies, kl, pl = [], [], [], [], []
        logs = dict()
        train_start = time.time()
        entropy = np.zeros(1)
        entropy_reg = 0.1

        # self.compute_old_probs(buffer)

        self.model.train()
        for _, trajs in enumerate(dataloader):
            # if trajs[0].shape[0] < 384:
            #     continue

            loss, kl_, entropy, policy_loss, entropy_reg = self.GRPO_train_step_stochastic(loss_fn, trajs, ref_model, old_model)
            losses.append(loss)
            entropies.append(entropy)
            kl.append(kl_)
            pl.append(policy_loss)

        logs["time/training"] = time.time() - train_start
        logs["training/train_loss_mean"] = np.mean(losses)
        logs["training/train_loss_std"] = np.std(losses)
        logs["training/kl_mean"] = np.mean(kl)
        logs["training/kl_std"] = np.std(kl)
        logs["training/entropy_mean"] = np.mean(entropy)
        logs["training/entropy_reg"] = entropy_reg
        logs["training/policy_loss_mean"] = np.mean(pl)
        logs["training/policy_loss_std"] = np.std(pl)
        logs["training/temp_value"] = self.model.temperature().detach().cpu().item()

        return logs, np.mean(kl)

    def GRPO_train_step_stochastic(self, loss_fn, trajs, ref_model, old_model):
        (
            states,
            actions,
            rewards,
            dones,
            rtg,
            atj,
            old_log_probs,
            timesteps,
            ordering,
            padding_mask
        ) = trajs
        batch_size = states.shape[0]
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        rtg = rtg.to(self.device)
        timesteps = timesteps.to(self.device)
        ordering = ordering.to(self.device)
        padding_mask = padding_mask.to(self.device)
        atj = atj.to(self.device)
        old_log_probs = old_log_probs.to(self.device)


        # tracker = ActivationTracker(model=self.model)
        log_probs = []
        entropies = []
        layer_past = None
        for ii in range(self.eval_length, actions.shape[1] + 1):

            _, action_preds, _, _ = self.model.get_predictions(
                states[:, :ii],
                actions[:, :ii],
                rewards[:, :ii],
                rtg[:, :-1][:, :ii],
                timesteps[:, :ii],
                padding_mask=padding_mask[:, :ii],
                num_envs = batch_size,
                use_cache=False,
                layer_past=layer_past
            )

            lp = (action_preds.log_likelihood(torch.cat([torch.zeros_like(actions)[:, :self.eval_length-1],
                                                                     actions[:, ii - 1].unsqueeze(1)], dim=1))[:, -1]) * padding_mask[:, ii-1]
            entropy = action_preds.entropy()[:, -1] * padding_mask[:, ii-1]

            log_probs.append(lp)
            entropies.append(entropy)

        log_probs_token = torch.stack(log_probs, dim=1)
        entropies = torch.stack(entropies, dim=1)#.mean()

        ref_log_probs = 0
        ref_log_probs_token = []
        with torch.no_grad():
            layer_past = None
            for ii in range(self.eval_length, actions.shape[1] + 1):
                _, ref_action_preds, _, _ = ref_model.get_predictions(
                    states[:, :ii],
                    actions[:, :ii],
                    rewards[:, :ii],
                    rtg[:, :-1][:, :ii],
                    timesteps[:, :ii],
                    padding_mask=padding_mask[:, :ii],
                    num_envs=batch_size,
                    use_cache=False,
                    layer_past=layer_past
                )

                ref_log_probs_token.append(ref_action_preds.log_likelihood(torch.cat([torch.zeros_like(actions)[:, :self.eval_length-1],
                                                                     actions[:, ii - 1].unsqueeze(1)], dim=1))[:,
                              -1] * padding_mask[:, ii - 1])

            ref_log_probs_token = torch.stack(ref_log_probs_token, dim=1)


        # import pdb
        # pdb.set_trace()
        print(ref_log_probs_token.shape, log_probs_token.shape)

        ref_ratio = torch.exp(torch.clamp(ref_log_probs_token - log_probs_token, -5, 5))
        kl_div = torch.mean(ref_ratio - torch.log(ref_ratio) - 1)

        print("kl_div:",  kl_div)

        with torch.autograd.detect_anomaly():
            loss, entropy, kl_div, policy_loss, left_size = loss_fn(
                entropies,
                old_log_probs.detach(),
                kl_div,
                log_probs_token,
                atj,
                self.model.temperature().detach(),
                padding_mask[:, self.eval_length-1:],
            )

            total_norm = 0
            for param in self.model.parameters():
                if param.grad is not None:
                    param_norm = param.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5
            print(f"Gradient norm before clipping: {total_norm}")


            self.optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)


            self.optimizer.step()

            self.log_temperature_optimizer.zero_grad()
            temperature_loss = (
                    self.model.temperature() * (entropy - self.model.target_entropy).detach()
            )
            temperature_loss.backward()
            self.log_temperature_optimizer.step()

            self.scheduler.step()
            print(f"LR: {self.optimizer.param_groups[0]['lr']}")

        with torch.no_grad():
            log_probs = []
            for ii in range(self.eval_length, actions.shape[1] + 1):

                _, action_preds, _, _ = self.model.get_predictions(
                    states[:, :ii],
                    actions[:, :ii],
                    rewards[:, :ii],
                    rtg[:, :-1][:, :ii],
                    timesteps[:, :ii],
                    padding_mask=padding_mask[:, :ii],
                    num_envs = batch_size,
                    use_cache=False,
                    layer_past=layer_past
                )

                lp = (action_preds.log_likelihood(torch.cat([torch.zeros_like(actions)[:, :self.eval_length-1],
                                                                        actions[:, ii - 1].unsqueeze(1)], dim=1))[:, -1]) * padding_mask[:, ii-1]
                log_probs.append(lp)
            log_probs_token = torch.stack(log_probs, dim=1)
            log_probs = log_probs_token

            assert log_probs.shape == old_log_probs.shape, "Error!"
            ratio = torch.exp(torch.clamp((log_probs * (padding_mask>0).float()).sum(-1) - (old_log_probs * (padding_mask>0).float()).sum(-1).detach(), -10, 10))
            print("after ratios: ", ratio.mean())
            print("after plain ratios: ", torch.abs(ratio - 1.0).mean())
            print("after revert ratios: ", torch.abs(torch.exp(torch.clamp((old_log_probs * (padding_mask>0).float()).sum(-1) - (log_probs * (padding_mask>0).float()).sum(-1).detach(), -10, 10)) - 1.0).mean())
            print("after token ratios: ", torch.abs(torch.exp(torch.clamp((log_probs * (padding_mask>0).float()) - (old_log_probs * (padding_mask>0).float()).detach(), -10, 10)) - 1.0).mean())
            print("after revert token ratios: ", torch.abs(torch.exp(torch.clamp((old_log_probs * (padding_mask>0).float()) - (log_probs * (padding_mask>0).float()).detach(), -10, 10)) - 1.0).mean())

        return (
            loss.detach().cpu().item(),
            kl_div.detach().cpu().item(),
            entropy.detach().cpu().item(),
            policy_loss.detach().cpu().item(),
            self.model.temperature().detach()
        )


    def PPO_train_critic(
        self,
        dataloader,
        buffer
    ):
        
        self.update_TD_lambda_by_buffer(buffer, ignore_exist=False)  # should only be triggered once
        for _, trajs in enumerate(dataloader):
            (
            states,
            actions,
            nsns,
            rewards,
            dones,
            rtg,
            timesteps,
            ordering,
            padding_mask,
            _,
            V_target,
            ) = trajs

            states = states.to(self.device)
            actions = actions.to(self.device)
            nsns = nsns.to(self.device)
            rewards = rewards.to(self.device)
            dones = dones.to(self.device)
            rtg = rtg.to(self.device)
            timesteps = timesteps.to(self.device)
            ordering = ordering.to(self.device)
            padding_mask = padding_mask.to(self.device)
            V_target = V_target.to(self.device)

            if _ % 4 == 0:
                self.update_TD_lambda_by_buffer(buffer, ignore_exist=False)  # should only be triggered once


            # critic loss
            if self.critic.time_aware == 0:
                V = self.critic(states, None)
            else:
                V = self.critic(states, None, timesteps)
            critic_loss = 0.5 * ((V - V_target) ** 2)[padding_mask > 0].mean()
            print(critic_loss)
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()



    def PPO_train_iteration(
        self,
        dataloader,
        ref_model,
        old_model,
        buffer,
    ):

        losses, nlls, entropies, kl, pl = [], [], [], [], []
        logs = dict()
        train_start = time.time()
        entropy = np.zeros(1)
        entropy_reg = 0.1

        # for trajs in dataloader_critic:
        #     self.V_critic_step_noTDlambda(trajs, None)

        self.update_TD_lambda_by_buffer(buffer, ignore_exist=False)  # should only be triggered once
        self.ppo_update_log_likelihood_by_buffer(buffer, ignore_exist=True)

        self.model.train()
        for _, trajs in enumerate(dataloader):
            (
            states,
            actions,
            nsns,
            rewards,
            dones,
            rtg,
            timesteps,
            ordering,
            padding_mask,
            old_log_probs,
            weight,
            V_old,
            V_target,
            ) = trajs

            loss, kl_, entropy, policy_loss, entropy_reg = self.PPO_train_step_stochastic(0, trajs, ref_model, old_model)
            losses.append(loss)
            entropies.append(entropy)
            kl.append(kl_)
            pl.append(policy_loss)

        logs["time/training"] = time.time() - train_start
        logs["training/train_loss_mean"] = np.mean(losses)
        logs["training/train_loss_std"] = np.std(losses)
        logs["training/kl_mean"] = np.mean(kl)
        logs["training/kl_std"] = np.std(kl)
        logs["training/entropy_mean"] = np.mean(entropy)
        logs["training/entropy_reg"] = entropy_reg
        logs["training/policy_loss_mean"] = np.mean(pl)
        logs["training/policy_loss_std"] = np.std(pl)
        logs["training/temp_value"] = self.model.temperature().detach().cpu().item()

        return logs, np.mean(kl)


    def PPO_train_step_stochastic(self, loss_rtg, trajs, ref_model, old_model):
        (
            states,
            actions,
            nsns,
            rewards,
            dones,
            rtg,
            timesteps,
            ordering,
            padding_mask,
            old_log_probs,
            weight,
            V_old,
            V_target,
        ) = trajs
        batch_size = states.shape[0]
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        rtg = rtg.to(self.device)
        timesteps = timesteps.to(self.device)
        padding_mask = padding_mask.to(self.device)
        old_log_probs = old_log_probs.to(self.device)
        weight = weight.to(self.device)
        V_old = V_old.to(self.device)
        V_target = V_target.to(self.device)


        # tracker = ActivationTracker(model=self.model)
        logs = []
        log_probs = []
        entropies = []
        layer_past = None
        for ii in range(self.eval_length + 1, actions.shape[1] + 1):
            _, action_preds, _, _ = self.model.get_predictions(
                states[:, :ii],
                actions[:, :ii],
                rewards[:, :ii],
                rtg[:, :-1][:, :ii],
                timesteps[:, :ii],
                padding_mask=padding_mask[:, :ii],
                num_envs = batch_size,
                use_cache=False,
                layer_past=layer_past
            )

            lp = (action_preds.log_likelihood(torch.cat([torch.zeros_like(actions)[:, :self.eval_length-1],
                                                                     actions[:, ii - 1].unsqueeze(1)], dim=1))[:, -1]) * padding_mask[:, ii-1]
            entropy = action_preds.entropy()[:, -1] * padding_mask[:, ii-1]

            log_probs.append(lp)
            entropies.append(entropy)
        log_probs = torch.stack(log_probs, dim=1)
        entropies = torch.stack(entropies, dim=1).mean()

        ref_log_probs = []
        with torch.no_grad():
            layer_past = None
            for ii in range(self.eval_length + 1, actions.shape[1] + 1):
                _, ref_action_preds, _, _ = ref_model.get_predictions(
                    states[:, :ii],
                    actions[:, :ii],
                    rewards[:, :ii],
                    rtg[:, :-1][:, :ii],
                    timesteps[:, :ii],
                    padding_mask=padding_mask[:, :ii],
                    num_envs=batch_size,
                    use_cache=False,
                    layer_past=layer_past
                )

                ref_log_prob = (ref_action_preds.log_likelihood(torch.cat([torch.zeros_like(actions)[:, :self.eval_length-1],
                                                                     actions[:, ii - 1].unsqueeze(1)], dim=1))[:,
                              -1]) * padding_mask[:, ii - 1]
                ref_log_probs.append(ref_log_prob)
            ref_log_probs = torch.stack(ref_log_probs, dim=1)

        old_log_probs = old_log_probs[:, self.eval_length:]
        assert log_probs.shape == old_log_probs.shape, "Error!"
        ratios = torch.exp((log_probs - old_log_probs.detach()).clamp(max=20))
        print("ratios: ", ratios.mean())
        print("abs ratios: ", torch.abs(ratios - 1.0).mean())

        assert rewards.shape == V_target.shape, "Error!"
        assert weight.shape == V_target.shape, "Error!"
        adv = (V_target - V_old)[:, self.eval_length:].squeeze()
        weight = weight / weight.sum()      
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        print(adv.shape, ratios.shape)
        surr1 = ratios * adv
        surr2 = torch.clamp(ratios, 1 - 0.2, 1 + 0.2) * adv
        clipped_ratio = torch.clamp(ratios, 1 - 0.2, 1 + 0.2)
        mask = (0.8 < clipped_ratio) & (clipped_ratio < 1.2)
        print(torch.sum(mask))
        print("shape4:", surr1.shape, surr2.shape, padding_mask.shape)
        actor_rl_loss = (-torch.min(surr1, surr2))[padding_mask[:, self.eval_length:]> 0]  # - 0.01 * dist_entropy

        print("shape5:", actor_rl_loss.shape)
        print(ref_log_probs.shape, log_probs.shape)
        ref_ratio = torch.exp(torch.clamp(ref_log_probs - log_probs, -10, 10))
        kl_div = torch.mean(ref_ratio - torch.log(ref_ratio) - 1)

        actor_rl_loss = actor_rl_loss.mean() - self.model.temperature().detach() * entropies + 0.001 * kl_div

        self.optimizer.zero_grad()
        actor_rl_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
        self.optimizer.step()

        self.log_temperature_optimizer.zero_grad()
        temperature_loss = (
                self.model.temperature() * (entropies - self.model.target_entropy).detach()
        )
        temperature_loss.backward()
        self.log_temperature_optimizer.step()

        # critic loss
        if self.critic.time_aware == 0:
            V = self.critic(states, None)
        else:
            V = self.critic(states, None, timesteps)

        critic_loss = 0.5 * ((V - V_target) ** 2)[padding_mask > 0].mean()
        print(critic_loss)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        return [
            actor_rl_loss.detach().cpu().numpy(),
            0,
            entropies.detach().cpu().numpy(),
            critic_loss.detach().cpu().numpy(),
            0.1
        ]
    
    def construct_next_action(self, trajs):
        (
            states,
            actions,
            next_states,
            rewards,
            dones,
            rtg,
            timesteps,
            ordering,
            padding_mask,
        ) = trajs
        batch_size = states.shape[0]

        states = states.to(self.device)
        actions = actions.to(self.device)
        nsns = next_states.to(self.device)
        rewards = rewards.to(self.device)
        dones = dones.to(self.device)
        rtg = rtg.to(self.device)
        timesteps = timesteps.to(self.device)
        ordering = ordering.to(self.device)
        padding_mask = padding_mask.to(self.device)
        t1 = time.time()
        
        with torch.no_grad():
            BATCH_SIZE, ACT_DIM = actions.shape[0], actions.shape[-1]
            
            next_actions_input = torch.cat([actions, torch.zeros(BATCH_SIZE, 1, ACT_DIM).to(self.device)], dim=1)[:, 1:]
            next_rewards_input = torch.cat([rewards, torch.zeros(BATCH_SIZE, 1, 1).to(self.device)], dim=1)[:, 1:]
            next_target_return_input = rtg[:, 1:]
            next_timesteps_input = torch.cat([timesteps, (timesteps[:, -1] + 1).reshape(BATCH_SIZE ,1)], dim=1)[:, 1:]
            
            state_pred, action_dist, reward_pred, _ = self.model_target.forward(
            nsns.to(dtype=torch.float32),
            next_actions_input.to(dtype=torch.float32),
            next_rewards_input.to(dtype=torch.float32),
            next_target_return_input.to(dtype=torch.float32),
            next_timesteps_input.to(dtype=torch.long),
            ordering=ordering
            )
            
        return action_dist
    
