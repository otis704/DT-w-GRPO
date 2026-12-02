from critic import V_Critic

import copy

from torch.utils.tensorboard import SummaryWriter
import argparse
import pickle
import random
import time
import gym
import d4rl
import torch
import numpy as np
import torch.nn as nn

import utils
from replay_buffer import ReplayBuffer
from lamb import Lamb
import torch.optim as optim
from stable_baselines3.common.vec_env import DummyVecEnv
from pathlib import Path
from data import create_dataloader, create_dataloader_grpo, create_dataloader_ppo, get_trajs4reset
from decision_transformer.models.decision_transformer import DecisionTransformer
from evaluation import create_vec_eval_episodes_fn, vec_evaluate_episode_rtg, get_reset
from trainer import SequenceTrainer
from logger import Logger
import torch.optim as optim
from gym.wrappers import TransformReward

MAX_EPISODE_LEN = 1000

class Experiment:
    def __init__(self, variant):

        self.state_dim, self.act_dim, self.action_range = self._get_env_spec(variant)
        self.variant = variant
        self.algo = variant["algo"]
        self.offline_trajs, self.state_mean, self.state_std = self._load_dataset(
            variant["env"]
        )
        # initialize by offline trajs
        if self.algo in ["PPO"]:
            self.replay_buffer = ReplayBuffer(variant["replay_size"])
        elif self.algo in ["GRPO"]:
            self.replay_buffer = ReplayBuffer(variant["num_reset_envs"] * 2)
            self.reset_buffer = ReplayBuffer(variant["replay_size"])

        self.aug_trajs = []

        self.device = variant.get("device", "cuda")
        self.target_entropy = -self.act_dim
        self.model = DecisionTransformer(
            state_dim=self.state_dim,
            act_dim=self.act_dim,
            action_range=self.action_range,
            max_length=variant["K"],
            eval_context_length=variant["eval_context_length"],
            max_ep_len=MAX_EPISODE_LEN,
            hidden_size=variant["embed_dim"],
            n_layer=variant["n_layer"],
            n_head=variant["n_head"],
            n_inner=4 * variant["embed_dim"],
            activation_function=variant["activation_function"],
            n_positions=1024,
            resid_pdrop=variant["dropout"],
            attn_pdrop=variant["dropout"],
            stochastic_policy=True,
            ordering=variant["ordering"],
            init_temperature=variant["init_temperature"],
            target_entropy=self.target_entropy,
        ).to(device=self.device)

        is_mujoco_flag = ((variant["env"].find("hopper-") != -1) or (variant["env"].find("ant-") != -1) or (variant["env"].find("walker2d-") != -1) or (variant["env"].find("halfcheetah-") != -1))
        if is_mujoco_flag:
            hidden_size_ = 256
        else:
            hidden_size_ = 512
        self.critic = V_Critic(state_dim=self.state_dim, action_dim=self.act_dim, time_dim=variant['critic_time_dim'],
                               time_aware=variant['critic_time_aware'], activation=variant['critic_activation'],
                               normalization=variant['critic_normalization'], with_layernorm=(
                        (variant["override_layernorm"] != -1) and (
                            (is_mujoco_flag == False) or (variant["override_layernorm"] == 1))), hidden_size=hidden_size_).to(device=self.device)


        for module in self.critic.modules():
            if isinstance(module, nn.Linear):
                self.orthogonal_init(module, gain=np.sqrt(2))
                
        self.critic_optimizer = torch.optim.AdamW(self.critic.parameters(), lr=variant['critic_learning_rate'])

        self.optimizer = Lamb(
            self.model.parameters(),
            lr=variant["learning_rate"],
            weight_decay=variant["weight_decay"],
            eps=1e-8,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda steps: min((steps + 1) / variant["warmup_steps"], 1)
        )

        self.log_temperature_optimizer = torch.optim.SGD(
            [self.model.log_temperature],
            lr=3e-4,

        )

        self.pretrain_iter = 0
        self.online_iter = 0
        self.total_transitions_sampled = 0
        if "antmaze" in variant["env"]:
            self.reward_scale = 1.0
        elif "door" in variant["env"]:
            self.reward_scale = 0.001
        elif "pen" in variant["env"]:
            self.reward_scale = 0.01
        else:
            self.reward_scale = 0.001
        if "antmaze" in variant["env"] and self.variant['algo'] == 'PPO':
            self.reward_scale = 0.001
        self.logger = Logger(variant)


    def orthogonal_init(self, module, gain=1.0):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=gain)
            nn.init.constant_(module.bias, 0)


    def _get_env_spec(self, variant):
        env = gym.make(variant["env"])
        state_dim = env.observation_space.shape[0]
        act_dim = env.action_space.shape[0]
        action_range = [
            float(env.action_space.low.min()) + 1e-6,
            float(env.action_space.high.max()) - 1e-6,
        ]
        env.close()
        return state_dim, act_dim, action_range

    def _save_model(self, path_prefix, is_pretrain_model=False):
        to_save = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "pretrain_iter": self.pretrain_iter,
            "online_iter": self.online_iter,
            "args": self.variant,
            "total_transitions_sampled": self.total_transitions_sampled,
            "np": np.random.get_state(),
            "python": random.getstate(),
            "pytorch": torch.get_rng_state(),
            "log_temperature_optimizer_state_dict": self.log_temperature_optimizer.state_dict(),
        }

        if self.variant['algo'] == "PPO":
            to_save['critic'] = self.critic.state_dict()

        with open(f"{path_prefix}/model.pt", "wb") as f:
            torch.save(to_save, f)
        print(f"\nModel saved at {path_prefix}/model.pt")

        if is_pretrain_model:
            with open(f"{path_prefix}/pretrain_model.pt", "wb") as f:
                torch.save(to_save, f)
            print(f"Model saved at {path_prefix}/pretrain_model.pt")
 
    def _load_model(self, path_prefix):
        if Path(f"{path_prefix}/model.pt").exists():
            with open(f"{path_prefix}/model.pt", "rb") as f:
                checkpoint = torch.load(f)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            self.log_temperature_optimizer.load_state_dict(
                checkpoint["log_temperature_optimizer_state_dict"]
            )
            self.pretrain_iter = checkpoint["pretrain_iter"]
            self.online_iter = checkpoint["online_iter"]
            self.total_transitions_sampled = checkpoint["total_transitions_sampled"]
            if self.variant['algo'] == "PPO":
                self.critic.load_state_dict(checkpoint['critic'])
            np.random.set_state(checkpoint["np"])
            random.setstate(checkpoint["python"])
            torch.set_rng_state(checkpoint["pytorch"])
            print(f"Model loaded at {path_prefix}/model.pt")


    def _load_pretrained_model(self, path_prefix):
        if Path(f"{path_prefix}/pretrain_model.pt").exists():
            with open(f"{path_prefix}/pretrain_model.pt", "rb") as f:
                checkpoint = torch.load(f)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            self.log_temperature_optimizer.load_state_dict(
                checkpoint["log_temperature_optimizer_state_dict"]
            )
            self.pretrain_iter = checkpoint["pretrain_iter"]
            self.online_iter = checkpoint["online_iter"]
            self.total_transitions_sampled = checkpoint["total_transitions_sampled"]
            if self.variant['algo'] == "PPO":
                self.critic.load_state_dict(checkpoint['critic'])
            np.random.set_state(checkpoint["np"])
            random.setstate(checkpoint["python"])
            torch.set_rng_state(checkpoint["pytorch"])
            print(f"Model loaded at {path_prefix}/pretrain_model.pt")


    def _load_dataset(self, env_name):

        dataset_path = f"./data/{env_name}.pkl"
        with open(dataset_path, "rb") as f:
            trajectories = pickle.load(f)

        states, traj_lens, returns = [], [], []

        if env_name.find('antmaze') != -1:  # False:
            one_step_traj_count = 0

            # if it is antmaze, rule out trajectories that are 1-len

            idx = []
            for i in range(len(trajectories)):
                if self.variant['algo'] == 'PPO':
                    trajectories[i]['rewards'] -= 1

                if trajectories[i]['observations'].shape[0] == 1 and self.variant['remove_trivial_trajs'] == 1:
                    one_step_traj_count += 1
                    if one_step_traj_count >= 10: continue

                idx.append(i)
            trajectories = [trajectories[i] for i in idx]

        for path in trajectories:
            states.append(path["observations"])
            traj_lens.append(len(path["observations"]))
            returns.append(path["rewards"].sum())
        traj_lens, returns = np.array(traj_lens), np.array(returns)

        # used for input normalization
        states = np.concatenate(states, axis=0)
        state_mean, state_std = np.mean(states, axis=0), np.std(states, axis=0) + 1e-6
        num_timesteps = sum(traj_lens)

        print("=" * 50)
        print(f"Starting new experiment: {env_name}")
        print(f"{len(traj_lens)} trajectories, {num_timesteps} timesteps found")
        print(f"Average return: {np.mean(returns):.2f}, std: {np.std(returns):.2f}")
        print(f"Max return: {np.max(returns):.2f}, min: {np.min(returns):.2f}")
        print(f"Average length: {np.mean(traj_lens):.2f}, std: {np.std(traj_lens):.2f}")
        print(f"Max length: {np.max(traj_lens):.2f}, min: {np.min(traj_lens):.2f}")
        print("=" * 50)

        sorted_inds = np.argsort(returns)  # lowest to highest
        num_trajectories = 1
        timesteps = traj_lens[sorted_inds[-1]]
        ind = len(trajectories) - 2
        while ind >= 0 and timesteps + traj_lens[sorted_inds[ind]] < num_timesteps:
            timesteps += traj_lens[sorted_inds[ind]]
            num_trajectories += 1
            ind -= 1
        sorted_inds = sorted_inds[-num_trajectories:]
        trajectories = [trajectories[ii] for ii in sorted_inds]

        return trajectories, state_mean, state_std

    def _augment_trajectories_grpo(
        self,
        model,
        online_env,
        num_envs,
        target_explore,
    ):

        max_ep_len = online_env.envs[0].spec.max_episode_steps


        with torch.no_grad():
            # generate init state
            target_return = [target_explore * self.reward_scale] * num_envs
            returns_ = None
            lengths_ = None
            env_name = self.variant["env"]
            mode = "normal"
            # self.replay_buffer.empty_trajs()
            returns, lengths, trajs= vec_evaluate_episode_rtg(
                self.algo,
                online_env,
                self.state_dim,
                self.act_dim,
                model,
                env_name=env_name,
                discount=self.variant['discount_factor'],
                eval_length=self.variant['eval_context_length'],
                subtraj_len=self.variant['subtraj_length'],
                num_paralell=self.variant['num_parallel'],
                max_ep_len=max_ep_len,
                reward_scale=self.reward_scale,
                target_return=target_return,
                sample_num=self.variant["group_size"],
                sample_length=self.variant["subtraj_evaluation_length"],
                state_mean=self.state_mean,
                state_std=self.state_std,
                device=self.device,
                mode=mode,
                use_mean=False,
            )
            self.replay_buffer.add_new_trajs(trajs)
            self.aug_trajs += trajs
            self.total_transitions_sampled += np.sum(lengths)

            if returns_ is None:
                returns_ = returns
                lengths_ = lengths
            else:
                returns_ = np.concatenate(
                    [returns_, returns]
                )
                lengths_ = np.concatenate(
                    [lengths_, lengths]
                )
        return {
            "aug_traj/return": np.mean(returns_),
            "aug_traj/length": np.mean(lengths_),
        }, lengths_

    def pretrain(self, eval_envs, loss_fn):
        print("\n\n\n*** Pretrain ***")

        eval_fns = [
            create_vec_eval_episodes_fn(
                algo=self.algo,
                vec_env=eval_envs,
                eval_rtg=self.variant["eval_rtg"],
                state_dim=self.state_dim,
                act_dim=self.act_dim,
                state_mean=self.state_mean,
                state_std=self.state_std,
                device=self.device,
                use_mean=True,
                reward_scale=self.reward_scale,
            )
        ]
        trainer = SequenceTrainer(
            algo=self.algo,
            model=self.model,
            optimizer=self.optimizer,
            state_mean=self.state_mean,
            state_std=self.state_std,
            critic=self.critic,
            gamma=0.99,
            critic_optimizer=self.critic_optimizer,
            log_temperature_optimizer=self.log_temperature_optimizer,
            scheduler=self.scheduler,
            device=self.device,
        )

        writer = (
            SummaryWriter(self.logger.log_path) if self.variant["log_to_tb"] else None
        )
        while self.pretrain_iter < self.variant["max_pretrain_iters"]:
            # in every iteration, prepare the data loader
            dataloader = create_dataloader(
                trajectories=self.offline_trajs,
                num_iters=self.variant["num_updates_per_pretrain_iter"],
                batch_size=self.variant["batch_size"],
                max_len=self.variant["K"],
                rtg=self.variant["online_rtg"],
                state_dim=self.state_dim,
                act_dim=self.act_dim,
                state_mean=self.state_mean,
                state_std=self.state_std,
                reward_scale=self.reward_scale,
                action_range=self.action_range,
            )

            train_outputs = trainer.train_iteration(
                loss_fn=loss_fn,
                dataloader=dataloader,
                eval_fns=eval_fns,
                evaluate=self.evaluate,
                logger=self.logger
            )
            self._save_model(
                path_prefix=self.logger.log_path,
                is_pretrain_model=True,
            )
            eval_outputs, eval_reward = self.evaluate(eval_fns)
            outputs = {"time/total": time.time() - self.start_time}
            outputs.update(train_outputs)
            outputs.update(eval_outputs)
            self.logger.log_metrics(
                outputs,
                iter_num=self.pretrain_iter,
                total_transitions_sampled=self.total_transitions_sampled,
                writer=writer,
            )


            self.pretrain_iter += 1

    def evaluate(self, eval_fns):
        eval_start = time.time()
        self.model.eval()
        outputs = {}
        for eval_fn in eval_fns:
            o = eval_fn(self.model)
            outputs.update(o)
        outputs["time/evaluation"] = time.time() - eval_start

        eval_reward = outputs["evaluation/return_mean_gm"]
        eval_length = int(outputs["evaluation/length_mean_gm"])
        return outputs, eval_reward

    def online_tuning_grpo(self, loss_fn):
        print("len replay buffer:", len(self.replay_buffer.trajectories))

        print("\n\n\n*** Online Finetuning with GRPO***")

        optimizer_grpo = Lamb(
            self.model.parameters(),
            lr=self.variant["online_lr"],
            weight_decay=self.variant["weight_decay"],
            eps=1e-5,
        )

        scheduler = torch.optim.lr_scheduler.LinearLR(
                    optimizer_grpo,
                    start_factor=1.0,
                    end_factor=0.2,
                    total_iters=self.variant['lr_decay'],
                )
        trainer = SequenceTrainer(
            algo=self.algo,
            model=self.model,
            optimizer=optimizer_grpo,
            log_temperature_optimizer=self.log_temperature_optimizer,
            eval_length=self.variant['eval_context_length'],
            subtraj_length=self.variant['subtraj_length'],
            scheduler=scheduler,
            device=self.device,
            critic=self.critic,
            critic_optimizer=self.critic_optimizer,
            gamma=0.99,
            state_mean=self.state_mean,
            state_std=self.state_std
        )


        eval_fns = [
            create_vec_eval_episodes_fn(
                algo=self.algo,
                vec_env=self.eval_envs,
                eval_rtg=self.variant["eval_rtg"],
                state_dim=self.state_dim,
                act_dim=self.act_dim,
                state_mean=self.state_mean,
                state_std=self.state_std,
                device=self.device,
                use_mean=True,
                reward_scale=self.reward_scale,
            )
        ]

        ref_model = copy.deepcopy(self.model).to(self.device)
        for param in ref_model.parameters():
            param.requires_grad_(False)

        writer = (
            SummaryWriter(self.logger.log_path) if self.variant["log_to_tb"] else None
        )
        max_reward = 0
        eval_reward = 0
        noise_std = 0.20

        while self.online_iter < self.variant["max_online_iters"]:
            
            outputs = {}
            samples = 0
            
            while True:
                augment_outputs, sample_num = self._augment_trajectories_grpo(
                    model = self.model,
                    online_env=self.online_env,
                    num_envs=self.variant["num_online_envs"],
                    target_explore=self.variant["online_rtg"],
                )
                samples += np.sum(sample_num)
                print(samples)
                if self.variant['min_transitions_sampled'] == 0 or samples >= self.variant['min_transitions_sampled']:
                    break

            aug_return = augment_outputs['aug_traj/return']

            outputs.update(augment_outputs)
            if self.algo == "GRPO":
                trajs, sample_ind, target_goal = get_trajs4reset(
                    trajectories=self.replay_buffer.trajectories,
                    batch_size=self.variant["num_reset_envs"],
                    num_iters=1,
                    max_len=1000,
                    state_dim=self.state_dim,
                    act_dim=self.act_dim,
                    state_mean=self.state_mean,
                    state_std=self.state_std,
                    action_range=self.action_range,
                )

                is_mujoco_flag = ((self.variant["env"].find("hammer-") != -1) or (self.variant["env"].find("hopper-") != -1) or (self.variant["env"].find("ant-") != -1) or (self.variant["env"].find("walker2d-") != -1) or (self.variant["env"].find("halfcheetah-") != -1))
                is_random_flag = (self.variant["env"].find("random") != -1)
                if (not is_mujoco_flag) or is_random_flag:
                    if aug_return >= 500:
                        grpo_clip = self.variant['group_clip']
                    else:
                        grpo_clip = 0
                else:
                    grpo_clip = self.variant['group_clip']
                reset_trajs = get_reset(
                    trajs=trajs,
                    model=self.model,
                    vec_env=self.reset_envs,
                    state_std=self.state_std,
                    state_mean=self.state_mean,
                    discount=self.variant["discount_factor"],
                    reward_scale=self.reward_scale,
                    eval_length=self.variant["eval_context_length"],
                    max_ep_len=MAX_EPISODE_LEN,
                    sample_num=self.variant["group_size"],
                    sample_length=self.variant["subtraj_evaluation_length"],
                    subtraj_len=self.variant["subtraj_length"],
                    device=self.device,
                    sample_ind=sample_ind,
                    buffer=self.replay_buffer,
                    clip=grpo_clip,
                    mode='normal',
                    target_goal=target_goal
                )
                self.reset_buffer.add_new_trajs(reset_trajs)
            
                dataloader = create_dataloader_grpo(
                    trajectories=self.reset_buffer.trajectories,
                    batch_size=self.variant['batchsize'],
                    max_len=self.variant['subtraj_length'] + self.variant["eval_context_length"] - 1,
                    state_dim=self.state_dim,
                    act_dim=self.act_dim,
                    state_mean=self.state_mean,
                    state_std=self.state_std,
                    action_range=self.action_range,
                )
            elif self.algo == "PPO":
                dataloader = create_dataloader_ppo(
                    trajectories=self.replay_buffer.trajectories,
                    batch_size=self.variant['batchsize'],
                    num_iters=self.variant['num_iters'],
                    max_len=self.variant['K'],
                    state_dim=self.state_dim,
                    act_dim=self.act_dim,
                    state_mean=self.state_mean,
                    state_std=self.state_std,
                    action_range=self.action_range,
                    eval_length=self.variant['eval_context_length']
                )


            # finetuning
            is_last_iter = self.online_iter == self.variant["max_online_iters"] - 1
            if (self.online_iter + 1) % self.variant[
                "eval_interval"
            ] == 0 or is_last_iter:
                evaluation = True
            else:
                evaluation = False

            if (self.online_iter + 1) % self.variant[
                "refer_interval"
            ] == 0 :
                ref_model = copy.deepcopy(self.model).to(self.device)
                for param in ref_model.parameters():
                    param.requires_grad_(False)
            if self.algo == "GRPO":
                train_outputs, kl_div = trainer.GRPO_train_iteration(
                    loss_fn=loss_fn,
                    dataloader=dataloader,
                    ref_model=ref_model,
                    old_model=self.model,
                    buffer=self.reset_buffer
                )
            elif self.algo == "PPO":
                train_outputs, kl_div = trainer.PPO_train_iteration(
                    dataloader=dataloader,
                    ref_model=ref_model,
                    old_model=self.model,
                    buffer=self.replay_buffer,
                )

            outputs.update(train_outputs)



            if evaluation:
                eval_outputs, eval_reward = self.evaluate(eval_fns)
                outputs.update(eval_outputs)

            outputs["time/total"] = time.time() - self.start_time
            outputs["noise_std"] = noise_std

            # log the metrics
            self.logger.log_metrics(
                outputs,
                iter_num=self.pretrain_iter + self.online_iter,
                total_transitions_sampled=self.total_transitions_sampled,
                writer=writer,
            )

            if eval_reward > max_reward:
                max_reward = eval_reward
                self._save_model(
                    path_prefix=self.logger.log_path,
                    is_pretrain_model=False,
                )

            self.online_iter += 1


    def __call__(self):

        utils.set_seed_everywhere(args.seed)

        import d4rl
        def disable_dropout(model):
            for module in model.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.p = 0  


        def loss_fn(
            a_hat_dist,
            a,
            attention_mask,
            entropy_reg,
        ):
            # a_hat is a SquashedNormal Distribution
            log_likelihood = a_hat_dist.log_likelihood(a)[attention_mask > 0].mean()

            entropy = a_hat_dist.entropy().mean()
            entropy_reg = torch.clamp(entropy_reg, 0.001, self.variant["entropy_reg_clip"])
            entropy_flag = self.variant['entropy_flag']
            print(entropy, entropy_reg)
            # entropy_reg_ = torch.clamp(entropy_reg, 0.001, 0.5)

            loss = -(log_likelihood + entropy_flag * entropy_reg * entropy)

            return (
                loss,
                -log_likelihood,
                entropy,
            )

        def loss_fn_grpo(
                entropy,
                old_log_probs,
                kl_div,
                log_probs,  #[5, 32, 20, 1]
                atj,
                entropy_reg,
                padding_mask
        ):
            entropy = entropy.mean(dim=-1)
            assert log_probs.shape == old_log_probs.shape, "Error!"
            ratio = torch.exp(torch.clamp((log_probs * (padding_mask>0).float()) - (old_log_probs * (padding_mask>0).float()).detach(), -5, 5))
            print("ratios: ", ratio.mean())
            print("plain ratios: ", torch.abs(ratio - 1.0).mean())
            print("revert ratios: ", torch.abs(torch.exp(torch.clamp((old_log_probs * (padding_mask>0).float()).sum(-1) - (log_probs * (padding_mask>0).float()).sum(-1).detach(), -10, 10)) - 1.0).mean())
            print("token ratios: ", torch.abs(torch.exp(torch.clamp((log_probs * (padding_mask>0).float()) - (old_log_probs * (padding_mask>0).float()).detach(), -10, 10)) - 1.0).mean())
            print("revert token ratios: ", torch.abs(torch.exp(torch.clamp((old_log_probs * (padding_mask>0).float()) - (log_probs * (padding_mask>0).float()).detach(), -10, 10)) - 1.0).mean())

            epsilo = self.variant['epsilon']
            print(epsilo)
            atj = torch.clamp(atj, -2, 2)
            clipped_ratio = torch.clamp(ratio, 1 - epsilo, 1 + epsilo)
            mask = (1 - epsilo < clipped_ratio) & (clipped_ratio < 1 + epsilo)
            print(torch.sum(mask))
            print(ratio.shape, atj.shape)
            policy_loss = torch.min(ratio * atj, clipped_ratio * atj).mean()
            kl_parameter = self.variant['kl_parameter']
            entropy_flag = self.variant['entropy_flag']
            entropy_reg_ = torch.clamp(entropy_reg, 0.001, self.variant["entropy_reg_clip"])
            loss = -(policy_loss - kl_parameter * kl_div + entropy_reg_ * entropy.mean() * entropy_flag)
            if torch.sum(mask) < 24:
                loss *= 0

            print(loss)
            return loss, entropy.mean(), kl_div, policy_loss, torch.sum(mask)


        def get_env_builder(seed, env_name, target_goal=None):
            def make_env_fn():
                import d4rl

                env = gym.make(env_name)
                if env_name.find('antmaze-') != -1 and self.variant['algo'] == 'PPO':
                    env = TransformReward(env, lambda r: r-1)
                env.seed(seed)
                if hasattr(env.env, "wrapped_env"):
                    env.env.wrapped_env.seed(seed)
                elif hasattr(env.env, "seed"):
                    env.env.seed(seed)
                else:
                    pass
                env.action_space.seed(seed)
                env.observation_space.seed(seed)

                if target_goal:
                    env.set_target_goal(target_goal)
                    print(f"Set the target goal to be {env.target_goal}")
                return env

            return make_env_fn

        print("\n\nMaking Eval Env.....")


        env_name = self.variant["env"]
        if "antmaze" in env_name:
            env = gym.make(env_name)
            target_goal = env.target_goal
            env.close()
            print(f"Generated the fixed target goal: {target_goal}")
        else:
            target_goal = None
        self.eval_envs = DummyVecEnv(
            [
                get_env_builder(i, env_name=env_name, target_goal=target_goal)
                for i in range(self.variant["num_eval_episodes"])
            ]
        )

        self.start_time = time.time()
        if self.variant["max_pretrain_iters"] and not self.variant["load_pretrained"]:
            self.pretrain(self.eval_envs, loss_fn)

        disable_dropout(self.model)

        if self.variant["max_online_iters"]:
            print("\n\nMaking Online Env.....")
            random_seed = [np.random.randint(0, 2 ** 31 - 1)

                           for _ in range(self.variant["num_online_envs"] )]

            # random_seed = [np.random.randint(0, 2 ** 31 - 1) for _ in range(self.variant["num_online_rollouts"])]
            self.online_env = DummyVecEnv(
                [
                    get_env_builder(i + 100, env_name=env_name, target_goal=None)
                      #for _ in range(self.variant["num_parallel"])
                    for i in random_seed]
            )
            log_temperature_param = getattr(self.model, 'log_temperature')
            log_temperature_param.data = torch.tensor(np.log(self.variant['entropy_reg']))

            #########Make reset envs###########
            random_seed = [np.random.randint(0, 2 ** 31 - 1)

                           for _ in range(self.variant["num_reset_envs"] )]
            self.reset_envs = DummyVecEnv(
                [
                    get_env_builder(i + 143, env_name=env_name, target_goal=None)
                      #for _ in range(self.variant["num_parallel"])
                    for i in random_seed]
            )
            log_temperature_param = getattr(self.model, 'log_temperature')
            log_temperature_param.data = torch.tensor(np.log(self.variant['entropy_reg']))
            self.online_tuning_grpo(loss_fn_grpo)
        self.eval_envs.close()
        self.online_env.close()
        self.reset_envs.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--env", type=str, default="hopper-medium-v2")
    parser.add_argument("--algo", type=str, default="GRPO")

    # model options
    parser.add_argument("--K", type=int, default=20)
    parser.add_argument("--embed_dim", type=int, default=512)
    parser.add_argument("--n_layer", type=int, default=4)
    parser.add_argument("--n_head", type=int, default=4)
    parser.add_argument("--activation_function", type=str, default="silu")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval_context_length", type=int, default=1)
    # 0: no pos embedding others: absolute ordering
    parser.add_argument("--ordering", type=int, default=0)

    # shared evaluation options
    parser.add_argument("--eval_rtg", type=int, default=6000)
    parser.add_argument("--num_eval_episodes", type=int, default=10)

    # shared training options
    parser.add_argument("--init_temperature", type=float, default=0.10)
    parser.add_argument("--batch_size", type=int, default=256)

    parser.add_argument("--learning_rate", "-lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", "-wd", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=2000)
    parser.add_argument("--entropy_flag", type=int, default=1)

    # pretraining options
    parser.add_argument("--max_pretrain_iters", type=int, default=1)
    parser.add_argument("--load_pretrained", type=int, default=0)
    parser.add_argument("--num_updates_per_pretrain_iter", type=int, default=5000)

    # finetuning options
    parser.add_argument("--batchsize", type=int, default=512)
    parser.add_argument("--num_iters", type=int, default=8)
    parser.add_argument("--epsilon", type=float, default=0.3)
    parser.add_argument("--online-lr", type=float, default=5e-5)
    parser.add_argument("--kl_parameter", type=float, default=0.01)
    parser.add_argument("--max_online_iters", type=int, default=10000)
    parser.add_argument("--grpo_batchsize", type=int, default=24)
    parser.add_argument("--online_rtg", type=int, default=6000)
    parser.add_argument("--num_reset_envs", type=int, default=16)
    parser.add_argument("--num_online_envs", type=int, default=16)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--num_parallel", type=int, default=1)
    parser.add_argument("--replay_size", type=int, default=2048)
    parser.add_argument("--subtraj_length", type=int, default=15)
    parser.add_argument("--subtraj_evaluation_length", type=int, default=400)
    parser.add_argument("--eval_interval", type=int, default=4)
    parser.add_argument("--refer_interval", type=int, default=1)
    parser.add_argument("--group_clip", type=float, default=2)
    parser.add_argument("--discount_factor", type=float, default=0.995)
    parser.add_argument("--remove_trivial_trajs", type=int, default=1)
    parser.add_argument("--entropy_reg_clip", type=float, default=0.2)
    parser.add_argument("--min_transitions_sampled", type=int, default=0)
    parser.add_argument("--lr_decay", type=int, default=20000)

    ####
    parser.add_argument('--override_layernorm', type=int,
                        default=0)  # 1 = must have layernorm, -1 = must not have layernorm

    parser.add_argument('--critic_time_aware', type=int, default=0)
    parser.add_argument('--critic_time_dim', type=int, default=10)
    parser.add_argument('--critic_learning_rate', type=float, default=1e-3)
    parser.add_argument('--critic_activation', type=str, default="swish")
    parser.add_argument('--critic_normalization', type=str, default='layernorm')
    parser.add_argument('--entropy_reg', type=float, default=0.04)


    # environment options
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log_to_tb", "-w", type=bool, default=True)
    parser.add_argument("--save_dir", type=str, default="./exp")
    parser.add_argument("--exp_name", type=str, default="default")

    args = parser.parse_args()

    utils.set_seed_everywhere(args.seed)
    experiment = Experiment(vars(args))

    print("=" * 50)
    experiment()
