import numpy as np


class ReplayBuffer(object):
    def __init__(self, capacity, trajectories=[]):
        self.capacity = capacity
        self.trajectories = trajectories[:capacity]
        self.start_idx = 0

    def __len__(self):
        return len(self.trajectories)

    def add_new_trajs(self, new_trajs):
        if len(self.trajectories) < self.capacity:
            self.trajectories.extend(new_trajs)
            self.trajectories = self.trajectories[-self.capacity :]
        else:
            end_idx = self.start_idx + len(new_trajs)
            if end_idx > self.capacity:
                first_part = self.capacity - self.start_idx
                self.trajectories[self.start_idx:self.capacity] = new_trajs[:first_part]
                self.trajectories[0:end_idx % self.capacity] = new_trajs[first_part:]
            else:
                self.trajectories[self.start_idx:end_idx] = new_trajs
            self.start_idx = end_idx % self.capacity


        assert len(self.trajectories) <= self.capacity


    def add_new_trajs_grpo(self, new_trajs):
        self.trajectories = new_trajs

    def empty_trajs(self):
        self.trajectories = []
        print("emptied!", self.trajectories)
        self.start_idx = 0