import torch.nn.functional as F
import torch.nn as nn
import torch

def Adanorm(x, shape):
    y = F.layer_norm(x, shape)
    C, k = 1, 0.1
    return C * (1 - k * y) * y

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, time_dim, time_aware, max_timestep=1024):
        super(Critic, self).__init__()
        assert time_aware in [0, 1, 2], "Error!"
        self.time_dim, self.time_aware = time_dim, time_aware
        if self.time_aware == 1:
            self.time_embed = nn.Embedding(max_timestep, time_dim)

    def binarize(self, timestep):
        res = torch.zeros(size=tuple(list(timestep.shape) + [self.time_dim]))
        ts = timestep.clone()

        for j in range(1, self.time_dim + 1):
            cur_val = 1 << (self.time_dim - j)
            is_one = (ts >= cur_val).int()
            res[..., j - 1] = is_one
            ts -= is_one * cur_val
        return res

    def forward(self, state_action, timesteps=None):
        pass


class V_Critic(Critic):
    def __init__(self, state_dim, action_dim, time_dim, time_aware, max_timestep=1024, with_layernorm=True,
                 normalization='layernorm', activation='relu', hidden_size=256):
        super(V_Critic, self).__init__(state_dim, action_dim, time_dim, time_aware, max_timestep)
        self.l1 = nn.Linear(state_dim, hidden_size)
        self.l2 = nn.Linear(hidden_size, hidden_size)
        self.l3 = nn.Linear(hidden_size, 1)
        self.with_layernorm = with_layernorm
        print("activation:", activation)
        assert activation in ['relu', 'tanh', 'leakyrelu', 'swish'] and normalization in ['layernorm', 'adanorm',
                                                                                          'affinenorm'], "Error!"  # layernorm = simplenorm, affinenorm = real layernorm
        if activation == 'relu':
            self.A = F.relu
        elif activation == 'tanh':
            self.A = F.tanh
        elif activation == 'leakyrelu':
            self.A = F.leaky_relu
        elif activation == 'swish':
            self.A = F.silu
        self.N = None
        self.normalization = normalization
        if self.with_layernorm:
            if normalization == "layernorm":
                self.N = lambda x: F.layer_norm(x, (hidden_size,))
            elif normalization == 'affinenorm':
                self.N = [nn.LayerNorm((hidden_size,)) for _ in range(2)]
            elif normalization == "adanorm":
                self.N = lambda x: Adanorm(x, (hidden_size,))
        print("with layernorm:", with_layernorm)


    def forward(self, state, action, timesteps=None):
        if self.time_aware == 1:
            sa = torch.cat([state, self.time_embed(timesteps)], -1)
        elif self.time_aware == 2:
            sa = torch.cat([state, self.binarize(timesteps).to(state.device)], -1)
        else:
            sa = state
        if not self.with_layernorm:
            q1 = self.A(self.l1(sa))
            q1 = self.A(self.l2(q1))
            q1 = self.l3(q1)
        else:
            if self.normalization == "affinenorm":
                q1 = self.A(self.N[0](self.l1(sa)))
                q1 = self.A(self.N[1](self.l2(q1)))
                q1 = self.l3(q1)
            else:
                q1 = self.A(self.N(self.l1(sa)))
                q1 = self.A(self.N(self.l2(q1)))
                q1 = self.l3(q1)

        return q1

