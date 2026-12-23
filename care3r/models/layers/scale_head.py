from torch import nn


class SingleHead(nn.Module):
    def __init__(self, dec_embed_dim, activation=nn.ReLU(inplace=True)):
        super(SingleHead, self).__init__()

        hidden_dim = dec_embed_dim // 2

        if hidden_dim < 1:
            hidden_dim = 1

        self.mlp = nn.Sequential(
            nn.Linear(dec_embed_dim, hidden_dim),
            activation,
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        B, N, C = x.shape
        x_pooled = x.mean(dim=1)
        output = self.mlp(x_pooled)
        return output
