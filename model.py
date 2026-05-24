import math
import matplotlib.pyplot as plt
import seaborn as sns


import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.modules.linear import Linear
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.normalization import LayerNorm



class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.shape[1], :]



class CAPMAttention(nn.Module):

    def __init__(
        self,
        d_model: int,
        rank: int = 32,
        dropout: float = 0.1,
        nhead: int = 2,
        k = 1, 
        seq_len = 10
    ):
        super().__init__()

        self.d_model = d_model
        self.rank = rank
        self.nhead = nhead
        
        # ------------------------
        # Market (systematic) part
        # ------------------------

        # Market prototype (global factor)
        self.market_proto = nn.Parameter(torch.randn(seq_len, k, d_model))

        self.q_market = nn.Linear(d_model, d_model, bias=False)
        self.k_market = nn.Linear(d_model, d_model, bias=False)
        self.v_market = nn.Linear(d_model, d_model, bias=False)

        # Market exposure (beta)
        self.beta_market = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1)
        )

        # -------------------------------
        # Idiosyncratic (stock-stock) part
        # -------------------------------

        self.q_idio = nn.Linear(d_model, rank, bias=False)
        self.k_idio = nn.Linear(d_model, rank, bias=False)
        self.v_idio = nn.Linear(d_model, d_model, bias=False)

        self.beta_idio = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1)
        )

        # ------------------------
        # Output normalization
        # ------------------------

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)


    def forward(self, x, test=False):
        """
        x: [B, N, D]
        returns: [B, N, D]
        """

        x = x.transpose(0, 1)
        B, N, D = x.shape

        # ======================================================
        # 1. Market (systematic) component
        # ======================================================

        # Queries from stocks
        q_m = self.q_market(x)                           # [B, N, D]


        # Single market key/value     
        k_m = self.k_market(self.market_proto)           # [1, D]
        v_m = self.v_market(self.market_proto)           # [1, D]
        
        # Exposure score (CAPM beta-like)
        score_m = torch.matmul(q_m, k_m.transpose(-1, -2)) / math.sqrt(D)  # [B, N, 1]

        # IMPORTANT: sigmoid, not softmax (exposure, not competition)
        
        att_m = torch.sigmoid(score_m)                   # [B, N, 1]
        if test:
            daily_att = att_m.mean(dim=1)
            daily_att_std = att_m.std(dim=1)

        # Market-driven delta
        delta_m = torch.matmul(att_m, v_m)               # [B, N, D]
   
        # Learned market coefficient
        alpha_m = torch.sigmoid(self.beta_market(x))     # [B, N, 1]

        # ======================================================
        # 2. Idiosyncratic (stock-stock) component
        # ======================================================

        q_s = self.q_idio(x).view(B, N, self.nhead, self.rank // self.nhead).transpose(1, 2)                              # [B, N, R]
        k_s = self.k_idio(x).view(B, N, self.nhead, self.rank // self.nhead).transpose(1, 2)                    # [B, N, R]
        v_s = self.v_idio(x).view(B, N, self.nhead, self.d_model // self.nhead).transpose(1, 2)                             # [B, N, D]

        scores_s = torch.matmul(
            q_s, k_s.transpose(-1, -2)
        ) / math.sqrt(self.rank)                          # [B, N, N]

        att_s = F.softmax(scores_s, dim=-1)              # [B, N, N]
        att_s = self.dropout(att_s)

        delta_s = torch.matmul(att_s, v_s).transpose(1, 2).contiguous().view(B, N, D)               # [B, N, D]

        # Learned idiosyncratic coefficient
        alpha_s = torch.sigmoid(self.beta_idio(x))       # [B, N, 1]

        # ======================================================
        # 3. Combine (CAPM-style decomposition)
        # ======================================================

        out = (
            x
            + alpha_m * delta_m
            + alpha_s * delta_s
        )


        out = self.norm(out)
        if test:
            return out.transpose(0, 1), daily_att, daily_att_std
        
        return out.transpose(0, 1)



class TAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.qtrans = nn.Linear(d_model, d_model, bias=False)
        self.ktrans = nn.Linear(d_model, d_model, bias=False)
        self.vtrans = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = []
        if dropout > 0:
            for i in range(nhead):
                self.attn_dropout.append(Dropout(p=dropout))
            self.attn_dropout = nn.ModuleList(self.attn_dropout)

        # input LayerNorm
        self.norm1 = LayerNorm(d_model, eps=1e-5)
        # FFN layerNorm
        self.norm2 = LayerNorm(d_model, eps=1e-5)
        # FFN
        self.ffn = nn.Sequential(
            Linear(d_model, d_model),
            nn.ReLU(),
            Dropout(p=dropout),
            Linear(d_model, d_model),
            Dropout(p=dropout)
        )

    def forward(self, x):
        x = self.norm1(x)
        q = self.qtrans(x)
        k = self.ktrans(x)
        v = self.vtrans(x)

        dim = int(self.d_model / self.nhead)
        att_output = []
        for i in range(self.nhead):
            if i==self.nhead-1:
                qh = q[:, :, i * dim:]
                kh = k[:, :, i * dim:]
                vh = v[:, :, i * dim:]
            else:
                qh = q[:, :, i * dim:(i + 1) * dim]
                kh = k[:, :, i * dim:(i + 1) * dim]
                vh = v[:, :, i * dim:(i + 1) * dim]
            atten_ave_matrixh = torch.softmax(torch.matmul(qh, kh.transpose(1, 2)), dim=-1)
            if self.attn_dropout:
                atten_ave_matrixh = self.attn_dropout[i](atten_ave_matrixh)
    
            att_output.append(torch.matmul(atten_ave_matrixh, vh))
        att_output = torch.concat(att_output, dim=-1)

        # FFN
        xt = x + att_output
        xt = self.norm2(xt)
        att_output = xt + self.ffn(xt)

        return att_output


class TemporalAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.trans = nn.Linear(d_model, d_model, bias=False)

    def forward(self, z):
        h = self.trans(z) # [N, T, D]
        query = h[:, -1, :].unsqueeze(-1)
        lam = torch.matmul(h, query).squeeze(-1)  # [N, T, D] --> [N, T]
        lam = torch.softmax(lam, dim=1).unsqueeze(1)
        output = torch.matmul(lam, z).squeeze(1)  # [N, 1, T], [N, T, D] --> [N, 1, D]
        return output


class CAPM_Master(nn.Module):
    def __init__(self, d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                 gate_input_start_index=158, gate_input_end_index=221, k=20, tau=1, seq_len=10, beta=None):
        super().__init__()
        # market
        self.k = k
        self.tau = tau
        self.gate_input_start_index = gate_input_start_index
        self.gate_input_end_index = gate_input_end_index
        self.d_gate_input = (gate_input_end_index - gate_input_start_index) # F'

        self.t_layers =  nn.Sequential(
            nn.Linear(d_feat, d_model),
            PositionalEncoding(d_model),
            # intra-stock aggregation
            TAttention(d_model=d_model, nhead=t_nhead, dropout=T_dropout_rate),
        )

        self.s_layers = CAPMAttention(d_model=d_model, nhead=s_nhead, k=k, seq_len=seq_len)

        self.agg_layers = nn.Sequential(
            TemporalAttention(d_model=d_model),
            # # decoder
            nn.Linear(d_model, 1)
        ) 


    def forward(self, x, test=False):
        src = x[:, :, :self.gate_input_start_index] # N, T, D
        output = self.t_layers(src)
        if test:
            output, daily_att, daily_att_std = self.s_layers(output, test)
        else:
            output = self.s_layers(output, test)

        output = self.agg_layers(output)
        if test:
            return output, daily_att, daily_att_std
        
        return output