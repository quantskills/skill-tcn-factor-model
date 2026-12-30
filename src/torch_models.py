from __future__ import annotations
from typing import Any
import numpy as np

def _torch():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise RuntimeError("PyTorch is required. Install it with: pip install torch") from exc
    return torch, nn, DataLoader, TensorDataset

class TorchRegressor:
    def __init__(self, network: Any, config: dict[str, Any], seed: int):
        torch, _, _, _ = _torch(); self.torch=torch; self.network=network; self.config=config; self.seed=seed
        self.device=torch.device("cuda" if torch.cuda.is_available() and config.get("device") != "cpu" else "cpu"); self.network.to(self.device)
    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int|None=None):
        torch, nn, DataLoader, TensorDataset=_torch(); torch.manual_seed(self.seed)
        from torch.utils.data import StackDataset
        loader = DataLoader(StackDataset(x, torch.as_tensor(y, dtype=torch.float32)),
                            batch_size=int(self.config.get("sample_batch_size", 8192)), shuffle=True)
        opt=torch.optim.AdamW(self.network.parameters(),lr=float(self.config.get("learning_rate",1e-3)),weight_decay=float(self.config.get("weight_decay",1e-5))); self.network.train()
        for _ in range(int(epochs or self.config.get("epochs",80))):
            for bx,by in loader:
                bx,by=bx.to(self.device),by.to(self.device); opt.zero_grad(set_to_none=True); pred=self.network(bx).squeeze(-1); loss=nn.functional.mse_loss(pred,by); loss.backward(); torch.nn.utils.clip_grad_norm_(self.network.parameters(),5.0); opt.step()
        return self
    def predict(self,x:np.ndarray)->np.ndarray:
        torch,_,_,_=_torch(); self.network.eval(); out=[]
        with torch.no_grad():
            _, _, DataLoader, _ = _torch()
            for batch in DataLoader(x, batch_size=int(self.config.get("sample_batch_size", 8192))):
                out.append(self.network(batch.to(self.device)).squeeze(-1).cpu().numpy())
        return np.concatenate(out) if out else np.empty(0,dtype="float32")

def _mlp(nn, dims, dropout):
    layers=[]
    for a,b in zip(dims[:-1],dims[1:]):
        layers += [nn.Linear(a,b), nn.LayerNorm(b), nn.GELU()]
        if dropout: layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)

def _factory(kind, input_dim, config, seed):
    torch, nn, _, _ = _torch()
    torch.manual_seed(seed)
    d = int(config.get("hidden_dims", [256, 128])[0])
    drop = float(config.get("dropout", 0.1))

    if kind == "tcn":
        class CausalResidualBlock(nn.Module):
            def __init__(self, channels, kernel_size, dilation):
                super().__init__()
                padding = (kernel_size - 1) * dilation
                self.conv1 = nn.Conv1d(
                    channels, channels, kernel_size, padding=padding, dilation=dilation
                )
                self.conv2 = nn.Conv1d(
                    channels, channels, kernel_size, padding=padding, dilation=dilation
                )
                self.activation = nn.GELU()
                self.dropout = nn.Dropout(drop)

            def forward(self, x):
                length = x.shape[-1]
                z = self.conv1(x)[..., :length]
                z = self.dropout(self.activation(z))
                z = self.conv2(z)[..., :length]
                z = self.dropout(self.activation(z))
                return x + z

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                channels = int(config.get("tcn_channels", 64))
                kernel_size = int(config.get("tcn_kernel_size", 3))
                dilations = config.get("tcn_dilations", [1, 2, 4, 8, 16])
                dilations = [int(value) for value in dilations]
                self.input_projection = nn.Conv1d(input_dim, channels, 1)
                self.blocks = nn.ModuleList(
                    [
                        CausalResidualBlock(channels, kernel_size, dilation)
                        for dilation in dilations
                    ]
                )
                self.head = nn.Sequential(
                    nn.LayerNorm(channels),
                    nn.Linear(channels, d),
                    nn.GELU(),
                    nn.Dropout(drop),
                    nn.Linear(d, 1),
                )

            def forward(self, x):
                if x.ndim != 3:
                    raise ValueError(
                        "TCN expects [batch, history_window, factor_count] input"
                    )
                z = self.input_projection(x.transpose(1, 2))
                for block in self.blocks:
                    z = block(z)
                return self.head(z[:, :, -1])
    elif kind=="deepsets":
        class Net(nn.Module):
            def __init__(self):
                super().__init__(); e=int(config.get("set_embedding_dim",64)); self.phi=_mlp(nn,[1,e,e],drop); self.rho=_mlp(nn,[e*2,d,d],drop); self.out=nn.Linear(d,1)
            def forward(self,x):
                t=self.phi(x.unsqueeze(-1)); pooled=torch.cat([t.mean(1),t.amax(1)],1); return self.out(self.rho(pooled))
    elif kind=="dcn":
        class Net(nn.Module):
            def __init__(self):
                super().__init__(); self.cross=nn.ModuleList([nn.Linear(input_dim,1) for _ in range(int(config.get("cross_layers",3)))]); self.deep=_mlp(nn,[input_dim,*[int(v) for v in config.get("hidden_dims",[256,128])]],drop); self.out=nn.Linear(input_dim+int(config.get("hidden_dims",[256,128])[-1]),1)
            def forward(self,x):
                x0=x; z=x
                for layer in self.cross: z=x0*layer(z)+z
                return self.out(torch.cat([z,self.deep(x)],1))
    elif kind=="deepfm":
        class Net(nn.Module):
            def __init__(self):
                super().__init__(); e=int(config.get("embedding_dim",16)); self.emb=nn.Parameter(torch.randn(input_dim,e)*.02); self.linear=nn.Linear(input_dim,1); self.deep=_mlp(nn,[input_dim,*[int(v) for v in config.get("hidden_dims",[256,128])]],drop); self.out=nn.Linear(int(config.get("hidden_dims",[256,128])[-1]),1)
            def forward(self,x):
                v=x.unsqueeze(-1)*self.emb; summed=v.sum(1); fm=.5*(summed.square()-v.square().sum(1)).sum(1,keepdim=True); return self.linear(x)+fm+self.out(self.deep(x))
    elif kind=="regime-moe":
        class Net(nn.Module):
            def __init__(self):
                super().__init__(); n=int(config.get("experts",4)); self.gate=nn.Sequential(nn.Linear(input_dim,d),nn.GELU(),nn.Linear(d,n)); self.experts=nn.ModuleList([nn.Sequential(_mlp(nn,[input_dim,d,d],drop),nn.Linear(d,1)) for _ in range(n)])
            def forward(self,x):
                w=torch.softmax(self.gate(x),1); p=torch.cat([e(x) for e in self.experts],1); return (w*p).sum(1,keepdim=True)
    elif kind=="graph":
        class Net(nn.Module):
            def __init__(self):
                super().__init__(); h=int(config.get("graph_hidden_dim",32)); self.proj=nn.Linear(1,h); self.mix=nn.Linear(h,h); self.head=_mlp(nn,[h*2,d,d],drop); self.out=nn.Linear(d,1)
            def forward(self,x):
                z=self.proj(x.unsqueeze(-1)); left=torch.roll(z,1,1); right=torch.roll(z,-1,1); z=torch.relu(self.mix((z+left+right)/3)); pooled=torch.cat([z.mean(1),z.amax(1)],1); return self.out(self.head(pooled))
    else: raise ValueError(f"unsupported model: {kind}")
    return TorchRegressor(Net(),config,seed)

def create_tcn(input_dim, config, seed):
    return _factory("tcn", input_dim, config, seed)
