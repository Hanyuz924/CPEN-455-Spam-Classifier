import torch, torch.nn as nn, torch.nn.functional as F
import re


class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r = 16, alpha = 32, dropout = 0.0):
        super().__init__()
        assert isinstance(base_linear, nn.Linear)
        #original linear layer dimension
        self.in_features  = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.scaling = alpha / r
        self.dropout = nn.Identity() if dropout == 0 else nn.Dropout(dropout)

        self.weight = base_linear.weight            # [out, in]
        self.bias   = base_linear.bias

        # LoRA : [r, in], B: [out, r]
        self.lora_A = nn.Parameter(torch.zeros(r, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))
        nn.init.normal_(self.lora_A, std=1.0 / (r ** 0.5))
        nn.init.zeros_(self.lora_B)


        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

        self.merged = False  

    def forward(self, x: torch.Tensor): 
        out = F.linear(x, self.weight, self.bias)  # original output
        if self.r >0 and not self.merged:
            x_dropped = self.dropout(x)
            out = out + self.scaling * F.linear(F.linear(x_dropped, self.lora_A), self.lora_B)
        return out
    
    @torch.no_grad()
    def merge_weights(self):
        if self.merged or self.r == 0: return
        # W <- W + scaling * (B @ A)
        delta = (self.lora_B @ self.lora_A) * self.scaling  # [out,in]
        self.weight.add_(delta)
        self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if not self.merged or self.r == 0: return
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.weight.sub_(delta)
        self.merged = False

@torch.no_grad()
def merge_all_lora(model: nn.Module):
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.merge_weights()   # W += scaling * (B @ A)

def inject_lora(
    model,
    target_modules=("q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"),
    r=16,
    alpha=32,
    dropout=0.05,
    add_layers = None,  
):

    module_pat = re.compile(r"(?:^|\.)(%s)$" % "|".join(target_modules))
    layer_pat = re.compile(r"layers\.(\d+)\.")

    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if not isinstance(child, nn.Linear):
                continue
            if not module_pat.search(full):
                continue
            if add_layers is not None:
                m = layer_pat.search(full)
                if m is None:
                    continue
                layer_idx = int(m.group(1))
                if layer_idx not in add_layers:
                    continue
            setattr(module, child_name,
                    LoRALinear(child, r=r, alpha=alpha, dropout=dropout))

    return model


@torch.no_grad()
def strip_lora_and_restore_linear(model: nn.Module):
    def _convert(module: nn.Module):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                if not child.merged and child.r > 0:
                    child.merge_weights()
                new_linear = nn.Linear(
                    in_features=child.in_features,
                    out_features=child.out_features,
                    bias=(child.bias is not None),
                    device=child.weight.device,
                    dtype=child.weight.dtype,
                )
                with torch.no_grad():
                    new_linear.weight.copy_(child.weight)
                    if child.bias is not None:
                        new_linear.bias.copy_(child.bias)
                setattr(module, name, new_linear)
            else:
                _convert(child)
    _convert(model)