"""Check fla's parallel_wall_attn forward against naive_wall_attn on CPU.

Runs the Triton kernel under the CPU interpreter, with gpu-kernel-fuzz's
interpreter shim, for three (BT, BS) configs, fp32 and bf16, and seven gate
patterns from mild to very strong decay. Before fix.patch, 33 of 42 cases
are wrong; after it, none are.

Run: python check-fix.py [T]   (needs torch, triton, fla and gpu-kernel-fuzz)
"""
import os, sys, time
os.environ["TRITON_INTERPRET"] = "1"
from gpu_kernel_fuzz.interpreter_compat import install
install()
import torch
from triton.runtime.autotuner import Autotuner
import fla.ops.wall_attn.parallel as wp
from fla.ops.wall_attn import parallel_wall_attn
from fla.ops.wall_attn.naive import naive_wall_attn

def tuner():
    for obj in vars(wp).values():
        for _ in range(8):
            if isinstance(obj, Autotuner):
                if obj.base_fn.__name__ == "parallel_wall_attn_fwd_kernel":
                    return obj
                break
            obj = getattr(obj, "fn", None)
T_ = tuner(); ALL = list(T_.configs)
def pin(BT, BS):
    T_.configs = [c for c in ALL if c.kwargs["BT"] == BT and c.kwargs["BS"] == BS][:1]
    T_.cache.clear()

def run(dtype, g, window=None):
    B, T, H, K = g.shape; V = 32
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(B, T, H, K, generator=gen); k = torch.randn(B, T, H, K, generator=gen); v = torch.randn(B, T, H, V, generator=gen)
    kw = {} if window is None else {"window_size": window}
    o = parallel_wall_attn(q.to(dtype), k.to(dtype), v.to(dtype), g, scale=K ** -0.5, **kw)
    o = o[0] if isinstance(o, tuple) else o
    ref = naive_wall_attn(q.double(), k.double(), v.double(), g.double(), scale=K ** -0.5, **kw)
    ref = ref[0] if isinstance(ref, tuple) else ref
    return (o.double() - ref).abs().max().item(), ref.abs().max().item()

B, T, H, K = 1, int(sys.argv[1]) if len(sys.argv) > 1 else 160, 2, 32
fails = 0
for BT, BS in [(64, 32), (64, 64), (128, 64)]:
    pin(BT, BS)
    for dtype in (torch.float32, torch.bfloat16):
        tol = 1e-3 if dtype == torch.float32 else 3e-2
        cases = [(f"g={x}", torch.full((B, T, H, K), x)) for x in (-0.5, -1.5, -4.0, -20.0)]
        g = torch.full((B, T, H, K), -0.01); g[..., :4] = -3.0; cases.append(("4ch g=-3", g))
        g = torch.nn.functional.logsigmoid(torch.randn(B, T, H, K, generator=torch.Generator().manual_seed(1)) * 2 - 1); cases.append(("logsigmoid", g))
        g = torch.nn.functional.logsigmoid(torch.randn(B, T, H, K, generator=torch.Generator().manual_seed(2)) * 8); cases.append(("logsigmoid 8x", g))
        for name, g in cases:
            t0 = time.time(); err, sc = run(dtype, g); bad = err > tol * max(1, sc); fails += bad
            print(f"BT={BT} BS={BS} {str(dtype)[6:]:8} {name:14} err {err:9.3g} max|ref| {sc:5.3g} {'WRONG' if bad else 'ok'} ({time.time()-t0:.1f}s)", flush=True)
print(fails, "wrong")
