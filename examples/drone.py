# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "torch>=2.6"]
# ///

import argparse
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

GRAVITY, INERTIA, DRAG, SPIN_DRAG = 9.81, .08, .15, .05
THRUST, TORQUE, DT = 24., 4., .04
FLIGHTS = 200
NAMES = ('x', 'z', 'phi', 'vx', 'vz', 'omega')
BOX = np.array((2., 1.5, .6, 2., 2., 2.))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 2))
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=.01)

    def forward(self, s):
        out = self.net(s*s.new_tensor((.5, .5, 1, .5, .5, .5)))
        hover = math.log(GRAVITY/(THRUST-GRAVITY))
        return THRUST*torch.sigmoid(out[..., 0]+hover), TORQUE*torch.tanh(out[..., 1])


def step(lib, s, thrust, torque, wind=0.):
    stack = (lambda v: torch.stack(v, -1)) if lib is torch else (lambda v: np.stack(v, -1))

    def rate(q):
        _, _, phi, vx, vz, omega = (q[..., i] for i in range(6))
        return stack((vx, vz, omega, -thrust*lib.sin(phi)-DRAG*vx+wind,
                      thrust*lib.cos(phi)-GRAVITY-DRAG*vz, torque/INERTIA-SPIN_DRAG*omega))
    a = rate(s)
    b = rate(s+DT/2*a)
    c = rate(s+DT/2*b)
    return s+DT/6*(a+2*b+2*c+rate(s+DT*c))


def train():
    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=2e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=500, eta_min=2e-4)
    box = torch.tensor((2, 1.5, .65, 2, 2, 2.))
    for epoch in range(1, 501):
        s = (2*torch.rand(192, 6)-1)*box*min(1., .3+.7*epoch/150)
        cost = 0.
        for t in range(90):
            thrust, torque = policy(s)
            s = step(torch, s, thrust, torque)
            x, z, phi, vx, vz, omega = s.unbind(-1)
            loss = (2*x**2+2.5*z**2+3*phi**2+20*torch.relu(phi.abs()-.55)**2+20*torch.relu(-1.8-z)**2
                    + .4*vx**2+.4*vz**2+.25*omega**2+.002*(thrust-GRAVITY)**2+.02*torque**2)
            cost = cost+(1 if t < 65 else 4)*loss.mean()/90
        optimizer.zero_grad()
        cost.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 5.)
        optimizer.step()
        schedule.step()
    return policy


def fly(control, gust):
    s = np.random.default_rng(1234).uniform(-1, 1, (FLIGHTS, 6))*BOX
    side = np.where(np.arange(FLIGHTS) % 2, -1., 1.)
    crashed = np.zeros(FLIGHTS, bool)
    for t in range(150):
        thrust, torque = control(s)
        s = step(np, s, np.clip(thrust, 0, THRUST), np.clip(torque, -TORQUE, TORQUE),
                 gust*side*(35 <= t < 50))
        crashed |= ~np.isfinite(s).all(1) | (abs(s[:, 2]) > math.pi/2) | (s[:, 1] < -2.5)
    good = ~crashed & (np.hypot(s[:, 0], s[:, 1]) < .15) & (np.hypot(s[:, 3], s[:, 4]) < .15) & (abs(s[:, 2]) < .12)
    return int(good.sum())


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--bin', default='eqfind')
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    torch.manual_seed(42)
    policy = train().eval()

    @torch.no_grad()
    def network(s):
        return (v.numpy().astype(float) for v in policy(torch.tensor(s, dtype=torch.float32)))

    def samples(n, seed):
        rng = np.random.default_rng(seed)
        wide = rng.uniform(-1, 1, (3*n//4, 6))*(2.2, 1.8, .75, 2.5, 2.5, 2.5)
        close = rng.uniform(-1, 1, (n-len(wide), 6))*(.5, .5, .25, .6, .6, .6)
        s = np.vstack((wide, close))
        return s, np.column_stack(tuple(network(s)))

    s, y = samples(1000, 102)
    fresh, truth = samples(1000, 103)
    laws, report = [], dict(weights=sum(p.numel() for p in policy.parameters()), samples=len(s))
    with TemporaryDirectory() as tmp:
        for k, name in enumerate(('thrust', 'torque')):
            table = Path(tmp)/f'{name}.csv'
            np.savetxt(table, np.c_[s, y[:, k]], header=','.join((*NAMES, name)), delimiter=',', comments='', fmt='%.12g')
            fit = json.loads(subprocess.run([args.bin, 'fit', table, '-y', name, '--json'], check=True,
                                            text=True, capture_output=True).stdout)
            law = eval(f"lambda {','.join(f'x{i}' for i in range(6))}: {fit['expression']}",
                       {'__builtins__': {}, 'Abs': np.abs, 'log': np.log, 'pi': np.pi,
                        **{f: getattr(np, f) for f in ('sin', 'cos', 'tan', 'tanh', 'exp', 'sqrt', 'arctan', 'sign')}})
            laws.append(law)
            miss = law(*fresh.T)-truth[:, k]
            report[name] = dict(formula=fit['title'], r2=1-float((miss**2).mean()/truth[:, k].var()))
    formulas = lambda s: (np.broadcast_to(law(*s.T), len(s)) for law in laws)
    for label, gust in (('still', 0.), ('gust', 2.5)):
        for who, control in (('network', network), ('formulas', formulas)):
            report[f'{label}_{who}'] = fly(control, gust)
    report['flights'] = FLIGHTS
    summary = json.dumps(report, indent=2, allow_nan=False)
    args.out.write_text(summary + '\n')
    print(summary)


if __name__ == '__main__':
    main()
