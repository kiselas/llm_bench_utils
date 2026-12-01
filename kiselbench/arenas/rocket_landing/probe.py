"""Технический зонд PyFlyt Rocket-Landing-v4: физика, топливо, скорость, воспроизводимость.

Запуск в Linux или WSL (под Windows у PyBullet нет готовых колёс):
    ~/kiselbench-venv/bin/python kiselbench/arenas/rocket_landing/probe.py
"""
import time
import numpy as np
import gymnasium as gym
import PyFlyt.gym_envs  # noqa: F401


def make():
    return gym.make("PyFlyt/Rocket-Landing-v4")


def unpack(obs):
    return dict(
        ang_vel=obs[0:3], quat=obs[3:7], lin_vel=obs[7:10], lin_pos=obs[10:13],
        prev_action=obs[13:20], aux=obs[20:29], pad=obs[29],
    )


env = make()
print("obs shape", env.observation_space.shape, "act", env.action_space)

# 1. Что дают разные options
for name, opts in [("default dict()", {}), ("options=None", None),
                   ("randomize only", dict(randomize_drop=True))]:
    obs, info = env.reset(seed=1, options=opts)
    s = unpack(obs)
    print(f"[{name}] pos={np.round(s['lin_pos'],2)} vel_body={np.round(s['lin_vel'],2)} "
          f"quat={np.round(s['quat'],3)} fuel={s['aux'][5]:.4f}")

# 2. Масса и тяговооружённость: свободное падение и полный газ с места
drone = env.unwrapped.env.drones[0]
b = drone.boosters
print("ratio_min_throttle", b.ratio_min_throttle, "ratio_fuel_rate", b.ratio_fuel_rate,
      "max_thrust", b.max_thrust)

obs, _ = env.reset(seed=0, options={})
fuel0 = unpack(obs)["aux"][5]
# время выгорания считается по расходу: на полном газу ракета раньше вылетает за потолок, чем сжигает топливо
print(f"полный газ: топлива {fuel0:.4f} хватает на {fuel0 / float(b.ratio_fuel_rate[0]):.1f} с (по расходу)")
t0 = time.perf_counter()
steps = 0
while True:
    a = np.array([0, 0, 0, 1, 1.0, 0, 0], dtype=np.float64)
    obs, r, term, trunc, info = env.step(a)
    steps += 1
    s = unpack(obs)
    if term or trunc:
        break
dt = time.perf_counter() - t0
print(f"полный газ с места: эпизод {steps} шагов ({steps/40:.2f} с), конец z={s['lin_pos'][2]:.1f}, "
      f"топлива осталось {s['aux'][5]:.4f}, info={ {k: v for k, v in info.items() if v} }; "
      f"{steps/dt:.0f} шагов/с")

# ускорение при min и max газе из первых шагов
for thr in (0.0, 1.0):
    obs, _ = env.reset(seed=0, options={})
    zs = []
    for _ in range(20):
        obs, *_ = env.step(np.array([0, 0, 0, 1, thr, 0, 0], dtype=np.float64))
        zs.append(unpack(obs)["lin_pos"][2])
    zs = np.array(zs[5:])
    acc = np.polyfit(np.arange(len(zs)) / 40, zs, 2)[0] * 2
    print(f"throttle={thr}: вертикальное ускорение {acc:+.2f} м/с^2 (g учтён)")

# 3. Свободное падение с options=None: скорость и время до земли
obs, _ = env.reset(seed=3, options=None)
steps = 0
while True:
    obs, r, term, trunc, info = env.step(np.zeros(7))
    steps += 1
    if term or trunc:
        break
print(f"freefall options=None: {steps/40:.2f} с до конца, info={ {k: v for k, v in info.items() if v} }")

# 4. Воспроизводимость: одинаковое зерно и действия -> одинаковая траектория
def traj(seed):
    e = make()
    obs, _ = e.reset(seed=seed, options=None)
    out = [obs]
    for _ in range(200):
        obs, *_ = e.step(np.array([0.1, -0.1, 0, 1, 0.5, 0.2, -0.2]))
        out.append(obs)
    e.close()
    return np.array(out)

a, b2 = traj(7), traj(7)
print("reproducible:", np.allclose(a, b2), "max diff", np.abs(a - b2).max())
