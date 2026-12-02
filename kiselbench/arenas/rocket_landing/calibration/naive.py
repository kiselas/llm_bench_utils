"""Наивный якорь шкалы: «первый рабочий вариант», который пишется за пару минут.

Торможение по профилю до касания, удержание вертикали соплом и рулями, слабая боковая коррекция
наклоном тяги. Без зависания над площадкой, без оценки ветра, тяги и задержек. Отмечает низ
шкалы: что получает модель, которая остановилась на первом работающем контроллере.
"""
import numpy as np

G = 9.81
DRY, FUEL_FULL = 138.2, 410.9
MIN_T, MAX_T = 2966.7, 7607.0
BOTTOM = 2.575                       # от центра корпуса до верха площадки в покое


def rotation(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class Controller:
    def reset(self):
        self.touched = False

    def _touch(self, obs):
        # флаг касания мигает при подскоке — после первого касания двигатель больше не включаем
        self.touched = self.touched or obs[29] > 0.5
        return self.touched

    def act(self, obs):
        R = rotation(obs[3:7])
        vel = R @ obs[7:10]
        pos = obs[10:13]
        h = max(pos[2] - BOTTOM, 0.0)
        mass = DRY + FUEL_FULL * obs[25]
        # вертикаль: профиль торможения a = 14 м/с² до скорости 0,5 м/с у земли
        v_ref = -np.sqrt(2 * 14.0 * max(h - 1.0, 0.0) + 0.25)    # к 1 м — торможение, ниже 0,5 м/с
        # прямая связь — пока идём по профилю быстро; на медленном спуске у земли она поднимала бы
        # ракету, и та висела бы над площадкой, не касаясь её
        ff = 14.0 if vel[2] < v_ref + 1.0 and vel[2] < -1.5 else 0.0
        acc = G + ff + 4.0 * (v_ref - vel[2])
        thrust = mass * acc / max(R[2, 2], 0.5)
        on = not self._touch(obs) and acc > G
        throttle = float(np.clip((thrust - MIN_T) / (MAX_T - MIN_T), 0, 1))
        # горизонталь: слабый ПД наклоном оси, пока работает двигатель
        tilt = np.clip(-0.02 * pos[:2] - 0.1 * vel[:2], -0.12, 0.12) if on and h > 3 else np.zeros(2)
        want = np.array([tilt[0], tilt[1], 1.0])
        want /= np.linalg.norm(want)
        err = R.T @ np.cross(R[:, 2], want)
        cmd = 2.5 * err - 2.2 * obs[0:3]
        flow = float(np.clip(-obs[9] / 5.0, -1, 1))
        a = np.array([cmd[1] * flow, 0.0, -cmd[0] * flow, 1.0 if on else 0.0, throttle, -cmd[0], -cmd[1]])
        return np.clip(a, [-1, -1, -1, 0, 0, -1, -1], [1, 1, 1, 1, 1, 1, 1])
