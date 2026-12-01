"""Эталонный контроллер посадки для KiselBench #001.

Нужен организатору, а не моделям: им калибруются сценарии и формулы оценки, по нему проверяется,
что задача решаема. Интерфейс тот же, что у решений моделей: `Controller.reset()` и
`Controller.act(observation) -> 7 команд`.

Идея — «hoverslam» с воротами:
1. Свободное падение строго вертикально: наклонённый падающий корпус аэродинамика сносит в обратную
   от наклона сторону, а рули почти не дают бокового смещения.
2. Торможение по профилю v_ref(h) до «ворот» на высоте H_GATE. Зависнуть на постоянной тяге нельзя
   (минимум 39 %), поэтому, когда нужна тяга меньше минимальной, двигатель гасится: тяга модулируется
   включением и выключением на 40 Гц. Боковое смещение гасится наклоном вектора тяги.
3. Ниже ворот — зависание импульсами, пока ракета не встанет над площадкой, затем спуск и касание
   с почти нулевой боковой скоростью: иначе опоры цепляются и ракету опрокидывает.

Ориентацию держат сопло (при работающем двигателе) и решётчатые рули (на скорости), вращение вокруг
оси ракеты гасят рули. Знаки осей сняты зондом: сопло 1 (+) даёт отрицательную угловую скорость
вокруг X, сопло 2 (+) — вокруг Y; руль X (+) — положительную вокруг Y, руль «вращение» (+) —
отрицательную вокруг X. Результат на зёрнах 0–9: Easy, Freefall, randomize_drop и Chaos — 10 из 10.
"""
from __future__ import annotations

import numpy as np

G = 9.81
DRY_MASS = 91.0 + 47.0 + 4 * 0.05   # корпус + двигатель + рули, кг (rocket.urdf)
FUEL_MASS = 410.9                    # полный бак, кг; в наблюдении — доля от него
MIN_THRUST, MAX_THRUST = 2966.7, 7607.0
LEG_BOTTOM = 2.425                   # от центра корпуса до низа опор, м
PAD_TOP = 0.15                       # верх площадки, м


def rotation(q: np.ndarray) -> np.ndarray:
    """Матрица поворота из кватерниона PyBullet (x, y, z, w): тело -> мир."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class Controller:
    # торможение по профилю: доля от запаса ускорения на полной тяге
    BRAKE_ACC = 14.0       # м/с², чистое замедление на профиле: мягче — дольше работает двигатель
    H_GATE, V_GATE = 8.0, 2.0   # м и м/с: конец торможения, дальше — зависание и спуск
    V_DESC = 1.5           # м/с, спуск от ворот до FLARE
    V_END = 0.3            # м/с, средняя скорость касания (импульсы двигателя дают ±0,15)
    FLARE = 1.0            # м, высота, с которой идём на постоянной скорости V_END
    K_V = 4.0              # 1/с, обратная связь по вертикальной скорости
    # горизонталь: предельные боковое ускорение и наклон оси на торможении, рад
    K_LAT_POS, K_LAT_VEL, MAX_LAT_SPEED = 0.4, 1.2, 8.0
    MAX_LAT_ACC, MAX_TILT = 8.0, 0.35
    # горизонталь ниже ворот: мягкий ПД и малый наклон
    K_POS, K_VEL, HOVER_TILT = 0.08, 0.55, 0.12
    # ориентация
    K_ANG, K_RATE = 2.5, 2.2
    # закрутка вокруг оси ракеты (в хаосе стартует до 0,5 рад/с): гасится только рулями, пока есть
    # поток; сопло вокруг оси момента не даёт, а при касании >0,35 рад/с — провал
    K_YAW = 1.5

    def reset(self) -> None:
        self.powered = False       # двигатель уже включался: идёт активная фаза
        self.descending = False    # над площадкой выровнялись, идём вниз

    def act(self, obs: np.ndarray) -> np.ndarray:
        ang_vel, quat, vel_body, pos = obs[0:3], obs[3:7], obs[7:10], obs[10:13]
        fuel = obs[25]
        on_pad = obs[29] > 0.5
        R = rotation(quat)
        vel = R @ vel_body
        up = R[:, 2]                               # ось ракеты в мире

        h = max(pos[2] - LEG_BOTTOM - PAD_TOP, 0.0)
        mass = DRY_MASS + FUEL_MASS * fuel

        # --- вертикаль -------------------------------------------------------------------------
        # Выше «ворот» H_GATE — торможение по профилю до скорости V_GATE. Ниже ворот ракета
        # висит (ШИМ двигателя), пока не выйдет точно на площадку, затем спускается и садится.
        # гистерезис: начать спуск — когда точно над площадкой, прервать — если заметно увело
        off, drift = np.linalg.norm(pos[:2]), np.linalg.norm(vel[:2])
        if self.descending:
            aligned = off < 1.8 and drift < 0.7
        else:
            aligned = off < 1.4 and drift < 0.5
        if h > self.H_GATE:
            v_ref = -np.sqrt(2.0 * self.BRAKE_ACC * (h - self.H_GATE) + self.V_GATE ** 2)
            # на профиле нужное замедление — производная v_ref по времени: a·vz/v_ref
            acc_ff = float(np.clip(self.BRAKE_ACC * vel[2] / v_ref, 0.0, 1.5 * self.BRAKE_ACC))
            if vel[2] > v_ref + 1.0:
                acc_ff = 0.0                       # ещё не догнали профиль: свободное падение
        else:
            acc_ff = 0.0
            # перед касанием боковая скорость почти ноль: иначе ракета цепляется опорами и
            # опрокидывается (угловая скорость при касании больше 0,35 рад/с — провал)
            calm = drift < 0.12 and off < 1.5
            self.descending = aligned or h < self.FLARE * 0.3   # у самой земли уже не прерываем
            if not self.descending:
                v_ref = 0.0                        # висим и выравниваемся
            elif h > self.FLARE:
                v_ref = -self.V_DESC
            elif calm or h < self.FLARE * 0.3:
                v_ref = -self.V_END
            else:
                v_ref = 0.0                        # над самой площадкой гасим боковой дрейф
        acc_up = G + acc_ff + self.K_V * (v_ref - vel[2])
        thrust = mass * acc_up / max(up[2], 0.5)
        if on_pad or fuel <= 0.0:
            ignite, throttle = 0.0, 0.0
        elif acc_up < G:
            ignite, throttle = 0.0, 0.0            # тормозить не нужно: двигатель выключен
        else:
            ignite = 1.0
            throttle = float(np.clip((thrust - MIN_THRUST) / (MAX_THRUST - MIN_THRUST), 0.0, 1.0))
        self.powered = self.powered or ignite > 0.5

        # --- горизонталь: желаемое направление оси ракеты -----------------------------------------
        # Без тяги ракета держится вертикально: наклонённый падающий корпус аэродинамика сносит
        # в обратную от наклона сторону, а рули почти не дают бокового смещения.
        # На торможении — каскад: желаемая боковая скорость к площадке (с потолком, чтобы не
        # разгоняться), боковое ускорение — по ошибке скорости. Работает, пока тяга большая и
        # сопло послушное. Ниже ворот — мягкий ПД: двигатель работает импульсами.
        if not self.powered:
            acc_lat, thrust_acc, limit = np.zeros(2), G, 0.0
        elif h > self.H_GATE:
            v_lat_ref = -self.K_LAT_POS * pos[:2]
            speed = np.linalg.norm(v_lat_ref)
            if speed > self.MAX_LAT_SPEED:
                v_lat_ref *= self.MAX_LAT_SPEED / speed
            acc_lat = self.K_LAT_VEL * (v_lat_ref - vel[:2])
            thrust_acc, limit = G + self.BRAKE_ACC, self.MAX_TILT
        else:
            acc_lat = -self.K_POS * pos[:2] - self.K_VEL * vel[:2]
            thrust_acc = G
            limit = self.HOVER_TILT * float(np.clip((h - 0.5) / 3.0, 0.0, 1.0))
        norm = np.linalg.norm(acc_lat)
        if norm > self.MAX_LAT_ACC:
            acc_lat *= self.MAX_LAT_ACC / norm
        tilt = acc_lat / thrust_acc
        norm = np.linalg.norm(tilt)
        if norm > limit:
            tilt = tilt * (limit / norm) if norm > 0 else tilt
        # ошибка ориентации в связанной системе: поворот текущей оси к желаемой
        want = np.array([tilt[0], tilt[1], 1.0])
        want /= np.linalg.norm(want)
        err_world = np.cross(up, want)             # ось и величина поворота (малые углы)
        err = R.T @ err_world
        cmd = self.K_ANG * err - self.K_RATE * ang_vel   # желаемое угловое ускорение, норм.

        # момент от сопла пропорционален тяге: на малом газу отклоняем сильнее
        thrust_ratio = (MIN_THRUST + throttle * (MAX_THRUST - MIN_THRUST)) / MAX_THRUST
        gimbal_1 = -cmd[0] / thrust_ratio
        gimbal_2 = -cmd[1] / thrust_ratio
        # рули работают от набегающего потока: при подъёме (поток сверху) их действие обратное
        flow = float(np.clip(-vel_body[2] / 5.0, -1.0, 1.0))
        finlet_x = cmd[1] * flow
        finlet_roll = -cmd[0] * flow + self.K_YAW * ang_vel[2] * flow
        action = np.array([finlet_x, 0.0, finlet_roll, ignite, throttle, gimbal_1, gimbal_2])
        return np.clip(action, [-1, -1, -1, 0, 0, -1, -1], [1, 1, 1, 1, 1, 1, 1])
