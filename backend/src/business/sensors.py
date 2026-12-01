"""Station RIG-04 optional acquisition channels and their per-specimen scan costs."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Sensor:
    key: str
    label: str
    port: str
    seconds: int


SENSORS = (
    Sensor("root_strain", "桨柄根部应变（με）", "A1", 8),
    Sensor("neck_travel", "过渡颈位移（mm）", "A2", 10),
    Sensor("tip_accel", "桨尖振动峰值（g）", "A3", 10),
    Sensor("clamp_pressure", "夹具气压（kPa）", "A4", 7),
    Sensor("shop_temp", "试验间温度（°C）", "A5", 6),
    Sensor("return_current", "回程电流（A）", "A6", 5),
)

BASELINE_SECONDS = sum(sensor.seconds for sensor in SENSORS)
