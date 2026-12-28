# load_map.py 独立脚本，模拟另一个进程加载地图
import numpy as np
import math

def xy_m_to_colrow(x_m, y_m, origin_x, origin_y, res):
    col = math.floor((x_m - origin_x)/res)
    row = math.floor((y_m - origin_y)/res)
    return col, row

def is_in_grid(col, row, w, h):
    if 0 <= col < w and 0 <= row < h:
        return True
    return False

data = np.load("occupancy_map.npz")
origin_x = data["origin_x"].item()
origin_y = data["origin_y"].item()
resolution = data["resolution"].item()
width = data["width"].item()
height = data["height"].item()
log_odds = data["log_odds"]
observed_mask = data["observed_mask"]

print(f"读回校验 origin({origin_x:.3f},{origin_y:.3f}), res={resolution}, w={width},h={height}")
print(f"读回已观测格子数 {np.sum(observed_mask)}")
