import numpy as np

data = np.load("occupancy_map.npz")
print("文件里的键：", list(data.keys()))
print("origin_x：", data["origin_x"])
print("origin_y：", data["origin_y"])
print("resolution：", data["resolution"])
print("width：", data["width"])
print("height：", data["height"])
print("log_odds 形状：", data["log_odds"].shape)
print("observed_mask 形状：", data["observed_mask"].shape)
print("已观测格子数：", int(data["observed_mask"].sum()))
