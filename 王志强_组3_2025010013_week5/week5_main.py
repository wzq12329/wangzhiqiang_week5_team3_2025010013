
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ===================== 参数 =====================
CSV_PATH = "beam_colrow.csv"
NPZ_PATH = "occupancy_map.npz"

p_occ = 0.7
p_free = 0.3
p_prior = 0.5

map_origin_x = -0.174
map_origin_y = -9.349
resolution = 0.05
width = 68
height = 236

log_min = -4.0
log_max = 4.0


def logit(p):
    return math.log(p / (1.0 - p))


log_prior = logit(p_prior)
log_occ_inc = logit(p_occ) - log_prior
log_free_inc = logit(p_free) - log_prior


def logodds2prob(log_value):
    return 1.0 / (1.0 + np.exp(-log_value))


def is_in_grid(c, r, w, h):
    return 0 <= c < w and 0 <= r < h


def bresenham_line(x0, y0, x1, y1):
    points = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    x, y = x0, y0
    while True:
        if (x, y) == (x1, y1):
            break
        points.append((x, y))

        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return points


# ===================== 初始化 =====================
log_odds = np.full((height, width), log_prior, dtype=np.float64)
observed_mask = np.zeros((height, width), dtype=bool)


def update_ray(log_odds, obs_mask, origin_col, origin_row, hit_col, hit_row):
    h, w = log_odds.shape

    if not is_in_grid(origin_col, origin_row, w, h):
        return

    if origin_col == hit_col and origin_row == hit_row:
        if is_in_grid(hit_col, hit_row, w, h):
            log_odds[hit_row, hit_col] = np.clip(
                log_odds[hit_row, hit_col] + log_occ_inc,
                log_min,
                log_max
            )
            obs_mask[hit_row, hit_col] = True
        return

    path = bresenham_line(
        origin_col, origin_row, hit_col, hit_row
    )

    for c, r in path:
        if is_in_grid(c, r, w, h):
            log_odds[r, c] = np.clip(
                log_odds[r, c] + log_free_inc,
                log_min,
                log_max
            )
            obs_mask[r, c] = True

    if is_in_grid(hit_col, hit_row, w, h):
        log_odds[hit_row, hit_col] = np.clip(
            log_odds[hit_row, hit_col] + log_occ_inc,
            log_min,
            log_max
        )
        obs_mask[hit_row, hit_col] = True


# ===================== 读取 CSV =====================
df = pd.read_csv(
    CSV_PATH,
    sep=None,
    engine="python",
    skipinitialspace=True
)

df.columns = [str(c).strip().lower() for c in df.columns]
print("解析后的列名：", list(df.columns))
print("数据形状：", df.shape)
print(df.head())

required = {
    "origin_col",
    "origin_row",
    "hit_col",
    "hit_row",
    "origin_in",
    "hit_in"
}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"缺少列：{missing}；当前列名：{list(df.columns)}")

for c in ["origin_col", "origin_row", "hit_col", "hit_row"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

total_beams = len(df)
valid_hit = 0
no_return = 0
skip_count = 0

for _, row in df.iterrows():
    # 无回波：hit_in 为 False，或者 hit 坐标是 NaN
    if (not bool(row["hit_in"])) or pd.isna(row["hit_col"]) or pd.isna(row["hit_row"]):
        no_return += 1
        continue

    # 起点不在地图内
    if not bool(row["origin_in"]):
        skip_count += 1
        continue

    oc = int(row["origin_col"])
    or_ = int(row["origin_row"])
    hc = int(row["hit_col"])
    hr = int(row["hit_row"])

    if not is_in_grid(oc, or_, width, height):
        skip_count += 1
        continue
    if not is_in_grid(hc, hr, width, height):
        skip_count += 1
        continue

    valid_hit += 1
    update_ray(log_odds, observed_mask, oc, or_, hc, hr)


# ===================== 统计 =====================
total_cell = width * height
obs_cell = int(np.sum(observed_mask))
unknown_cell = total_cell - obs_cell

print(
    f"总射线数：{total_beams}，有效命中：{valid_hit}，"
    f"无回波：{no_return}，跳过：{skip_count}"
)
print(
    f"总格子：{total_cell}，已观测：{obs_cell}，"
    f"未知格子：{unknown_cell}"
)


# ===================== 绘图 =====================
prob_map = logodds2prob(log_odds)

vis = np.full_like(prob_map, 0.5)
vis[observed_mask & (prob_map < 0.5)] = 1.0
vis[observed_mask & (prob_map > 0.5)] = 0.0

plt.figure(figsize=(6, 10))
plt.imshow(
    vis,
    cmap="gray",
    origin="lower",
    vmin=0.0,
    vmax=1.0
)
plt.title("Occupancy grid map")
plt.xlabel("col")
plt.ylabel("row")
plt.savefig("grid_map.png", dpi=300, bbox_inches="tight")
plt.show()


# ===================== 保存 =====================
np.savez(
    NPZ_PATH,
    origin_x=map_origin_x,
    origin_y=map_origin_y,
    resolution=resolution,
    width=width,
    height=height,
    log_odds=log_odds,
    observed_mask=observed_mask
)

print(
    f"读回校验 origin=({map_origin_x}, {map_origin_y}), "
    f"res={resolution}, w={width}, h={height}"
)
print(f"读回已观测格子数：{obs_cell}")
