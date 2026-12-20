---
name: satisfying-physics
description: 解压物理模拟视频（含三种爆款玩法，全纯代码本地渲染）：1）齿轮变球（Gear Multiply）：无重力圆圈里齿轮挂双弯臂旋转，小球碰齿轮分裂成新颜色装满撑破全屏，碰撞声从稀到密；2）破环逃逸（Ring Escape）：2000 层带缺口同心旋转细环包裹纯黑倒计时圆心，发光彩球冲破缺口连环碎环并爆出日食强光晕与星尘粒子，支持拖入任意歌曲或内置合成配乐，实现「困住时音乐发闷 → 破圈踩点瞬间变清晰」听觉释放；3）行星齿轮碾压（Planetary Gear Crush）：外圈 56 齿固定内齿环里，一大一小（或三枚）金属行星齿轮零打滑纯滚动啮合，单颗小球坠入齿谷后被齿面真挤压分裂、从稀到密弹爆五声音阶水滴泡泡音，顶满整个圆腔后外环连爆 6 道橙白灼热裂纹并在重低音与碎裂声中炸碎成 14 块金属弧段飞散。全部用 numpy + scipy + opencv-python + ffmpeg 本地算，不用拍、不用 AI 视频模型。用户说「做一条解压小球视频」「物理模拟视频」「齿轮变球」「破环逃逸」「ring escape」「小球破圈」「行星齿轮」「齿轮碾压」「齿轮挤球」「像 NexusBox Lab、ring_escape0 或 PhysicsPop 那样的号」「satisfying physics」时使用，哪怕没提 Skill 名字。Make oddly-satisfying physics simulation shorts (Gear Multiply, Beat-Synced Ring Escape, and Planetary Gear Crush) entirely from local code.
---

# 解压物理模拟视频（三玩法）

本 Skill 收录三套 IG / TikTok 上单条几百万到几千万播放的纯代码物理解压玩法，全部在本机用 `numpy + scipy + opencv-python + ffmpeg` 算出来，不联网、不用视频模型：

- **玩法一：齿轮变球（`scripts/physim.py`）** — 无重力圆圈里齿轮挂双弯臂一顺一逆旋转，球碰齿轮分裂成新颜色，装满后撑破铺满全屏再飞散，碰撞声从稀到密。
- **玩法二：破环逃逸（`scripts/ring_escape.py`）** — 两遍真 2D 刚体碰撞物理：先按歌曲鼓点与能量峰值雕刻出不冲突的固定缺口角度，再锁定全部圆环做 100% 确定性物理回放。小球撞到最内层实体环壁时真实弹性反弹、数字冻结、音乐低通发闷并压低 **9 dB**；真正穿过缺口连撞外环时，发光白圈外炸出 360° 闪烁星尘和日食强光晕，音乐同步抬升 **+9 dB** 全频放开，撞上未对齐的实体环壁后真实弹回圆心重新困住，归零瞬间炸开星尘冲击波与刻度环。
- **玩法三：行星齿轮碾压（`scripts/planetary_crush.py`）** — 严格零打滑内啮合行星齿轮 + 不可压缩 2D 刚体挤压物理（对标 `@physics.pop` 920 万播放单条）：外圈 56 齿（或 54 齿）拉丝不锈钢内齿环配 12 颗铆钉，内部行星轮按 $\phi_p = -\frac{N_{\text{ring}} - N_p}{N_p}\theta_p + \frac{\pi}{N_p}$ 纯滚动啮合零穿模；重力下单颗彩球坠入齿谷，每次被行星轮齿面压紧即真挤压分裂、迸发彩光微火花并触发上升五声音阶水滴泡泡音；球体顶满整腔进入过压阶段，转速受阻、机身震颤、外环依次崩开 6 道白芯橙红灼热裂纹，最终在重低音与玻璃金属爆裂声中炸成 14 块带齿弧段与满屏彩球星爆。

## 0. 先说清楚

- 用中文和用户说话。
- 依赖：Python 3.10+，`pip install numpy scipy opencv-python`，命令行能用 `ffmpeg`。第一次用先检查这三样，缺什么告诉用户装什么，用户同意后再装。
- 别人号里的视频只用来参考玩法，不拿来剪、不去水印；我们的画面和声音都从零算出来。
- 先问用户要做哪一种玩法（没说就按需求自动选；说「齿轮变球 / 越变越多」走玩法一，说「破环 / 破圈 / 倒计时环 / 闷音变清晰 / 配歌」走玩法二，说「行星齿轮 / 齿轮碾压 / 齿轮挤球 / 裂纹炸环 / PhysicsPop」走玩法三）。

---

## 玩法一：齿轮变球（Gear Multiply）

脚本：`scripts/physim.py`；默认预设：`presets/gear-multiply.json`。

### 1. 常用参数（用户说「你定」就全用默认）

| 项 | 默认 | 改哪里 |
| --- | --- | --- |
| 总时长 | 约 45 秒（41 秒撑破 + 4.5 秒结尾） | `burst.at_time`、`burst.tail` |
| 涨球节奏 | 12 秒 20 个，28 秒装满 | `multiply.curve`：`t1`、`n1`、`t_full` |
| 装满几个 | 700 | `burst.full_at`；约等于 0.9 ×（圆半径 ÷ 球半径）² |
| 球大小 | 15（1080 宽下的像素半径） | `ball.r` |
| 颜色 | 10 种亮色，每 3 秒换一种 | `palette`、`multiply.color_every`；`multiply.color` 改 `next` 则用下一种颜色 |
| 弯臂转速 | 一条 1.25、一条 -0.85（弧度 / 秒） | `spinner.omega` |
| 撑破后 | 铺满全屏 2400 个球，停 2 秒再飞走 | `burst.fill`、`burst.hold` |
| 重力 / 计数器 | 重力 0、计数器关 | `gravity`、`hud.counter` |
| 声音 | 开，-14 LUFS | `audio.on`、`audio.click_gain`、`audio.pop_gain` |

### 2. 运行步骤

1. 复制 `presets/gear-multiply.json` 按需改参数。
2. 预览（半分辨率，二三十秒）：
   `python scripts/physim.py presets/gear-multiply.json -o 预览.mp4 --preview`
3. 抽帧检查：`ffmpeg -i 预览.mp4 -vf "fps=1/4,scale=200:-1,tile=6x2" -frames:v 1 抽帧.jpg`
4. 正片（1080×1920 30fps，同目录自动生成 `_cover.jpg`）：
   `python scripts/physim.py presets/gear-multiply.json -o 成片.mp4`

---

## 玩法二：破环逃逸（Ring Escape）

脚本：`scripts/ring_escape.py`；内置三套预设：
- `presets/ring-escape-eclipse.json`（1200 环 · 38 秒日食银蓝版，60 秒可设 `--rings 2000 --seconds 60`）
- `presets/ring-escape-fire.json`（1500 环 · 烈焰金橙强光晕）
- `presets/ring-escape-rainbow.json`（1000 环 · 彩虹渐变环）

### 1. 常用参数与命令行快捷覆盖

| 项 | 默认 | 改哪里 / 快捷参数 |
| --- | --- | --- |
| 配色皮肤 | `eclipse`（共 6 套：`eclipse` / `fire` / `rainbow` / `neon` / `aurora` / `cosmos`） | `theme` 或 `--theme fire` |
| 视觉设计 | `classic_glow`（可选 `classic_glow` / `wide_bold` / `rainbow_rings`） | `design` |
| 起始环数 | `1200`（按 60 环/秒 真实速率；60 秒建议 `2000`） | `rings.count` 或 `--rings 2000` |
| 视频时长与帧率 | `38` 秒、`60fps`（1080×1920） | `duration` / `fps` 或 `--seconds 60` |
| 配乐来源 | 内置 108 BPM 深夜氛围合成配乐（零版权风险） | `audio.file` 或 `--audio 歌曲.mp3`（支持任意 mp3/wav/m4a） |
| 踩点破圈 | 开（自动对齐歌曲鼓点，规划多段「2–4 秒困住闷音 → 2–7 秒破圈清晰」区间） | `audio.beat_sync` |
| 闷小声 → 亮大声 | 困住时 `360 Hz` 低通且压低 `-9 dB`（先归一化清晰原曲、不做二次压缩，真实保留 9 dB 响度跃升） | `audio.muffle_hz`、`audio.muffle_db`、`audio.attack_ms`、`audio.release_ms` |
| 响度目标 | 清晰破圈段 `-13 LUFS`，困住闷音段约 `-22 dB` | `audio.lufs` |

### 2. 运行步骤

1. 先出半分辨率 30fps 预览（约 30–40 秒，确认踩点、光晕和倒计时归零）：
   `python scripts/ring_escape.py presets/ring-escape-eclipse.json -o 预览.mp4 --preview`
   想直接配自己的歌：
   `python scripts/ring_escape.py presets/ring-escape-eclipse.json -o 预览.mp4 --audio my_song.mp3 --preview`
2. 抽帧检查：`ffmpeg -i 预览.mp4 -vf "fps=16/35,scale=270:-1,tile=4x4" -frames:v 1 抽帧.jpg`
   重点核对三点：环数是否一路归零到 `0`、破圈瞬间光晕和细环线条是否清晰不糊、闷音与清晰切换是否明显。
3. 出 1080×1920 60fps 正片（同目录自动生成 `_cover.jpg` 强光晕封面）：
   `python scripts/ring_escape.py presets/ring-escape-eclipse.json -o 成片.mp4`
4. 查响度：`ffmpeg -i 成片.mp4 -vn -af ebur128 -f null -`（I 值应在 `-14 LUFS` 附近）。

---

## 玩法三：行星齿轮碾压（Planetary Gear Crush）

脚本：`scripts/planetary_crush.py`；内置三套预设：
- `presets/planetary-crush-twin.json`（经典一大一小双行星轮：`56T` 外内齿环 + `24T` & `12T` 相对 180° 啮合，糖果色光泽球，约 28 秒）
- `presets/planetary-crush-triple.json`（三枚等大行星轮：`54T` 外内齿环 + 三枚 `16T` 隔 120° 啮合，柑橘暖色球）
- `presets/planetary-crush-neon.json`（暗铬工业金属风：`56T` 暗铬齿环 + `24T` & `12T`，霓虹发光球）

### 1. 常用参数与物理约束

| 项 | 默认 | 改哪里 / 快捷参数 |
| --- | --- | --- |
| 外环与行星轮齿数 | `56T` 外环 + `24T / 12T` 双轮（注：均匀排布 `K` 个行星轮时，`ring_teeth` 必须能被 `K` 整除才能全部零打滑啮合） | `gears.ring_teeth`、`gears.planets` |
| 公转角速度 | `0.92 rad/s`（顺时针公转，行星轮自动按齿数比逆时针自转） | `gears.orbit_omega` |
| 小球半径与装满度 | 半径 `11.6 px`、`fill_ratio: 0.99`（约 1200–1280 颗 3D 光泽球顶满至 12 点钟齿谷） | `balls.radius`、`balls.fill_ratio` |
| 颜色与金属质感 | `candy` 糖果色（可选 `candy` / `neon` / `citrus`）、`dark_chrome` 亮银/暗铬 | `palette` 或 `--palette neon`、`dark_chrome` |
| 分裂冷却与速率 | `cooldown: 0.54`、`max_spawns_per_sec: 240`（控制从 1 颗涨满的节奏，通常 23–26 秒顶满） | `multiply.cooldown`、`multiply.max_spawns_per_sec` |
| 过压裂纹与爆裂 | 6 道橙白发光裂纹持续 `2.8s` + 炸环尾帧 `1.35s` | `climax.cracks`、`climax.crack_duration`、`climax.shatter_tail` |
| 4 层物理合成音轨 | 98 Hz 机械低鸣 + 上升五声音阶水滴泡泡音 + 6 声金属玻璃脆裂 + 76 Hz 重低音爆裂，自动归一化至 `-14 LUFS` | `audio.hum_gain`、`audio.pop_gain`、`audio.crack_gain`、`audio.shatter_gain` |

### 2. 运行步骤

1. 先出半分辨率 30fps 预览（约 25–30 秒，使用 `cKDTree` + 多轮 PBD 刚体求解）：
   `python scripts/planetary_crush.py presets/planetary-crush-twin.json -o 预览.mp4 --preview`
2. 抽帧核验：`ffmpeg -i 预览.mp4 -vf "fps=16/28,scale=270:-1,tile=4x4" -frames:v 1 抽帧.jpg`
   重点核对三点：齿牙啮合是否零重叠零打滑、顶满裂纹期是否 100% 填满至顶部齿谷（无黑洞空腔）、炸环瞬间 14 块弧段与彩球星爆是否干脆利落。
3. 出 1080×1920 60fps 正片（约 2 分钟，同目录自动生成 `_cover.jpg` 满腔裂纹封面）：
   `python scripts/planetary_crush.py presets/planetary-crush-twin.json -o 成片.mp4`
4. 查响度：`ffmpeg -i 成片.mp4 -vn -af ebur128 -f null -`（I 值应在 `-14 LUFS` 附近）。

---

## 交付与常见问题

- 交付成片 `.mp4`、封面 `_cover.jpg` 路径，并附一句英文/中文短标题与 3–5 个标签（如 `Wait for the shatter... #satisfying #oddlysatisfying #physics #gears`）。
- 齿轮变球装满后颜色混成彩点：`ball.restitution` 调低（0.85 → 0.75）；球穿弯臂：`substeps` 调到 8。
- 破环逃逸觉得闷音对比不够强：把 `audio.muffle_hz` 降到 `300`、`audio.muffle_gain` 降到 `0.55`。
- 行星齿轮碾压自定义多枚行星轮：保持所有行星轮相同模数（脚本自动按 `ring_pitch_radius / ring_teeth` 统算），均匀隔角排布时确保 `ring_teeth % K == 0` 即可保证每一枚齿面严格啮合；若希望更早或更晚爆裂，调 `multiply.cooldown` 即可。
- 中文路径存封面：三个脚本均已用 `cv2.imencode` 写文件，避免直接用 `cv2.imwrite`。
