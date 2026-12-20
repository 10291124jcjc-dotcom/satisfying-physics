# 解压物理模拟视频 · Satisfying Physics

[中文](#中文) · [English](#english)

本仓库是一个纯代码本地渲染的 **Claude / Antigravity Skill**，现已收录 **三种** IG / TikTok 千万级播放物理解压玩法，不用实拍、不用 AI 视频模型，全靠本机 `numpy + scipy + opencv-python + ffmpeg` 算出来。

### 玩法一：齿轮变球（Gear Multiply）

https://github.com/user-attachments/assets/08556da7-03e0-4452-b9a4-7d23c0d080c3

45 秒纯代码实测样片（[`assets/demo.mp4`](assets/demo.mp4)）：无重力圆圈里齿轮挂双弯臂一顺一逆旋转，球碰齿轮不断变多换色，装满撑破铺满全屏再飞散，碰撞声从稀到密。

### 玩法二：破环逃逸（Ring Escape）

<a href="https://raw.githubusercontent.com/10291124jcjc-dotcom/satisfying-physics/main/assets/ring_escape_demo.mp4"><img src="assets/ring_escape_preview.gif" width="360" alt="Ring Escape 破环逃逸演示（点击查看 35 秒有声原片）"></a>

38 秒纯代码实测样片（[`assets/ring_escape_demo.mp4`](assets/ring_escape_demo.mp4)，点击上方动图或链接看有声完整版）：小球困在纯黑圆心时数字冻结、音乐发闷；冲出缺口飞入外侧黑色峡谷后，旋转细环以每秒 60 环向内崩塌、炸出 360° 闪烁星尘和日食强光晕，音乐同步放开变通透清晰，归零瞬间炸开星尘冲击波与精密刻度环。**支持拖入任意歌曲或使用内置深夜合成配乐。**

### 玩法三：行星齿轮碾压（Planetary Gear Crush）

<a href="https://raw.githubusercontent.com/10291124jcjc-dotcom/satisfying-physics/main/assets/planetary_crush_demo.mp4"><img src="assets/planetary_crush_preview.gif" width="360" alt="Planetary Gear Crush 行星齿轮碾压演示（点击查看 28 秒有声原片）"></a>

28 秒纯代码实测样片（[`assets/planetary_crush_demo.mp4`](assets/planetary_crush_demo.mp4)，点击上方动图或链接看有声完整版）：外圈 56 齿拉丝金属内齿环内，24 齿与 12 齿双行星轮严格零打滑啮合公转；单颗彩球坠入齿谷后被齿面挤压真分裂、从稀到密弹爆上升五声音阶水滴泡泡音，1,280 颗光泽球顶满全腔至 12 点钟齿谷，外环依次崩开 6 道白芯橙红灼热裂纹并在重低音与爆裂声中炸成 14 块带齿金属弧段飞散。**内置双轮糖果、三轮柑橘、暗铬霓虹三套预设。**

---

## 中文

### 为什么直接做成开源 Skill
- **纯代码、零抽卡费**：物理模拟、画面渲染、动态滤波和配乐全在本机算，不烧视频模型积分
- **三种爆款模板一步到位**：
  - `scripts/physim.py`：齿轮变球（对标 NexusBox Lab 风格）
  - `scripts/ring_escape.py`：破环逃逸（含 6 套配色主题、3 种环型设计、自动鼓点检测踩点破圈、闷音→清晰实时滤镜，内置原创合成配乐，也可一键换任意本地歌曲）
  - `scripts/planetary_crush.py`：行星齿轮碾压（对标 PhysicsPop 风格，精确梯形齿面零打滑啮合 + 不可压缩多轮 PBD 刚体堆积 + 过压 6 裂纹震颤炸环 + 机械低鸣/五声泡泡音/碎裂重低音 4 层合成音轨）
- **快且可改**：半分辨率预览二三十秒出片，正片 1080×1920，所有参数都在 `presets/*.json` 里

### 装

把这个仓库的链接丢给 Claude Code / Codex / Antigravity，说「帮我装成 Skill」。

需要 Python 3.10+、`pip install numpy scipy opencv-python`，以及命令行能用的 `ffmpeg`。

### 用

**1）齿轮变球**
```bash
python scripts/physim.py presets/gear-multiply.json -o 预览.mp4 --preview   # 半分辨率，二三十秒
python scripts/physim.py presets/gear-multiply.json -o 成片.mp4             # 1080x1920 正片
```

**2）破环逃逸（内置配乐或换自己的歌）**
```bash
python scripts/ring_escape.py presets/ring-escape-eclipse.json -o 预览.mp4 --preview
python scripts/ring_escape.py presets/ring-escape-eclipse.json -o 成片.mp4
python scripts/ring_escape.py presets/ring-escape-fire.json -o 烈焰版.mp4 --audio my_song.mp3
```

**3）行星齿轮碾压（双轮 / 三轮 / 暗铬霓虹）**
```bash
python scripts/planetary_crush.py presets/planetary-crush-twin.json -o 预览.mp4 --preview
python scripts/planetary_crush.py presets/planetary-crush-twin.json -o 成片.mp4
python scripts/planetary_crush.py presets/planetary-crush-triple.json -o 三轮版.mp4
python scripts/planetary_crush.py presets/planetary-crush-neon.json -o 暗铬霓虹.mp4
```

可用预设：`presets/gear-multiply.json`、`presets/ring-escape-eclipse.json`、`presets/ring-escape-fire.json`、`presets/ring-escape-rainbow.json`、`presets/planetary-crush-twin.json`、`presets/planetary-crush-triple.json`、`presets/planetary-crush-neon.json`。完整参数说明见 [`SKILL.md`](SKILL.md)。

### 许可

代码 MIT。玩法参考了 IG / TikTok 上的物理解压号（如 NexusBox Lab、ring_escape0、PhysicsPop），全部代码与内置配乐均从零编写，不含对方任何素材。

---

## English

A pure-code **Claude / Antigravity Skill** for generating oddly-satisfying physics shorts locally with `numpy`, `scipy`, `opencv-python`, and `ffmpeg` — no footage, no AI video APIs.

- **Mode 1 · Gear Multiply (`scripts/physim.py`)**: Zero-gravity balls multiply when touching a dual-arm rotating gear until the circle bursts, with synthesized collision audio. Demo: [`assets/demo.mp4`](assets/demo.mp4).
- **Mode 2 · Ring Escape (`scripts/ring_escape.py`)**: 2,000 concentric notched rotating rings count down around a dark core while a neon orb shatters cascades of rings with eclipse corona flares and stardust. Features **beat-synced breakouts** and **dynamic muffled-to-clear low-pass audio** — works out-of-the-box with a built-in 2am synth track or any MP3/WAV via `--audio`. Demo: [`assets/ring_escape_demo.mp4`](assets/ring_escape_demo.mp4).
- **Mode 3 · Planetary Gear Crush (`scripts/planetary_crush.py`)**: Zero-slip meshing planet gears orbit inside a brushed-steel 56T internal ring gear. A single glossy bead drops under gravity, multiplies on every gear-tooth pinch with sparks and ascending pentatonic bubble pops, packs 1,280 incompressible marbles wall-to-wall to overpressure with 6 glowing cracks, and shatters the ring into 14 flying toothed shards. Demo: [`assets/planetary_crush_demo.mp4`](assets/planetary_crush_demo.mp4).

Install by sharing this repo URL with Claude Code / Codex / Antigravity. Requires Python 3.10+, `numpy scipy opencv-python`, and `ffmpeg`.

```bash
# Mode 1: Gear Multiply
python scripts/physim.py presets/gear-multiply.json -o out.mp4

# Mode 2: Ring Escape (built-in music or drop your own song)
python scripts/ring_escape.py presets/ring-escape-eclipse.json -o ring_out.mp4
python scripts/ring_escape.py presets/ring-escape-fire.json -o ring_fire.mp4 --audio song.mp3

# Mode 3: Planetary Gear Crush (twin / triple / dark-chrome neon)
python scripts/planetary_crush.py presets/planetary-crush-twin.json -o crush_out.mp4
python scripts/planetary_crush.py presets/planetary-crush-triple.json -o crush_triple.mp4
```

License: MIT.
