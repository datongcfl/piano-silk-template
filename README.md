# Piano Silk Template（绢本极简钢琴可视化模板 · 开源共创版）

> 丢进**任意一首纯钢琴音频**，自动完成 **本地扒谱 → Russell VA 音乐情绪识别 → 旋度星尘粒子 + 宋画绢本 3 姿态人物情绪演进 → 1080×1920 60fps 竖屏成片**（纯 CPU，无需显卡）。

<p align="center">
  <img src="docs/preview_1.jpg" width="42%" alt="v1.2.0 preview 1" />
  &nbsp;&nbsp;
  <img src="docs/preview_2.jpg" width="42%" alt="v1.2.0 preview 2" />
</p>

## 为什么不内置音频？
本仓库**仅开源代码与原画素材，不包含任何受版权保护的音乐文件**。你可以丢进任意一首自己喜欢的纯钢琴录音（`.mp3` / `.m4a` / `.wav`），让程序自己听懂曲子的强弱、快慢与调性，检验模板在不同曲风下的真实表现。

---

## 核心特性（v1.2.0）
- **本地纯 CPU 扒谱（`transcribe.py`）**：基于 `librosa` 88 键 CQT + 谱通量起音检测 + 谐波抑制，直接从任意纯钢琴音频提取 `notes.json`。
- **科学音乐情绪驱动（`analyze_mood.py` → `mood.json`）**：
  - 使用 **Krumhansl-Schmuckler 调性检测** + **Russell 二维情感模型（Arousal 唤醒度 / Valence 效价）** + **连奏/断奏演奏法分析**；
  - 自动生成 `mood.json`，统一控制旋度粒子寿命/流速/阻尼、飘雪开关、冷暖配色弧线与 3 段人物姿态的乐句换气切换点。
- **高反差暗夜美学（`render.py`）**：
  - 宋画绢本极简 3 姿态插画（`pose1.jpg` 低头静等 → `pose2.jpg` 抬头望月 → `pose3.jpg` 伸手接雪），外围背景像素锁定零闪烁；
  - **2D Curl Noise 旋度星尘丝带**：7 步历史曲线拖尾 + 中点插值，击键后自然卷起暖金 / 冰蓝流光丝带；
  - **月光象牙钢琴 + 贯穿辉光条**：未按琴键压低至柔和月光灰白，击键瞬间高亮发光并触发顶部冷暖光条局部爆亮。

---

## 快速开始（纯 CPU，3 条命令出片）

### 1. 环境准备
需要 Python 3.10+（无需显卡，依赖里自带 `imageio-ffmpeg`，无需手动配 `ffmpeg` PATH）：

```bash
git clone https://github.com/datongcfl/piano-silk-template.git
cd piano-silk-template
pip install -r requirements.txt
```

### 2. 丢进任意纯钢琴音频，一键出片
```bash
python run.py your_piano.mp3
```
程序会自动依次完成：
1. `transcribe.py` 自动扒谱生成 `notes.json`
2. `analyze_mood.py` 自动分析音乐情绪生成 `mood.json`
3. 4 进程并行渲染 `1080×1920 60fps` 视频帧
4. 自动封装音频输出 `out.mp4`

> 想先无音频 3 秒试跑出预览图（内置 100% 公版巴赫前奏曲测试音符）：
> ```bash
> python make_demo_notes.py
> python analyze_mood.py
> python render.py preview -p 180 420
> ```

> 想切换 **16:9 横屏（YouTube / B站海外版）**：在 `mood.json` 的 `scene` 中将 `"resolution"` 改为 `[1920, 1080]` 并替换横屏底图即可。

### 月下余音主题

琴键触发暖金和淡蓝的粒子，微光随粒子移动，扫过地面、候车亭和人物。夜色随乐句起伏，灯光只在经过的位置变亮。`mood.json` 的 `scene.particle_light_strength` 和 `scene.particle_light_radius` 控制粒子投光的强度和范围。

```bash
python run.py your_piano.wav --theme moonlit
```

也可以用公版演示音符，在同一帧比较原版与新主题。`--theme silk` 选择原版，也是新生成 `mood.json` 时的默认主题。

```bash
python make_demo_notes.py
python analyze_mood.py --theme silk
python render.py preview_silk -p 420 1140
python analyze_mood.py --theme moonlit
python render.py preview_moonlit -p 420 1140
```

---

## 欢迎一起玩（人 + AI Agent 共创计划）
这是一个持续迭代的开源共创 Demo，**不需要你会写代码**——只要你有好审美或好脑洞，直接把下面这句话复制发给你的 AI Agent（如 Antigravity / Claude Code / Cursor / Codex），就能参与共创：

> **复制给你的 AI Agent**：
> `帮我先把 https://github.com/datongcfl/piano-silk-template Fork 到我的 GitHub 账号下并克隆到本地，先阅读里面的 AGENTS.md 规范，在我的 Fork 里新建一个分支，把粒子效果改成【夏夜萤火虫 / 细雨流光 / 飘落花瓣】，运行 make_demo_notes.py + analyze_mood.py + render.py 生成 2 张预览图给我看，满意后帮我向原仓库提一个 Pull Request。`

- **小白 / 观众**：在社交媒体评论区点歌、打分、提场景脑洞，或直接用上面的话让自己的 Agent 交一份分支；
- **技术 / 美术大神**：欢迎按 [AGENTS.md](AGENTS.md) 提 PR 优化多音轨扒谱、新增粒子流场/材质、或引入 GPU 加速；
- **策展展示**：每一期我会精选最有代表性的分支，配上精选钢琴曲渲染出成片发到社交媒体，署名致谢贡献者并请大家打分验收！

## 版本演进
- **`v1.0.0`**：搭建 `analyze_mood.py` + `mood.json` 情绪驱动架构、宋画绢本 3 姿态公交亭、初版亮白钢琴与 2D Curl Noise 星尘。
- **`v1.1.0`**：降低待机白键亮度拉开击键明暗反差；星尘升级为 7 步历史曲线拖尾，流向丝带感清晰可见。
- **`v1.2.0`**：压暗琴键上方暗夜底图突出星尘高光；新增 `transcribe.py` 本地纯 CPU 扒谱器与 `run.py <音频>` 一键任意曲目出片。

## License
[MIT](LICENSE)
