"""一键出片脚本：丢进任意纯钢琴音频，自动扒谱 -> 情绪分析 -> 多进程渲染 -> 封装音频为 out.mp4。

用法:
    python run.py your_piano.mp3          (默认 4 进程，自动扒谱 + 情绪分析)
    python run.py your_piano.m4a 6        (指定 6 进程)
    python run.py your_piano.wav --theme moonlit  (使用「月下余音」)
    python run.py                         (如目录已有 seg.m4a，直接运行)
"""
import argparse
import json, os, shutil, subprocess, sys, time
from analyze_mood import THEMES


def find_ffmpeg():
    env_ff = os.environ.get("FFMPEG_PATH")
    if env_ff and os.path.isfile(env_ff):
        return env_ff
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        if ff and os.path.isfile(ff):
            return ff
    except Exception:
        pass
    return "ffmpeg"


D = os.path.dirname(os.path.abspath(__file__))
os.chdir(D)

audio_arg = None
workers = min(4, os.cpu_count() or 4)
parser = argparse.ArgumentParser(description="Render a piano recording as a video.")
parser.add_argument("inputs", nargs="*", metavar="audio_or_workers")
parser.add_argument("--theme", choices=THEMES)
args = parser.parse_intermixed_args()
for arg in args.inputs:
    if arg.isdigit():
        workers = int(arg)
    else:
        audio_arg = os.path.abspath(arg)

if audio_arg:
    if not os.path.isfile(audio_arg):
        sys.exit(f"找不到音频文件: {audio_arg}")
    audio_path = audio_arg
    print(f"[1/4] 自动扒谱: {os.path.basename(audio_path)} -> notes.json")
    subprocess.check_call([sys.executable, "transcribe.py", audio_path, "notes.json"])
else:
    audio_path = os.path.join(D, "seg.m4a")
    if not os.path.isfile(audio_path):
        sys.exit("用法: python run.py <你的钢琴音频.mp3/.m4a/.wav> [进程数]")
    if not os.path.isfile("notes.json"):
        print("[1/4] 自动扒谱: seg.m4a -> notes.json")
        subprocess.check_call([sys.executable, "transcribe.py", audio_path, "notes.json"])

if audio_arg or args.theme or not os.path.isfile("mood.json"):
    print("[2/4] 自动情绪分析: notes.json -> mood.json")
    mood_command = [sys.executable, "analyze_mood.py", "notes.json", "mood.json"]
    if args.theme:
        mood_command.extend(["--theme", args.theme])
    subprocess.check_call(mood_command)

NF = int(json.load(open("notes.json", encoding="utf-8"))["DUR"] * 60)
step = -(-NF // workers)
t0 = time.time()

print(f"[3/4] 启动 {workers} 进程渲染 {NF} 帧 (1080x1920 60fps)...")
procs = [
    subprocess.Popen([sys.executable, "render.py", f"c{i}.mp4", str(i * step), str(min(NF, (i + 1) * step))])
    for i in range(workers)
]
bad = [p.wait() for p in procs]
if any(bad):
    sys.exit(f"渲染出错，返回码 {bad}")

with open("list.txt", "w", encoding="utf-8") as f:
    for i in range(workers):
        f.write(f"file c{i}.mp4\n")

print("[4/4] 合并分段并封装音频 -> out.mp4")
subprocess.check_call([
    find_ffmpeg(), "-v", "error", "-y", "-f", "concat", "-i", "list.txt", "-i", audio_path,
    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "out.mp4"
])

for i in range(workers):
    os.remove(f"c{i}.mp4")
os.remove("list.txt")
print("完成: out.mp4  用时 %d 秒" % (time.time() - t0))
