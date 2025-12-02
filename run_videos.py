import subprocess
from pathlib import Path
with open("commands.txt", "r", encoding="utf-8") as f:
    commands = f.readline()
Path_obj = Path(r"F:\Brake_Video\2025年隧道刹车视频")
for video_path in Path_obj.rglob("*.mkv"):
    try:
        real_file_name = str(video_path).replace("\\","/")
        command = commands.replace("%{file_name}%",real_file_name)
        command = command.replace("%{out_name}%",Path(video_path).stem)
        print("Running:", command)
        subprocess.run(command, shell=True)
    except Exception as e:
        print(f"Error processing {video_path}: {e}")