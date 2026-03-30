import subprocess

with open('result.txt', 'w', encoding='utf-8') as f:
    res = subprocess.run(["python", "-u", "train.py"], capture_output=True, text=True)
    f.write(f"CODE: {res.returncode}\n")
    f.write(f"OUT:\n{res.stdout}\n")
    f.write(f"ERR:\n{res.stderr}\n")
