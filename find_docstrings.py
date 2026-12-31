import sys

file_path = 'chararep/face_swapper.py'
with open(file_path, 'r') as f:
    lines = f.readlines()

for i, line in enumerate(lines):
    if '"""' in line:
        print(f"{i+1}: {line.strip()}")
