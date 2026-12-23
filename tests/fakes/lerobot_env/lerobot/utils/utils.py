import select
import sys


def enter_pressed():
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    return bool(ready) and sys.stdin.readline().strip() == ""


def move_cursor_up(lines):
    print(f"\033[{lines}A", end="")
