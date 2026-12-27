"""Materialize a standalone RepoPilot folder in a new destination."""
import argparse
from pathlib import Path
from shutil import copyfile, copytree


def build(destination):
    root = Path(__file__).resolve().parent
    output = Path(destination) / 'repopilot'
    copytree(root/'skill_src'/'repopilot', output)
    scripts = output/'scripts'
    scripts.mkdir()
    for name in ('report_summary.py', 'static_outcome.py'):
        copyfile(root/name, scripts/name)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='生成独立的 RepoPilot Skill 目录，不覆盖已有安装')
    parser.add_argument('destination', type=Path)
    try:
        print(build(parser.parse_args().destination))
    except FileExistsError:
        parser.error('目标已存在，请选择新的输出目录。')
