"""Read-only checks for NeuroNet-AD's class/view/filename layout."""
from contextlib import contextmanager
import os
from stat import S_ISREG

from .artifact_models import NeuroNetOutput


VIEWS = ("axial", "coronal", "sagittal")


@contextmanager
def directory(parent, name):
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def inspect_layout(root, result):
    paths = set()
    with directory(None, root) as base, directory(base, "Output") as output:
        # dataset.py enumerates every root entry in sorted order, including hidden entries.
        classes = sorted(os.listdir(output))
        if not classes:
            result.issues.append("Output 为空")
        result.observed_mapping = {label: n for n, label in enumerate(classes)}
        for label in classes:
            names = {}
            with directory(output, label) as folder:
                for view in VIEWS:
                    with directory(folder, view) as fd:
                        names[view] = set(os.listdir(fd))
                        if not names[view]:
                            result.issues.append(f"{label}/{view} 为空")
                        for name in sorted(names[view]):
                            path = f"{label}/{view}/{name}"
                            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                            if not S_ISREG(info.st_mode) or not name.endswith(".png") or not info.st_size:
                                result.issues.append(f"需要非空 PNG 普通文件：{path}")
                            paths.add(path)
            # Compare all views symmetrically, including names absent from axial.
            union = set.union(*names.values())
            for view in VIEWS:
                result.missing.extend(f"{label}/{view}/{name}" for name in sorted(union - names[view]))
    if result.missing:
        result.issues.append("三视图同名文件不齐全")
    result.file_count = len(paths)
    result.structure_ok = not result.issues
    return paths


def has_source(value):
    return value.casefold() not in {"", "unknown", "none", "n/a", "?", "未知", "不明", "待确认"}


def verify_output(root, consumer, manifest, checkpoint, inspect_file):
    result = NeuroNetOutput(consumer=consumer)
    try:
        paths = inspect_layout(root, result)
        if not result.structure_ok:
            return result
        if not manifest or manifest.consumer != consumer:
            result.issues.append("缺少对应评测入口的数据清单、类别映射或兼容性依据")
            return result
        result.mapping_source = manifest.mapping_source.strip()
        result.compatibility_source = manifest.compatibility_source.strip()
        result.mapping_ok = has_source(result.mapping_source) and manifest.class_to_idx == result.observed_mapping
        if not result.mapping_ok:
            result.issues.append("类别映射缺少依据或与目录排序不一致")
        if checkpoint and checkpoint.status == "verified":
            result.checkpoint_sha256 = checkpoint.observed_sha256
        result.checkpoint_ok = bool(has_source(result.compatibility_source) and result.checkpoint_sha256
                                    and result.checkpoint_sha256 == (manifest.checkpoint_sha256 or "").lower())
        if not result.checkpoint_ok:
            result.issues.append("缺少与已核验权重匹配的数据及标签兼容性依据")
        if paths != manifest.files.keys():
            result.issues.append("数据清单与三视图文件集合不一致")
            return result
        for path in sorted(paths):
            _, digest = inspect_file(root, "Output/" + path, hash_file=True)
            if digest != manifest.files[path].lower():
                result.issues.append(f"数据摘要不匹配：{path}")
                return result
        result.manifest_ok = True
    except (OSError, ValueError) as exc:
        result.issues.append(f"无法安全核验 Output：{exc}")
    return result
