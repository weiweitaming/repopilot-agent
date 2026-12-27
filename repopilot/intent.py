"""Local, bounded interpretation of Chinese reproduction requests."""
from dataclasses import dataclass
import re
from http.client import HTTPException


@dataclass(frozen=True)
class Intent:
    goal: str
    media: str | None
    mac_only: bool
    avoid_training: bool
    assisted: bool = False

    def summary(self):
        labels = {"inference": "推理", "evaluation": "评测", "training": "训练", "smoke": "冒烟测试"}
        parts = [labels[self.goal]]
        if self.media:
            parts.append("图片" if self.media == "image" else "视频")
        if self.mac_only:
            parts.append("仅本机 Mac")
        if self.avoid_training:
            parts.append("不训练")
        return ("本机模型辅助识别目标为" if self.assisted else "已识别目标为") + "、".join(parts) + "。"


class MissingGoal(ValueError):
    """Only an unclassified goal may be passed to the local model."""

    def __init__(self, candidate):
        self.candidate = candidate
        super().__init__("请描述一个明确目标，或启用本机模型辅助识别。")


def training_actions(text):
    """Ignore references to existing assets when interpreting the requested action."""
    text = re.sub(r"\s+", "", text or "")
    # "训练一个…预训练模型" describes the output. "用预训练模型" describes an input.
    def asset(match):
        if re.search(r"训练(?:一个|一套)[^，。；,]*$", text[:match.start()]):
            return match.group()
        return ""

    return re.sub(r"(?:预训练|蒸馏)(?=好的?|过的?|的?(?:权重|参数|检查点|文件|"
                  r"(?:语言|视觉|视频|图像|多模态|大)?(?:模型|网络)))", asset, text)


def training_subtasks(text):
    actions = training_actions(text)
    return {key for key in ('预训练', '微调', '蒸馏') if key in actions}


def parse_intent(text, suggestion=None):
    text = re.sub(r"\s+", "", text.lower())
    rest = re.sub(r"(?:不(?:打算|计划|需要|想要|要|想|做|用|进行|会|准备)?|无需|跳过|避免)(?:再|重新|从头|自己)?训练", "", text)
    avoid = rest != text
    rest = training_actions(rest)
    if re.search(r"(?:不|别|无需|跳过|避免)[^，。；,]{0,5}(?:推理|评测|训练|微调|蒸馏|图片|视频|mac|预测)", rest):
        raise ValueError("无法确定否定范围，请只描述要执行的目标，或用下拉选项。")
    mac = bool(re.search(r"(?:只(?:有|用|在|使用|能用|能在)|仅(?:有|用|在|使用))(?:一台|我的|这台|本机的?)?mac(?:book)?", rest))
    if ("mac" in rest and not mac) or re.search(r"远程|服务器|云端|linux|windows|多卡|单卡|单进程|gpu|cpu|cuda|mps|仅本机|只用本机(?!mac)", rest):
        raise ValueError("设备描述暂只支持“只有一台 Mac”。其他约束请使用设备或入口选项。")
    goals = [goal for goal,pattern in (("inference","推理|预测|推断"),("training","训练|微调|蒸馏"),
             ("evaluation","评测|评估|验证集"),("smoke","冒烟|最低运行验证")) if re.search(pattern,rest)]
    media = [kind for kind,pattern in (("image","图片|图像|照片"),("video","视频")) if re.search(pattern,rest)]
    if not goals and media:
        goals = ["inference"]
    if not goals:
        if re.search(r"不|别|无需|避免|禁止|跳过", rest.replace("能不能", "能否").replace("跑不跑", "跑")):
            raise ValueError("请明确描述正向目标，或使用下拉选项。")
        hints = {key for key, pattern in (
            ("image", "(?:这|那|一|几|两|多|[0-9])张|相片|截图|静态图|单图|[.]jpe?g|[.]png"),
            ("video", "录像|短片|影片|逐帧|[.]mp4"),
            ("evaluation", "准确率|精度|指标|打分|得分|召回率|跑分|基准|性能测试"),
            ("smoke", "启动|起得来|跑不跑得起来|跑起来|跑通|能不能跑|能否运行|安装成功"),
        ) if re.search(pattern, rest)}
        if len(hints) > 1:
            raise ValueError("描述中有多个可能的目标，请明确输入类型或阶段。")
        if suggestion is None:
            if not hints:
                raise ValueError("缺少可核验的目标线索，请明确要做的任务。")
            raise MissingGoal(next(iter(hints)))
        if hints != {suggestion}:
            raise ValueError("本机模型建议与可核对的目标线索不一致，请明确目标。")
        if suggestion in {"image", "video"}:
            return Intent("inference", suggestion, mac, avoid, True)
        return Intent(suggestion, None, mac, avoid, True)
    if len(goals) != 1 or (avoid and goals[0] == "training"):
        raise ValueError("请只描述一个目标，例如“用图片推理，不训练”。")
    if goals[0] == "inference" and len(media) > 1:
        raise ValueError("请一次只选择图片或视频。")
    return Intent(goals[0], media[0] if media and goals[0] == "inference" else None, mac, avoid)


def suggest_goal(text, choose):
    try:
        parse_intent(text)
        return None
    except MissingGoal as error:
        candidate = error.candidate
    if choose is None:
        raise ValueError("未配置本机模型，请直接填写推理、训练、评测或冒烟测试。")
    allowed = (candidate, "stop")
    try:
        action = choose({"task": "interpret_goal", "text": text}, list(allowed))
    except (OSError, HTTPException, ValueError, TypeError, KeyError, RecursionError):
        raise ValueError("本机模型不可用，请改用明确的目标描述。") from None
    if action not in allowed or action == "stop":
        raise ValueError("本机模型无法确定目标，请改用明确的目标描述。")
    parse_intent(text, action)
    return action
