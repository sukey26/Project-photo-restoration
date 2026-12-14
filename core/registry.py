from modules.face_detect import run as face_detect_run
from modules.face_enhance import run as face_enhance_run

TASK_REGISTRY = {
    "face_detect": face_detect_run,
    "face_enhance": face_enhance_run,
}

def get_task(name: str):
    if name not in TASK_REGISTRY:
        raise KeyError(f"任务 {name} 不存在：{name}")
    return TASK_REGISTRY[name]
