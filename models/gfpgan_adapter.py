from . import _e_runtime


def run(image, params=None, mask=None):
    return _e_runtime.run("gfpgan", image, params, mask)


def check_available(params=None):
    return _e_runtime.check_available("gfpgan", params)
