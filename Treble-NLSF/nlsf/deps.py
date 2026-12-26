"""Optional feature dependencies and their pip package names.

Core packages live in requirements.txt; the ones here are only needed by
specific features (autopitch training, speech recognition) and are offered
for installation from the UI when a feature asks for them.
"""

PIP_NAMES = {
    "torch": "torch",
    "tensorboard": "tensorboard",
    "transformers": "transformers",
    "huggingface_hub": "huggingface_hub",
    "onnx": "onnx",
    "onnxruntime": "onnxruntime",
    "yaml": "PyYAML",
    "zmq": "pyzmq",
}


def missing(*modules):
    """Names of the given modules that cannot be imported right now."""
    import importlib.util
    return [m for m in modules if importlib.util.find_spec(m) is None]
