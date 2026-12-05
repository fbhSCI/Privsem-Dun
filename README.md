# PRIVSEM-DUN

Core implementation of privileged semantic distillation for 28-band KAIST spectral compressive reconstruction.

- [Student](privsem_dun/student.py) and [refinement](privsem_dun/refinement.py) reconstruct from a coded measurement, a mask and RGB.
- [Teacher](privsem_dun/teacher.py) uses training-only language conditioning and half-resolution spatial optimal transport.
- [Losses](privsem_dun/losses.py) implement ordinal-energy supervision for the teacher and output distillation for the student.
- [Evaluation](privsem_dun/evaluation.py) computes raw KAIST metrics from caller-supplied scenes.

## Installation

Use Python 3.10 or newer with CUDA-compatible PyTorch and torchvision. Build the [VMamba selective-scan extension](https://github.com/MzeroMiko/VMamba/tree/main/kernels/selective_scan) with the `core` mode enabled in the same PyTorch and CUDA environment, then install this repository.

```sh
python -m pip install -e .
```

The model uses the CLIP image tower. Supply an accessible Hugging Face model ID or a local CLIP model directory. For the teacher, pass `dictionary_path` to an external training spectral dictionary in NumPy `.npz` format. The file must contain `spectral_dictionary_28` with shape `(64, 28)`. The scalar `retrieval_temperature` is optional.

## Student inference and evaluation

```python
import torch

from privsem_dun.evaluation import evaluate_kaist
from privsem_dun.student import make_student

student = make_student().cuda().eval()
state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
student.load_state_dict(state, strict=True)

with torch.inference_mode():
    reconstruction = student(measurement, mask, rgb)

metrics = evaluate_kaist(student, scenes, mask)
```

Pass `scenes` as an iterable of `(name, cube)` pairs, where each normalized cube has shape `[28, H, W]` or `[1, 28, H, W]`. The evaluator synthesizes the CASSI measurement with a dispersion step of 2 and uses zero-based channels `(22, 14, 5)` for RGB. The protocol uses raw KAIST metrics each epoch for checkpoint selection (**KAIST-selected**).
