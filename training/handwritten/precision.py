import torch


def native_bf16() -> bool:
    """
    True only for GPUs with real bf16 (Ampere and newer). torch.cuda.is_bf16_supported()
    also says True for Turing, where bf16 is emulated and slow.
    """
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def precision_flags(bf16_supported: bool) -> dict[str, bool]:
    """
    Mixed precision flags for transformers' TrainingArguments: bf16 where the GPU has it,
    fp16 otherwise (the RTX 2070 has no bf16).
    """
    return {"bf16": bf16_supported, "fp16": not bf16_supported}
