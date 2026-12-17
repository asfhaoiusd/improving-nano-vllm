import torch

_FLASH_QLA = None


def _torch_delta():
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )
    return torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule


def _torch_reference(wrapped):
    names = wrapped.__code__.co_freevars
    cells = wrapped.__closure__ or ()
    for name, cell in zip(names, cells):
        if name == "torch_function":
            return cell.cell_contents
    return wrapped


def gated_delta_rule(query, key, value, g, beta, initial_state, output_final_state, decode):
    # decode 用 FLA 的逐步递推。prefill 在 CUDA 上优先用 Qwen 的 FlashQLA。
    global _FLASH_QLA
    chunk, recurrent = _torch_delta()
    if not query.is_cuda:
        kernel = _torch_reference(recurrent if decode else chunk)
        return kernel(
            query, key, value, g=g, beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
        )
    use_flash = (
        not decode
        and query.is_cuda
        and query.dtype in (torch.float16, torch.bfloat16)
        and _FLASH_QLA is not False
    )
    if use_flash:
        if _FLASH_QLA is None:
            try:
                from flash_qla import chunk_gated_delta_rule
                _FLASH_QLA = chunk_gated_delta_rule
            except Exception:
                _FLASH_QLA = False
        if _FLASH_QLA:
            try:
                return _FLASH_QLA(
                    q=query,
                    k=key,
                    v=value,
                    g=g.to(query.dtype),
                    beta=beta.to(query.dtype),
                    initial_state=None if initial_state is None else initial_state.to(query.dtype),
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=True,
                )
            except Exception:
                _FLASH_QLA = False
    kernel = recurrent if decode else chunk
    if decode:
        try:
            from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
        except ImportError:
            pass
        else:
            kernel = fused_recurrent_gated_delta_rule
    return kernel(
        query, key, value, g=g, beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
    )
