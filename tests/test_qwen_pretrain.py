import os

import pytest
import torch

import nanollm.flash_attention as flash_attention
from nanollm.models import qwen
from nanollm.checkpoint_manager import load_pretrained_hf
from nanovllm import EngineConfig, LLMEngine, SamplingParams


def test_load_pretrained_and_inference():
    pretrained_dir = os.getenv("QWEN_MODEL_PATH")
    if not pretrained_dir:
        pytest.skip("Set QWEN_MODEL_PATH to run pretrained inference")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model and tokenizer
    model, tokenizer, meta = load_pretrained_hf(pretrained_dir, device=device, phase="eval")
    
    # Check if they are loaded successfully
    assert model is not None
    assert tokenizer is not None
    
    # Create engine
    engine = LLMEngine(model, tokenizer, EngineConfig(max_num_seqs=1))
    
    # Run inference
    prompt = "The capital of France is"
    
    # Need to properly prepend bos token
    bos_id = tokenizer.get_bos_token_id()
    if bos_id is not None:
        tokens = tokenizer.encode(prompt, prepend=bos_id)
    else:
        tokens = tokenizer.encode(prompt)
        
    outputs = engine.generate(tokens, sampling=SamplingParams(max_tokens=10, temperature=0.0))
    output_text = tokenizer.decode(tokens + outputs[0].output_token_ids)
    
    print(f"Prompt: {prompt}")
    print(f"Output: {output_text}")
    
    # Very basic check to see if the inference runs and returns text
    assert len(output_text) > len(prompt)
    assert "Paris" in output_text or output_text != prompt


def test_qwen_ma_gradient_checkpointing_interval(monkeypatch):
    monkeypatch.setattr(qwen, "COMPUTE_DTYPE", torch.float32)
    monkeypatch.setattr(flash_attention, "_override_impl", "sdpa")
    config = qwen.Qwen3_5ModelConfig(
        vocab_size=32, context_length=16, emb_dim=16, n_heads=2, n_layers=3,
        hidden_dim=32, head_dim=8, n_kv_groups=1,
        layer_types=["linear_attention", "full_attention", "full_attention"],
        linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8, gemma_embedding_dim=8,
    )
    model = qwen.Qwen3_5Model(config).train()
    model.init_weights()
    tokens = torch.tensor([[1, 2, 3]])
    targets = torch.tensor([[2, 3, 4]])
    baseline_loss = model(tokens, targets)
    baseline_loss.backward()
    baseline_grads = {name: param.grad.clone() for name, param in model.named_parameters()}
    model.zero_grad(set_to_none=True)

    checkpoint = qwen.gradient_checkpoint
    checkpointed_layers = []
    layer_by_block = {block: idx for idx, block in enumerate(model.transformer.h)}

    def record_checkpoint(block, *args, **kwargs):
        checkpointed_layers.append(layer_by_block[block])
        return checkpoint(block, *args, **kwargs)

    monkeypatch.setattr(qwen, "gradient_checkpoint", record_checkpoint)
    model.enable_gradient_checkpointing()
    with torch.no_grad():
        model(tokens)
    assert checkpointed_layers == [0, 1, 2]
    checkpointed_layers.clear()

    model.set_gradient_checkpointing_interval(2)
    loss = model(tokens, targets)
    loss.backward()
    assert checkpointed_layers == [0, 2]
    torch.testing.assert_close(loss, baseline_loss)
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, baseline_grads[name], msg=name)

    checkpointed_layers.clear()
    model.eval()
    with torch.no_grad():
        model(tokens)
    assert checkpointed_layers == []
