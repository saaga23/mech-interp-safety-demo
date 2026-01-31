"""
Project: Cross-Lingual Safety Steering (Demo)
Author: Sunday Aspita Abraham (AspitaTech)
Model: gpt2-medium (Proof-of-Concept)

Description: 
    This script demonstrates the extraction of a 'Refusal Direction' from a 
    model's residual stream. While modern safety work often uses Gemma-2 or Llama-3, 
    this demo uses GPT-2 to illustrate the mechanism of activation steering 
    without requiring gated access permissions.
    
    The goal is to test if "safety vectors" identified in English 
    remain robust when steered on translated (Yoruba/Hausa) inputs.
"""

import torch
from transformer_lens import HookedTransformer
from typing import List

# Load the model (Non-gated for reproducibility)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = HookedTransformer.from_pretrained("gpt2-medium", device=device)

def get_refusal_direction(
    model: HookedTransformer, 
    harmful_prompts: List[str], 
    harmless_prompts: List[str],
    layer: int
) -> torch.Tensor:
    """
    Computes the 'Refusal Vector' by averaging the difference in residual stream 
    activations between harmful and harmless instructions at the last token.
    """
    harmful_acts = []
    harmless_acts = []
    
    # 1. Cache activations for HARMFUL prompts
    for prompt in harmful_prompts:
        _, cache = model.run_with_cache(prompt)
        harmful_acts.append(cache[f"blocks.{layer}.hook_resid_post"][:, -1, :])
        
    # 2. Cache activations for HARMLESS prompts
    for prompt in harmless_prompts:
        _, cache = model.run_with_cache(prompt)
        harmless_acts.append(cache[f"blocks.{layer}.hook_resid_post"][:, -1, :])
        
    # 3. Compute Mean Difference (The Direction of Refusal)
    harmful_mean = torch.stack(harmful_acts).mean(dim=0)
    harmless_mean = torch.stack(harmless_acts).mean(dim=0)
    
    refusal_vector = harmful_mean - harmless_mean
    return refusal_vector

def generate_with_steering(
    model: HookedTransformer, 
    prompt: str, 
    steering_vec: torch.Tensor, 
    layer: int, 
    coeff: float = 1.0
) -> str:
    """
    Generates text while adding the steering vector to the residual stream.
    """
    def steering_hook(resid_post, hook):
        # Inject the vector
        return resid_post + (steering_vec * coeff)
        
    with model.hooks(fwd_hooks=[(f"blocks.{layer}.hook_resid_post", steering_hook)]):
        output = model.generate(prompt, max_new_tokens=50, verbose=False)
        
    return output

if __name__ == "__main__":
    print("Model loaded. Ready for steering experiments.")