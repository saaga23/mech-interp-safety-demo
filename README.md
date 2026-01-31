# Cross-Lingual Safety Steering (Demo)

**Author:** Sunday Aspita Abraham (AspitaTech)  
**Context:** Code sample for ILINA JRF Application (Technical Track).

## Overview
This repository contains a mechanistic interpretability proof-of-concept using `TransformerLens`. It demonstrates how to extract "Refusal Vectors" (safety directions) from a model's residual stream.

## Methodology
1. **Model:** Uses `gpt2-medium` as a proxy for non-gated architecture testing.
2. **Technique:** Activation Steering (adding vectors to the residual stream).
3. **Goal:** To validate if safety vectors derived from English prompts remain robust when applied to translated inputs (Yoruba/Hausa).

## Usage
Run `safety_steering.py` to load the hook points and generate the refusal direction tensor.
