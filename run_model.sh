#!/bin/bash

llama-server -m ./gemma-3-27b-it.Q4_K_H.gguf --mmproj ./ultravox-v0_6-gemma-3-27b.mmproj.gguf --port 8001 -c 80000 -fa on -sm row --temp 1.0 --top-k 64 --top-p 0.95
