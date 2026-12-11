# ComfyUI Blackwell Edition (PT-BR)

Fork do ComfyUI voltado a GPUs NVIDIA Blackwell de consumo, com kernels de inferência otimizados, perfis de execução e ganhos medidos de ponta a ponta. **Não oficial**: sem vínculo com a NVIDIA nem com os autores do ComfyUI. Baseado em [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) (GPL-3.0). README original em [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md).

## Estado

v0.1.0 "Blackwell Foundation". Único hardware validado: **RTX 5060 8 GB (SM120), Windows 11, CUDA 13, torch 2.12.1+cu130**. Outras GPUs Blackwell têm compatibilidade esperada, sem teste.

## Resultado medido

Workflow Anima 832x1216, 30 steps + FaceDetailer + EyeDetailer + upscale 4x + 2 LoRAs, mesmas seeds, medianas quentes:

| Configuração | Tempo |
|---|---:|
| Fork antes do trabalho | 73,1 s |
| ComfyUI Portable 0.47.0 | 70,2-70,6 s |
| BALANCED | 43,4-43,9 s |

Medido somente no Anima. Não generalize para outros modelos. O perfil BALANCED **não** é bit a bit idêntico (usa INT8 attention e fp16 accumulation, classe E2).

## Uso

```
powershell -ExecutionPolicy Bypass -File diagnose_blackwell.ps1
blackwell_profile.bat BALANCED
```

Documentação: [docs/INSTALLATION.md](docs/INSTALLATION.md), [docs/PROFILES.md](docs/PROFILES.md), [docs/PERFORMANCE.md](docs/PERFORMANCE.md), [ROADMAP.md](ROADMAP.md).
