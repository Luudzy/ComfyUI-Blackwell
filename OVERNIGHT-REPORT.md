# Overnight report

## Resumo executivo
Workflow real sanitizado, mesmas seeds, medianas quentes. Portable (0.47.0, torch 2.14.1, flags do run_triton.bat, diretórios temporários separados): 70,2–70,6 s no mesmo workflow.

| Estado | Total |
| --- | ---: |
| Blackwell no início (bf16) | 73,1 s |
| + upscaler fp16 | ~70 s (−3 s no nó) |
| + fp16 accumulation | 55,4–55,7 s |
| + Kitchen INT8 attention | 50,8–51,1 s |
| + Kitchen fused AdaLN nos blocos do Anima | 45,0–45,3 s |
| + addcmul com promoção de dtype (E0) | 43,85 s |

Variação entre execuções quentes: cerca de ±0,5 s no total, mas o tempo dos Detailers depende da imagem gerada.

## Estabilidade
10 execuções consecutivas: 42,0–43,9 s após a primeira (50,6 s), RAM e VRAM estáveis. Troca de força da LoRA e retorno gera saída idêntica à original.

## Melhorias (classe)
- Upscaler fp16 + channels_last (E1).
- fp16 accumulation (E2).
- Kitchen INT8 attention (E2, cosseno 0,9999 por operação).
- AdaLN fusionado do Kitchen em predict2.py (E1; sampler −14% em fp16, −10% em bf16).

## Rejeitados
Ver OVERNIGHT-CHECKPOINT.md.

## Pendências
Estabilidade longa, perfis LOW VRAM e EXTREME, NVFP4.