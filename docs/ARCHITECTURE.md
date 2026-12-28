# LPSCam SDK — Arquitetura do Runtime Nativo

Este documento descreve a arquitetura de dois processos (`LPSCamMonitor` + `LPSCamService`), os canais IPC em memória compartilhada, o modelo de segurança Windows e o ciclo de vida sob demanda da PlayStation 4 Camera.

---

## 1. Visão Geral dos Processos

```text
                [ PlayStation 4 Camera (OV580 + Dual OV9713) ]
                            ▲                    ▲
         PnP 0580→058B      │                    │ WinUSB 8-URB 60 FPS
         (Firmware upload)  │                    │ (somente se clients > 0)
                            │                    │
┌───────────────────────────┴──────┐    ┌────────┴────────────────────────────┐
│      LPSCamMonitor.exe           │    │        LPSCamService.exe            │
│  Serviço Windows (LocalSystem)   │───▶│  Worker supervisionado pelo Monitor │
│  • CM_Register_Notification      │    │  • Pipe: \\.\pipe\LPSCamControl     │
│  • Auto-upload de firmware.bin   │    │  • SHM:  Global\LPSCamVideo (LPV1)  │
│  • Inicia/encerra LPSCamService  │    │  • SHM:  Global\LPSCamBody  (LPB1)* │
│    conforme câmera plugada       │    │  • Evento: Global\LPSCamVideoReady  │
└──────────────────────────────────┘    └─────────────────┬───────────────────┘
                                                          │ Read-Only SHM + Pipe
                                                          ▼
                                        ┌─────────────────────────────────────┐
                                        │    LPSCam.dll (System32 & Runtime)  │
                                        └───────┬─────────────┬───────────────┘
                                                ▼             ▼
                                        [LPSCamViewer]  [Jogos / SDK / Apps]
```
*\*`Global\LPSCamBody` (`LPB1`) e ONNX/Skalitz C++ entram nos Marcos 2 e 3.*

---

## 2. Máquina de Estados e Economia de Recursos

1. **Câmera desconectada (`DISCONNECTED`):**
   - Apenas `LPSCamMonitor.exe` permanece residente (~2 MB RAM, **0% CPU** esperando callbacks do kernel via `CM_Register_Notification`).
   - `LPSCamService.exe` **não fica rodando** quando não há câmera plugada.
2. **Câmera conectada em bootloader (`05A9:0580`):**
   - `LPSCamMonitor` detecta o evento PnP, valida `C:\ProgramData\LegacySensor\Firmware\firmware.bin` (68.032 bytes + SHA-256 via `BCrypt`), envia o firmware em blocos de 512 bytes + comando de reboot `0x5B`, e fecha o handle bootloader imediatamente.
3. **Câmera pronta (`05A9:058B` / `05A9:058A`) — Warm Standby (`READY`):**
   - `LPSCamMonitor` inicia `LPSCamService.exe` em estado aquecido (**Warm Standby**).
   - Enquanto `active_clients == 0`, o `LPSCamService` **não segura o handle WinUSB** da câmera (0% CPU, 0% tráfego USB, LED apagado), permitindo que aplicativos legados que acessam WinUSB diretamente continuem funcionando sem conflito.
4. **Um ou mais clientes conectados (`STREAMING`):**
   - Quando o primeiro app chama `LPSCam_Open()`, a `LPSCam.dll` abre uma conexão persistente em `\\.\pipe\LPSCamControl`.
   - O `LPSCamService` incrementa `active_clients` (0 → 1), abre a câmera via WinUSB (VideoControl + VideoStreaming alt-setting 1 + UVC Probe/Commit + 8 URBs assíncronos) e publica frames estéreo L+R YUY2 a 60 FPS em `Global\LPSCamVideo`.
   - Clientes adicionais (`LPSCamViewer` + script Python + jogo) compartilham o mesmo stream zero-copy sem abrir novamente a USB.
5. **Desconexão ou crash de clientes:**
   - Como cada cliente segura um handle aberto do Named Pipe, se um app fechar ou travar (`TerminateProcess`), o kernel do Windows sinaliza desconexão imediatamente no servidor do pipe.
   - O `LPSCamService` decrementa `active_clients`; ao chegar a `0`, desliga o LED (`0x2706 = 0`) e fecha o handle WinUSB.

---

## 3. Contratos Binários IPC

### 3.1 Canal de Vídeo — `Global\LPSCamVideo` (Magic `'LPV1'`, v1)

Todos os campos são *little-endian* com alinhamento natural de 8 bytes. Leitores usam o protocolo **seqlock**:

1. Ler `seq1 = header->seq` (acquire barrier). Se `seq1` for ímpar ou `0`, aguardar/retentar.
2. Copiar cabeçalho + planos YUY2 desejados (`left_yuy2` e/ou `right_yuy2`).
3. Ler `seq2 = header->seq` (acquire barrier). Se `seq1 == seq2`, o frame é consistente.

| Offset | Tamanho | Campo | Descrição |
|---:|---:|---|---|
| `0` | 4 | `magic` | `0x3156504C` (`'LPV1'`) |
| `4` | 4 | `version` | `1` |
| `8` | 4 | `header_size` | `64` |
| `12` | 4 | `flags` | Bitmask (`bit 0 = SYNTHETIC_TEST`, `bit 1 = LED_ON`) |
| `16` | 8 | `seq` | Contador seqlock (ímpar = escrevendo, par = estável) |
| `24` | 8 | `timestamp_us` | Timestamp monotônico em microssegundos (`QueryPerformanceCounter`) |
| `32` | 4 | `uvc_pts` | Presentation Timestamp bruto de 32 bits do ISP OV580 |
| `36` | 4 | `device_state` | `0=DISCONNECTED`, `1=DRIVER_MISSING`, `2=BOOTLOADER`, `3=READY`, `4=STREAMING` |
| `40` | 4 | `width` | Largura de cada olho (ex.: `1280`, `640`, `320`) |
| `44` | 4 | `height` | Altura de cada olho (ex.: `800`, `400`, `192`) |
| `48` | 4 | `fps` | FPS negociado (ex.: `60`, `30`, `120`) |
| `52` | 4 | `active_clients` | Número de clientes ativos conectados ao `LPSCamService` |
| `56` | 4 | `left_offset` | Offset em bytes do plano YUY2 esquerdo (`64`) |
| `60` | 4 | `right_offset` | Offset em bytes do plano YUY2 direito (`64 + 2.048.000`) |

- **Capacidade fixa de cada plano:** `1280 × 800 × 2 = 2.048.000` bytes (tamanho total do mapeamento: `64 + 4.096.000 = 4.096.064` bytes ≈ 3,91 MB).
- **Evento de notificação:** `Global\LPSCamVideoReady` (sinalizado a cada frame publicado para acordar clientes bloqueados em `LPSCam_Read*` sem busy-wait).

### 3.2 Canal de Controle — `\\.\pipe\LPSCamControl` (Message Mode)

Troca pacotes binários fixos `LPSCamPipeRequest` (32 bytes) → `LPSCamPipeResponse` (48 bytes):
- `CMD_HELLO_VIDEO (1)`: registra cliente de vídeo (com `req_width`, `req_height`, `req_fps`).
- `CMD_GET_STATUS (2)`: consulta snapshot de status sem iniciar captura USB.
- `CMD_SET_LED (3)`: liga/desliga o LED frontal (`0x2706`).
- `CMD_SET_MODE (4)`: altera geometria/FPS solicitados.
- `CMD_ENABLE_BODY (5)`: reservado para o Marco 2 (ativa/desativa tracking corporal sob demanda).

### 3.3 Canal de Corpo — `Global\LPSCamBody` (Magic `'LPB1'`, v1 — 81.312 bytes)
- Cabeçalho seqlock de 64 bytes (`magic = 0x3142504C`, `version = 1`, `header_size = 64`, `flags`, `seq`, `timestamp_us`, `source_video_seq`, `tracked_mask`, `active_body_clients`, `provider_id` [`1=CPU`, `2=DirectML`, `3=Synthetic`], `inference_ms`, `mask_width = 320`, `mask_height = 240`).
- **4 slots `LPSCamBodySlot`** (`4 × 1.112 = 4.448` bytes): `tracked`, `body_id`, `depth_source`, `presence_score`, `(center_x_m, center_y_m, depth_m)`, `bbox[4]`, `energy_raw`/`energy_norm`, 33 landmarks 2D+Z (`LPSCamLandmark`) e 33 world landmarks 3D em metros (`LPSCamWorldPoint`).
- **Máscara de silhueta indexada `320×240`** (`76.800` bytes; `0` = fundo, `1..4` = jogador `1..4`), refinada em C++20 por `SilhouetteMaskRefinerCpp` (morfologia 3×3 + fallback anatômico + histerese temporal).
- **Motor Skalitz C++20 integrado (`native/skalitz_cpp/`, flag `LPSCAM_BODY_FLAG_SKALITZ_ACTIVE = 0x04`):** roda imediatamente após o ONNX dentro do `LPSCamService.exe` (`< 0,5 ms`, zero OpenCV, zero GIL) unificando triangulação estéreo real das duas lentes OV9713 (`StereoMatcherCpp`), `HandAnchorFilterCpp`, IMM Kalman de 3 modelos (`UnifiedSkeletonEstimatorCpp`), `RootSwayFilterCpp`, energia de 8 articulações (`ArticulationEnergyMeterCpp`) e coasting inercial (`InertialCoastingFilterCpp`).
- **Seleção segura de Execution Provider:** Em **Session 0** (serviço Windows `LocalSystem`), o `LPSCamService` utiliza automaticamente o **CPU EP multi-thread (AVX2/MLAS)** para evitar bloqueios de drivers WDDM/DirectML em isolamento de Sessão 0 (~170 ms de boot, ~13–15 ms por quadro). Em sessões interativas (`--console`, Sessão ≥ 1), tenta **DirectML GPU** primeiro com fallback automático para CPU (sobrescrevível via `LPSCAM_ORT_PROVIDER=cpu|directml|auto`). Logs operacionais são gravados em `%ProgramData%\LegacySensor\Logs\lpscam_service.log`.
- **Carregamento estritamente sob demanda:** `onnxruntime.dll`, `pose_landmark_full.onnx` e a instância da `SkalitzPipelineCpp` existem apenas enquanto `active_body_clients > 0`, e são destruídos (RAII `ReleaseSession` + `FreeLibrary`) assim que o último cliente desativa ou encerra.

---

## 4. Segurança Windows (Service `LocalSystem` ↔ Cliente Padrão)

- Quando executados em contexto de serviço (`LocalSystem`, Session 0), `Global\LPSCamVideo`, `Global\LPSCamVideoReady` e `\\.\pipe\LPSCamControl` são criados com descritores de segurança explícitos (`ConvertStringSecurityDescriptorToSecurityDescriptorW`):
  - **Shared Memory & Event:** `D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GR;;;AU)` — escrita exclusiva para `SYSTEM`/Administradores e **somente leitura** para usuários autenticados (nenhum cliente consegue corromper frames de outros clientes).
  - **Named Pipe:** `D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;AU)` — usuários autenticados podem conectar e enviar comandos de controle.
- Em modo `--console` (desenvolvimento / testes não elevados sem `SeCreateGlobalPrivilege`), o serviço suporta o prefixo `Local\` ou namespace isolado via `LPSCAM_IPC_NAMESPACE`, permitindo testes automatizados completos sem privilégios de administrador.
