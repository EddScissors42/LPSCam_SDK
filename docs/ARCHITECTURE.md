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
*\*`Global\LPSCamBody` (`LPB1`) foi adicionado no Marco 2 e o motor Skalitz C++ no Marco 3. O mapeamento é criado junto com o de vídeo; ONNX Runtime e Skalitz só são carregados enquanto há clientes de body tracking.*

O **LPSCam Camera Viewer** (`LPSCamViewer.exe`) é um cliente comum da `LPSCam.dll`. Ele tem dois componentes na barra lateral (**Camera Preview** e **Body Tracking**) e uma página **Settings** em tela cheia (o botão "..." ao lado da versão desliza a janela inteira, barra lateral incluída, para ela; o botão "<" ou Esc volta), no mesmo padrão do Legacy PSCam Sensor. A aba **General** só mostra o status do driver e do firmware (com Refresh), sem ações, e a aba **About** mostra nome e versão do app. A câmera continua aberta enquanto Settings está na tela (só a leitura dos quadros pausa). A instalação, o reparo e a remoção do driver WinUSB ficam no assistente **LPSCam SDK Setup** (`packaging/installer/`).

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
- **Nomes dos olhos:** `left`/`right` seguem os rótulos da própria PS4 Camera (a ordem em que o OV580 empacota os olhos), não a convenção de geometria estéreo. O plano **RIGHT** é a câmera **geometricamente ESQUERDA** do par: a cena aparece ~`d` px mais à direita nele do que no plano LEFT. A disparidade é `d = u_right - u_left >= 0` e a profundidade `Z = f · B / d`. Os valores usados para `f` (815 px a 1280×800) e `B` (80,4 mm) são **nominais e ainda não verificados** no hardware (falta uma calibração com alvo estático).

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
  - **Hoje só um corpo é rastreado:** `publish_body_to_shm` preenche apenas `slots[0]` (`body_id = 1`) e o bit 0 de `tracked_mask`. Os slots 1–3 são zerados a cada quadro e ficam reservados.
- **Máscara de silhueta indexada `320×240`** (`76.800` bytes; `0` = fundo, valor `n` = jogador do slot `n - 1`). Hoje a máscara só contém `0` e `1`; os valores `2..4` estão reservados. Refinada em C++20 por `SilhouetteMaskRefinerCpp` (morfologia 3×3 + fallback anatômico + histerese temporal).
- **Motor Skalitz C++20 integrado (`native/skalitz_cpp/`, flag `LPSCAM_BODY_FLAG_SKALITZ_ACTIVE = 0x04`):** roda logo após o ONNX dentro do `LPSCamService.exe` (zero OpenCV, zero GIL). Ordem de `SkalitzPipelineCpp::process` (`skalitz_pipeline.hpp`):
  0. `DancerIdentityGateCpp` (port de `DancerIdentityLock.validate_candidate`): rejeita uma detecção que salta pelo quadro **e** não se parece com o dançarino travado (histograma Y/U/V do torso, coeficiente de Bhattacharyya contra `0,50`), ou que salta longe demais num só tick. A detecção rejeitada vira "sem pessoa" e o dançarino travado é mantido por coasting; após 18 rejeições seguidas a trava é solta. Ligado por padrão, desligado em vídeo sintético.
  1. `StereoMatcherCpp`: triangulação ZNCC esparsa direto na luma YUY2 L+R (varredura densa de todos os deslocamentos, sub-pixel parabólico medido contra o centro inteiro do template, verificação bidirecional nos braços, auto-calibração do offset epipolar vertical). O template vem do plano RIGHT (o olho do BlazePose), e o casamento no plano LEFT fica em `u_left = u_right - d`.
  2. Raiz absoluta (`center_x_m`, `center_y_m`, `depth_m`): centro/profundidade estéreo do torso (mediana de 5 amostras na profundidade) quando há estéreo; sem estéreo, a estimativa monocular mais o offset estéreo-menos-mono, mantido por 0,5 s e depois decaindo (τ = 1 s). Em seguida EMA e `RootSwayFilterCpp` (One-Euro) **sobre a raiz absoluta**, não sobre os world landmarks (que são centrados no quadril).
  3. `LimbDepthFusionCpp` (`limb_depth_fusion.hpp`, port de `SkeletonCalibrator._fuse_limb_depth`): a Z da rede continua sendo a medida; o estéreo só ensina um viés por articulação, com gate e lento, para cotovelos e pulsos (a mão herda o viés do pulso). Tronco, cabeça e pernas mantêm a Z da rede. O `sqrt` da variância do viés vai para o IMM como `depth_sigma`.
  4. `HandAnchorFilterCpp`: guarda de comprimento da mão (indicador, mínimo e polegar com comprimentos nominais próprios), antes do IMM.
  5. `UnifiedSkeletonEstimatorCpp`: IMM Kalman de 3 modelos, membros ocultos carregados pelo tronco (velocidade e rotação), limites de braço oculto (`_limit_arm`, flexão do cotovelo até ~150°) e de joelho (`_limit_knee`), e suavizador 2D.
  6. `LimbEnergyScalerCpp` (ligado no pipeline; com `energy_scale = 1,0`, o padrão do serviço, é identidade) e `ArticulationEnergyMeterCpp` (8 articulações; quadros com `dt` fora de `[8 ms, 200 ms]` não são medidos, e um travamento decai como corpo ausente).
  7. Suavização 2D (One-Euro + deadzone de jitter) dos landmarks exibidos.
  8. `SilhouetteMaskRefinerCpp` e `InertialCoastingFilterCpp` (coasting inercial em micro-quedas + assinatura Y/U/V do torso).
- **Seleção segura de Execution Provider:** Em **Session 0** (serviço Windows `LocalSystem`), o `LPSCamService` utiliza automaticamente o **CPU EP multi-thread (AVX2/MLAS)** para evitar bloqueios de drivers WDDM/DirectML em isolamento de Sessão 0 (~170 ms de boot, ~13–15 ms por quadro). Em sessões interativas (Sessão ≥ 1, por exemplo `LPSCamService.exe` iniciado à mão ou supervisionado por `LPSCamMonitor.exe --console`), tenta **DirectML GPU** primeiro com fallback automático para CPU (sobrescrevível via `LPSCAM_ORT_PROVIDER=cpu|directml|auto`). Logs operacionais são gravados em `%ProgramData%\LegacySensor\Logs\lpscam_service.log`.
- **Carregamento estritamente sob demanda:** `onnxruntime.dll`, `pose_landmark_full.onnx` e a instância da `SkalitzPipelineCpp` existem apenas enquanto `active_body_clients > 0`, e são destruídos (RAII `ReleaseSession` + `FreeLibrary`) assim que o último cliente desativa ou encerra.

---

## 4. Segurança Windows (Service `LocalSystem` ↔ Cliente Padrão)

- Quando executados em contexto de serviço (`LocalSystem`, Session 0), `Global\LPSCamVideo`, `Global\LPSCamBody`, seus eventos e `\\.\pipe\LPSCamControl` são criados com descritores de segurança explícitos (`ConvertStringSecurityDescriptorToSecurityDescriptorW`):
  - **Shared Memory** (`Global\LPSCamVideo`, `Global\LPSCamBody`): `D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;0x00020004;;;AU)` — acesso total para `SYSTEM`/Administradores; usuários autenticados recebem só `READ_CONTROL | FILE_MAP_READ` (nenhum cliente consegue corromper frames de outros clientes).
  - **Events** (`Global\LPSCamVideoReady`, `Global\LPSCamBodyReady`, `Global\LPSCamServiceStop`): `D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;0x00100001;;;AU)` — usuários autenticados recebem só `SYNCHRONIZE | EVENT_QUERY_STATE` (podem esperar, não sinalizar).
  - **Named Pipe:** `D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;AU)` — usuários autenticados podem conectar e enviar comandos de controle (GRGW mantido por compatibilidade com DLLs `LPSCam.dll` já distribuídas). Contra sequestro do nome, o serviço reivindica o pipe com `FILE_FLAG_FIRST_PIPE_INSTANCE` e nunca deixa o nome sem uma instância viva: a próxima instância de escuta é criada antes de entregar a atual a um cliente, e uma conexão falha é reaproveitada com `DisconnectNamedPipe`.
- O `LPSCamService.exe` **não tem flag `--console`**. Ele aceita apenas `--version`, `--test-synthetic`, `--test-real-onnx` e `--managed` (esta última é passada pelo `LPSCamMonitor` ao iniciá-lo). Para uso interativo, rode `LPSCamService.exe` sem flags ou `LPSCamMonitor.exe --console` (o `--console` é do Monitor).
- Quando o processo não consegue criar os objetos `Global\` (desenvolvimento / testes não elevados sem `SeCreateGlobalPrivilege`), o serviço cai para os nomes `Local\` sem descritor explícito. Com `LPSCAM_IPC_NAMESPACE` definido, todos os nomes (pipe, SHMs e eventos) recebem o sufixo `_<namespace>`, os objetos `Global\` não são tentados e o pipe é criado sem SDDL, permitindo testes automatizados isolados sem privilégios de administrador.
