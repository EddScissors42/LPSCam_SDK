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
  - **Multi-corpo (até 4, elástico):** `publish_bodies_to_shm` (`main.cpp`) grava os 4 slots e a máscara numa única escrita seqlock. `tracked_mask = OR(slots[i].tracked << i)`; um slot livre é publicado todo zerado. O layout, os structs e a `LPSCam.dll` v2 (`LPSCAM_API_VERSION = 2`) **não mudaram**: a DLL já copiava os 4 slots e a máscara sem interpretar nada.
  - **Limite desta fase:** `kMaxBodies = LPSCAM_MAX_BODIES = 4` é o teto do ABI; `kPhaseLimit = 2` (`multi_body_tracker.hpp`) é o número de corpos rastreados ao mesmo tempo até o 3P/4P ser validado ao vivo. Subir para 4 é trocar só essa constante. O modo `--test-synthetic-bodies=N` usa limite `N` (ou `--test-synthetic-phase-limit=K`) e prova o caminho de 3 e 4 corpos.
  - **Slots estáveis:** um corpo fica no seu slot até ser perdido (coasting expirado) ou liberado como duplicata. Ao ser perdido, o slot é zerado e liberado, e a assinatura de torso fica guardada 15 s. Um corpo que volta dentro desse prazo e cuja assinatura bate (custo de reentrada `0,25·dist + 1,35·(1 − sim) + 0,30·|log escala|` abaixo de `0,65`, `sim` = Bhattacharyya da assinatura Y/U/V) recebe o slot antigo; senão, o menor slot livre. Uma duplicata liberada não deixa memória.
  - **`body_id` monotônico:** é um id de rastreio (como o TrackingId do Kinect), não um índice de slot. Aumenta 1 a cada aquisição, inclusive quando o mesmo corpo é perdido e readquirido, então pode passar de 4. Use `slot` (o índice em `bodies[]`) para cor e posição; use `body_id` para saber se ainda é a mesma aquisição.
  - **`inference_ms`:** soma de todos os `Run`s ONNX do quadro: uma ROI de landmarks por corpo rastreado, as ROIs que verificam candidatos novos (inclusive os rejeitados), a busca na imagem inteira enquanto ninguém é rastreado e o detector, quando rodou. Não é custo por corpo.
- **Máscara de silhueta indexada `320×240`** (`76.800` bytes; `0` = fundo, valor `slot + 1` = corpo daquele slot, ou seja `1..4`). Cada corpo tem uma máscara privada refinada em C++20 por `SilhouetteMaskRefinerCpp` (morfologia 3×3 + fallback anatômico + histerese temporal). Com 2 ou mais corpos, cada máscara privada passa por um passo de posse (port do modo "accurate" de `body_mask.py`: só ficam os componentes 8-conexos que tocam os landmarks do próprio corpo, recortados na bbox dos landmarks ± 0,10). A composição pinta do mais longe para o mais perto por `depth_m`, então na sobreposição vence o mais perto. Com 1 corpo a máscara não passa pela posse.
- **Cursores separados:** na `LPSCam.dll`, `LPSCam_ReadBodyFrame` e `LPSCam_ReadSilhouetteMask` têm cursores próprios por handle (`last_body_seq` / `last_mask_seq`). Ler um não consome o outro; os dois devolvem o mesmo `seq` para o mesmo quadro publicado, e é por ele que se casa corpo e máscara.
- **Detector de pessoa (`pose_detector.hpp`, `PoseDetectorOnnx`):** `pose_detection.onnx` (BlazePose detector, conversão `unity/inference-engine-blaze-pose`, Apache-2.0, SHA-256 fixado em `packaging/fetch_onnx_runtime.py`; o instalador põe em `{app}\Runtime\models\` com `NOTICE.txt`). Entrada `[1,224,224,3]` NHWC RGB em `[-1,1]` (letterbox quadrado do plano RIGHT, faixas pretas = `-1`, como o `ImageToTensorCalculator` do MediaPipe); saídas `[1,2254,12]` (caixa + 4 keypoints) e `[1,2254,1]` (logits). A matemática pura fica em `pose_detector_math.hpp`: 2254 âncoras SSD, sigmoide, NMS ponderado (IoU 0,3), remoção do letterbox e ROI quadrada (centro kp0, lado `2·|kp1 − kp0|·1,25`). O modelo é procurado em `LPSCAM_DETECTOR_MODEL`, `<exe>\models`, `<exe>\..\onnx_runtime\models`, `%LPSCAM_SDK_DIR%\Runtime\models` e `%ProgramData%\LPSCamSDK\Models`. Usa a mesma `onnxruntime.dll` e o mesmo `OrtEnv` do landmark, sempre no CPU EP; DirectML só com `LPSCAM_DETECTOR_PROVIDER=directml` e o landmark também em DirectML.
- **Orquestrador (`multi_body_tracker.hpp`, `MultiBodyTracker`):** cada track tem seu `TrackRoiState` (estado de recorte), sua `SkalitzPipelineCpp`, sua máscara privada e seu `body_id`. Uma só sessão de landmarks (`OnnxPoseBackend::infer_roi`) e um só detector atendem todos. O offset epipolar vertical do estéreo é da câmera e é compartilhado entre os corpos; o resto do estado é por corpo.
  - **Elástico:** o modelo de landmarks só roda para slots ocupados.
  - **Gate do detector:** roda quando ainda cabe um corpo (tracks < limite) e passaram 0,30 s desde a última vez, ou no quadro seguinte a uma perda. Roda também, mesmo no limite, enquanto um track está perdido entre 2 ou mais (para reancorá-lo). Um cruzamento (IoU > 0,45 entre bboxes) não força o detector: a saída dele não corrige tracks vivos (reancorar no cruzamento ainda não foi portado).
  - **Primeiro corpo (guarda de regressão 1P):** enquanto ninguém é rastreado, todo quadro roda a busca de antes no slot 0 (ROI na imagem inteira, a pipeline do slot 0 alimentada todo quadro, sem gate e sem confirmação). Um corpo achado ali ocupa o slot 0 na hora. Um track sozinho que se perde volta a ser procurado na imagem inteira, como antes. O detector só acrescenta o 2º corpo em diante.
  - **Track novo pelo detector:** a detecção é descartada se pertence a um corpo já rastreado (IoU > 0,3 contra uma caixa do tamanho do corpo, ou kp0 dentro da bbox de um track), precisa de 2 detecções seguidas, roda uma ROI semeada e passa pelo gate de plausibilidade (port de `player_reid._evaluate_plausibility`, sem o teste de segmentação). Se ainda não há nenhum track (a busca na imagem inteira não achou ninguém), usa o gate leniente de rastreio; um recém-chegado ao lado de um corpo rastreado usa o gate estrito de aquisição e precisa de `|Δx ombros| ≥ 0,20` e não pode ser uma pose parcial dentro de outro corpo.
  - **Track perdido:** faz coasting na própria pipeline. Sozinho, é procurado na imagem inteira (como antes). Com outros tracks, nunca procura na imagem inteira (acharia o parceiro): recorta na última bbox viva ou é ressemeado por uma detecção que nenhum track vivo possui e cujo centro do quadril está perto do último quadril vivo (raio `max(0,15; 1,5·largura dos ombros) + 0,5 por segundo de coasting`, no máximo 0,40). Uma detecção mais longe é outra pessoa e passa por pendente + gate + escolha de slot. Ao ser perdido, a pipeline do slot não é zerada (como o serviço de 1 corpo fazia); uma aquisição pelo detector zera.
  - **Duplicatas:** port de `_release_duplicate_slots` (sem a admissão do jogo). Se dois slots seguem a mesma pessoa por 0,3 s, perde a cópia em coasting; com duas cópias vivas, perde a pose parcial interna, senão a aquisição mais nova (empate: o slot mais alto).
  - **Escalonador justo (`FairShareScheduler`):** créditos `+K/n` por quadro, teto 2,0, custo 1,0. Hoje `K = n`, então todo track roda todo quadro.
  - **Fora do SDK:** a política de jogo (admissão por movimento, rejeição de fantasma, `OUT_STILL_S`). O serviço publica todo corpo plausível, e o cliente decide.
  - **Sem o modelo do detector** (ou limite 1): comportamento de 1 corpo de antes (slot 0, imagem inteira enquanto ninguém é rastreado, sem gate, sem posse, máscara com valor 1), com uma diferença: o `body_id` aumenta a cada readquisição (antes era sempre 1). O log de início diz qual modo está ativo.
  - **Com o modelo e 1 pessoa:** mesmos slots, máscara e recortes de antes (busca na imagem inteira enquanto ninguém é rastreado ou o único track está perdido). As diferenças são o `body_id` que aumenta a cada readquisição, o `inference_ms` que inclui o detector quando ele roda (a cada 0,30 s) e o custo de CPU desse detector.
- **Motor Skalitz C++20 integrado (`native/skalitz_cpp/`, flag `LPSCAM_BODY_FLAG_SKALITZ_ACTIVE = 0x04`):** roda logo após o ONNX dentro do `LPSCamService.exe` (zero OpenCV, zero GIL), uma instância por corpo rastreado. Ordem de `SkalitzPipelineCpp::process` (`skalitz_pipeline.hpp`):
  0. `DancerIdentityGateCpp` (port de `DancerIdentityLock.validate_candidate`): rejeita uma detecção que salta pelo quadro **e** não se parece com o dançarino travado (histograma Y/U/V do torso, coeficiente de Bhattacharyya contra `0,50`), ou que salta longe demais num só tick. A detecção rejeitada vira "sem pessoa" e o dançarino travado é mantido por coasting; após 18 rejeições seguidas a trava é solta. Ligado por padrão, desligado em vídeo sintético.
  1. `StereoMatcherCpp`: triangulação ZNCC esparsa direto na luma YUY2 L+R (varredura densa de todos os deslocamentos, sub-pixel parabólico medido contra o centro inteiro do template, verificação bidirecional nos braços, auto-calibração do offset epipolar vertical). O template vem do plano RIGHT (o olho do BlazePose), e o casamento no plano LEFT fica em `u_left = u_right - d`.
  2. Raiz absoluta (`center_x_m`, `center_y_m`, `depth_m`): centro/profundidade estéreo do torso (mediana de 5 amostras na profundidade) quando há estéreo; sem estéreo, a estimativa monocular mais o offset estéreo-menos-mono, mantido por 0,5 s e depois decaindo (τ = 1 s). Em seguida EMA e `RootSwayFilterCpp` (One-Euro) **sobre a raiz absoluta**, não sobre os world landmarks (que são centrados no quadril).
  3. `LimbDepthFusionCpp` (`limb_depth_fusion.hpp`, port de `SkeletonCalibrator._fuse_limb_depth`): a Z da rede continua sendo a medida; o estéreo só ensina um viés por articulação, com gate e lento, para cotovelos e pulsos (a mão herda o viés do pulso). Tronco, cabeça e pernas mantêm a Z da rede. O `sqrt` da variância do viés vai para o IMM como `depth_sigma`.
  4. `HandAnchorFilterCpp`: guarda de comprimento da mão (indicador, mínimo e polegar com comprimentos nominais próprios), antes do IMM.
  5. `UnifiedSkeletonEstimatorCpp`: IMM Kalman de 3 modelos, membros ocultos carregados pelo tronco (velocidade e rotação), limites de braço oculto (`_limit_arm`, flexão do cotovelo até ~150°) e de joelho (`_limit_knee`), e suavizador 2D.
  6. `LimbEnergyScalerCpp` e `ArticulationEnergyMeterCpp` (8 articulações; quadros com `dt` fora de `[8 ms, 200 ms]` não são medidos, e um travamento decai como corpo ausente). O medidor lê os world landmarks **depois** do escalonador, então `energy_raw`/`energy_norm` também refletem o perfil abaixo.
     - **Perfil de energia do serviço ("faixa aberta", `kEnergyOpenRange` em `native/service/main.cpp`):** o `LPSCamService` aplica `scale = 0,5`, `fast_keep = 0`, `z_scale = 1,0`, `deadzone = 0°` a **toda** `SkalitzPipelineCpp` que cria (todos os slots do `MultiBodyTracker`, incluindo slots liberados e readquiridos, e o loop sintético legado). Cada osso dos 4 membros (12 ossos) é girado em torno da sua direção média de 0,8 s por um fator que depende da velocidade da cadeia (ombro→indicador, quadril→tornozelo, EMA de 0,3 s): `×0,5` até 0,6 m/s, subindo por smoothstep até `×1,0` (intocado) a partir de 2,0 m/s. Comprimentos de osso e tronco são preservados; mão (mínimo/polegar) e pé acompanham por translação. Fórmula: `adaptive_energy_scale(v, s, fast_keep)` com `s_fast = 1 − (1 − s)·fast_keep` (a forma de 2 argumentos, `fast_keep = 0,4`, continua bit a bit igual ao Python).
     - **Por quê [HIPÓTESE, a confirmar no jogo]:** os únicos dados de Just Sweat (Legacy PSCam Sensor pelo caminho Kinect, 2026-12-26) saíram comprimidos (leve lido alto, forte lido baixo), e a calibração com o celular na mão mostrou a câmera inflando ~2× o movimento lento da mão. A energia do jogo é `Σ massa do membro · |aceleração linear do membro|` após um filtro pesado de 2 estágios, então cortar só o balanço lento baixa a energia de parado/leve sem tirar força dos movimentos fortes.
     - **Overrides (lidos uma vez a cada início do body tracking; valor inválido ou fora da faixa é ignorado com uma linha no log):** `LPSCAM_ENERGY_SCALE` (`0,3..1,0`; `1,0` desliga), `LPSCAM_ENERGY_FAST_KEEP` (`0..1`), `LPSCAM_ENERGY_Z_SCALE` (`0,3..1,0`), `LPSCAM_ENERGY_DEADZONE_DEG` (`0..12`). Atenção: o `×1,0 (intocado)` dos membros rápidos só vale com `z_scale = 1` e `deadzone = 0`. O fator de Z é `escala_da_cadeia × z_scale` e a deadzone (slerp de passos menores que o limiar) roda em qualquer velocidade, então com `LPSCAM_ENERGY_Z_SCALE` ou `LPSCAM_ENERGY_DEADZONE_DEG` os membros rápidos também mudam, mesmo com `fast_keep = 0` (ex.: `Z_SCALE=0.5` corta metade do balanço em Z de um soco rápido para a frente). O perfil ativo vai para o log uma vez: `[LPSCamBody] energy shaping: scale=0.5 fast_keep=0 z=1 deadzone=0deg (default)` (ou `(env)`).
     - A `SkalitzPipelineCpp` e o `MultiBodyTracker` continuam com identidade (`1, 1, 0`) por padrão, para os testes de paridade e outros usos; só o serviço liga o perfil. `reset()` não apaga o perfil.
  7. Suavização 2D (One-Euro + deadzone de jitter) dos landmarks exibidos.
  8. `SilhouetteMaskRefinerCpp` e `InertialCoastingFilterCpp` (coasting inercial em micro-quedas + assinatura Y/U/V do torso).
- **Seleção segura de Execution Provider:** Em **Session 0** (serviço Windows `LocalSystem`), o `LPSCamService` utiliza automaticamente o **CPU EP multi-thread (AVX2/MLAS)** para evitar bloqueios de drivers WDDM/DirectML em isolamento de Sessão 0 (~170 ms de boot, ~13–15 ms por `Run` de landmarks; com vários corpos os `Run`s são sequenciais e somam, mais o detector quando roda. O custo real por corpo com 2 pessoas ainda não foi medido ao vivo; `--log-body-timing` mostra a divisão). Em sessões interativas (Sessão ≥ 1, por exemplo `LPSCamService.exe` iniciado à mão ou supervisionado por `LPSCamMonitor.exe --console`), tenta **DirectML GPU** primeiro com fallback automático para CPU (sobrescrevível via `LPSCAM_ORT_PROVIDER=cpu|directml|auto`). Logs operacionais são gravados em `%ProgramData%\LegacySensor\Logs\lpscam_service.log`.
- **Carregamento estritamente sob demanda:** `onnxruntime.dll`, `pose_landmark_full.onnx`, `pose_detection.onnx` e as instâncias da `SkalitzPipelineCpp` (uma por track) existem apenas enquanto `active_body_clients > 0`, e são destruídos (RAII `ReleaseSession` + `FreeLibrary`) assim que o último cliente desativa ou encerra.

---

## 4. Segurança Windows (Service `LocalSystem` ↔ Cliente Padrão)

- Quando executados em contexto de serviço (`LocalSystem`, Session 0), `Global\LPSCamVideo`, `Global\LPSCamBody`, seus eventos e `\\.\pipe\LPSCamControl` são criados com descritores de segurança explícitos (`ConvertStringSecurityDescriptorToSecurityDescriptorW`):
  - **Shared Memory** (`Global\LPSCamVideo`, `Global\LPSCamBody`): `D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;0x00020004;;;AU)` — acesso total para `SYSTEM`/Administradores; usuários autenticados recebem só `READ_CONTROL | FILE_MAP_READ` (nenhum cliente consegue corromper frames de outros clientes).
  - **Events** (`Global\LPSCamVideoReady`, `Global\LPSCamBodyReady`, `Global\LPSCamServiceStop`): `D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;0x00100001;;;AU)` — usuários autenticados recebem só `SYNCHRONIZE | EVENT_QUERY_STATE` (podem esperar, não sinalizar).
  - **Named Pipe:** `D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;AU)` — usuários autenticados podem conectar e enviar comandos de controle (GRGW mantido por compatibilidade com DLLs `LPSCam.dll` já distribuídas). Contra sequestro do nome, o serviço reivindica o pipe com `FILE_FLAG_FIRST_PIPE_INSTANCE` e nunca deixa o nome sem uma instância viva: a próxima instância de escuta é criada antes de entregar a atual a um cliente, e uma conexão falha é reaproveitada com `DisconnectNamedPipe`.
- O `LPSCamService.exe` **não tem flag `--console`**. Ele aceita apenas `--version`, `--test-synthetic`, `--test-synthetic-bodies=N` (`1..4` corpos sintéticos pelo `MultiBodyTracker`), `--test-synthetic-drop-after=S` (o último corpo sintético sai após `S` segundos; auxílio de teste), `--test-synthetic-phase-limit=K` (limite do tracker sintético, padrão `N`; por exemplo 1 pessoa sob o limite 2 de produção), `--test-real-onnx`, `--log-body-timing` (uma linha por segundo no log: fps, corpos, ms por ROI e runs por quadro, ms e runs do detector, ms da Skalitz por quadro e o modo) e `--managed` (esta última é passada pelo `LPSCamMonitor` ao iniciá-lo). Para uso interativo, rode `LPSCamService.exe` sem flags ou `LPSCamMonitor.exe --console` (o `--console` é do Monitor).
- Quando o processo não consegue criar os objetos `Global\` (desenvolvimento / testes não elevados sem `SeCreateGlobalPrivilege`), o serviço cai para os nomes `Local\` sem descritor explícito. Com `LPSCAM_IPC_NAMESPACE` definido, todos os nomes (pipe, SHMs e eventos) recebem o sufixo `_<namespace>`, os objetos `Global\` não são tentados e o pipe é criado sem SDDL, permitindo testes automatizados isolados sem privilégios de administrador.
