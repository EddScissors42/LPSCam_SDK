# LPSCam SDK — Roadmap da Plataforma Nativa

O **LPSCam SDK** é uma plataforma nativa e independente para a **PlayStation 4 Camera (CUH-ZEY1 / CUH-ZEY2 — OV580 + Dual OV9713)** no Windows, inspirada na arquitetura limpa de serviço + DLL do Kinect for Windows SDK v2.0, **sem qualquer emulação de `Kinect20.dll`**.

---

## Visão dos 3 Marcos

| Marco | Escopo Principal | Binários & Contratos | Status |
|---|---|---|---|
| **Marco 1** | **Native Core Runtime:** serviço supervisor `LPSCamMonitor` (PnP + auto-firmware), worker multi-cliente `LPSCamService` (WinUSB 8-URB 60 FPS sob demanda), memória compartilhada `Global\LPSCamVideo`, biblioteca cliente `LPSCam.dll` + `lpscam.h`, integração no `lpscam_sdk`, `LPSCamViewer` e instalador Inno Setup (`System32\LPSCam.dll`) | `LPSCamMonitor.exe`, `LPSCamService.exe`, `LPSCam.dll`, `lpscam.h`, `Global\LPSCamVideo` (`LPV1`), `\\.\pipe\LPSCamControl` | **Concluído** |
| **Marco 2** | **ONNX Body Runtime (`LPB1`):** contrato binário próprio `Global\LPSCamBody`, carregamento dinâmico de `onnxruntime.dll` (`OrtGetApiBase`) sob demanda (DirectML GPU + fallback CPU), inferência BlazePose Full em C++ (`LPSCamService`), aba dedicada **Body Tracking** no Viewer e runtime ONNX embutido no instalador | `Global\LPSCamBody` (`LPB1`), `onnx_backend.hpp`, `LPSCam_EnableBodyTracking`, `LPSCam_ReadBodyFrame`, `LPSCam_ReadSilhouetteMask` | **Concluído** |
| **Marco 3** | **Skalitz C++ Engine & LPSCam Studio:** port do núcleo matemático/estéreo da Skalitz Engine para C++20 dentro do `LPSCamService` (profundidade estéreo pelas 2 lentes OV9713, fusão de profundidade dos braços, `HandAnchor`, IMM Kalman adaptativo, `arm_guards`, `LimbEnergyScaler`, trava de identidade + coasting de 1 jogador, silhueta `320×240`) + visualização ao vivo no `LPSCamViewer` (Skeleton / Silhouette / Depth Radar) rodando em paralelo com jogos | `native/skalitz_cpp/`, `tests/test_skalitz_parity.py`, overlays Studio no `LPSCamViewer` | **Concluído** |

---

## Detalhamento por Marco

### Marco 1 — `LPSCamMonitor` + `LPSCamService` + `LPSCam.dll` (Vídeo Estéreo Multi-Cliente)
- **`LPSCamMonitor.exe` (Serviço Windows `LPSCamMonitor`):**
  - Inicia com o Windows (`SERVICE_AUTO_START`) consumindo ~2 MB de RAM e **0% CPU em idle**.
  - Escuta notificações PnP nativas (`CM_Register_Notification`) para `VID_05A9&PID_0580`, `PID_058A` e `PID_058B`.
  - Quando a PS4 Camera é conectada em modo bootloader (`0580`), valida (SHA-256 via `bcrypt.dll`) e envia `%ProgramData%\LegacySensor\Firmware\firmware.bin` automaticamente.
  - Assim que a câmera está pronta (`058B`/`058A`), inicia e supervisiona o processo **`LPSCamService.exe`** (mantendo-o "quente" enquanto o hardware estiver conectado, e encerrando-o limpo quando a câmera for desconectada).
- **`LPSCamService.exe` (Frame Broker Multi-Cliente em C++20):**
  - Aceita conexões simultâneas via Named Pipe `\\.\pipe\LPSCamControl`.
  - **WinUSB sob demanda:** só abre a interface isócrona da PS4 Camera quando `active_clients > 0`; quando o último cliente fecha (ou cai), desliga o LED frontal (`0x2706`) e libera o dispositivo USB imediatamente — mantendo compatibilidade total com apps que ainda acessam WinUSB diretamente.
  - Publica os dois sensores (Left + Right YUY2) em `Global\LPSCamVideo` com seqlock zero-copy a 60 FPS para múltiplos aplicativos simultâneos.
- **`LPSCam.dll` + `lpscam.h`:**
  - Instalada em `C:\Program Files\LPSCam SDK\Runtime\LPSCam.dll` e em `C:\Windows\System32\LPSCam.dll` para carregamento imediato via `LoadLibraryW(L"LPSCam.dll")`.
  - API C estável (`LPSCAM_API_VERSION = 1` no Marco 1; `2` desde o Marco 2) consumida pelo Python SDK (`lpscam_sdk`), `LPSCamViewer`, exemplos C/C++ e jogos integrados.
- **`LPSCamViewer` (LPSCam Camera Viewer):** dois componentes na barra lateral, **Camera Preview** e **Body Tracking**, e uma página **Settings** em tela cheia (botão "..." ao lado da versão; "<" ou Esc volta) com as abas **General** (status do driver/firmware somente leitura) e **About**. O Viewer não instala, repara nem remove o driver: isso é feito apenas pelo assistente **LPSCam SDK Setup** (rodar o Setup de novo repara; o desinstalador pergunta se também remove o driver).

### Marco 2 — Contrato `LPSCamBody` (`LPB1`) + ONNX Runtime Dinâmico
- Carregamento dinâmico de `onnxruntime.dll` **apenas quando um cliente ativa body tracking** (`LPSCam_EnableBodyTracking`), evitando consumo de memória/GPU quando apenas vídeo estiver em uso.
- Suporte a **DirectML (GPU)** com fallback automático para CPU multi-thread. Na Sessão 0 (serviço `LocalSystem`) o padrão é CPU; DirectML só é tentado fora da Sessão 0 ou com `LPSCAM_ORT_PROVIDER=directml`.
- Canal de memória compartilhada próprio `Global\LPSCamBody` (`LPB1`, 100% independente de structs Kinect): 4 slots de jogadores (33 landmarks 2D+3D, confiança, centro métrico, energia) + máscara de silhueta indexada `320×240`. Hoje só o slot 0 é preenchido (máscara com valor `1`); os slots 1–3 e os valores `2..4` estão reservados.

### Marco 3 — Skalitz Engine Nativa em C++20 + LPSCam Studio (Concluído)
- Port dos algoritmos centrais de rastreamento corporal para C++20 (`native/skalitz_cpp/`, zero OpenCV, zero GIL), orquestrados por `SkalitzPipelineCpp` (`skalitz_pipeline.hpp`). Hoje o pipeline rastreia **um** jogador (slot 0); `PlayerReID` e o multi-jogador 1P–4P não foram portados.
  - **`stereo_matcher.hpp` (`StereoMatcherCpp`):** triangulação estéreo esparsa ZNCC direto nos planos YUY2 L+R das duas lentes OV9713, com varredura densa de todos os deslocamentos, ajuste parabólico sub-pixel medido contra o centro inteiro do template (sem viés de arredondamento de ±0,5 px), banda estreita guiada por prior de velocidade (±16 px) com fallback para a banda inteira, verificação bidirecional nos braços e auto-calibração do offset epipolar vertical.
    - **Ordem dos olhos:** o plano RIGHT da PS4 Camera (o olho do BlazePose) é a câmera **geometricamente ESQUERDA** do par; o casamento no plano LEFT fica em `u_left = u_right - d`, ou seja, `d = u_right - u_left >= 0` (`set_primary_is_geometric_left(true)` é o padrão).
    - **Geometria nominal, não verificada:** `B = 80,4 mm` e `f = 815 px @ 1280` são os mesmos valores do app Python, mas ainda não foram medidos no hardware. Falta uma calibração com alvo estático (ajuste de `d = f·B/Z + d0` em distâncias conhecidas); `f` e `B` devem ser atualizados juntos.
  - **`limb_depth_fusion.hpp` (`LimbDepthFusionCpp`):** port de `SkeletonCalibrator._fuse_limb_depth`. A Z da rede continua sendo a medida; o estéreo ensina um viés por articulação, lento e com gate, para cotovelos e pulsos (a mão herda o viés do pulso), ponderado pela variância da triangulação e por um fator de dispersão aprendido. O `sqrt` da variância do viés vai para o IMM como `depth_sigma`. Tronco, cabeça e pernas mantêm a Z da rede.
  - **`hand_anchor.hpp` (`HandAnchorFilterCpp`):** extrapolação 3D da mão ao longo do antebraço e limites de comprimento (indicador como junta principal; mínimo e polegar com comprimentos nominais próprios), antes do IMM.
  - **`imm_kalman.hpp` (`UnifiedSkeletonEstimatorCpp`):** filtro IMM Kalman de 3 modelos simultâneos (`still=0.0043`, `dancing=6.7`, `explosive=77.0 m²/s³`), observador adaptativo de ruído por 3ª diferença, fusão de `depth_sigma` estéreo, gate de outlier em 2 quadros, absorvedor de trancos, repouso de profundidade de braços/pernas, raio de jitter Kinect, suavizador One-Euro 2D, membros ocultos carregados pela velocidade e rotação do tronco, e ajuste pós-filtro (`_limit_arm` só em braços ocultos, com a trava de flexão do cotovelo `MIN_ELBOW_COS = -0.87`, e `_limit_knee`). Landmarks NaN/Inf são tratados como ocultos.
  - **`energy_engine.hpp`:** `ArticulationEnergyMeterCpp` (energia de 8 articulações em rad/s no referencial do torso; quadros com `dt` fora de `[8 ms, 200 ms]` não são medidos e um travamento decai como corpo ausente), `LimbEnergyScalerCpp` (`adaptive_energy_scale` + slerp, 12 ossos incluindo pulso→indicador e tornozelo→pé; ligado no pipeline, mas com `energy_scale = 1,0`, o padrão do serviço, é identidade) e `RootSwayFilterCpp` (One-Euro aplicado à raiz absoluta `center_x_m`/`center_y_m`/`depth_m`, não aos world landmarks centrados no quadril).
  - **`person_lock.hpp`:** `DancerIdentityGateCpp` (port de `DancerIdentityLock.validate_candidate`: gate de salto espacial + aparência do torso por histograma Y/U/V e coeficiente de Bhattacharyya; a detecção rejeitada é tratada como "sem pessoa" e coberta pelo coasting; solta a trava após 18 rejeições seguidas) e `InertialCoastingFilterCpp` + `TorsoSignatureYuv` (coasting inercial com amortecimento em micro-quedas, `250 ms` borda / `650 ms` centro / `900 ms` solo, e recuperação LERP em 3 quadros).
  - **`silhouette_mask.hpp` (`SilhouetteMaskRefinerCpp`):** fechamento/abertura morfológica 3×3, fallback anatômico por cápsulas e histerese temporal anti-flicker na máscara `320×240`.
  - **Raiz no pipeline:** centro/profundidade estéreo do torso (mediana de 5 amostras) quando há estéreo; sem estéreo, a estimativa monocular mais o offset estéreo-menos-mono mantido por 0,5 s e depois decaindo (τ = 1 s).
- Suíte de paridade numérica Python vs C++20 (`tests/test_skalitz_parity.py` + `native/skalitz_cpp/parity_cli.cpp`). Os testes que comparam com a referência Python importam os módulos de `LegacyPSCam_Sensor` e são pulados quando ela não está disponível; os demais checam invariantes do C++ sozinhos.
- Evolução da aba **Body Tracking** no `LPSCamViewer` para visualização limpa de estúdio (silhueta + esqueleto de 33 pontos sem RGB da câmera) + **Play-Space Depth Radar** top-down com indicação ao vivo de profundidade **Stereo / Mono**.
