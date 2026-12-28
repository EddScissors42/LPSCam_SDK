# LPSCam SDK — Roadmap da Plataforma Nativa

O **LPSCam SDK** é uma plataforma nativa e independente para a **PlayStation 4 Camera (CUH-ZEY1 / CUH-ZEY2 — OV580 + Dual OV9713)** no Windows, inspirada na arquitetura limpa de serviço + DLL do Kinect for Windows SDK v2.0, **sem qualquer emulação de `Kinect20.dll`**.

---

## Visão dos 3 Marcos

| Marco | Escopo Principal | Binários & Contratos | Status |
|---|---|---|---|
| **Marco 1** | **Native Core Runtime:** serviço supervisor `LPSCamMonitor` (PnP + auto-firmware), worker multi-cliente `LPSCamService` (WinUSB 8-URB 60 FPS sob demanda), memória compartilhada `Global\LPSCamVideo`, biblioteca cliente `LPSCam.dll` + `lpscam.h`, integração no `lpscam_sdk`, `LPSCamViewer` e instalador Inno Setup (`System32\LPSCam.dll`) | `LPSCamMonitor.exe`, `LPSCamService.exe`, `LPSCam.dll`, `lpscam.h`, `Global\LPSCamVideo` (`LPV1`), `\\.\pipe\LPSCamControl` | **Concluído** |
| **Marco 2** | **ONNX Body Runtime (`LPB1`):** contrato binário próprio `Global\LPSCamBody`, carregamento dinâmico de `onnxruntime.dll` (`OrtGetApiBase`) sob demanda (DirectML GPU + fallback CPU), inferência BlazePose Full em C++ (`LPSCamService`), aba dedicada **Body Tracking** no Viewer e runtime ONNX embutido no instalador | `Global\LPSCamBody` (`LPB1`), `onnx_backend.hpp`, `LPSCam_EnableBodyTracking`, `LPSCam_ReadBodyFrame`, `LPSCam_ReadSilhouetteMask` | **Concluído** |
| **Marco 3** | **Skalitz C++ Engine & LPSCam Studio:** port do núcleo matemático/estéreo da Skalitz Engine para C++20 dentro do `LPSCamService` (profundidade estéreo real pelas 2 lentes OV9713, `HandAnchor`, IMM Kalman adaptativo, `arm_guards`, `LimbEnergyScaler`, `PersonLock`/`PlayerReID` 1P–4P, silhueta `320×240`) + visualização ao vivo no `LPSCamViewer` (Skeleton / Silhouette / Depth Radar) rodando em paralelo com jogos | `native/skalitz_cpp/`, `tests/test_skalitz_parity.py`, overlays Studio no `LPSCamViewer` | **Concluído** |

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
  - API C estável (`LPSCAM_API_VERSION = 1`) consumida pelo Python SDK (`lpscam_sdk`), `LPSCamViewer`, exemplos C/C++ e jogos integrados.

### Marco 2 — Contrato `LPSCamBody` (`LPB1`) + ONNX Runtime Dinâmico
- Carregamento dinâmico de `onnxruntime.dll` **apenas quando um cliente ativa body tracking** (`LPSCam_EnableBodyTracking`), evitando consumo de memória/GPU quando apenas vídeo estiver em uso.
- Suporte a **DirectML (GPU)** com fallback automático para CPU multi-thread.
- Canal de memória compartilhada próprio `Global\LPSCamBody` (`LPB1`, 100% independente de structs Kinect): 4 slots de jogadores (33 landmarks 2D+3D, confiança, centro métrico, energia) + máscara de silhueta indexada `320×240`.

### Marco 3 — Skalitz Engine Nativa em C++20 + LPSCam Studio (Concluído)
- Port completo dos algoritmos centrais de rastreamento corporal para C++20 (`native/skalitz_cpp/`, zero OpenCV, zero GIL, `< 0,5 ms` por quadro):
  - **`stereo_matcher.hpp` (`StereoMatcherCpp`):** triangulação estéreo esparsa ZNCC + ajuste parabólico sub-pixel diretamente nos planos YUY2 L+R das duas lentes OV9713 (`B = 80,4 mm`, `f = 815 px @ 1280`), verificação bidirecional nos braços e auto-calibração dinâmica do offset epipolar vertical.
  - **`hand_anchor.hpp` (`HandAnchorFilterCpp`):** extrapolação 3D da mão ao longo do antebraço, limites de comprimento e trava de hiperflexão de cotovelo (`MIN_ELBOW_COS = -0.87`).
  - **`imm_kalman.hpp` (`UnifiedSkeletonEstimatorCpp`):** filtro IMM Kalman de 3 modelos simultâneos (`still=0.0043`, `dancing=6.7`, `explosive=77.0 m²/s³`), observador adaptativo de ruído por 3ª diferença, fusão de `depth_sigma` estéreo, gate de outlier em 2 quadros, absorvedor de trancos, repouso de profundidade de braços/pernas, raio de jitter Kinect e suavizador One-Euro 2D.
  - **`energy_engine.hpp`:** `ArticulationEnergyMeterCpp` (energia real de 8 articulações em rad/s no referencial do torso), `LimbEnergyScalerCpp` (`adaptive_energy_scale` + slerp) e `RootSwayFilterCpp`.
  - **`person_lock.hpp` (`InertialCoastingFilterCpp` + `TorsoSignatureYuv`):** coasting inercial com amortecimento em micro-quedas (`250 ms` borda / `650 ms` centro / `900 ms` solo), recuperação LERP em 3 quadros e assinatura Y/U/V do torso para trava anti-swap 1P–4P.
  - **`silhouette_mask.hpp` (`SilhouetteMaskRefinerCpp`):** fechamento/abertura morfológica 3×3, fallback anatômico por cápsulas e histerese temporal anti-flicker na máscara `320×240`.
- Suíte de paridade numérica Python vs C++20 (`tests/test_skalitz_parity.py` + `native/skalitz_cpp/parity_cli.cpp`).
- Evolução da aba **Body Tracking** no `LPSCamViewer` para visualização limpa de estúdio (silhueta + esqueleto de 33 pontos sem RGB da câmera) + **Play-Space Depth Radar** top-down com indicação ao vivo de profundidade **Stereo / Mono**.
