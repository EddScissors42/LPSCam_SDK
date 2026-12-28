# LPSCam SDK — Referência da API C Nativa (`lpscam.h` / `LPSCam.dll`)

A biblioteca **`LPSCam.dll`** (64-bit x64) expõe uma ABI C estável, sem dependências externas além das DLLs padrão do Windows, instalada em:
- `C:\Windows\System32\LPSCam.dll` (carregamento direto via `LoadLibraryW(L"LPSCam.dll")`)
- `C:\Program Files\LPSCam SDK\Runtime\LPSCam.dll`
- Header oficial: `C:\Program Files\LPSCam SDK\SDK\include\lpscam.h`

---

## 1. Versão e Códigos de Retorno

```c
#include "lpscam.h"

uint32_t api_ver = LPSCam_GetApiVersion(); // 2
```

| Código | Valor | Significado |
|---|---:|---|
| `LPSCAM_OK` | `0` | Sucesso |
| `LPSCAM_ERR_INVALID_ARG` | `-1` | Ponteiro nulo, buffer insuficiente ou `struct_size` inválido |
| `LPSCAM_ERR_NO_SERVICE` | `-2` | `LPSCamService` não está em execução / acessível |
| `LPSCAM_ERR_NO_DEVICE` | `-3` | PlayStation 4 Camera não conectada ou driver WinUSB ausente |
| `LPSCAM_ERR_NO_FRAME` | `-4` | Nenhum frame novo disponível dentro de `timeout_ms` |
| `LPSCAM_ERR_BUSY` | `-5` | Reservado: nenhuma função retorna este código hoje (um `LPSCam_Open` sem câmera utilizável retorna `LPSCAM_ERR_NO_DEVICE`) |
| `LPSCAM_ERR_UNSUPPORTED` | `-6` | Recurso ainda não disponível nesta versão da API |
| `LPSCAM_ERR_INTERNAL` | `-7` | Erro interno de IPC/sistema |

---

## 2. Funções Principais (Marco 1 — `LPSCAM_API_VERSION == 1`)

### `LPSCam_GetStatus`
Consulta o estado atual do serviço e da PlayStation 4 Camera **sem abrir o stream USB**:
```c
LPSCamDeviceStatus st = {0};
st.struct_size = sizeof(st);
if (LPSCam_GetStatus(&st) == LPSCAM_OK) {
    printf("state=%u clients=%u %ux%u@%u\n",
           st.device_state, st.active_clients, st.width, st.height, st.fps);
}
```

### `LPSCam_Open` / `LPSCam_Close`
Abre uma sessão cliente no `LPSCamService` (compartilhada com outros apps abertos):
```c
LPSCamOpenConfig cfg = {0};
cfg.struct_size = sizeof(cfg);
cfg.width = 1280;
cfg.height = 800;
cfg.fps = 60;

LPSCamHandle cam = NULL;
if (LPSCam_Open(&cam, &cfg) == LPSCAM_OK) {
    // ... ler frames ...
    LPSCam_Close(cam);
}
```

`LPSCamHandle` é um id opaco que nunca é reutilizado. Depois de `LPSCam_Close`, qualquer chamada com o mesmo handle retorna `LPSCAM_ERR_INVALID_ARG` (em vez de acessar memória liberada); uma chamada que já estava em andamento é cancelada e os recursos são liberados quando ela retorna.

### `LPSCam_ReadColorBgr`
Lê o frame mais recente convertido para **BGR24** diretamente no buffer fornecido pelo chamador:
```c
uint32_t buf_size = 1280u * 800u * 3u;
uint8_t* bgr = (uint8_t*)malloc(buf_size);
LPSCamFrameMeta meta = {0};
meta.struct_size = sizeof(meta);

LPSCamStatus rc = LPSCam_ReadColorBgr(
    cam,
    LPSCAM_EYE_RIGHT, // ou LPSCAM_EYE_LEFT / LPSCAM_EYE_BOTH_SBS (precisa 2x largura)
    bgr,
    buf_size,
    &meta,
    100 /* timeout_ms */
);
```

### `LPSCam_ReadStereoYuy2`
Copia os planos YUY2 brutos (esquerdo e/ou direito) em zero-alloc, ideal para pipelines de visão computacional/estéreo:
```c
LPSCamStatus rc = LPSCam_ReadStereoYuy2(
    cam,
    left_yuy2_buf,  left_buf_bytes,   // pode ser NULL se não quiser este olho
    right_yuy2_buf, right_buf_bytes,  // pode ser NULL se não quiser este olho
    &meta,
    100 /* timeout_ms */
);
```

> **Nomes dos olhos (estéreo):** `LPSCAM_EYE_RIGHT` / `LPSCAM_EYE_LEFT` e os planos `right_yuy2` / `left_yuy2` seguem os rótulos da PS4 Camera, não a convenção de geometria estéreo. O plano **RIGHT** é a câmera **geometricamente ESQUERDA** do par (a cena aparece ~`d` px mais à direita nele). A disparidade é `d = u_right - u_left >= 0` e `Z = f · B / d`. Os valores usados pelo motor Skalitz para `f` (815 px a 1280×800) e `B` (80,4 mm) são **nominais e ainda não verificados** no hardware.

### `LPSCam_SetLed` / `LPSCam_SetVideoMode`
- `LPSCam_SetLed(cam, 1)` / `LPSCam_SetLed(cam, 0)`: controla o LED frontal (`0x2706`) da PS4 Camera.
- `LPSCam_SetVideoMode(cam, width, height, fps)`: solicita mudança de resolução/FPS (`1280x800@60/30`, `640x400@120/60/30`, `320x192@240/120/60`).

---

## 3. Carregamento Dinâmico (`LoadLibraryW` — C++ / Jogos)

```cpp
HMODULE mod = LoadLibraryW(L"LPSCam.dll");
if (mod) {
    using FnGetVer = uint32_t (__cdecl *)(void);
    auto get_ver = reinterpret_cast<FnGetVer>(GetProcAddress(mod, "LPSCam_GetApiVersion"));
    if (get_ver && get_ver() >= 1) {
        // LPSCam Runtime disponível no sistema!
    }
}
```

## 4. Rastreamento Corporal Sob Demanda (API v2 + Skalitz C++20 — `Global\LPSCamBody`)

```c
if (LPSCam_EnableBodyTracking(cam, 1) == LPSCAM_OK) {
    LPSCamBodyFrame body = {0};
    body.struct_size = sizeof(body);
    if (LPSCam_ReadBodyFrame(cam, &body, 100) == LPSCAM_OK) {
        // body.provider_id (1=CPU, 2=DirectML), body.inference_ms
        // (body.flags & 0x04) != 0 indica Skalitz C++20 Engine ativo
        // body.bodies[0].depth_source == LPSCAM_DEPTH_STEREO (2) quando triangulado nas 2 lentes OV9713
    }
    uint8_t mask[LPSCAM_MASK_BYTES];
    LPSCamMaskMeta mmeta = {0};
    mmeta.struct_size = sizeof(mmeta);
    LPSCam_ReadSilhouetteMask(cam, mask, sizeof(mask), &mmeta, 100);
    LPSCam_EnableBodyTracking(cam, 0); // descarrega ONNX + Skalitz imediatamente se último cliente
}
```

- `LPSCamBodyFrame.bodies` tem `LPSCAM_MAX_BODIES = 4` slots, mas **hoje só um corpo é rastreado**: o serviço preenche apenas `bodies[0]` (`body_id = 1`) e o bit 0 de `tracked_mask`. Os slots 1–3 chegam zerados e estão reservados.
- A máscara indexada `320×240` hoje só contém `0` (fundo) e `1` (o corpo do slot 0); os valores `2..4` estão reservados.
- `depth_source == LPSCAM_DEPTH_STEREO` indica que a raiz (`center_x_m`, `center_y_m`, `depth_m`) veio da triangulação estéreo neste quadro. A profundidade estéreo depende de `f` e `B` nominais (ver a nota sobre os olhos acima). Nos world landmarks, o estéreo só corrige a profundidade de cotovelos, pulsos e mãos (viés por articulação); o resto mantém a Z da rede.
