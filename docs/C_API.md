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

- `depth_source == LPSCAM_DEPTH_STEREO` indica que a raiz (`center_x_m`, `center_y_m`, `depth_m`) veio da triangulação estéreo neste quadro. A profundidade estéreo depende de `f` e `B` nominais (ver a nota sobre os olhos acima). Nos world landmarks, o estéreo só corrige a profundidade de cotovelos, pulsos e mãos (viés por articulação); o resto mantém a Z da rede.
- **Confiança por articulação (`landmarks[i].visibility`) é mantida, não crua:** o `LPSCamService` publica a confiança do BlazePose com ataque rápido e liberação segurada, por articulação e por slot. Um valor igual ou maior que o mantido sai na hora; abaixo dele, o valor mantido é segurado por 0,25 s e depois decai para o valor cru (τ = 0,12 s), nunca abaixo dele. Uma queda curta (ex.: pulso borrado lendo ~0,4 por alguns quadros num balanço rápido) não aparece na saída. Uma articulação perdida não é segurada: se a rede der menos de 0,10 neste quadro, se o landmark 2D sair mais de 5% da imagem ou se o valor não for finito, sai o valor do pipeline na hora (para um braço que a rede não vê, isso é o piso de braço oculto de 0,32 do estimador). Uma queda longa (valor cru baixo por mais de 0,25 s) passa de 0,5 para baixo pouco depois do hold (de 0,9 para cru 0,2: em ~0,35 s). Nos quadros de coasting (corpo sumiu por instantes) o mesmo hold vale sobre a confiança do coasting, e quando o slot é liberado o estado é zerado. O `presence` e o `presence_score` não passam pelo hold.
  - **Uso recomendado:** a confiança serve direto para limiares de `TrackingState` no estilo Kinect (ex.: `Tracked` a partir de 0,3 ou 0,5, `Inferred` abaixo). O motivo é o jogo: o Legacy Lab zera velocidade/aceleração (energia) e reinicia o filtro de uma articulação que esteja `Inferred` agora ou que não estava `Tracked` no quadro anterior, então uma queda de um quadro custava a energia do braço justamente nos movimentos mais fortes. Não aplique outro hold por cima. Para a confiança crua da rede não há campo (ABI inalterado).
- **Energia dos membros moldada por padrão:** nos `world_landmarks`, os ossos de braços e pernas saem do `LPSCamService` com o balanço lento reduzido: `×0,5` em torno da direção média (0,8 s) quando a cadeia do membro se move a até ~0,6 m/s, subindo suavemente até `×1,0` (intocado) a partir de ~2,0 m/s. Comprimentos de osso, tronco, cabeça e raiz não mudam. `energy_raw`/`energy_norm` são medidos depois disso. Os `landmarks` 2D não passam pelo escalonador. **[HIPÓTESE]** O objetivo é baixar a energia de parado/leve sem tirar força dos movimentos fortes; ainda não foi confirmado no jogo (`docs/ARCHITECTURE.md`, seção do motor Skalitz).
- **Efeito colateral: muda o esqueleto inteiro, não só a energia.** Os `world_landmarks` moldados são os mesmos que alimentam a pontuação dos moves de **todas** as músicas, não só o Just Sweat. Num movimento lento (cadeia até ~0,6 m/s, `×0,5`) a saída é `média + 0,5·(direção − média)`, com a média em EMA de 0,8 s: cada osso do membro fica atrás da direção medida por cerca de metade do atraso da média, e só converge depois que a pose é segurada. Exemplo: levantar o braço 90° em ~2 s dá ~26° de atraso na média e ~13° no braço de saída durante o movimento, corrigido só ~1 s depois que o braço para; a amplitude do balanço lento também cai. **[HIPÓTESE]** Coreografias lentas com pose segurada (músicas que não são Sweat) podem perder notas de move por isso. Se um move lento pontuar mal, teste também com `LPSCAM_ENERGY_SCALE=1.0`.
- **Para desligar:** defina `LPSCAM_ENERGY_SCALE=1.0` no valor `Environment` (`REG_MULTI_SZ`) do serviço `LPSCamMonitor`, num prompt de administrador: `reg add "HKLM\SYSTEM\CurrentControlSet\Services\LPSCamMonitor" /v Environment /t REG_MULTI_SZ /d "LPSCAM_ENERGY_SCALE=1.0" /f` (o `/f` sobrescreve um `Environment` que já exista: confira antes com `reg query` e, para várias variáveis, use `/d "A=1\0B=2"`), e reinicie o serviço (`sc stop LPSCamMonitor` e `sc start LPSCamMonitor`). O `services.exe` aplica esse valor a cada início do serviço, e o `LPSCamService` herda o ambiente do monitor. Para voltar ao padrão: `reg delete "HKLM\SYSTEM\CurrentControlSet\Services\LPSCamMonitor" /v Environment /f` e reinicie o serviço. Uma variável de sistema (`setx /M LPSCAM_ENERGY_SCALE 1.0`) **só vale depois de reiniciar o PC**: o `services.exe` lê o ambiente do sistema uma vez no boot, então reiniciar só o `LPSCamMonitor` não basta. Confira sempre a linha do log. O perfil ativo aparece uma vez por início do body tracking em `%ProgramData%\LegacySensor\Logs\lpscam_service.log` (`[LPSCamBody] energy shaping: scale=1 ... (env)`). Também existem `LPSCAM_ENERGY_FAST_KEEP` (`0..1`), `LPSCAM_ENERGY_Z_SCALE` (`0,3..1,0`) e `LPSCAM_ENERGY_DEADZONE_DEG` (`0..12`); esses dois últimos agem em qualquer velocidade, inclusive nos membros rápidos. Não há ajuste pela API (ABI inalterado).

### Vários corpos (sem mudança de ABI)

O `LPSCamService` rastreia vários corpos com a mesma `LPSCam.dll` v2 (`LPSCAM_API_VERSION = 2`): o layout de `LPSCamBodyFrame`, `LPSCamBodySlot`, `LPSCamMaskMeta` e da memória `LPB1` não mudou, e uma DLL já distribuída lê tudo.

- **Slots:** `bodies[i]` é o slot `i`, com `i` de `0` a `3` (`LPSCAM_MAX_BODIES = 4` slots). Nesta fase o serviço rastreia no máximo **2 corpos ao mesmo tempo** (limite interno; o ABI já comporta 4). Sem o modelo do detector de pessoa (`pose_detection.onnx`) ele rastreia 1 corpo, no slot 0 (o `body_id` aumenta a cada readquisição; antes era sempre 1).
- **`tracked_mask`:** o bit `i` é igual a `bodies[i].tracked`. Um slot não rastreado chega todo zerado, então percorra os 4 slots e teste `tracked` (o slot 1 pode estar ocupado com o slot 0 livre).
- **Slots estáveis:** um corpo fica no mesmo slot até ser perdido ou liberado como duplicata. Se voltar em até 15 s com a mesma aparência de torso, recupera o slot antigo; senão, pega o menor slot livre. Use o slot para cor e lado do jogador.
- **`body_id`:** é um id de rastreio, **não** o slot. Aumenta 1 a cada aquisição (também quando o mesmo corpo é perdido e readquirido) e pode passar de 4. Mudou o `body_id` de um slot = é uma nova aquisição.
- **`inference_ms`:** soma de todos os `Run`s ONNX do quadro (um por corpo rastreado, as verificações de candidatos novos, inclusive os rejeitados, e o detector de pessoa, quando rodou). Não é o tempo por corpo.
- **Máscara:** valor `slot + 1` (`1..4`), `0` = fundo. Onde dois corpos se sobrepõem, vence o mais perto (menor `depth_m`). `LPSCamMaskMeta.tracked_mask` é o mesmo bitmask do quadro.
- **Cursores separados:** `LPSCam_ReadBodyFrame` e `LPSCam_ReadSilhouetteMask` lembram, cada um, o último `seq` lido por handle. Ler o corpo não consome a máscara e vice-versa. Para casar os dois, compare `LPSCamBodyFrame.seq` com `LPSCamMaskMeta.seq`.
- O serviço publica todo corpo plausível. Política de jogo (quem conta como jogador, quem está parado demais) fica no cliente.

```c
for (uint32_t i = 0; i < LPSCAM_MAX_BODIES; ++i) {
    const LPSCamBodySlot* b = &body.bodies[i];
    if (!b->tracked) continue;
    // i = slot (estável, cor do jogador; mask value i + 1); b->body_id = id da aquisição
}
```

---

## 5. Recuperação / reconnect (para quem integra a DLL num jogo)

A `LPSCam.dll` (API v2) **não reconecta sozinha**: `LPSCam_Open` abre o pipe de controle e mapeia a memória uma vez só. A recuperação é dividida entre o serviço (que faz o possível para que um handle já aberto volte a receber frames) e o cliente (que deve fechar e reabrir quando o handle não volta). O que o jogo vê em cada falha:

| Situação | Leituras (`ReadColorBgr` / `ReadStereoYuy2` / `ReadBodyFrame` / `ReadSilhouetteMask`) | Controle (`SetLed` / `SetVideoMode` / `EnableBodyTracking`) | `LPSCam_GetStatus` |
|---|---|---|---|
| Cabo USB solto / hub reiniciou, serviço vivo | `LPSCAM_ERR_NO_FRAME` (`-4`) a cada `timeout_ms`. Quando a câmera volta, os frames **voltam no mesmo handle** (o serviço tenta reabrir a captura a cada ~500 ms e o monitor não o encerra enquanto houver cliente) | funcionam (o pipe continua vivo) | `LPSCAM_OK`, `device_state` = `DISCONNECTED` / `BOOTLOADER` e depois `STREAMING` |
| `LPSCamService` caiu e foi reiniciado pelo monitor (~1–3 s; backoff até 30 s se cair em sequência) | `LPSCAM_ERR_NO_FRAME` durante a queda. Depois, os frames **voltam no mesmo handle**, no modo em que estavam, e o body tracking também volta se estava ligado | `LPSCAM_ERR_NO_SERVICE` (`-2`) **para sempre nesse handle**: o pipe dele morreu e a DLL não o refaz | `LPSCAM_ERR_NO_SERVICE` durante a queda, depois `LPSCAM_OK` |
| Serviço parado (desinstalado, `sc stop`, monitor parou sem câmera e sem clientes) | `LPSCAM_ERR_NO_FRAME` para sempre | `LPSCAM_ERR_NO_SERVICE` | `LPSCAM_ERR_NO_SERVICE` |

Durante uma queda, o último esqueleto **não** é republicado: `LPSCam_ReadBodyFrame` só devolve `LPSCAM_ERR_NO_FRAME`. Não continue mostrando o último corpo indefinidamente; trate o corpo como perdido depois de alguns centésimos de segundo sem frame.

### Política recomendada

1. **Leia com timeout curto** (por exemplo `timeout_ms = 50..100`) numa thread de captura, e guarde o instante do último `LPSCAM_OK`.
2. **Feche e reabra com backoff** quando:
   - qualquer chamada de controle retornar `LPSCAM_ERR_NO_SERVICE` (`-2`), ou
   - não houver frame novo por **3 s** e `LPSCam_GetStatus` retornar `LPSCAM_ERR_NO_SERVICE` ou um erro, ou retornar `device_state == LPSCAM_STATE_STREAMING` e o seu handle continuar sem frame por mais **2 s**. Com `device_state` = `LPSCAM_STATE_DISCONNECTED` ou `LPSCAM_STATE_BOOTLOADER`, a câmera ainda está voltando: mantenha o handle e espere.
3. **Reabrir** = `LPSCam_Close(old)` e depois `LPSCam_Open(&cam, &cfg)` repetido com espera de 0,5 s, 1 s, 2 s, 4 s e depois 5 s, enquanto ele retornar `LPSCAM_ERR_NO_SERVICE` (`-2`, serviço ainda não voltou), `LPSCAM_ERR_NO_DEVICE` (`-3`, câmera ausente ou em bootloader) ou `LPSCAM_ERR_INTERNAL` (`-7`, falha de IPC). `LPSCam_Open` pode demorar até ~10 s (ele espera o envio do firmware a uma câmera em bootloader), então nunca o chame na thread de render.
4. **Depois de reabrir, refaça o estado do handle:** `LPSCam_EnableBodyTracking(cam, 1)`, `LPSCam_SetLed` e `LPSCam_SetVideoMode`, se você os usava. Esse estado é por handle e não passa para o novo.
5. **Leia num buffer temporário.** As funções de leitura copiam direto no buffer do chamador **antes** de confirmar o seqlock e repetem a cópia se o frame mudou no meio. Se o retorno não for `LPSCAM_OK`, o buffer pode conter um frame parcial. Só troque o seu "último frame bom" (ou o `LPSCamBodyFrame` usado pelo jogo) quando o retorno for `LPSCAM_OK`.
6. **Use a largura e a altura de cada frame**, não as que você pediu: `LPSCamFrameMeta.width`, `height` e `stride_bytes` (e `LPSCamMaskMeta.width`/`height`). O modo é compartilhado entre os apps (outro cliente pode chamar `LPSCam_SetVideoMode`), e depois de um reinício o serviço retoma o modo anterior. Aloque os buffers para o máximo (`LPSCAM_MAX_EYE_YUY2_BYTES` por olho em YUY2; `LPSCAM_MAX_WIDTH * LPSCAM_MAX_HEIGHT * 3`, ou o dobro em `LPSCAM_EYE_BOTH_SBS`, em BGR). Um buffer pequeno demais retorna `LPSCAM_ERR_INVALID_ARG` (`-1`).
7. `LPSCamFrameMeta.seq` e `LPSCamBodyFrame.seq` continuam crescendo depois de um reinício do serviço (o serviço reaproveita o contador). Mesmo assim, use o `seq` só para detectar frame novo, não para contar frames perdidos.

```c
/* Esboço: thread de captura de um jogo */
static LPSCamHandle cam = NULL;
static ULONGLONG last_ok_ms = 0;

static void reopen_with_backoff(const LPSCamOpenConfig* cfg) {
    static const DWORD waits[] = { 500, 1000, 2000, 4000, 5000 };
    if (cam) { LPSCam_Close(cam); cam = NULL; }
    for (unsigned i = 0; !cam; i += (i < 4)) {
        LPSCamStatus rc = LPSCam_Open(&cam, cfg);
        if (rc == LPSCAM_OK) break;
        cam = NULL;
        Sleep(waits[i]);                 /* -2 / -3 / -7: tente de novo */
    }
    LPSCam_EnableBodyTracking(cam, 1);   /* estado por handle: refaça */
    last_ok_ms = GetTickCount64();
}

/* no laço: */
LPSCamFrameMeta meta = { sizeof(meta) };
LPSCamStatus rc = LPSCam_ReadColorBgr(cam, LPSCAM_EYE_RIGHT, tmp_bgr, tmp_bytes, &meta, 100);
if (rc == LPSCAM_OK) {
    last_ok_ms = GetTickCount64();
    publish_frame(tmp_bgr, meta.width, meta.height, meta.stride_bytes); /* só agora troca o frame bom */
} else if (GetTickCount64() - last_ok_ms > 3000) {
    LPSCamDeviceStatus st = { sizeof(st) };
    LPSCamStatus s = LPSCam_GetStatus(&st);
    if (s != LPSCAM_OK || (st.device_state == LPSCAM_STATE_STREAMING &&
                           GetTickCount64() - last_ok_ms > 5000)) {
        reopen_with_backoff(&cfg);
    }
}
```
