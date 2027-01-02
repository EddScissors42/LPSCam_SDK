# LPSCam SDK — Referência da API C Nativa (`lpscam.h` / `PSCamera10.dll`)

A biblioteca **`PSCamera10.dll`** (64-bit x64) expõe uma ABI C estável, sem dependências externas além das DLLs padrão do Windows, instalada em:
- `C:\Windows\System32\PSCamera10.dll` (carregamento direto via `LoadLibraryExW(L"PSCamera10.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32)`)
- `C:\Program Files\LPSCam SDK\Runtime\PSCamera10.dll`
- Header oficial: `C:\Program Files\LPSCam SDK\SDK\include\lpscam.h`
- Biblioteca de importação: `C:\Program Files\LPSCam SDK\SDK\lib\PSCamera10.lib`

A `PSCamera10.dll` é uma DLL de sensor própria, que fica **ao lado** da `Kinect10.dll` / `Kinect20.dll` num jogo: é uma terceira opção de sensor. Ela não substitui, não embrulha e não emula as DLLs do Kinect nem as interfaces COM delas; o nome só segue o mesmo estilo. **LPSCam** continua sendo o nome do SDK: as funções mantêm o prefixo `LPSCam_`, as constantes `LPSCAM_*` e o header `lpscam.h`. Até a API v2 a DLL se chamava `LPSCam.dll`; o instalador apaga a `LPSCam.dll` antiga (`System32` e `Runtime\`) e a `LPSCam.lib` antiga ao atualizar.

---

## 1. Versão e Códigos de Retorno

```c
#include "lpscam.h"

uint32_t api_ver = LPSCam_GetApiVersion(); // 3
```

| Versão | O que trouxe |
|---|---|
| 1 | Vídeo estéreo YUY2 / BGR24, LED, modo de vídeo |
| 2 | Body tracking sob demanda (33 landmarks BlazePose + máscara 320×240) |
| 3 | `LPSCam_ReadKinectBodies` (corpos já no formato Kinect v2, seção 4.1). Só acrescenta: funções, structs e layouts das versões 1 e 2 não mudaram, e um chamador escrito para a v2 funciona sem mudança |

Teste `LPSCam_GetApiVersion() >= 2` para body tracking e `>= 3` (ou `GetProcAddress(mod, "LPSCam_ReadKinectBodies") != NULL`) para o formato Kinect.

| Código | Valor | Significado |
|---|---:|---|
| `LPSCAM_OK` | `0` | Sucesso |
| `LPSCAM_ERR_INVALID_ARG` | `-1` | Ponteiro nulo, buffer insuficiente ou `struct_size` inválido. Com `struct_size` menor que o mínimo, a struct não é tocada |
| `LPSCAM_ERR_NO_SERVICE` | `-2` | `LPSCamService` não está em execução / acessível, ou a sessão deste handle acabou (o serviço reiniciou: feche e abra de novo) |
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

> **Nomes dos olhos (estéreo):** `LPSCAM_EYE_RIGHT` / `LPSCAM_EYE_LEFT` e os planos `right_yuy2` / `left_yuy2` seguem os rótulos da PS4 Camera, não a convenção de geometria estéreo. O plano **RIGHT** é a câmera **geometricamente ESQUERDA** do par (a cena aparece ~`d` px mais à direita nele). A disparidade é `d = u_right - u_left >= 0` e `Z = f · B / d`. Os valores usados pelo motor Skalitz para `f` (815 px a 1280×800) e `B` (80,4 mm) foram **medidos** em 20/12/2026 numa CUH-ZEY2, com um alvo de 200×275 mm a 1,10, 1,59 e 2,29 m (erro de distância abaixo de 2%).

### `LPSCam_SetLed` / `LPSCam_SetVideoMode`
- `LPSCam_SetLed(cam, 1)` / `LPSCam_SetLed(cam, 0)`: controla o LED frontal (`0x2706`) da PS4 Camera.
- `LPSCam_SetVideoMode(cam, width, height, fps)`: solicita mudança de resolução/FPS (`1280x800@60/30`, `640x400@120/60/30`, `320x192@240/120/60`).

---

### Leituras: espera e tudo-ou-nada (todas as funções `LPSCam_Read*`)

- `timeout_ms = 0` olha uma vez e retorna `LPSCAM_ERR_NO_FRAME` se não houver frame novo.
- `timeout_ms > 0` espera no **evento de frame** do serviço (`Global\LPSCamVideoTick0/1`, `Global\LPSCamBodyTick0/1`), não em `Sleep`: a leitura retorna assim que o frame novo é publicado (cerca de 0,3 ms medidos com um serviço de teste; a `LPSCam.dll` v2 dormia em passos de `Sleep(2)`, que na resolução padrão de 15,6 ms do timer do Windows acordavam até ~16 ms atrasados), ou `LPSCAM_ERR_NO_FRAME` no fim do timeout. `LPSCam_Close` acorda uma leitura bloqueada na hora. Com um `LPSCamService` antigo, sem esses eventos, a espera cai para um timer de alta resolução de 1 ms.
- **Tudo ou nada:** o frame é copiado para um buffer interno, conferido no seqlock e só então copiado para o chamador. Com qualquer retorno diferente de `LPSCAM_OK`, os buffers e structs do chamador ficam **exatamente como estavam** (inclusive com buffer pequeno demais: `LPSCAM_ERR_INVALID_ARG` e o frame não é consumido).
- Chamadas de leitura no mesmo handle vindas de várias threads são serializadas por canal (vídeo / corpo); uma leitura bloqueada não segura a trava enquanto espera.

---

## 3. Carregamento Dinâmico (`LoadLibraryExW` — C++ / Jogos)

```cpp
HMODULE mod = LoadLibraryExW(L"PSCamera10.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
if (mod) {
    using FnGetVer = uint32_t (__cdecl *)(void);
    auto get_ver = reinterpret_cast<FnGetVer>(GetProcAddress(mod, "LPSCam_GetApiVersion"));
    if (get_ver && get_ver() >= 2) {
        // LPSCam Runtime com body tracking disponível no sistema
    }
}
```

O jogo pode carregar a `PSCamera10.dll` e a `Kinect10.dll` / `Kinect20.dll` no mesmo processo: são DLLs independentes, sem nomes ou exports em comum.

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

- `depth_source == LPSCAM_DEPTH_STEREO` indica que a raiz (`center_x_m`, `center_y_m`, `depth_m`) veio da triangulação estéreo neste quadro. A distância vem de `f` e `B`, medidos em uma câmera (ver a nota sobre os olhos acima). Nos world landmarks, o estéreo só corrige a profundidade de cotovelos, pulsos e mãos (viés por articulação); o resto usa a Z da rede.
- **Os world landmarks são normalizados, não uma medida do corpo real:** como no motor Python, o esqueleto é escalado para um dançarino de 1,75 m, a profundidade da rede recebe um ganho (maior nas pernas que nos braços) e a inclinação da câmera é descontada. A posição do corpo (`center_x_m`, `center_y_m`, `depth_m`) continua em metros reais no espaço da câmera. A pose também é adiantada em até 60 ms para compensar a latência. Cada etapa pode ser desligada no serviço com `LPSCAM_SKALITZ_OFF` (`docs/ARCHITECTURE.md`).
- **Confiança por articulação (`landmarks[i].visibility`) é mantida, não crua:** o `LPSCamService` publica a confiança do BlazePose com ataque rápido e liberação segurada, por articulação e por slot. Um valor igual ou maior que o mantido sai na hora; abaixo dele, o valor mantido é segurado por 0,25 s e depois decai para o valor cru (τ = 0,12 s), nunca abaixo dele. Uma queda curta (ex.: pulso borrado lendo ~0,4 por alguns quadros num balanço rápido) não aparece na saída. Uma articulação perdida não é segurada: se a rede der menos de 0,10 neste quadro, se o landmark 2D sair mais de 5% da imagem ou se o valor não for finito, sai o valor do pipeline na hora (para um braço que a rede não vê, isso é o piso de braço oculto de 0,28 do estimador, que o SDK lê como `Inferred`). Uma queda longa (valor cru baixo por mais de 0,25 s) passa de 0,5 para baixo pouco depois do hold (de 0,9 para cru 0,2: em ~0,35 s). Nos quadros de coasting (corpo sumiu por instantes) o mesmo hold vale sobre a confiança do coasting, e quando o slot é liberado o estado é zerado. O `presence` e o `presence_score` não passam pelo hold.
- **Braço que a câmera não vê:** a posição é um palpite, então a confiança de cotovelo, pulso e mão escondidos fica no máximo em 0,28 quando a rede não os vê: `Inferred`, nunca `Tracked`.
- **`LPSCam_EnableBodyTracking(cam, 1)` pode bloquear:** a primeira vez carrega os modelos (menos de 1 s no normal, até ~11 s num PC muito ocupado). Chame fora da thread de render.
- **Câmera inclinada:** a inclinação é medida em quem está de pé, com as pernas visíveis, e já sai nivelada nos `world_landmarks`; não corrija de novo no jogo.
  - **Uso recomendado:** use `LPSCam_ReadKinectBodies` (seção 4.1), que já calcula o `TrackingState` dessa confiança mantida com os limiares do SDK (`Tracked` a partir de 0,30, `Inferred` a partir de 0,10). Se ler `LPSCam_ReadBodyFrame` direto, a confiança serve para os mesmos limiares. O motivo é o jogo: o Legacy Lab zera velocidade/aceleração (energia) e reinicia o filtro de uma articulação que esteja `Inferred` agora ou que não estava `Tracked` no quadro anterior, então uma queda de um quadro custava a energia do braço justamente nos movimentos mais fortes. Não aplique outro hold por cima. Para a confiança crua da rede não há campo (ABI inalterado).
- **Membros sem moldagem de energia por padrão (desde 31/12/2026):** os ossos de braços e pernas dos `world_landmarks` saem do `LPSCamService` como foram medidos. `energy_raw` é a média de 8 articulações em rad/s e `energy_norm` a mesma média com cada articulação dividida por 6 rad/s (4,5 até 30/12/2026), de 0 a 1. Só contam articulações `Tracked` (confiança publicada de 0,30 ou mais).
- **Moldagem opcional (`LPSCAM_ENERGY_SCALE` menor que 1):** reduz o balanço lento dos membros em torno da direção média de 0,8 s, até `×1,0` a partir de ~2,0 m/s. **Muda o esqueleto inteiro, não só a energia:** com `0,5`, o padrão de 28 a 30/12/2026, um balanço lento do braço saía com 60–73 % do tamanho e até 0,2 s de atraso, e um braço levantado em 0,4 a 2 s e segurado ainda ficava 17–48° errado meio segundo depois de chegar. Por isso está desligada; não use para músicas normais. Os `landmarks` 2D não passam por ela.
- **Para ligar:** defina `LPSCAM_ENERGY_SCALE` (por exemplo `0.7`) no valor `Environment` (`REG_MULTI_SZ`) do serviço `LPSCamMonitor`, num prompt de administrador: `reg add "HKLM\SYSTEM\CurrentControlSet\Services\LPSCamMonitor" /v Environment /t REG_MULTI_SZ /d "LPSCAM_ENERGY_SCALE=0.7" /f` (o `/f` sobrescreve um `Environment` que já exista: confira antes com `reg query` e, para várias variáveis, use `/d "A=1\0B=2"`), e reinicie o serviço (no PowerShell: `Restart-Service LPSCamMonitor`; `sc stop` seguido de `sc start` pode falhar, porque o `sc stop` não espera a parada). O `services.exe` aplica esse valor a cada início do serviço, e o `LPSCamService` herda o ambiente do monitor. Para voltar ao padrão: `reg delete "HKLM\SYSTEM\CurrentControlSet\Services\LPSCamMonitor" /v Environment /f` e reinicie o serviço. Uma variável de sistema (`setx /M LPSCAM_ENERGY_SCALE 0.7`) **só vale depois de reiniciar o PC**: o `services.exe` lê o ambiente do sistema uma vez no boot, então reiniciar só o `LPSCamMonitor` não basta. Confira sempre a linha do log. O perfil ativo aparece uma vez por início do body tracking em `%ProgramData%\LegacySensor\Logs\lpscam_service.log` (`[LPSCamBody] energy shaping: scale=0.7 ... (env)`). Também existem `LPSCAM_ENERGY_FAST_KEEP` (`0..1`), `LPSCAM_ENERGY_Z_SCALE` (`0,3..1,0`) e `LPSCAM_ENERGY_DEADZONE_DEG` (`0..12`); esses dois últimos agem em qualquer velocidade, inclusive nos membros rápidos. Não há ajuste pela API (ABI inalterado).

### Vários corpos (sem mudança de ABI)

O `LPSCamService` rastreia vários corpos sem mudar o ABI da API v2: o layout de `LPSCamBodyFrame`, `LPSCamBodySlot`, `LPSCamMaskMeta` e da memória `LPB1` não mudou (nem na API v3).

- **Slots:** `bodies[i]` é o slot `i`, com `i` de `0` a `3` (`LPSCAM_MAX_BODIES = 4` slots): o serviço rastreia até **4 corpos ao mesmo tempo**. Sem o modelo do detector de pessoa (`pose_detection.onnx`) ele rastreia 1 corpo, no slot 0 (o `body_id` aumenta a cada readquisição; antes era sempre 1).
- **`tracked_mask`:** o bit `i` é igual a `bodies[i].tracked`. Um slot não rastreado chega todo zerado, então percorra os 4 slots e teste `tracked` (o slot 1 pode estar ocupado com o slot 0 livre).
- **Slots estáveis:** um corpo fica no mesmo slot até ser perdido, ser liberado como duplicata ou ficar parado por 15 s enquanto outro dança (só conta o tempo em que alguém dança). Quem não se mexeu desde que apareceu, há 3 s ou mais, cede o slot assim que outra pessoa dança o bastante para entrar, ou assim que volta o jogador de quem era o slot. Se um corpo perdido voltar perto de onde sumiu em até 3 s, ou em até 15 s com a mesma aparência de torso, recupera o slot antigo se ele estiver livre; senão, pega o menor slot livre. Quem já estava na imagem junto com ele não herda o slot. O slot é o número do jogador menos 1 e casa o corpo com a máscara (`slot + 1`). Um dançarino sozinho pode estar no slot 1, se o jogador 1 saiu.
- **`body_id`:** é um id de rastreio, **não** o slot. Aumenta 1 a cada aquisição (também quando o mesmo corpo é perdido e readquirido) e pode passar de 4. Mudou o `body_id` de um slot = é uma nova aquisição.
- **`inference_ms`:** soma dos `Run`s do modelo do corpo neste quadro: um por corpo com 1 ou 2 corpos, quantos couberem no quadro com 3 ou 4, um a cada 4 quadros para quem só olha, e as verificações de candidatos novos (inclusive os rejeitados). O detector de pessoa roda em segundo plano e não entra na soma. Não é o tempo por corpo.
- **Máscara:** valor `slot + 1` (`1..4`), `0` = fundo. Onde dois corpos se sobrepõem, vence o mais perto (menor `depth_m`). `LPSCamMaskMeta.tracked_mask` é o mesmo bitmask do quadro.
- **Cursores separados:** `LPSCam_ReadBodyFrame`, `LPSCam_ReadSilhouetteMask` e `LPSCam_ReadKinectBodies` lembram, cada um, o último `seq` lido por handle. Ler um não consome os outros. Para casar corpo e máscara, compare `LPSCamBodyFrame.seq` (ou `LPSCamKinectFrame.seq`) com `LPSCamMaskMeta.seq`.
- **Quem aparece em `bodies[]`:** a primeira pessoa na imagem, na hora, e depois quem dança (cerca de 2 s dançando). Quem só olha fica de fora, também da máscara; os bits 8 a 10 de `flags` dizem quantos são (`LPSCAM_BODY_FLAG_WATCHING_SHIFT` / `_MASK` em `lpscam_ipc.h`). Um jogador parado por 15 s enquanto outro dança sai até dançar de novo, e volta no mesmo slot se ele estiver livre. Com `LPSCAM_PLAYER_GATE=0` no ambiente do serviço, todo corpo plausível é publicado e o cliente decide.

```c
for (uint32_t i = 0; i < LPSCAM_MAX_BODIES; ++i) {
    const LPSCamBodySlot* b = &body.bodies[i];
    if (!b->tracked) continue;
    // i = slot (casa o corpo com a máscara: valor i + 1); b->body_id = id da aquisição
}
```

### 4.1 Corpos no formato Kinect v2 (API v3 — `LPSCam_ReadKinectBodies`)

```c
LPSCAM_API LPSCamStatus LPSCAM_CALL LPSCam_ReadKinectBodies(
    LPSCamHandle handle,
    LPSCamKinectFrame* out_frame,   /* out_frame->struct_size = sizeof(LPSCamKinectFrame) */
    uint32_t timeout_ms
);
```

A DLL converte os 33 landmarks BlazePose de cada slot rastreado nas **25 articulações do Kinect v2**, na ordem `JointType` do Kinect for Windows SDK 2.0 (`LPSCAM_KJ_SPINE_BASE = 0` … `LPSCAM_KJ_THUMB_RIGHT = 24`). O jogo não precisa portar o mapeamento nem escolher limiares de `TrackingState`.

- **Espaço:** camera space do Kinect em metros: `+X` para a esquerda do sensor (= esquerda da imagem não espelhada), `+Y` para cima, `+Z` para longe da câmera. "Left" é o lado anatômico esquerdo do jogador (`LEFT_*` do BlazePose). O esqueleto é ancorado no centro do torso do slot (`center_x_m`, `center_y_m`, `depth_m`).
- **Mapeamento** (parte do exemplo do kit, com as proporções de um Kinect v2, ver abaixo): `SpineBase` = centro dos quadris, `SpineShoulder` = centro dos ombros, `HipLeft` / `HipRight` = quadris a 65% da distância até `SpineBase`, `SpineMid` = 57,3% do quadril ao ombro, `Head` = média(média das orelhas, nariz) 17% mais longe de `SpineShoulder`, `Neck` = 31,5% de `SpineShoulder` até `Head`; `Hand` = palma (média ponderada de indicador / mínimo / polegar, pesos 0,42 / 0,36 / 0,22 × confiança, pontos abaixo de 0,25 / 0,25 / 0,28 descartados); `HandTip` = `Hand` + 7,5 cm na direção dos dedos (ou punho → mão sem dedos visíveis); `Thumb` = punho + punho → polegar limitado a 5,2..10,5 cm (sem polegar visível, 65% de punho → mão).
- **`tracking_state` por articulação** a partir de `confidence`, que é a visibilidade **mantida** publicada pelo serviço (o hold da seção 4); uma articulação derivada usa o mínimo dos pontos de que vem (a palma, o melhor ponto ponderado):

  | `confidence` | `tracking_state` |
  |---|---|
  | `>= LPSCAM_KINECT_TRACKED_MIN_CONF` (0,30) | `LPSCAM_TRACKING_STATE_TRACKED` (2) |
  | `>= LPSCAM_KINECT_INFERRED_MIN_CONF` (0,10) | `LPSCAM_TRACKING_STATE_INFERRED` (1) |
  | abaixo, ou posição não finita | `LPSCAM_TRACKING_STATE_NOT_TRACKED` (0) |

  Os limiares ficam num lugar só (`lpscam.h`) e são ajustáveis no SDK: uma DLL nova pode retuná-los. 0,30 é o mesmo limiar do PS4CAM nativo do jogo. Leia `tracking_state` em vez de reaplicar limiar na `confidence`, e não aplique outro hold por cima: o jogo zera a energia de uma articulação `Inferred`, e é por isso que o SDK calcula o estado de uma confiança mantida.
- **Orientações:** `orientations[j]` é o quatérnio unitário do osso que termina na articulação `j` (pai → `j`), no mesmo camera space: `+Y` local ao longo do osso, `+Z` local o mais perto possível da frente do tronco (em `Wrist`, `Hand` e `HandTip`, a normal da palma, com a torção limitada a ±85° em relação ao tronco), `+X = Y × Z`. `SpineBase` usa o osso `SpineBase` → `SpineMid`. As pontas (`Head`, `HandTip`, `Thumb`, `Foot`) têm a orientação do osso que termina nelas. É um port da regra do Legacy PSCam Sensor (`durango_body25.py`), calculado na DLL (`native/tracking/kinect_orientation.hpp`) a partir das 25 articulações devolvidas. Uma pessoa de frente para a câmera dá quase a identidade. **[NÃO VERIFICADO]** A convenção não foi comparada com um Kinect v2 real nem no jogo, só com a referência em Python.
  - Sempre finito e de norma 1 num corpo rastreado. O `tracking_state` não muda a orientação: uma articulação `NotTracked` ou `Inferred` segue a posição publicada, então confira o estado das duas pontas do osso. Sai a identidade `(0, 0, 0, 1)` quando o osso não tem comprimento ou uma das pontas não tem posição finita (num osso filtrado sem comprimento, o filtro converge para ela).
  - `Wrist`, `Hand` e `HandTip` (dos dois lados) passam por um filtro SLERP no tempo (τ de 55 ms com a mão calma a 18 ms em giro rápido), com o `dt` tirado do `timestamp_us` dos quadros lidos (limitado a 4..150 ms). O estado é por handle e por slot e recomeça quando o `tracking_id` muda, o slot é perdido, o body tracking para ou passa mais de 1 s sem leitura. As outras 19 dependem só do quadro atual.
  - `q` e `-q` são a mesma rotação, e o sinal pode trocar de um quadro para o outro: use o caminho mais curto ao interpolar.
- **Mãos:** `hand_left_state` / `hand_right_state` usam os valores `HandState` do Kinect. O serviço ainda não classifica a mão (o BlazePose Full só tem 3 pontos por mão, que não distinguem mão aberta de punho fechado com segurança): um corpo rastreado informa `LPSCAM_HAND_STATE_UNKNOWN` (0) enquanto a articulação `Hand` está `Tracked` ou `Inferred`, e `LPSCAM_HAND_STATE_NOT_TRACKED` (1) quando ela está `NotTracked`, sempre com `LPSCAM_TRACKING_CONFIDENCE_LOW`. `Open`, `Closed` e `Lasso` ainda não aparecem.
- **Corpos:** `bodies[6]` (`LPSCAM_KINECT_BODY_COUNT`, o `BODY_COUNT` do Kinect); `bodies[i]` é o slot `i` do LPSCam e só os slots `0..3` (`LPSCAM_MAX_BODIES`) podem estar rastreados. `is_tracked` = `bodies[i].tracked` e o bit `i` de `tracked_mask`. `tracking_id` (64 bits, como o `TrackingId` do Kinect) = `body_id`. Um corpo não rastreado vem todo zerado, menos `slot`. `presence_score`, `depth_source`, `energy_raw` e `energy_norm` são os mesmos do slot.
- **Proporções do Kinect v2:** os moves são gravados e calibrados num Kinect v2, então a DLL põe quadril (65 % da largura dos `world_landmarks`), `SpineMid` (0,573 do tronco), `Neck` (0,315 do caminho até a cabeça) e `Head` (17 % mais longe dos ombros) onde o Kinect põe. Medido com os dois esqueletos no mesmo corpo e instante (117 momentos de frente, um dançarino); ombros e tronco já batiam. São os mesmos valores do Legacy PSCam Sensor. `LPSCam_ReadBodyFrame` continua com os pontos do BlazePose. **Precisa da `PSCamera10.dll` nova: não vem do serviço. O efeito na nota ainda não foi medido no jogo.**
- **Quadro:** `seq` (o mesmo de `LPSCam_ReadBodyFrame` para o mesmo quadro), `timestamp_us` (hora do **quadro de vídeo** que gerou os corpos, na base QPC, em µs, e não a hora da publicação; os corpos saem a no máximo 30 por segundo, como no Kinect v2, e um corpo interpolado para esse ritmo leva a hora do passo: use a diferença entre dois quadros como `dt` de velocidade; o `RelativeTime` do Kinect é em unidades de 100 ns), `source_video_seq`, `provider_id`, `inference_ms`, `body_frame_flags` (os `flags` do `LPB1`).
- **Chão:** `floor_clip_plane` (`x·X + y·Y + z·Z + w = 0`) traz sempre o chão plano padrão `(0, 1, 0, 1,05)`, isto é, 1,05 m abaixo da câmera (`LPSCAM_KINECT_ASSUMED_FLOOR_DISTANCE_M`, o mesmo padrão da `Legacy20.dll` do Legacy PSCam Sensor), com o flag `LPSCAM_KINECT_FRAME_FLAG_FLOOR_ASSUMED` (`0x2`) ligado. `LPSCAM_KINECT_FRAME_FLAG_FLOOR_VALID` (`0x1`) continua significando "medido" e nunca é ligado hoje. O SDK **não mede** a altura da câmera, e os pés não caem necessariamente nesse plano. A inclinação da câmera é estimada e já descontada das articulações em volta do centro do corpo (não nivele de novo no jogo); a posição do centro do corpo não é nivelada.
- Mesma sessão, espera e regras de tudo-ou-nada das outras leituras; o body tracking precisa estar ligado (`LPSCam_EnableBodyTracking`).

```c
LPSCamKinectFrame kf;
memset(&kf, 0, sizeof(kf));
kf.struct_size = sizeof(kf);
if (LPSCam_ReadKinectBodies(cam, &kf, 100) == LPSCAM_OK) {
    for (uint32_t i = 0; i < LPSCAM_KINECT_BODY_COUNT; ++i) {
        const LPSCamKinectBody* b = &kf.bodies[i];
        if (!b->is_tracked) continue;
        const LPSCamKinectJoint* hr = &b->joints[LPSCAM_KJ_HAND_RIGHT];
        if (hr->tracking_state == LPSCAM_TRACKING_STATE_TRACKED) {
            /* hr->x, hr->y, hr->z em metros (camera space do Kinect) */
        }
    }
}
```

---

## 5. Recuperação / reconnect (para quem integra a DLL num jogo)

A `PSCamera10.dll` **não reconecta sozinha**: `LPSCam_Open` abre o pipe de controle e mapeia a memória uma vez só. A recuperação é dividida entre o serviço (que faz o possível para que um handle já aberto volte a receber frames) e o cliente (que deve fechar e reabrir quando o handle não volta). O que o jogo vê em cada falha:

| Situação | Leituras (`ReadColorBgr` / `ReadStereoYuy2` / `ReadBodyFrame` / `ReadSilhouetteMask` / `ReadKinectBodies`) | Controle (`SetLed` / `SetVideoMode` / `EnableBodyTracking`) | `LPSCam_GetStatus` |
|---|---|---|---|
| Cabo USB solto / hub reiniciou, serviço vivo | `LPSCAM_ERR_NO_FRAME` (`-4`) a cada `timeout_ms`. Quando a câmera volta, os frames **voltam no mesmo handle** (o serviço tenta reabrir a captura a cada ~500 ms e o monitor não o encerra enquanto houver cliente) | funcionam (o pipe continua vivo) | `LPSCAM_OK`, `device_state` = `DISCONNECTED` / `BOOTLOADER` e depois `STREAMING` |
| `LPSCamService` caiu e foi reiniciado pelo monitor (~1–3 s; backoff até 30 s se cair em sequência) | `LPSCAM_ERR_NO_FRAME` durante a queda. Depois, os frames **voltam no mesmo handle**, no modo em que estavam, e o body tracking também volta se estava ligado | `LPSCAM_ERR_NO_SERVICE` (`-2`) **para sempre nesse handle**: o pipe dele morreu e a DLL não o refaz | `LPSCAM_ERR_NO_SERVICE` durante a queda, depois `LPSCAM_OK` |
| Serviço parado (desinstalado, `sc stop`, monitor parou sem câmera e sem clientes) | `LPSCAM_ERR_NO_FRAME` para sempre | `LPSCAM_ERR_NO_SERVICE` | `LPSCAM_ERR_NO_SERVICE` |

Se o serviço reinicia (atualização, recuperação do monitor, falha), ele retoma sozinho o vídeo e o body tracking dos programas que continuam abertos: as leituras do handle antigo voltam em cerca de 1 s. As chamadas de **controle** desse handle (`SetLed`, `SetVideoMode`, `EnableBodyTracking`) passam a dar `LPSCAM_ERR_NO_SERVICE`, e aí é preciso reabrir.

Durante uma queda, o último esqueleto **não** é republicado: `LPSCam_ReadBodyFrame` e `LPSCam_ReadKinectBodies` só devolvem `LPSCAM_ERR_NO_FRAME`. Não continue mostrando o último corpo indefinidamente; trate o corpo como perdido depois de alguns centésimos de segundo sem frame.

### Política recomendada

1. **Leia com timeout curto** (por exemplo `timeout_ms = 50..100`) numa thread de captura, e guarde o instante do último `LPSCAM_OK`.
2. **Feche e reabra com backoff** quando:
   - qualquer chamada de controle retornar `LPSCAM_ERR_NO_SERVICE` (`-2`), ou
   - não houver frame novo por **3 s** e `LPSCam_GetStatus` retornar `LPSCAM_ERR_NO_SERVICE` ou um erro, ou retornar `device_state` = `LPSCAM_STATE_STREAMING` ou `LPSCAM_STATE_READY` e o seu handle continuar sem frame por mais **2 s**. Com `device_state` = `LPSCAM_STATE_DISCONNECTED` ou `LPSCAM_STATE_BOOTLOADER`, a câmera ainda está voltando: mantenha o handle e espere.
3. **Reabrir** = `LPSCam_Close(old)` e depois `LPSCam_Open(&cam, &cfg)` repetido com espera de 0,5 s, 1 s, 2 s, 4 s e depois 5 s, enquanto ele retornar `LPSCAM_ERR_NO_SERVICE` (`-2`, serviço ainda não voltou), `LPSCAM_ERR_NO_DEVICE` (`-3`, câmera ausente ou em bootloader) ou `LPSCAM_ERR_INTERNAL` (`-7`, falha de IPC). `LPSCam_Open` pode demorar até ~10 s (ele espera o envio do firmware a uma câmera em bootloader), então nunca o chame na thread de render.
4. **Depois de reabrir, refaça o estado do handle:** `LPSCam_EnableBodyTracking(cam, 1)`, `LPSCam_SetLed` e `LPSCam_SetVideoMode`, se você os usava. Esse estado é por handle e não passa para o novo.
5. **Um retorno diferente de `LPSCAM_OK` não mexe no seu buffer** (seção 2, tudo ou nada): pode ler direto no "último frame bom". A `LPSCam.dll` v2 antiga não garantia isso (copiava no buffer do chamador antes de confirmar o seqlock); quem ainda a suporta deve ler num buffer temporário.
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
    if (s != LPSCAM_OK || ((st.device_state == LPSCAM_STATE_STREAMING || st.device_state == LPSCAM_STATE_READY) &&
                           GetTickCount64() - last_ok_ms > 5000)) {
        reopen_with_backoff(&cfg);
    }
}
```
