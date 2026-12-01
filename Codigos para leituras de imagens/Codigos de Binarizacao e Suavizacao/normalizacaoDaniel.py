import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2 as cv
import numpy as np

# ---------------- Valores iniciais dos parâmetros ----------------
LIMIAR_S = 0          # 0 = automático (vale do histograma); ou fixo, ex.: 156
LIMIAR_SOLDA_B = 130  # b* (Lab) abaixo disso = solda (o estanho puxa pro azul)
SOMBRA_V = 70         # brilho (V) abaixo disso = sombra em volta da solda (conta como solda)
MEDIANA = 7           # filtro de mediana (ímpar): apaga riscos/textura do cobre
KERNEL = 5            # morfologia; tem que ser MENOR que a largura do canal de isolação
AREA_MIN = 300        # descarta manchas menores que isso (px²)


def detectar_gpus():
    """Detecta as GPUs disponíveis no sistema (CUDA e/ou OpenCL)."""
    gpus = []
    nomes_vistos = set()

    if hasattr(cv, "cuda"):
        try:
            qtd_cuda = cv.cuda.getCudaEnabledDeviceCount()
            for idx in range(qtd_cuda):
                nome = f"CUDA GPU {idx}"
                if hasattr(cv.cuda, "DeviceInfo"):
                    try:
                        nome = cv.cuda.DeviceInfo(idx).name()
                    except Exception:
                        pass
                rotulo = f"GPU {len(gpus)}: {nome} (CUDA)"
                gpus.append({
                    "id": idx,
                    "nome": nome,
                    "rotulo": rotulo,
                    "backend": "cuda",
                    "ocl_spec": f":GPU:{idx}",
                })
                nomes_vistos.add(nome.lower())
        except Exception:
            pass

    tem_ocl = False
    try:
        tem_ocl = cv.ocl.haveOpenCL()
    except Exception:
        tem_ocl = False

    if tem_ocl:
        nomes_sistema = []
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

        if os.name == "nt":
            try:
                out = subprocess.check_output(
                    ["wmic", "path", "win32_VideoController", "get", "name"],
                    stderr=subprocess.DEVNULL,
                    creationflags=flags,
                    timeout=1.5,
                ).decode("utf-8", errors="ignore")
                nomes_sistema = [
                    linha.strip()
                    for linha in out.splitlines()
                    if linha.strip() and linha.strip().lower() != "name"
                ]
            except Exception:
                try:
                    out = subprocess.check_output(
                        [
                            "powershell",
                            "-NoProfile",
                            "-Command",
                            "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
                        ],
                        stderr=subprocess.DEVNULL,
                        creationflags=flags,
                        timeout=2.0,
                    ).decode("utf-8", errors="ignore")
                    nomes_sistema = [linha.strip() for linha in out.splitlines() if linha.strip()]
                except Exception:
                    pass

        if nomes_sistema:
            for idx, nome in enumerate(nomes_sistema):
                if nome.lower() in nomes_vistos:
                    continue
                rotulo = f"GPU {len(gpus)}: {nome} (OpenCL)"
                gpus.append({
                    "id": idx,
                    "nome": nome,
                    "rotulo": rotulo,
                    "backend": "opencl",
                    "ocl_spec": f":GPU:{idx}",
                })
                nomes_vistos.add(nome.lower())
        else:
            try:
                cv.ocl.setUseOpenCL(True)
                dev_nome = cv.ocl.Device.getDefault().name().strip() or "GPU OpenCL Padrão"
            except Exception:
                dev_nome = "GPU OpenCL Padrão"
            if dev_nome.lower() not in nomes_vistos:
                gpus.append({
                    "id": 0,
                    "nome": dev_nome,
                    "rotulo": f"GPU 0: {dev_nome} (OpenCL)",
                    "backend": "opencl",
                    "ocl_spec": ":GPU:0",
                })

    return gpus


def configurar_gpu(usar_gpu, gpu_info):
    """Ativa ou desativa o dispositivo GPU escolhido no OpenCV."""
    if not usar_gpu or gpu_info is None:
        try:
            cv.ocl.setUseOpenCL(False)
        except Exception:
            pass
        return "cpu"

    backend = gpu_info.get("backend", "opencl")
    if backend == "cuda" and hasattr(cv, "cuda"):
        try:
            cv.cuda.setDevice(gpu_info["id"])
            return "cuda"
        except Exception:
            pass

    try:
        os.environ["OPENCV_OPENCL_DEVICE"] = gpu_info.get("ocl_spec", ":GPU:0")
        cv.ocl.setUseOpenCL(True)
        return "opencl"
    except Exception:
        return "cpu"


class ToolTip:
    """Exibe uma janela flutuante temporária quando o mouse fica parado sobre um widget."""

    def __init__(self, widget, texto, atraso_ms=600):
        self.widget = widget
        self.texto = texto
        self.atraso_ms = atraso_ms
        self.job_id = None
        self.janela = None

        widget.bind("<Enter>", self._agendar, add="+")
        widget.bind("<Leave>", self._esconder, add="+")
        widget.bind("<ButtonPress>", self._esconder, add="+")
        widget.bind("<Motion>", self._reiniciar, add="+")

    def _agendar(self, event=None):
        self._cancelar()
        x = event.x_root if event else self.widget.winfo_rootx()
        y = event.y_root if event else self.widget.winfo_rooty()
        self.job_id = self.widget.after(self.atraso_ms, lambda: self._mostrar(x, y))

    def _reiniciar(self, event):
        if self.janela is None:
            self._agendar(event)

    def _cancelar(self):
        if self.job_id is not None:
            self.widget.after_cancel(self.job_id)
            self.job_id = None

    def _mostrar(self, x_root, y_root):
        if self.janela is not None:
            return
        self.janela = tk.Toplevel(self.widget)
        self.janela.wm_overrideredirect(True)
        self.janela.wm_attributes("-topmost", True)
        self.janela.wm_geometry(f"+{x_root + 14}+{y_root + 18}")

        lbl = tk.Label(
            self.janela,
            text=self.texto,
            justify=tk.LEFT,
            background="#fef9c3",
            foreground="#1f2937",
            relief=tk.SOLID,
            borderwidth=1,
            font=("Segoe UI", 9),
            padx=8,
            pady=5,
            wraplength=310,
        )
        lbl.pack()

    def esconder(self, _=None):
        self._cancelar()
        if self.janela is not None:
            self.janela.destroy()
            self.janela = None

    _esconder = esconder


def carregar(caminho):
    # fromfile + imdecode abre mesmo com acento/ç no caminho (cv.imread falha nisso no Windows)
    img = cv.imdecode(np.fromfile(caminho, dtype=np.uint8), cv.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Não consegui abrir a imagem: {caminho}")
    return img


def gerar_caminho_saida(caminho_entrada, limiar_s, solda_b, sombra_v, mediana, kernel, area_min):
    """Monta o caminho no mesmo diretório da imagem original com os parâmetros no nome."""
    diretorio = os.path.dirname(caminho_entrada)
    nome_arquivo = os.path.basename(caminho_entrada)
    base, ext = os.path.splitext(nome_arquivo)
    if not ext:
        ext = ".png"
    sufixo = f"_S{limiar_s}_B{solda_b}_SOMBRA{sombra_v}_MED{mediana}_KE{kernel}_A{area_min}"
    return os.path.join(diretorio, f"{base}{sufixo}{ext}")


def limiar_vale(canal, janela=15, dist_min=30):
    """Limiar no vale entre os dois picos principais do histograma.
    Aqui é melhor que Otsu: o reflexo no cobre cria uma 'cauda' longa de S baixo que
    puxa o Otsu pra baixo (nessa foto o Otsu deu 125; o vale real fica em ~156)."""
    hist = cv.calcHist([canal], [0], None, [256], [0, 256]).ravel()
    hist = np.convolve(hist, np.ones(janela) / janela, mode="same")
    pico1 = int(np.argmax(hist))
    longe = hist.copy()
    longe[max(0, pico1 - dist_min):pico1 + dist_min] = 0  # o 2º pico tem que estar longe do 1º
    pico2 = int(np.argmax(longe))
    a, b = sorted((pico1, pico2))
    return a + int(np.argmin(hist[a:b + 1]))


def limpar(mascara, k=KERNEL):
    """Abertura apaga pontinhos; fechamento tapa furinhos.
    Funciona tanto com numpy.ndarray (CPU) quanto com cv.UMat (GPU)."""
    if k < 2:
        return mascara
    el = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    mascara = cv.morphologyEx(mascara, cv.MORPH_OPEN, el)
    return cv.morphologyEx(mascara, cv.MORPH_CLOSE, el)


def _segmentar_impl(img, limiar_s=LIMIAR_S, solda_b=LIMIAR_SOLDA_B, sombra_v=SOMBRA_V,
                    mediana=MEDIANA, kernel=KERNEL, usar_gpu=False):
    if usar_gpu:
        u_img = cv.UMat(img)
        u_hsv = cv.cvtColor(u_img, cv.COLOR_BGR2HSV)
        u_lab = cv.cvtColor(u_img, cv.COLOR_BGR2LAB)
        _, u_S, u_V = cv.split(u_hsv)
        _, _, u_B = cv.split(u_lab)

        if mediana >= 3:
            m = mediana | 1  # medianBlur exige ímpar
            u_S = cv.medianBlur(u_S, m)
            u_V = cv.medianBlur(u_V, m)
            u_B = cv.medianBlur(u_B, m)

        if limiar_s <= 0:
            limiar_s = limiar_vale(u_S.get())

        u_circuito = cv.compare(u_S, float(limiar_s), cv.CMP_LT)
        u_cond_b = cv.compare(u_B, float(solda_b), cv.CMP_LT)
        u_cond_v = cv.compare(u_V, float(sombra_v), cv.CMP_LT)
        u_solda = cv.bitwise_and(u_circuito, cv.bitwise_or(u_cond_b, u_cond_v))

        u_circuito = limpar(u_circuito, kernel)
        u_solda = cv.bitwise_and(limpar(u_solda, kernel), u_circuito)
        return u_circuito.get(), u_solda.get(), limiar_s

    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    lab = cv.cvtColor(img, cv.COLOR_BGR2LAB)
    _, S, V = cv.split(hsv)
    B = cv.split(lab)[2]
    if mediana >= 3:
        m = mediana | 1  # medianBlur exige ímpar
        S, V, B = (cv.medianBlur(c, m) for c in (S, V, B))

    if limiar_s <= 0:
        limiar_s = limiar_vale(S)

    substrato = S >= limiar_s
    circuito = np.where(~substrato, 255, 0).astype(np.uint8)
    solda = np.where(~substrato & ((B < solda_b) | (V < sombra_v)), 255, 0).astype(np.uint8)

    circuito = limpar(circuito, kernel)
    solda = cv.bitwise_and(limpar(solda, kernel), circuito)
    return circuito, solda, limiar_s


def segmentar(img, limiar_s=LIMIAR_S, solda_b=LIMIAR_SOLDA_B, sombra_v=SOMBRA_V,
              mediana=MEDIANA, kernel=KERNEL, usar_gpu=False):
    """Devolve (circuito, solda, limiar_usado). Máscaras uint8 0/255."""
    try:
        return _segmentar_impl(
            img, limiar_s, solda_b, sombra_v, mediana, kernel, usar_gpu=usar_gpu
        )
    except cv.error:
        configurar_gpu(False, None)
        return _segmentar_impl(
            img, limiar_s, solda_b, sombra_v, mediana, kernel, usar_gpu=False
        )


def achar_contornos(mascara, area_min=AREA_MIN):
    contornos, hier = cv.findContours(mascara, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
    externos, internos = [], []
    if hier is None:
        return externos, internos
    for cnt, h in zip(contornos, hier[0]):
        if cv.contourArea(cnt) < area_min:
            continue
        (internos if h[3] != -1 else externos).append(cnt)
    return externos, internos


def processar(img, limiar_s=LIMIAR_S, solda_b=LIMIAR_SOLDA_B, sombra_v=SOMBRA_V,
              mediana=MEDIANA, kernel=KERNEL, area_min=AREA_MIN,
              usar_gpu=False, gpu_info=None):
    configurar_gpu(usar_gpu, gpu_info)
    circuito, solda, t = segmentar(
        img, limiar_s, solda_b, sombra_v, mediana, kernel, usar_gpu=usar_gpu
    )
    externos, internos = achar_contornos(circuito, area_min)
    soldas, _ = achar_contornos(solda, area_min)
    return dict(circuito=circuito, solda=solda, limiar=t,
                externos=externos, internos=internos, soldas=soldas)


def rotular_imagem(img, texto):
    """Adiciona uma tarja discreta no canto superior esquerdo para identificar o painel."""
    saida = img.copy()
    (tw, th), _ = cv.getTextSize(texto, cv.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv.rectangle(saida, (5, 5), (15 + tw, 15 + th), (0, 0, 0), -1)
    cv.putText(saida, texto, (10, 10 + th), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
               cv.LINE_AA)
    return saida


def desenhar(img, r):
    saida = img.copy()
    cv.drawContours(saida, r["externos"], -1, (0, 0, 255), 2, cv.LINE_AA)  # vermelho
    cv.drawContours(saida, r["internos"], -1, (255, 0, 0), 2, cv.LINE_AA)  # azul
    cv.drawContours(saida, r["soldas"], -1, (0, 255, 255), 1, cv.LINE_AA)  # amarelo
    texto = (f"S>={r['limiar']} | {len(r['externos'])} ext, {len(r['internos'])} int, "
             f"{len(r['soldas'])} soldas")
    return rotular_imagem(saida, texto)


def remover_pequenos(mascara, area_min):
    """Apaga componentes brancos com área < area_min (ruído)."""
    n, rotulos, stats, _ = cv.connectedComponentsWithStats(mascara, connectivity=8)
    manter = stats[:, cv.CC_STAT_AREA] >= area_min
    manter[0] = False  # rótulo 0 é o fundo
    return np.where(manter[rotulos], 255, 0).astype(np.uint8)


def circuito_pb(r, area_min=AREA_MIN):
    """Circuito (cobre + solda) em PRETO, resto (substrato) em BRANCO."""
    circ = remover_pequenos(r["circuito"], area_min)
    circ = cv.bitwise_not(remover_pequenos(cv.bitwise_not(circ), area_min))
    return cv.bitwise_not(circ)


def salvar(caminho, imagem):
    ext = os.path.splitext(caminho)[1] or ".png"
    ok, buf = cv.imencode(ext, imagem)
    if not ok:
        raise IOError(f"Não consegui salvar: {caminho}")
    buf.tofile(caminho)


def iniciar_interface(caminho_inicial=None):
    root = tk.Tk()
    root.title("Normalização de PCB (DeepPCB) - Segmentação Interativa + GPU")
    root.geometry("1460x800")
    root.minsize(1040, 560)

    gpus_disponiveis = detectar_gpus()
    tem_gpu = len(gpus_disponiveis) > 0
    opcoes_gpu = [g["rotulo"] for g in gpus_disponiveis] if tem_gpu else ["Nenhuma GPU detectada (CPU)"]

    controles_config = [
        (
            "LimiarS", "limiar_s", LIMIAR_S, 0, 255,
            "Separa o fundo colorido da placa (verde/azul) do metal das trilhas.\n"
            "• 0 = calcula sozinho.\n"
            "• Aumente se o fundo estiver saindo preto.\n"
            "• Diminua se as trilhas estiverem sumindo."
        ),
        (
            "SoldaB", "solda_b", LIMIAR_SOLDA_B, 0, 255,
            "Identifica o estanho da solda (que tem tom mais frio/azulado que o cobre).\n"
            "• Aumente para marcar mais áreas como solda (contorno amarelo).\n"
            "• Diminua para ser mais exigente."
        ),
        (
            "SombraV", "sombra_v", SOMBRA_V, 0, 255,
            "Inclui na solda as regiões escuras/sombreadas ao redor das bolinhas de estanho.\n"
            "• Aumente se as bordas escuras da solda estiverem falhando.\n"
            "• Diminua se sombras do fundo entrarem como solda."
        ),
        (
            "Mediana", "mediana", MEDIANA, 0, 15,
            "Suaviza riscos, textura escovada e granulação do cobre antes do corte.\n"
            "• Valores maiores deixam as bordas mais lisas.\n"
            "• Valores altos demais borram detalhes finos (0 desativa)."
        ),
        (
            "Kernel", "kernel", KERNEL, 0, 15,
            "Pincel de limpeza morfológica: apaga pontinhos soltos e tapa microfuros.\n"
            "• Use o menor valor possível (ex.: 3 ou 5): se for grande demais, pode fechar "
            "trilhas rompidas e esconder defeitos reais."
        ),
        (
            "AreaMin", "area_min", AREA_MIN, 0, 3000,
            "Tamanho mínimo (em pixels) para uma mancha ou furo sobreviver na imagem final.\n"
            "• Aumente para limpar sujeiras isoladas no fundo branco ou furinhos dentro da trilha."
        ),
    ]

    vars_int = {}
    vars_txt = {}
    var_usar_gpu = tk.BooleanVar(value=tem_gpu)
    var_gpu_selecionada = tk.StringVar(value=opcoes_gpu[0])

    lock = threading.Lock()
    estado = {
        "img_original": None,
        "caminho_entrada": None,
        "job_id": 0,
        "solicitado": None,
        "processando": False,
        "resultado_pronto": None,
        "exibido_id": 0,
        "painel_bgr": None,
        "pb": None,
        "p_concluido": None,
        "tempo_ms": 0.0,
        "dispositivo_usado": "CPU",
        "erro": None,
    }

    # ---------------- Barra de ações (Importar / Salvar / Reset / Help / Arquivo) ----------------
    frame_acoes = tk.Frame(root, padx=10, pady=8, bg="#f3f4f6")
    frame_acoes.pack(side=tk.TOP, fill=tk.X)

    btn_importar = tk.Button(
        frame_acoes, text="Importar Imagem (PNG / JPG)",
        font=("Segoe UI", 9, "bold"), bg="#2563eb", fg="white",
        activebackground="#1d4ed8", activeforeground="white",
        padx=12, pady=4, relief=tk.FLAT, cursor="hand2"
    )
    btn_importar.pack(side=tk.LEFT)

    btn_salvar = tk.Button(
        frame_acoes, text="Salvar Imagem (S)",
        font=("Segoe UI", 9, "bold"), bg="#16a34a", fg="white",
        activebackground="#15803d", activeforeground="white",
        padx=12, pady=4, relief=tk.FLAT, cursor="hand2", state=tk.DISABLED
    )
    btn_salvar.pack(side=tk.LEFT, padx=(8, 0))

    btn_reset = tk.Button(
        frame_acoes, text="Reset Parâmetros",
        font=("Segoe UI", 9, "bold"), bg="#ea580c", fg="white",
        activebackground="#c2410c", activeforeground="white",
        padx=12, pady=4, relief=tk.FLAT, cursor="hand2"
    )
    btn_reset.pack(side=tk.LEFT, padx=(8, 0))

    btn_help = tk.Button(
        frame_acoes, text="Help",
        font=("Segoe UI", 9, "bold"), bg="#4b5563", fg="white",
        activebackground="#374151", activeforeground="white",
        padx=12, pady=4, relief=tk.FLAT, cursor="hand2"
    )
    btn_help.pack(side=tk.LEFT, padx=(8, 14))

    lbl_arquivo = tk.Label(
        frame_acoes, text="Nenhuma imagem carregada",
        font=("Segoe UI", 9), bg="#f3f4f6", fg="#374151", anchor="w"
    )
    lbl_arquivo.pack(side=tk.LEFT, fill=tk.X, expand=True)

    # ---------------- Barra de Aceleração por GPU ----------------
    frame_gpu = tk.Frame(root, padx=14, pady=5, bg="#e5e7eb")
    frame_gpu.pack(side=tk.TOP, fill=tk.X)

    chk_gpu = tk.Checkbutton(
        frame_gpu,
        text="Usar GPU",
        variable=var_usar_gpu,
        font=("Segoe UI", 9, "bold"),
        fg="#1d4ed8" if tem_gpu else "#6b7280",
        bg="#e5e7eb",
        activebackground="#e5e7eb",
        cursor="hand2" if tem_gpu else "arrow",
        state=tk.NORMAL if tem_gpu else tk.DISABLED,
    )
    chk_gpu.pack(side=tk.LEFT, padx=(0, 6))

    lbl_gpu = tk.Label(
        frame_gpu, text="GPU:", font=("Segoe UI", 9, "bold"),
        bg="#e5e7eb", fg="#111827" if tem_gpu else "#9ca3af"
    )
    lbl_gpu.pack(side=tk.LEFT, padx=(0, 4))

    combo_gpu = ttk.Combobox(
        frame_gpu,
        textvariable=var_gpu_selecionada,
        values=opcoes_gpu,
        width=40,
        state="readonly" if tem_gpu else "disabled",
    )
    combo_gpu.pack(side=tk.LEFT)

    tooltips_refs = [
        ToolTip(
            chk_gpu,
            "Usar GPU\n"
            "• Acelera os filtros de mediana, conversões HSV/LAB e morfologia usando a GPU selecionada."
        ),
        ToolTip(
            combo_gpu,
            "Selecionar GPU\n"
            "Escolha qual placa gráfica será usada no processamento da imagem."
        ),
    ]

    # ---------------- Controles (3 colunas x 2 linhas) ----------------
    frame_topo = tk.Frame(root, padx=10, pady=6)
    frame_topo.pack(side=tk.TOP, fill=tk.X)

    def obter_gpu_escolhida():
        if not tem_gpu or not var_usar_gpu.get():
            return None
        idx = combo_gpu.current()
        if 0 <= idx < len(gpus_disponiveis):
            return gpus_disponiveis[idx]
        return gpus_disponiveis[0]

    def atualizar_estado_gpu():
        if tem_gpu and var_usar_gpu.get():
            combo_gpu.config(state="readonly")
            lbl_gpu.config(fg="#111827")
        else:
            combo_gpu.config(state="disabled")
            lbl_gpu.config(fg="#9ca3af")

    def ler_parametros():
        p = {chave: vars_int[chave].get() for _, chave, _, _, _, _ in controles_config}
        p["usar_gpu"] = bool(tem_gpu and var_usar_gpu.get())
        p["gpu_info"] = obter_gpu_escolhida()
        return p

    def agendar_processamento(*_):
        atualizar_estado_gpu()
        with lock:
            img_atual = estado["img_original"]
            if img_atual is None:
                return
            p = ler_parametros()
            estado["job_id"] += 1
            jid = estado["job_id"]
            estado["solicitado"] = (jid, img_atual, p)
            iniciar_thread = not estado["processando"]
            estado["processando"] = True

        lbl_status.config(text="Processando", fg="#d97706")
        if iniciar_thread:
            threading.Thread(target=trabalhador, daemon=True).start()

    def trabalhador():
        while True:
            with lock:
                item = estado["solicitado"]
                if item is None:
                    estado["processando"] = False
                    return
                estado["solicitado"] = None

            jid, img_job, p_job = item
            try:
                t0 = time.perf_counter()
                r = processar(img_job, **p_job)
                pb = circuito_pb(r, p_job["area_min"])
                duracao_ms = (time.perf_counter() - t0) * 1000.0

                painel = np.hstack([
                    rotular_imagem(img_job, "Original"),
                    desenhar(img_job, r),
                    cv.cvtColor(pb, cv.COLOR_GRAY2BGR),
                ])

                disp_nome = (
                    f"GPU: {p_job['gpu_info']['nome']}"
                    if p_job["usar_gpu"] and p_job["gpu_info"]
                    else "CPU"
                )

                with lock:
                    estado["resultado_pronto"] = (
                        jid, painel, pb, p_job, duracao_ms, disp_nome
                    )
            except Exception as exc:
                with lock:
                    estado["erro"] = str(exc)

    def aplicar_texto(chave, minimo, maximo):
        try:
            val = int(vars_txt[chave].get().strip())
        except ValueError:
            vars_txt[chave].set(str(vars_int[chave].get()))
            return
        val = max(minimo, min(maximo, val))
        vars_int[chave].set(val)
        vars_txt[chave].set(str(val))
        agendar_processamento()

    for idx, (rotulo, chave, inicial, minimo, maximo, dica) in enumerate(controles_config):
        lin, col = divmod(idx, 3)
        celula = tk.Frame(frame_topo, padx=8, pady=2)
        celula.grid(row=lin, column=col, sticky="ew")
        frame_topo.columnconfigure(col, weight=1)

        lbl_nome = tk.Label(celula, text=f"{rotulo}:", width=8, anchor="w")
        lbl_nome.pack(side=tk.LEFT)

        v_int = tk.IntVar(value=inicial)
        v_txt = tk.StringVar(value=str(inicial))
        vars_int[chave] = v_int
        vars_txt[chave] = v_txt

        def ao_mover_slider(val_str, vt=v_txt):
            novo = int(float(val_str))
            vt.set(str(novo))
            agendar_processamento()

        slider = tk.Scale(
            celula, from_=minimo, to=maximo, orient=tk.HORIZONTAL,
            variable=v_int, showvalue=False, command=ao_mover_slider
        )
        slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 6))

        entry = tk.Entry(celula, textvariable=v_txt, width=6, justify="center")
        entry.pack(side=tk.LEFT)
        entry.bind("<Return>", lambda _, c=chave, mn=minimo, mx=maximo: aplicar_texto(c, mn, mx))
        entry.bind("<FocusOut>", lambda _, c=chave, mn=minimo, mx=maximo: aplicar_texto(c, mn, mx))

        tt_slider = ToolTip(slider, f"{rotulo}\n{dica}")
        tt_label = ToolTip(lbl_nome, f"{rotulo}\n{dica}")
        tooltips_refs.extend([tt_slider, tt_label])

        passo = 10 if chave == "area_min" else 1

        def ao_rodar_mouse(event, vi=v_int, vt=v_txt, mn=minimo, mx=maximo, st=passo,
                           t1=tt_slider, t2=tt_label):
            t1.esconder()
            t2.esconder()
            if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
                direcao = 1
            elif getattr(event, "num", None) == 5 or getattr(event, "delta", 0) < 0:
                direcao = -1
            else:
                return "break"

            novo = max(mn, min(mx, vi.get() + direcao * st))
            if novo != vi.get():
                vi.set(novo)
                vt.set(str(novo))
                agendar_processamento()
            return "break"

        for widget_scroll in (slider, entry):
            widget_scroll.bind("<MouseWheel>", ao_rodar_mouse)
            widget_scroll.bind("<Button-4>", ao_rodar_mouse)
            widget_scroll.bind("<Button-5>", ao_rodar_mouse)

    chk_gpu.config(command=agendar_processamento)
    combo_gpu.bind("<<ComboboxSelected>>", agendar_processamento)
    atualizar_estado_gpu()

    # ---------------- Barra de status ----------------
    frame_status = tk.Frame(root, padx=12, pady=3)
    frame_status.pack(side=tk.TOP, fill=tk.X)

    tk.Label(frame_status, text="Status:", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
    lbl_status = tk.Label(
        frame_status, text="Aguardando imagem",
        font=("Segoe UI", 9, "bold"), fg="#6b7280"
    )
    lbl_status.pack(side=tk.LEFT, padx=(4, 20))
    tk.Label(
        frame_status,
        text="Esquerda: Original | Centro: Contornos | Direita: Binarizada P&B  •  S = Salvar | ESC = Sair",
        fg="#555555"
    ).pack(side=tk.LEFT)

    # ---------------- Área de exibição da imagem ----------------
    lbl_img = tk.Label(
        root,
        text="Clique em 'Importar Imagem (PNG / JPG)' acima para selecionar a foto da placa",
        font=("Segoe UI", 11),
        bg="#1e1e1e",
        fg="#9ca3af"
    )
    lbl_img.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(2, 8))

    def renderizar_painel(*_):
        with lock:
            painel = estado["painel_bgr"]
        if painel is None:
            return
        w_disp = lbl_img.winfo_width()
        h_disp = lbl_img.winfo_height()
        if w_disp < 20 or h_disp < 20:
            w_disp, h_disp = 1420, 580

        h_img, w_img = painel.shape[:2]
        escala = min(w_disp / w_img, h_disp / h_img)
        novo_w = max(1, int(w_img * escala))
        novo_h = max(1, int(h_img * escala))

        interp = cv.INTER_AREA if escala < 1.0 else cv.INTER_LINEAR
        redim = cv.resize(painel, (novo_w, novo_h), interpolation=interp)
        ok, buf = cv.imencode(".ppm", redim)
        if ok:
            tk_img = tk.PhotoImage(data=buf.tobytes())
            lbl_img.config(image=tk_img, text="")
            lbl_img.image = tk_img

    def verificar_fila():
        atualizar_tela = False
        with lock:
            erro = estado["erro"]
            estado["erro"] = None

            res = estado["resultado_pronto"]
            if res is not None:
                jid, painel, pb, p_job, dur_ms, disp_nome = res
                estado["resultado_pronto"] = None
                if jid > estado["exibido_id"]:
                    estado["exibido_id"] = jid
                    estado["painel_bgr"] = painel
                    estado["pb"] = pb
                    estado["p_concluido"] = p_job
                    estado["tempo_ms"] = dur_ms
                    estado["dispositivo_usado"] = disp_nome
                    atualizar_tela = True

            em_proc = estado["processando"]
            tem_img = estado["img_original"] is not None
            concluido = (not em_proc) and (estado["solicitado"] is None) and (estado["exibido_id"] == estado["job_id"])
            t_ms = estado["tempo_ms"]
            d_nome = estado["dispositivo_usado"]

        if erro:
            lbl_status.config(text=f"Erro: {erro}", fg="#dc2626")
        elif atualizar_tela:
            renderizar_painel()
            btn_salvar.config(state=tk.NORMAL)

        if tem_img and concluido and not erro:
            if lbl_status.cget("text") == "Processando":
                lbl_status.config(text=f"Ok ({t_ms:.0f} ms | {d_nome})", fg="#15803d")

        root.after(40, verificar_fila)

    def reset_parametros():
        var_usar_gpu.set(tem_gpu)
        if tem_gpu:
            var_gpu_selecionada.set(opcoes_gpu[0])
        for _, chave, inicial, _, _, _ in controles_config:
            vars_int[chave].set(inicial)
            vars_txt[chave].set(str(inicial))
        agendar_processamento()

    def abrir_help():
        win = tk.Toplevel(root)
        win.title("Ajuda — O que faz cada parâmetro?")
        win.geometry("660x600")
        win.resizable(False, False)
        win.transient(root)

        texto_ajuda = (
            "Objetivo da ferramenta:\n"
            "Transformar a foto real da placa em uma imagem preto e branco limpa (estilo DeepPCB), "
            "onde PRETO = trilhas/solda e BRANCO = fundo da placa.\n\n"
            "• Usar GPU + Lista de GPU:\n"
            "  Quando ativado, transfere as conversões de espaço de cor (HSV/LAB), os filtros de mediana "
            "e as operações morfológicas para a GPU escolhida (via OpenCL / CUDA), mostrando o tempo em ms.\n\n"
            "1. LimiarS (Separação entre fundo e metal)\n"
            "Define o quanto uma região precisa ser colorida (saturada) para ser considerada "
            "o fundo da placa (verniz verde/azul) em vez de trilha metálica (0 = automático).\n\n"
            "2. SoldaB (Detecção do estanho da solda)\n"
            "Reconhece os pontos de solda (tom mais azulado/frio que o cobre, contornados em amarelo).\n\n"
            "3. SombraV (Sombras ao redor da solda)\n"
            "Inclui as pequenas sombras escuras ao redor da solda para evitar buracos.\n\n"
            "4. Mediana (Suavização de riscos e granulação)\n"
            "Apaga ranhuras, textura escovada e pequenos brilhos no cobre antes de separar fundo e trilha.\n\n"
            "5. Kernel (Pincel de limpeza de bordas)\n"
            "Remove pontinhos isolados e fecha microfuros. Mantenha o menor possível (ex.: 3 ou 5) "
            "para não fechar trilhas rompidas e esconder defeitos.\n\n"
            "6. AreaMin (Filtro de tamanho mínimo)\n"
            "Apaga manchas pretas soltas no fundo branco ou furinhos brancos dentro da trilha menores "
            "que essa quantidade de pixels."
        )

        frame_txt = tk.Frame(win, padx=16, pady=14)
        frame_txt.pack(fill=tk.BOTH, expand=True)

        txt = tk.Text(
            frame_txt, wrap=tk.WORD, font=("Segoe UI", 9.5),
            bg="#f9fafb", fg="#111827", relief=tk.FLAT, padx=10, pady=10
        )
        txt.insert("1.0", texto_ajuda)
        txt.config(state=tk.DISABLED)
        txt.pack(fill=tk.BOTH, expand=True)

        btn_fechar = tk.Button(
            win, text="Entendi", font=("Segoe UI", 9, "bold"),
            bg="#2563eb", fg="white", padx=18, pady=5, relief=tk.FLAT,
            cursor="hand2", command=win.destroy
        )
        btn_fechar.pack(pady=(0, 12))

    def carregar_arquivo(caminho):
        if not caminho:
            return
        try:
            nova_img = carregar(caminho)
        except Exception as exc:
            messagebox.showerror("Erro ao abrir imagem", str(exc))
            return

        with lock:
            estado["img_original"] = nova_img
            estado["caminho_entrada"] = caminho
            estado["painel_bgr"] = None
            estado["pb"] = None

        btn_salvar.config(state=tk.DISABLED)
        lbl_arquivo.config(text=caminho)
        agendar_processamento()

    def importar_imagem():
        caminho = filedialog.askopenfilename(
            title="Selecione a imagem da PCB",
            filetypes=[
                ("Imagens suportadas", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("PNG", "*.png"),
                ("JPEG", "*.jpg *.jpeg"),
                ("Todos os arquivos", "*.*"),
            ],
        )
        carregar_arquivo(caminho)

    def salvar_atual(*_):
        with lock:
            if estado["processando"] or estado["pb"] is None or estado["caminho_entrada"] is None:
                return
            pb_salvar = estado["pb"].copy()
            p_salvar = estado["p_concluido"].copy()
            caminho_orig = estado["caminho_entrada"]

        saida_pb = gerar_caminho_saida(caminho_orig, **p_salvar)
        try:
            salvar(saida_pb, pb_salvar)
        except Exception as exc:
            messagebox.showerror("Erro ao salvar", str(exc))
            return

        lbl_status.config(text=f"Ok — Salvo: {os.path.basename(saida_pb)}", fg="#15803d")
        print(f"\nSalvo em: {saida_pb}")
        print("# Parâmetros utilizados:")
        nomes = dict(limiar_s="LIMIAR_S", solda_b="LIMIAR_SOLDA_B", sombra_v="SOMBRA_V",
                     mediana="MEDIANA", kernel="KERNEL", area_min="AREA_MIN")
        for chave, var in nomes.items():
            print(f"{var} = {p_salvar[chave]}")

    def on_key(event):
        if event.keysym == "Escape":
            root.destroy()
        elif event.char in ("s", "S") and not isinstance(root.focus_get(), tk.Entry):
            salvar_atual()

    btn_importar.config(command=importar_imagem)
    btn_salvar.config(command=salvar_atual)
    btn_reset.config(command=reset_parametros)
    btn_help.config(command=abrir_help)
    lbl_img.bind("<Configure>", renderizar_painel)
    root.bind("<Key>", on_key)

    if caminho_inicial and os.path.isfile(caminho_inicial):
        root.after(100, lambda: carregar_arquivo(caminho_inicial))

    root.after(40, verificar_fila)
    root.mainloop()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    iniciar_interface(args[0] if args else None)