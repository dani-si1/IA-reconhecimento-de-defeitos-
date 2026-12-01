import os
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

# ---------------- Valores padrão dos parâmetros ----------------
FUROS_BRANCOS_PADRAO = 250
FUROS_PRETOS_PADRAO = 250
RAIO_CURVA_PADRAO = 8
FECHAR_FALHAS_PADRAO = 2
LIMPAR_REBARBAS_PADRAO = 2
ESPESSURA_PADRAO = 0
INVERTER_ENTRADA_PADRAO = False

ZOOM_MIN = 1.0
ZOOM_MAX = 20.0
ZOOM_FATOR = 1.25


def detectar_gpus():
    """Detecta as GPUs disponíveis no sistema (CUDA e/ou OpenCL)."""
    gpus = []
    nomes_vistos = set()

    if hasattr(cv2, "cuda"):
        try:
            qtd_cuda = cv2.cuda.getCudaEnabledDeviceCount()
            for idx in range(qtd_cuda):
                nome = f"CUDA GPU {idx}"
                if hasattr(cv2.cuda, "DeviceInfo"):
                    try:
                        nome = cv2.cuda.DeviceInfo(idx).name()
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
        tem_ocl = cv2.ocl.haveOpenCL()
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
                cv2.ocl.setUseOpenCL(True)
                dev_nome = cv2.ocl.Device.getDefault().name().strip() or "GPU OpenCL Padrão"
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
            cv2.ocl.setUseOpenCL(False)
        except Exception:
            pass
        return "cpu"

    backend = gpu_info.get("backend", "opencl")
    if backend == "cuda" and hasattr(cv2, "cuda"):
        try:
            cv2.cuda.setDevice(gpu_info["id"])
            return "cuda"
        except Exception:
            pass

    try:
        os.environ["OPENCV_OPENCL_DEVICE"] = gpu_info.get("ocl_spec", ":GPU:0")
        cv2.ocl.setUseOpenCL(True)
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
            wraplength=340,
        )
        lbl.pack()

    def esconder(self, _=None):
        self._cancelar()
        if self.janela is not None:
            self.janela.destroy()
            self.janela = None

    _esconder = esconder


def carregar_imagem(caminho):
    """Abre imagem mesmo com acentos/ç no caminho no Windows."""
    img = cv2.imdecode(np.fromfile(str(caminho), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Não foi possível abrir a imagem: {caminho}")
    return img


def salvar_imagem(caminho, imagem):
    """Salva imagem mesmo com acentos/ç no caminho no Windows."""
    ext = os.path.splitext(str(caminho))[1] or ".png"
    ok, buf = cv2.imencode(ext, imagem)
    if not ok:
        raise IOError(f"Não foi possível salvar a imagem: {caminho}")
    buf.tofile(str(caminho))


def preencher_regioes_pequenas(binaria, max_furos_brancos=250, max_furos_pretos=250):
    """
    Preenche componentes conexos isolados menores ou iguais aos limites definidos:
    - max_furos_brancos: apaga manchas brancas (255) dentro de regiões pretas (0).
    - max_furos_pretos: preenche furinhos pretos (0) dentro de regiões brancas (255).
    """
    saida = binaria.copy()

    if max_furos_brancos > 0:
        masc_branca = (saida == 255).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(masc_branca, connectivity=8)
        if num_labels > 1:
            areas = stats[:, cv2.CC_STAT_AREA]
            pequenos = np.where((np.arange(num_labels) > 0) & (areas <= max_furos_brancos))[0]
            if len(pequenos) > 0:
                saida[np.isin(labels, pequenos)] = 0

    if max_furos_pretos > 0:
        masc_preta = (saida == 0).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(masc_preta, connectivity=8)
        if num_labels > 1:
            areas = stats[:, cv2.CC_STAT_AREA]
            pequenos = np.where((np.arange(num_labels) > 0) & (areas <= max_furos_pretos))[0]
            if len(pequenos) > 0:
                saida[np.isin(labels, pequenos)] = 255

    return saida


def _executar_refinamento(
    img_bgr,
    furos_brancos=250,
    furos_pretos=250,
    raio_curva=8,
    fechar_falhas=2,
    limpar_rebarbas=2,
    espessura=0,
    inverter_entrada=False,
    usar_gpu=False,
):
    # 1. Converte para cinza e binariza estritamente (0 ou 255) para remover artefatos JPG
    cinza = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, bin_orig = cv2.threshold(cinza, 127, 255, cv2.THRESH_BINARY)
    if inverter_entrada:
        bin_orig = cv2.bitwise_not(bin_orig)

    atual = bin_orig.copy()

    # 2. Preenchimento inicial de furos antes de suavizar contornos
    if furos_brancos > 0 or furos_pretos > 0:
        atual = preencher_regioes_pequenas(
            atual,
            max_furos_brancos=furos_brancos,
            max_furos_pretos=furos_pretos,
        )

    # 3. Fechamento de falhas estreitas nas trilhas/anéis + novo preenchimento de cavidades fechadas
    if fechar_falhas > 0:
        k_close = 2 * fechar_falhas + 1
        elem_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
        if usar_gpu:
            atual = cv2.morphologyEx(cv2.UMat(atual), cv2.MORPH_CLOSE, elem_close).get()
        else:
            atual = cv2.morphologyEx(atual, cv2.MORPH_CLOSE, elem_close)

        if furos_brancos > 0 or furos_pretos > 0:
            atual = preencher_regioes_pequenas(
                atual,
                max_furos_brancos=furos_brancos,
                max_furos_pretos=furos_pretos,
            )

    # 4. Remoção de rebarbas/pontas salientes (abertura elíptica)
    if limpar_rebarbas > 0:
        k_open = 2 * limpar_rebarbas + 1
        elem_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
        if usar_gpu:
            atual = cv2.morphologyEx(cv2.UMat(atual), cv2.MORPH_OPEN, elem_open).get()
        else:
            atual = cv2.morphologyEx(atual, cv2.MORPH_OPEN, elem_open)

    # 5. Arredondamento das curvas das trilhas (fluxo de curvatura via suavização Gaussiana + limiar 127)
    if raio_curva > 0:
        sigma = float(raio_curva) * 0.65
        k_gauss = int(round(sigma * 6)) | 1
        k_gauss = max(3, k_gauss)
        if usar_gpu:
            u_blur = cv2.GaussianBlur(cv2.UMat(atual), (k_gauss, k_gauss), sigmaX=sigma, sigmaY=sigma)
            _, atual = cv2.threshold(u_blur.get(), 127, 255, cv2.THRESH_BINARY)
        else:
            blur = cv2.GaussianBlur(atual, (k_gauss, k_gauss), sigmaX=sigma, sigmaY=sigma)
            _, atual = cv2.threshold(blur, 127, 255, cv2.THRESH_BINARY)

    # 6. Ajuste fino de espessura das trilhas brancas
    if espessura != 0:
        k_esp = 2 * abs(espessura) + 1
        elem_esp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_esp, k_esp))
        op = cv2.MORPH_DILATE if espessura > 0 else cv2.MORPH_ERODE
        if usar_gpu:
            atual = cv2.morphologyEx(cv2.UMat(atual), op, elem_esp).get()
        else:
            atual = cv2.morphologyEx(atual, op, elem_esp)

    # 7. Limpeza final de eventuais micro-ilhas isoladas geradas pelo arredondamento
    if furos_brancos > 0 or furos_pretos > 0:
        atual = preencher_regioes_pequenas(
            atual,
            max_furos_brancos=furos_brancos,
            max_furos_pretos=furos_pretos,
        )

    # Mapa visual de diferenças (painel central):
    # - Azul (255, 140, 20): regiões preenchidas (era preto 0, virou branco 255)
    # - Vermelho (40, 40, 235): regiões/ruídos removidos (era branco 255, virou preto 0)
    diff_bgr = cv2.cvtColor(atual, cv2.COLOR_GRAY2BGR)
    adicionado_branco = (bin_orig == 0) & (atual == 255)
    removido_branco = (bin_orig == 255) & (atual == 0)
    diff_bgr[adicionado_branco] = (235, 130, 20)
    diff_bgr[removido_branco] = (45, 45, 230)

    entrada_bgr = cv2.cvtColor(bin_orig, cv2.COLOR_GRAY2BGR)
    refinada_bgr = cv2.cvtColor(atual, cv2.COLOR_GRAY2BGR)
    return entrada_bgr, diff_bgr, refinada_bgr


def processar_refinamento(
    img_bgr,
    furos_brancos=250,
    furos_pretos=250,
    raio_curva=8,
    fechar_falhas=2,
    limpar_rebarbas=2,
    espessura=0,
    inverter_entrada=False,
    usar_gpu=False,
    gpu_info=None,
):
    """Executa o pipeline com GPU selecionada e fallback automático para CPU."""
    configurar_gpu(usar_gpu, gpu_info)
    try:
        return _executar_refinamento(
            img_bgr,
            furos_brancos=furos_brancos,
            furos_pretos=furos_pretos,
            raio_curva=raio_curva,
            fechar_falhas=fechar_falhas,
            limpar_rebarbas=limpar_rebarbas,
            espessura=espessura,
            inverter_entrada=inverter_entrada,
            usar_gpu=usar_gpu,
        )
    except cv2.error:
        configurar_gpu(False, None)
        return _executar_refinamento(
            img_bgr,
            furos_brancos=furos_brancos,
            furos_pretos=furos_pretos,
            raio_curva=raio_curva,
            fechar_falhas=fechar_falhas,
            limpar_rebarbas=limpar_rebarbas,
            espessura=espessura,
            inverter_entrada=inverter_entrada,
            usar_gpu=False,
        )


def recortar_viewport_zoom(img, view_x0, view_y0, zoom):
    """Recorta a região ampliada (view_x0, view_y0, 1/zoom, 1/zoom) e reescala ao tamanho original."""
    if zoom <= 1.001:
        return img
    h, w = img.shape[:2]
    view_w = 1.0 / zoom
    view_h = 1.0 / zoom

    x0 = max(0, min(w - 1, int(round(view_x0 * w))))
    y0 = max(0, min(h - 1, int(round(view_y0 * h))))
    x1 = max(x0 + 1, min(w, int(round((view_x0 + view_w) * w))))
    y1 = max(y0 + 1, min(h, int(round((view_y0 + view_h) * h))))

    recorte = img[y0:y1, x0:x1]
    interp = cv2.INTER_NEAREST if zoom >= 3.0 else cv2.INTER_LINEAR
    return cv2.resize(recorte, (w, h), interpolation=interp)


def desenhar_minimapa_zoom(img_painel, img_referencia, view_x0, view_y0, zoom):
    """Desenha um minimapa discreto no canto inferior direito do primeiro painel durante o zoom."""
    if zoom <= 1.01:
        return img_painel
    saida = img_painel.copy()
    h, w = saida.shape[:2]
    mini_w = max(70, int(w * 0.18))
    mini_h = max(50, int(h * 0.18))
    if mini_w >= w // 2 or mini_h >= h // 2:
        return saida

    mini = cv2.resize(img_referencia, (mini_w, mini_h), interpolation=cv2.INTER_AREA)
    rx0 = int(round(view_x0 * mini_w))
    ry0 = int(round(view_y0 * mini_h))
    rx1 = max(rx0 + 2, min(mini_w - 1, int(round((view_x0 + 1.0 / zoom) * mini_w))))
    ry1 = max(ry0 + 2, min(mini_h - 1, int(round((view_y0 + 1.0 / zoom) * mini_h))))

    cv2.rectangle(mini, (rx0, ry0), (rx1, ry1), (0, 235, 255), 2)
    cv2.rectangle(mini, (0, 0), (mini_w - 1, mini_h - 1), (255, 255, 255), 1)

    margem = 10
    y_ini = h - mini_h - margem
    x_ini = w - mini_w - margem
    saida[y_ini:y_ini + mini_h, x_ini:x_ini + mini_w] = mini
    return saida


def rotular_imagem(img, texto):
    """Adiciona uma tarja discreta no canto superior esquerdo para identificar o painel."""
    saida = img.copy()
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
    cv2.rectangle(saida, (5, 5), (15 + tw, 15 + th), (0, 0, 0), -1)
    cv2.putText(saida, texto, (10, 10 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1,
                cv2.LINE_AA)
    return saida


def gerar_caminho_saida(
    imagem_path: Path,
    furos_brancos: int,
    furos_pretos: int,
    raio_curva: int,
) -> Path:
    """Gera o caminho no mesmo diretório com numeração incremental: <Nome>Ref<XX>FB<...>FP<...>R<...><ext>."""
    pasta = imagem_path.parent
    stem = imagem_path.stem
    ext = imagem_path.suffix or ".png"

    padrao = re.compile(rf"^{re.escape(stem)}Ref(\d+)", re.IGNORECASE)
    maior_indice = 0

    for arquivo in pasta.iterdir():
        if arquivo.is_file():
            m = padrao.match(arquivo.stem)
            if m:
                idx = int(m.group(1))
                if idx > maior_indice:
                    maior_indice = idx

    proximo_indice = maior_indice + 1
    nome_saida = f"{stem}Ref{proximo_indice:02d}FB{furos_brancos}FP{furos_pretos}R{raio_curva:02d}{ext}"
    return pasta / nome_saida


def iniciar_interface(caminho_inicial=None):
    root = tk.Tk()
    root.title("Refinamento de PCB Binarizada — Preenchimento de Furinhos e Arredondamento de Curvas")
    root.geometry("1500x820")
    root.minsize(1100, 600)

    gpus_disponiveis = detectar_gpus()
    tem_gpu = len(gpus_disponiveis) > 0
    opcoes_gpu = [g["rotulo"] for g in gpus_disponiveis] if tem_gpu else ["Nenhuma GPU detectada (CPU)"]

    controles_config = [
        (
            "Furos Brancos", "furos_brancos", FUROS_BRANCOS_PADRAO, 0, 10000, 25,
            "Limite de área (em pixels) para preencher manchas/furinhos BRANCOS isolados dentro de regiões pretas.\n"
            "• Aumente para eliminar pontos brancos dispersos no plano terra preto."
        ),
        (
            "Furos Pretos", "furos_pretos", FUROS_PRETOS_PADRAO, 0, 10000, 25,
            "Limite de área (em pixels) para preencher furinhos PRETOS isolados dentro das trilhas/soldas brancas.\n"
            "• Aumente para fechar buracos internos nas trilhas e ilhas de solda."
        ),
        (
            "Raio Curva", "raio_curva", RAIO_CURVA_PADRAO, 0, 40, 1,
            "Intensidade de arredondamento das curvas e cantos das trilhas.\n"
            "• 0 desativa; valores maiores suavizam cantos vivos e eliminam bordas serrilhadas."
        ),
        (
            "Fechar Falhas", "fechar_falhas", FECHAR_FALHAS_PADRAO, 0, 25, 1,
            "Raio do fechamento morfológico elíptico.\n"
            "• Une pequenas interrupções nas trilhas e fecha anéis de solda antes de preencher o miolo."
        ),
        (
            "Limpar Rebarbas", "limpar_rebarbas", LIMPAR_REBARBAS_PADRAO, 0, 20, 1,
            "Raio da abertura morfológica elíptica.\n"
            "• Remove pontas estreitas e espinhos que saem das bordas das trilhas."
        ),
        (
            "Espessura", "espessura", ESPESSURA_PADRAO, -15, 15, 1,
            "Ajuste fino da largura das trilhas brancas após o arredondamento.\n"
            "• Positivo (+): engrossa as trilhas brancas.\n"
            "• Negativo (-): afina as trilhas brancas."
        ),
    ]

    vars_int = {}
    vars_txt = {}
    widgets_por_chave = {}
    var_inverter = tk.BooleanVar(value=INVERTER_ENTRADA_PADRAO)
    var_mostrar_ref_foto = tk.BooleanVar(value=False)
    var_usar_gpu = tk.BooleanVar(value=tem_gpu)
    var_gpu_selecionada = tk.StringVar(value=opcoes_gpu[0])

    lock = threading.Lock()
    estado = {
        "img_original": None,
        "img_ref_foto": None,
        "caminho_entrada": None,
        "job_id": 0,
        "solicitado": None,
        "processando": False,
        "resultado_pronto": None,
        "exibido_id": 0,
        "entrada_bgr": None,
        "diff_bgr": None,
        "refinada_bgr": None,
        "painel_bgr": None,
        "p_concluido": None,
        "tempo_ms": 0.0,
        "dispositivo_usado": "CPU",
        "erro": None,
        # Estado de zoom e pan sincronizados
        "zoom": 1.0,
        "view_x0": 0.0,
        "view_y0": 0.0,
        "pan_inicio": None,
        "geom_render": None,
    }

    # ---------------- Barra superior de ações ----------------
    frame_acoes = tk.Frame(root, padx=10, pady=7, bg="#f3f4f6")
    frame_acoes.pack(side=tk.TOP, fill=tk.X)

    btn_importar = tk.Button(
        frame_acoes, text="Importar Binarizada (PNG / JPG)",
        font=("Segoe UI", 9, "bold"), bg="#2563eb", fg="white",
        activebackground="#1d4ed8", activeforeground="white",
        padx=12, pady=4, relief=tk.FLAT, cursor="hand2"
    )
    btn_importar.pack(side=tk.LEFT)

    btn_ref_foto = tk.Button(
        frame_acoes, text="Carregar Foto Ref. (Opcional)",
        font=("Segoe UI", 9, "bold"), bg="#7c3aed", fg="white",
        activebackground="#6d28d9", activeforeground="white",
        padx=11, pady=4, relief=tk.FLAT, cursor="hand2"
    )
    btn_ref_foto.pack(side=tk.LEFT, padx=(8, 0))

    btn_salvar = tk.Button(
        frame_acoes, text="Salvar Resultado (S)",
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

    btn_reset_zoom = tk.Button(
        frame_acoes, text="Reset Zoom (Z)",
        font=("Segoe UI", 9, "bold"), bg="#0284c7", fg="white",
        activebackground="#0369a1", activeforeground="white",
        padx=12, pady=4, relief=tk.FLAT, cursor="hand2", state=tk.DISABLED
    )
    btn_reset_zoom.pack(side=tk.LEFT, padx=(8, 0))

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

    # ---------------- Barra 2: Opções + GPU ----------------
    frame_checks = tk.Frame(root, padx=14, pady=5, bg="#e5e7eb")
    frame_checks.pack(side=tk.TOP, fill=tk.X)

    chk_inverter = tk.Checkbutton(
        frame_checks,
        text="Inverter polaridade (preto ↔ branco)",
        variable=var_inverter,
        font=("Segoe UI", 9, "bold"),
        bg="#e5e7eb",
        activebackground="#e5e7eb",
        cursor="hand2"
    )
    chk_inverter.pack(side=tk.LEFT, padx=(0, 16))

    chk_mostrar_ref = tk.Checkbutton(
        frame_checks,
        text="Mostrar foto original no painel central",
        variable=var_mostrar_ref_foto,
        font=("Segoe UI", 9, "bold"),
        fg="#6d28d9",
        bg="#e5e7eb",
        activebackground="#e5e7eb",
        cursor="hand2",
        state=tk.DISABLED,
    )
    chk_mostrar_ref.pack(side=tk.LEFT, padx=(0, 18))

    chk_gpu = tk.Checkbutton(
        frame_checks,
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
        frame_checks, text="GPU:", font=("Segoe UI", 9, "bold"),
        bg="#e5e7eb", fg="#111827" if tem_gpu else "#9ca3af"
    )
    lbl_gpu.pack(side=tk.LEFT, padx=(0, 4))

    combo_gpu = ttk.Combobox(
        frame_checks,
        textvariable=var_gpu_selecionada,
        values=opcoes_gpu,
        width=36,
        state="readonly" if tem_gpu else "disabled",
    )
    combo_gpu.pack(side=tk.LEFT)

    tooltips_refs = [
        ToolTip(
            btn_ref_foto,
            "Carregar Foto Original de Referência\n"
            "Permite carregar a foto original da placa (ex: dimmer.jpg) para comparar lado a lado no painel central."
        ),
        ToolTip(
            btn_reset_zoom,
            "Reset Zoom (Z ou 0)\n"
            "• Volta o zoom dos 3 painéis para 1.0x.\n"
            "• Use a roda do mouse sobre qualquer painel para ampliar e arraste para mover."
        ),
        ToolTip(
            chk_inverter,
            "Inverter polaridade\n"
            "• Inverte preto e branco caso suas trilhas estejam em preto e o fundo em branco."
        ),
        ToolTip(
            chk_mostrar_ref,
            "Alternar painel central\n"
            "• Marcado: exibe a foto original de referência carregada.\n"
            "• Desmarcado: exibe o mapa de alterações (Azul = preenchido, Vermelho = removido)."
        ),
    ]

    # ---------------- Sliders (3 colunas x 2 linhas) ----------------
    frame_topo = tk.Frame(root, padx=10, pady=6)
    frame_topo.pack(side=tk.TOP, fill=tk.X)

    def obter_gpu_escolhida():
        if not tem_gpu or not var_usar_gpu.get():
            return None
        idx = combo_gpu.current()
        if 0 <= idx < len(gpus_disponiveis):
            return gpus_disponiveis[idx]
        return gpus_disponiveis[0]

    def atualizar_ui_zoom():
        z = estado["zoom"]
        lbl_zoom.config(text=f"Zoom: {z:.1f}x")
        if z > 1.001:
            btn_reset_zoom.config(state=tk.NORMAL)
            lbl_img.config(cursor="fleur")
        else:
            btn_reset_zoom.config(state=tk.DISABLED)
            lbl_img.config(cursor="")

    def atualizar_estado_controles():
        if tem_gpu and var_usar_gpu.get():
            combo_gpu.config(state="readonly")
            lbl_gpu.config(fg="#111827")
        else:
            combo_gpu.config(state="disabled")
            lbl_gpu.config(fg="#9ca3af")

        if estado["img_ref_foto"] is not None:
            chk_mostrar_ref.config(state=tk.NORMAL)
        else:
            chk_mostrar_ref.config(state=tk.DISABLED)

    def ler_parametros():
        p = {chave: vars_int[chave].get() for _, chave, _, _, _, _, _ in controles_config}
        p["inverter_entrada"] = var_inverter.get()
        p["usar_gpu"] = bool(tem_gpu and var_usar_gpu.get())
        p["gpu_info"] = obter_gpu_escolhida()
        return p

    def montar_painel_completo(entrada_bgr, diff_bgr, refinada_bgr, ref_foto, mostrar_ref, p_job, zoom, view_x0, view_y0):
        h0, w0 = entrada_bgr.shape[:2]

        if mostrar_ref and ref_foto is not None:
            if ref_foto.shape[:2] != (h0, w0):
                centro_base = cv2.resize(ref_foto, (w0, h0), interpolation=cv2.INTER_AREA)
            else:
                centro_base = ref_foto
            centro_titulo = "Referencia Original"
        else:
            centro_base = diff_bgr
            centro_titulo = "Alteracoes (Azul=Preenchido | Vermelho=Removido)"

        ent_zoom = recortar_viewport_zoom(entrada_bgr, view_x0, view_y0, zoom)
        cen_zoom = recortar_viewport_zoom(centro_base, view_x0, view_y0, zoom)
        ref_zoom = recortar_viewport_zoom(refinada_bgr, view_x0, view_y0, zoom)

        ent_zoom = desenhar_minimapa_zoom(ent_zoom, entrada_bgr, view_x0, view_y0, zoom)

        zoom_sufixo = f" [{zoom:.1f}x]" if zoom > 1.01 else ""
        res_titulo = f"Refinada (FB={p_job['furos_brancos']} FP={p_job['furos_pretos']} Curva={p_job['raio_curva']})"
        return np.hstack([
            rotular_imagem(ent_zoom, f"Entrada Binarizada{zoom_sufixo}"),
            rotular_imagem(cen_zoom, f"{centro_titulo}{zoom_sufixo}"),
            rotular_imagem(ref_zoom, f"{res_titulo}{zoom_sufixo}"),
        ])

    def atualizar_preview_rapido():
        with lock:
            entrada_bgr = estado["entrada_bgr"]
            diff_bgr = estado["diff_bgr"]
            refinada_bgr = estado["refinada_bgr"]
            ref_foto = estado["img_ref_foto"]
            p_conc = estado["p_concluido"]
            zoom = estado["zoom"]
            vx0 = estado["view_x0"]
            vy0 = estado["view_y0"]

        if entrada_bgr is None or diff_bgr is None or refinada_bgr is None or p_conc is None:
            return
        painel = montar_painel_completo(
            entrada_bgr,
            diff_bgr,
            refinada_bgr,
            ref_foto,
            var_mostrar_ref_foto.get(),
            p_conc,
            zoom,
            vx0,
            vy0,
        )
        with lock:
            estado["painel_bgr"] = painel
        atualizar_ui_zoom()
        renderizar_painel()

    def agendar_processamento(*_):
        atualizar_estado_controles()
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
                entrada_bgr, diff_bgr, refinada_bgr = processar_refinamento(img_job, **p_job)
                duracao_ms = (time.perf_counter() - t0) * 1000.0

                disp_nome = (
                    f"GPU: {p_job['gpu_info']['nome']}"
                    if p_job["usar_gpu"] and p_job["gpu_info"]
                    else "CPU"
                )

                with lock:
                    estado["resultado_pronto"] = (
                        jid, entrada_bgr, diff_bgr, refinada_bgr, p_job, duracao_ms, disp_nome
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

    for idx, (rotulo, chave, inicial, minimo, maximo, passo_scroll, dica) in enumerate(controles_config):
        lin, col = divmod(idx, 3)
        celula = tk.Frame(frame_topo, padx=8, pady=2)
        celula.grid(row=lin, column=col, sticky="ew")
        frame_topo.columnconfigure(col, weight=1)

        lbl_nome = tk.Label(celula, text=f"{rotulo}:", width=13, anchor="w")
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

        widgets_por_chave[chave] = {"label": lbl_nome, "slider": slider, "entry": entry}

        tt_slider = ToolTip(slider, f"{rotulo}\n{dica}")
        tt_label = ToolTip(lbl_nome, f"{rotulo}\n{dica}")
        tooltips_refs.extend([tt_slider, tt_label])

        def ao_rodar_mouse(event, c=chave, vi=v_int, vt=v_txt, mn=minimo, mx=maximo, st=passo_scroll,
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

    # ---------------- Barra de status ----------------
    frame_status = tk.Frame(root, padx=12, pady=3)
    frame_status.pack(side=tk.TOP, fill=tk.X)

    tk.Label(frame_status, text="Status:", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
    lbl_status = tk.Label(
        frame_status, text="Aguardando imagem binarizada",
        font=("Segoe UI", 9, "bold"), fg="#6b7280"
    )
    lbl_status.pack(side=tk.LEFT, padx=(4, 14))

    lbl_zoom = tk.Label(
        frame_status, text="Zoom: 1.0x",
        font=("Segoe UI", 9, "bold"), fg="#0284c7"
    )
    lbl_zoom.pack(side=tk.LEFT, padx=(0, 14))

    tk.Label(
        frame_status,
        text="Scroll = Zoom Comparativo | Arrastar = Mover | Z = Reset Zoom | S = Salvar",
        fg="#555555"
    ).pack(side=tk.LEFT)

    # ---------------- Área de exibição das 3 imagens ----------------
    lbl_img = tk.Label(
        root,
        text="Clique em 'Importar Binarizada (PNG / JPG)' acima para selecionar a imagem",
        font=("Segoe UI", 11),
        bg="#1e1e1e",
        fg="#9ca3af"
    )
    lbl_img.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(2, 8))

    def mapear_evento_para_painel(event_x, event_y):
        geom = estado["geom_render"]
        if geom is None:
            return None, 0.0, 0.0
        offset_x, offset_y, escala, w0, h0 = geom
        px = (event_x - offset_x) / escala
        py = (event_y - offset_y) / escala

        if py < 0 or py >= h0 or px < 0:
            return None, 0.0, 0.0

        v = min(1.0, max(0.0, py / float(h0)))
        if px < w0:
            return 0, min(1.0, max(0.0, px / float(w0))), v
        if px < 2 * w0:
            return 1, min(1.0, max(0.0, (px - w0) / float(w0))), v
        if px < 3 * w0:
            return 2, min(1.0, max(0.0, (px - 2 * w0) / float(w0))), v
        return None, 0.0, 0.0

    def resetar_zoom(*_):
        if estado["img_original"] is None:
            return
        estado["zoom"] = 1.0
        estado["view_x0"] = 0.0
        estado["view_y0"] = 0.0
        estado["pan_inicio"] = None
        atualizar_preview_rapido()

    def ao_zoom_roda_imagem(event):
        if estado["img_original"] is None or estado["geom_render"] is None:
            return "break"

        if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
            fator = ZOOM_FATOR
        elif getattr(event, "num", None) == 5 or getattr(event, "delta", 0) < 0:
            fator = 1.0 / ZOOM_FATOR
        else:
            return "break"

        zoom_atual = estado["zoom"]
        novo_zoom = max(ZOOM_MIN, min(ZOOM_MAX, zoom_atual * fator))
        if abs(novo_zoom - 1.0) < 0.03:
            novo_zoom = 1.0
        if abs(novo_zoom - zoom_atual) < 1e-4:
            return "break"

        painel_idx, u, v = mapear_evento_para_painel(event.x, event.y)
        if painel_idx is None:
            u, v = 0.5, 0.5

        view_w_atual = 1.0 / zoom_atual
        view_h_atual = 1.0 / zoom_atual
        nx = estado["view_x0"] + u * view_w_atual
        ny = estado["view_y0"] + v * view_h_atual

        novo_view_w = 1.0 / novo_zoom
        novo_view_h = 1.0 / novo_zoom
        novo_x0 = max(0.0, min(1.0 - novo_view_w, nx - u * novo_view_w))
        novo_y0 = max(0.0, min(1.0 - novo_view_h, ny - v * novo_view_h))

        estado["zoom"] = novo_zoom
        estado["view_x0"] = novo_x0
        estado["view_y0"] = novo_y0
        atualizar_preview_rapido()
        return "break"

    def iniciar_pan(event):
        if estado["img_original"] is None or estado["geom_render"] is None or estado["zoom"] <= 1.001:
            return
        painel_idx, _, _ = mapear_evento_para_painel(event.x, event.y)
        if painel_idx is None:
            return
        _, _, escala, w0, h0 = estado["geom_render"]
        estado["pan_inicio"] = (
            event.x,
            event.y,
            estado["view_x0"],
            estado["view_y0"],
            max(1.0, w0 * escala),
            max(1.0, h0 * escala),
        )

    def mover_pan(event):
        pan = estado["pan_inicio"]
        if pan is None or estado["zoom"] <= 1.001:
            return
        sx, sy, svx0, svy0, pw_tela, ph_tela = pan
        view_w = 1.0 / estado["zoom"]
        view_h = 1.0 / estado["zoom"]

        dx = event.x - sx
        dy = event.y - sy
        novo_x0 = max(0.0, min(1.0 - view_w, svx0 - (dx / pw_tela) * view_w))
        novo_y0 = max(0.0, min(1.0 - view_h, svy0 - (dy / ph_tela) * view_h))

        if abs(novo_x0 - estado["view_x0"]) > 1e-5 or abs(novo_y0 - estado["view_y0"]) > 1e-5:
            estado["view_x0"] = novo_x0
            estado["view_y0"] = novo_y0
            atualizar_preview_rapido()

    def encerrar_pan(_):
        estado["pan_inicio"] = None

    def renderizar_painel(*_):
        with lock:
            painel = estado["painel_bgr"]
            entrada_bgr = estado["entrada_bgr"]
        if painel is None or entrada_bgr is None:
            return

        w_disp = lbl_img.winfo_width()
        h_disp = lbl_img.winfo_height()
        if w_disp < 20 or h_disp < 20:
            w_disp, h_disp = 1460, 580

        h_img, w_img = painel.shape[:2]
        escala = min(w_disp / w_img, h_disp / h_img)
        novo_w = max(1, int(w_img * escala))
        novo_h = max(1, int(h_img * escala))

        offset_x = (w_disp - novo_w) // 2
        offset_y = (h_disp - novo_h) // 2
        h0, w0 = entrada_bgr.shape[:2]
        estado["geom_render"] = (offset_x, offset_y, escala, w0, h0)

        interp = cv2.INTER_AREA if escala < 1.0 else cv2.INTER_LINEAR
        redim = cv2.resize(painel, (novo_w, novo_h), interpolation=interp)
        ok, buf = cv2.imencode(".ppm", redim)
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
                jid, entrada_bgr, diff_bgr, refinada_bgr, p_job, dur_ms, disp_nome = res
                estado["resultado_pronto"] = None
                if jid > estado["exibido_id"]:
                    estado["exibido_id"] = jid
                    estado["entrada_bgr"] = entrada_bgr
                    estado["diff_bgr"] = diff_bgr
                    estado["refinada_bgr"] = refinada_bgr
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
            atualizar_preview_rapido()
            btn_salvar.config(state=tk.NORMAL)

        if tem_img and concluido and not erro:
            if lbl_status.cget("text") == "Processando":
                lbl_status.config(text=f"Ok ({t_ms:.0f} ms | {d_nome})", fg="#15803d")

        root.after(40, verificar_fila)

    def reset_parametros():
        var_inverter.set(INVERTER_ENTRADA_PADRAO)
        var_usar_gpu.set(tem_gpu)
        if tem_gpu:
            var_gpu_selecionada.set(opcoes_gpu[0])
        for _, chave, inicial, _, _, _, _ in controles_config:
            vars_int[chave].set(inicial)
            vars_txt[chave].set(str(inicial))
        agendar_processamento()

    def abrir_help():
        win = tk.Toplevel(root)
        win.title("Ajuda — Refinamento de PCB Binarizada")
        win.geometry("700x600")
        win.resizable(False, False)
        win.transient(root)

        texto_ajuda = (
            "1. Objetivo da Ferramenta:\n"
            "• Recebe uma imagem binarizada (preto e branco) e corrige furinhos internos e "
            "bordas serrilhadas para aproximá-la da geometria limpa da placa original.\n\n"
            "2. Preenchimento de Regiões (Furinhos):\n"
            "• Furos Brancos: preenche de preto qualquer mancha branca isolada com área <= N pixels "
            "(ideal para limpar pontos brancos espalhados no plano terra preto).\n"
            "• Furos Pretos: preenche de branco qualquer furinho preto isolado com área <= N pixels "
            "(ideal para fechar buracos dentro das trilhas e ilhas de solda).\n"
            "• Fechar Falhas: une pequenas quebras nas trilhas e fecha anéis de solda antes do preenchimento.\n\n"
            "3. Arredondamento de Curvas:\n"
            "• Raio Curva: suaviza cantos e serrilhados das trilhas, arredondando as curvas.\n"
            "• Limpar Rebarbas: elimina pontas finas e irregularidades salientes.\n"
            "• Espessura: engrossa (+) ou afina (-) as trilhas brancas após o arredondamento.\n\n"
            "4. Painel Central e Zoom:\n"
            "• Por padrão, o painel central mostra em AZUL o que foi preenchido e em VERMELHO o que foi removido.\n"
            "• Você pode carregar a foto original da placa em 'Carregar Foto Ref.' para comparar diretamente.\n"
            "• Use a roda do mouse para dar zoom sincronizado (1x a 20x) e arraste para navegar."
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
            nova_img = carregar_imagem(caminho)
        except Exception as exc:
            messagebox.showerror("Erro ao abrir imagem", str(exc))
            return

        with lock:
            estado["img_original"] = nova_img
            estado["caminho_entrada"] = Path(caminho)
            estado["painel_bgr"] = None
            estado["entrada_bgr"] = None
            estado["diff_bgr"] = None
            estado["refinada_bgr"] = None
            estado["zoom"] = 1.0
            estado["view_x0"] = 0.0
            estado["view_y0"] = 0.0
            estado["pan_inicio"] = None

        atualizar_ui_zoom()
        btn_salvar.config(state=tk.DISABLED)
        lbl_arquivo.config(text=str(caminho))
        agendar_processamento()

    def importar_imagem():
        caminho = filedialog.askopenfilename(
            title="Selecione a imagem binarizada da PCB",
            filetypes=[
                ("Imagens suportadas", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("PNG", "*.png"),
                ("JPEG", "*.jpg *.jpeg"),
                ("Todos os arquivos", "*.*"),
            ],
        )
        carregar_arquivo(caminho)

    def carregar_foto_referencia():
        caminho = filedialog.askopenfilename(
            title="Selecione a foto original de referência (ex: dimmer.jpg)",
            filetypes=[
                ("Imagens suportadas", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("Todos os arquivos", "*.*"),
            ],
        )
        if not caminho:
            return
        try:
            ref_img = carregar_imagem(caminho)
        except Exception as exc:
            messagebox.showerror("Erro ao abrir referência", str(exc))
            return

        with lock:
            estado["img_ref_foto"] = ref_img
        var_mostrar_ref_foto.set(True)
        atualizar_estado_controles()
        atualizar_preview_rapido()

    def salvar_atual(*_):
        with lock:
            if estado["processando"] or estado["refinada_bgr"] is None or estado["caminho_entrada"] is None:
                return
            img_salvar = estado["refinada_bgr"].copy()
            p_salvar = estado["p_concluido"].copy()
            caminho_orig = estado["caminho_entrada"]

        saida_path = gerar_caminho_saida(
            caminho_orig,
            furos_brancos=p_salvar["furos_brancos"],
            furos_pretos=p_salvar["furos_pretos"],
            raio_curva=p_salvar["raio_curva"],
        )
        try:
            salvar_imagem(saida_path, img_salvar)
        except Exception as exc:
            messagebox.showerror("Erro ao salvar", str(exc))
            return

        lbl_status.config(text=f"Ok — Salvo: {saida_path.name}", fg="#15803d")
        print(f"Imagem refinada salva em: {saida_path}")

    def on_key(event):
        if event.keysym == "Escape":
            root.destroy()
        elif event.char in ("z", "Z", "0") and not isinstance(root.focus_get(), tk.Entry):
            resetar_zoom()
        elif event.char in ("s", "S") and not isinstance(root.focus_get(), tk.Entry):
            salvar_atual()

    chk_inverter.config(command=agendar_processamento)
    chk_mostrar_ref.config(command=atualizar_preview_rapido)
    chk_gpu.config(command=agendar_processamento)
    combo_gpu.bind("<<ComboboxSelected>>", agendar_processamento)

    btn_importar.config(command=importar_imagem)
    btn_ref_foto.config(command=carregar_foto_referencia)
    btn_salvar.config(command=salvar_atual)
    btn_reset.config(command=reset_parametros)
    btn_reset_zoom.config(command=resetar_zoom)
    btn_help.config(command=abrir_help)

    lbl_img.bind("<ButtonPress-1>", iniciar_pan)
    lbl_img.bind("<B1-Motion>", mover_pan)
    lbl_img.bind("<ButtonRelease-1>", encerrar_pan)
    lbl_img.bind("<ButtonPress-2>", iniciar_pan)
    lbl_img.bind("<B2-Motion>", mover_pan)
    lbl_img.bind("<ButtonRelease-2>", encerrar_pan)
    lbl_img.bind("<MouseWheel>", ao_zoom_roda_imagem)
    lbl_img.bind("<Button-4>", ao_zoom_roda_imagem)
    lbl_img.bind("<Button-5>", ao_zoom_roda_imagem)
    lbl_img.bind("<Configure>", renderizar_painel)
    root.bind("<Key>", on_key)

    atualizar_estado_controles()

    if caminho_inicial and os.path.isfile(caminho_inicial):
        root.after(100, lambda: carregar_arquivo(caminho_inicial))

    root.after(40, verificar_fila)
    root.mainloop()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    iniciar_interface(args[0] if args else None)