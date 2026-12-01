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
USAR_FILTRAGEM_ORIGINAL_PADRAO = True
BYPASS_GAUSS_PADRAO = False
RECORTAR_PLACA_PADRAO = True
EVITAR_INVERSAO_PADRAO = False
KERNEL_GAUSS_PADRAO = 5
RAIO_ESPACIAL_PADRAO = 15
RAIO_COR_PADRAO = 35
BLOCO_ADAPT_PADRAO = 0
C_ADAPT_PADRAO = -3
AREA_MINIMA_PADRAO = 40

ZOOM_MIN = 1.0
ZOOM_MAX = 20.0
ZOOM_FATOR = 1.25

CLASSES_COR = {
    "placa": {
        "nome": "Placa",
        "cor_bgr": (60, 220, 60),     # Verde vivo para marcador no OpenCV
        "cor_hex": "#15803d",
    },
    "trilha": {
        "nome": "Trilha",
        "cor_bgr": (0, 140, 255),     # Laranja/cobre para marcador no OpenCV
        "cor_hex": "#b45309",
    },
    "solda": {
        "nome": "Solda",
        "cor_bgr": (255, 200, 0),     # Ciano para marcador no OpenCV
        "cor_hex": "#0369a1",
    },
}


def detectar_gpus():
    """Detecta as GPUs disponíveis no sistema (CUDA e/ou OpenCL)."""
    gpus = []
    nomes_vistos = set()

    # 1. Verifica suporte nativo OpenCV CUDA (caso compilado com CUDA)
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

    # 2. Verifica suporte OpenCL (funciona nativamente no opencv-python padrão)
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
            wraplength=330,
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


def extrair_amostra_lab(img_bgr, x, y, raio=3):
    """
    Extrai a mediana em CIE LAB numa janela (2*raio+1)x(2*raio+1) ao redor de (x, y),
    descartando pixels de reflexo especular estourado (L > 245) quando possível.
    """
    h, w = img_bgr.shape[:2]
    x0 = max(0, x - raio)
    y0 = max(0, y - raio)
    x1 = min(w, x + raio + 1)
    y1 = min(h, y + raio + 1)

    recorte_bgr = img_bgr[y0:y1, x0:x1]
    recorte_lab = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3)

    sem_reflexo = recorte_lab[recorte_lab[:, 0] <= 245]
    base_lab = sem_reflexo if len(sem_reflexo) >= 3 else recorte_lab
    mediana_lab = np.median(base_lab, axis=0).astype(np.float32)

    mediana_bgr = tuple(int(v) for v in np.median(recorte_bgr.reshape(-1, 3), axis=0))
    return mediana_lab, mediana_bgr


def ordenar_pontos(pts):
    """Ordena os 4 cantos: topo-esquerda, topo-direita, base-direita, base-esquerda."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def recortar_placa(img_bgr, usar_gpu=False):
    """Localiza o contorno da placa (verde FR-4 ou marrom fenolite) e corrige perspectiva."""
    h, w = img_bgr.shape[:2]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))

    if usar_gpu:
        u_bgr = cv2.UMat(img_bgr)
        u_hsv = cv2.cvtColor(u_bgr, cv2.COLOR_BGR2HSV)
        u_fen = cv2.inRange(u_hsv, np.array([5, 35, 30]), np.array([35, 255, 255]))
        u_vrd = cv2.inRange(u_hsv, np.array([35, 35, 25]), np.array([95, 255, 255]))
        u_masc = cv2.bitwise_or(u_fen, u_vrd)
        u_masc = cv2.morphologyEx(u_masc, cv2.MORPH_CLOSE, kernel)
        u_masc = cv2.morphologyEx(u_masc, cv2.MORPH_OPEN, kernel)
        mascara = u_masc.get()
    else:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        mask_fenolite = cv2.inRange(hsv, np.array([5, 35, 30]), np.array([35, 255, 255]))
        mask_verde = cv2.inRange(hsv, np.array([35, 35, 25]), np.array([95, 255, 255]))
        mascara = cv2.bitwise_or(mask_fenolite, mask_verde)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, kernel)

    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return img_bgr

    maior = max(contornos, key=cv2.contourArea)
    area_ratio = cv2.contourArea(maior) / float(w * h)
    if area_ratio < 0.15 or area_ratio > 0.85:
        return img_bgr

    peri = cv2.arcLength(maior, True)
    approx = cv2.approxPolyDP(maior, 0.03 * peri, True)
    if len(approx) == 4:
        pts = approx.reshape(4, 2).astype("float32")
    else:
        box = cv2.boxPoints(cv2.minAreaRect(maior))
        pts = np.array(box, dtype="float32")

    rect = ordenar_pontos(pts)
    (tl, tr, br, bl) = rect
    largura = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    altura = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if largura < 10 or altura < 10:
        return img_bgr

    dst = np.array([
        [0, 0],
        [largura - 1, 0],
        [largura - 1, altura - 1],
        [0, altura - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    if usar_gpu:
        recortada = cv2.warpPerspective(u_bgr, M, (largura, altura)).get()
    else:
        recortada = cv2.warpPerspective(img_bgr, M, (largura, altura))
    mh, mw = int(altura * 0.02), int(largura * 0.02)
    return recortada[mh:altura - mh, mw:largura - mw]


def achatar_grafico(img_bgr, raio_espacial=15, raio_cor=35, usar_gpu=False):
    """Bilateral + Mean Shift (com aceleração GPU via OpenCL/UMat quando ativo)."""
    if usar_gpu:
        u_img = cv2.UMat(img_bgr)
        u_suave = cv2.bilateralFilter(u_img, d=9, sigmaColor=50, sigmaSpace=50)
        h, w = img_bgr.shape[:2]

        # pyrMeanShiftFiltering não possui kernel OpenCL nativo; reduzimos em GPU antes
        # e reescalamos + refinamos com bilateral na GPU para ganho real de velocidade.
        if max(h, w) > 720:
            u_reduz = cv2.resize(u_suave, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            sp_reduz = max(1, raio_espacial // 2)
            ms_reduz = cv2.pyrMeanShiftFiltering(u_reduz.get(), sp=sp_reduz, sr=raio_cor, maxLevel=1)
            u_up = cv2.resize(cv2.UMat(ms_reduz), (w, h), interpolation=cv2.INTER_LINEAR)
            u_final = cv2.bilateralFilter(u_up, d=7, sigmaColor=40, sigmaSpace=40)
            return u_final.get()

        return cv2.pyrMeanShiftFiltering(u_suave.get(), sp=raio_espacial, sr=raio_cor, maxLevel=1)

    suave = cv2.bilateralFilter(img_bgr, d=9, sigmaColor=50, sigmaSpace=50)
    grafica = cv2.pyrMeanShiftFiltering(suave, sp=raio_espacial, sr=raio_cor, maxLevel=1)
    return grafica


def remover_ilhas_pequenas(binaria, area_minima=40):
    """Apaga manchas isoladas (pretas ou brancas) menores que area_minima pixels."""
    limpa = binaria.copy()
    for valor_alvo in (0, 255):
        mascara = (limpa == valor_alvo).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mascara, connectivity=8)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] < area_minima:
                limpa[labels == i] = 255 - valor_alvo
    return limpa


def _distancia_minima_prototipos(lab_img_f32, prototipos):
    """Calcula a menor distância ponderada em CIE LAB de cada pixel até uma lista de protótipos."""
    if not prototipos:
        return None
    # Peso 0.55 no canal L reduz sensibilidade a sombras mantendo contraste entre metal e verniz
    pesos = np.array([0.55, 1.0, 1.0], dtype=np.float32)
    dist_min = None
    for proto in prototipos:
        diff = (lab_img_f32 - proto) * pesos
        d = np.sqrt(np.sum(diff * diff, axis=2))
        dist_min = d if dist_min is None else np.minimum(dist_min, d)
    return dist_min


def _processar_por_pontos_cor(
    img_base,
    amostras_lab,
    bypass_gauss=False,
    kernel_gauss=5,
    c_adapt=-3,
    area_minima=40,
    evitar_inversao=False,
    usar_gpu=False,
):
    """
    Classifica cada pixel por proximidade cromática em CIE LAB aos pontos amostrados
    de Placa (fundo -> branco), Trilha (metal -> preto) e Solda (metal -> preto).
    """
    k = kernel_gauss if kernel_gauss % 2 == 1 else kernel_gauss + 1
    if usar_gpu:
        u_img = cv2.UMat(img_base)
        if bypass_gauss and k > 1:
            u_suave = cv2.GaussianBlur(u_img, (k, k), 0)
        else:
            u_suave = cv2.bilateralFilter(u_img, d=7, sigmaColor=35, sigmaSpace=35)
        lab_u8 = cv2.cvtColor(u_suave, cv2.COLOR_BGR2LAB).get()
    else:
        if bypass_gauss and k > 1:
            suave = cv2.GaussianBlur(img_base, (k, k), 0)
        else:
            suave = cv2.bilateralFilter(img_base, d=7, sigmaColor=35, sigmaSpace=35)
        lab_u8 = cv2.cvtColor(suave, cv2.COLOR_BGR2LAB)

    lab_f32 = lab_u8.astype(np.float32)

    d_placa = _distancia_minima_prototipos(lab_f32, amostras_lab.get("placa", []))
    d_trilha = _distancia_minima_prototipos(lab_f32, amostras_lab.get("trilha", []))
    d_solda = _distancia_minima_prototipos(lab_f32, amostras_lab.get("solda", []))

    inf_arr = np.full(lab_f32.shape[:2], np.inf, dtype=np.float32)
    d_placa_eff = d_placa if d_placa is not None else inf_arr
    d_trilha_eff = d_trilha if d_trilha is not None else inf_arr
    d_solda_eff = d_solda if d_solda is not None else inf_arr

    # Menor distância para qualquer material metálico (Trilha ou Solda)
    d_metal = np.minimum(d_trilha_eff, d_solda_eff)

    # Ajuste fino pelo slider C: valores negativos favorecem metal (trilhas mais grossas)
    vies = float(c_adapt) * 1.5
    eh_metal = (d_metal + vies) < d_placa_eff

    # Binarizada final (DeepPCB): 0 = trilhas + solda (preto), 255 = placa (branco)
    if evitar_inversao:
        binaria = np.where(eh_metal, 255, 0).astype(np.uint8)
    else:
        binaria = np.where(eh_metal, 0, 255).astype(np.uint8)

    kernel_morf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if usar_gpu:
        binaria = cv2.morphologyEx(cv2.UMat(binaria), cv2.MORPH_CLOSE, kernel_morf, iterations=1).get()
    else:
        binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel_morf, iterations=1)

    if area_minima > 0:
        binaria = remover_ilhas_pequenas(binaria, area_minima=area_minima)

    # Painel central: mapa visual colorido das 3 classes segmentadas
    mapa_classes = np.full(img_base.shape, (245, 245, 245), dtype=np.uint8)  # Placa = branco suave
    eh_solda_dominante = eh_metal & (d_solda_eff < d_trilha_eff)
    eh_trilha_dominante = eh_metal & (~eh_solda_dominante)
    mapa_classes[eh_trilha_dominante] = (35, 95, 195)   # Trilha em tom cobre/âmbar
    mapa_classes[eh_solda_dominante] = (205, 135, 20)   # Solda em tom azul/ciano

    binaria_bgr = cv2.cvtColor(binaria, cv2.COLOR_GRAY2BGR)
    return mapa_classes, binaria_bgr


def _executar_pipeline(
    img_bgr,
    usar_filtragem_original=True,
    amostras_lab=None,
    bypass_gauss=False,
    recortar=True,
    evitar_inversao=False,
    kernel_gauss=5,
    raio_espacial=15,
    raio_cor=35,
    bloco_adapt=0,
    c_adapt=-3,
    area_minima=40,
    usar_gpu=False,
):
    # Passo 1: Recorte opcional
    img_base = recortar_placa(img_bgr, usar_gpu=usar_gpu) if recortar else img_bgr
    h, w = img_base.shape[:2]

    # Modo por Pontos de Cor (quando checkbox "Usar filtragem original" está desmarcado)
    if not usar_filtragem_original and amostras_lab:
        tem_placa = len(amostras_lab.get("placa", [])) > 0
        tem_metal = (len(amostras_lab.get("trilha", [])) + len(amostras_lab.get("solda", []))) > 0
        if tem_placa and tem_metal:
            return _processar_por_pontos_cor(
                img_base,
                amostras_lab=amostras_lab,
                bypass_gauss=bypass_gauss,
                kernel_gauss=kernel_gauss,
                c_adapt=c_adapt,
                area_minima=area_minima,
                evitar_inversao=evitar_inversao,
                usar_gpu=usar_gpu,
            )

    # Passo 2 (Filtragem original): Bypass Gaussiano OU Bilateral + Mean Shift
    if bypass_gauss:
        k = kernel_gauss if kernel_gauss % 2 == 1 else kernel_gauss + 1
        if k > 1:
            if usar_gpu:
                filtrada = cv2.GaussianBlur(cv2.UMat(img_base), (k, k), 0).get()
            else:
                filtrada = cv2.GaussianBlur(img_base, (k, k), 0)
        else:
            filtrada = img_base
    else:
        filtrada = achatar_grafico(
            img_base,
            raio_espacial=raio_espacial,
            raio_cor=raio_cor,
            usar_gpu=usar_gpu,
        )

    canal_g = filtrada[:, :, 1]

    # Saída intermediária ("apenas-gráfica"): canal verde filtrado (invertido ou preservado)
    if evitar_inversao:
        cinza_graf = canal_g
    elif usar_gpu:
        cinza_graf = cv2.bitwise_not(cv2.UMat(canal_g)).get()
    else:
        cinza_graf = cv2.bitwise_not(canal_g)
    grafica_bgr = cv2.cvtColor(cinza_graf, cv2.COLOR_GRAY2BGR)

    # Passo 3: Binarização adaptativa (100% preto e branco)
    if bloco_adapt <= 0:
        b = max(51, int(min(h, w) * 0.18))
        if b % 2 == 0:
            b += 1
    else:
        b = bloco_adapt if bloco_adapt % 2 == 1 else bloco_adapt + 1

    # Quando evitar_inversao está ativo em imagens já binarizadas (trilhas pretas=0, fundo branco=255),
    # mantemos o mesmo significado de C (valores negativos engrossam o preto) invertendo o sinal de C.
    c_efetivo = -c_adapt if evitar_inversao else c_adapt

    binaria = cv2.adaptiveThreshold(
        canal_g,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        b,
        c_efetivo
    )

    # Passo 4: Inversão opcional e limpeza de ruídos
    kernel_morf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if usar_gpu:
        u_bin = cv2.UMat(binaria) if evitar_inversao else cv2.bitwise_not(cv2.UMat(binaria))
        u_bin = cv2.morphologyEx(u_bin, cv2.MORPH_CLOSE, kernel_morf, iterations=1)
        binaria = u_bin.get()
    else:
        if not evitar_inversao:
            binaria = cv2.bitwise_not(binaria)
        binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel_morf, iterations=1)

    if area_minima > 0:
        binaria = remover_ilhas_pequenas(binaria, area_minima=area_minima)

    binaria_bgr = cv2.cvtColor(binaria, cv2.COLOR_GRAY2BGR)
    return grafica_bgr, binaria_bgr


def processar_pcb_completo(
    img_bgr,
    usar_filtragem_original=True,
    amostras_lab=None,
    bypass_gauss=False,
    recortar=True,
    evitar_inversao=False,
    kernel_gauss=5,
    raio_espacial=15,
    raio_cor=35,
    bloco_adapt=0,
    c_adapt=-3,
    area_minima=40,
    usar_gpu=False,
    gpu_info=None,
):
    """Executa o pipeline usando a GPU selecionada, com fallback automático para CPU."""
    configurar_gpu(usar_gpu, gpu_info)
    try:
        return _executar_pipeline(
            img_bgr,
            usar_filtragem_original=usar_filtragem_original,
            amostras_lab=amostras_lab,
            bypass_gauss=bypass_gauss,
            recortar=recortar,
            evitar_inversao=evitar_inversao,
            kernel_gauss=kernel_gauss,
            raio_espacial=raio_espacial,
            raio_cor=raio_cor,
            bloco_adapt=bloco_adapt,
            c_adapt=c_adapt,
            area_minima=area_minima,
            usar_gpu=usar_gpu,
        )
    except cv2.error:
        configurar_gpu(False, None)
        return _executar_pipeline(
            img_bgr,
            usar_filtragem_original=usar_filtragem_original,
            amostras_lab=amostras_lab,
            bypass_gauss=bypass_gauss,
            recortar=recortar,
            evitar_inversao=evitar_inversao,
            kernel_gauss=kernel_gauss,
            raio_espacial=raio_espacial,
            raio_cor=raio_cor,
            bloco_adapt=bloco_adapt,
            c_adapt=c_adapt,
            area_minima=area_minima,
            usar_gpu=False,
        )


def desenhar_marcadores_pontos(img_bgr, pontos_por_classe):
    """Desenha os pontos amostrados sobre a cópia de exibição da imagem original."""
    saida = img_bgr.copy()
    raio = max(5, int(min(img_bgr.shape[:2]) * 0.008))
    for chave, info in CLASSES_COR.items():
        cor = info["cor_bgr"]
        for (px, py) in pontos_por_classe.get(chave, []):
            cv2.circle(saida, (px, py), raio + 2, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(saida, (px, py), raio, cor, -1, cv2.LINE_AA)
            cv2.circle(saida, (px, py), raio + 2, (255, 255, 255), 1, cv2.LINE_AA)
    return saida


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
    """Desenha um minimapa discreto no canto inferior direito do painel Original durante o zoom."""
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
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(saida, (5, 5), (15 + tw, 15 + th), (0, 0, 0), -1)
    cv2.putText(saida, texto, (10, 10 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                cv2.LINE_AA)
    return saida


def gerar_caminho_saida(
    imagem_path: Path,
    usar_filtragem_original: bool,
    bypass_gauss: bool,
    gauss: int,
    sp: int,
    sr: int,
    c: int,
) -> Path:
    """
    Gera o caminho no mesmo diretório com numeração incremental:
    - Por pontos de cor: <NomeOriginal>Norm<XX>CORC<XXX><ext>
    - Com Bypass Gaussiano: <NomeOriginal>Norm<XX>G<XX>C<XXX><ext>
    - Sem Bypass Gaussiano: <NomeOriginal>Norm<XX>SP<XX>SR<XX>C<XXX><ext>
    """
    pasta = imagem_path.parent
    stem = imagem_path.stem
    ext = imagem_path.suffix or ".png"

    padrao = re.compile(rf"^{re.escape(stem)}Norm(\d+)", re.IGNORECASE)
    maior_indice = 0

    for arquivo in pasta.iterdir():
        if arquivo.is_file():
            m = padrao.match(arquivo.stem)
            if m:
                idx = int(m.group(1))
                if idx > maior_indice:
                    maior_indice = idx

    proximo_indice = maior_indice + 1
    c_str = f"{c:03d}" if c >= 0 else f"-{abs(c):02d}"

    if not usar_filtragem_original:
        filtro_tag = "COR"
    elif bypass_gauss:
        k = gauss if gauss % 2 == 1 else gauss + 1
        filtro_tag = f"G{k:02d}"
    else:
        filtro_tag = f"SP{sp:02d}SR{sr:02d}"

    nome_saida = f"{stem}Norm{proximo_indice:02d}{filtro_tag}C{c_str}{ext}"
    return pasta / nome_saida


def iniciar_interface(caminho_inicial=None):
    root = tk.Tk()
    root.title("Normalização de PCB (Bilateral/MeanShift & Bypass Gaussiano + Pontos + Zoom + GPU)")
    root.geometry("1500x840")
    root.minsize(1100, 620)

    gpus_disponiveis = detectar_gpus()
    tem_gpu = len(gpus_disponiveis) > 0
    opcoes_gpu = [g["rotulo"] for g in gpus_disponiveis] if tem_gpu else ["Nenhuma GPU detectada (CPU)"]

    controles_config = [
        (
            "Gauss", "kernel_gauss", KERNEL_GAUSS_PADRAO, 1, 31,
            "Tamanho do filtro Gaussiano (NxN).\n"
            "• Na filtragem original: substitui Bilateral + Mean Shift.\n"
            "• Na seleção por pontos: aplica suavização prévia leve se 'Bypass Gaussiano' estiver marcado."
        ),
        (
            "SP (Espacial)", "raio_espacial", RAIO_ESPACIAL_PADRAO, 1, 50,
            "Raio espacial do Mean Shift (ativo na filtragem original sem Bypass Gaussiano).\n"
            "• Define a distância física dos pixels misturados para uniformizar regiões."
        ),
        (
            "SR (Cor)", "raio_cor", RAIO_COR_PADRAO, 1, 100,
            "Raio de cor do Mean Shift (ativo na filtragem original sem Bypass Gaussiano).\n"
            "• Valores maiores aglutinam variações de brilho/reflexo em manchas mais homogêneas."
        ),
        (
            "Bloco", "bloco_adapt", BLOCO_ADAPT_PADRAO, 0, 255,
            "Tamanho da vizinhança usada na binarização adaptativa (filtragem original).\n"
            "• 0 = calcula automaticamente (~18% da menor dimensão da placa)."
        ),
        (
            "C (Limiar)", "c_adapt", C_ADAPT_PADRAO, -30, 30,
            "Ajuste fino do limiar (funciona nos dois modos!).\n"
            "• Valores mais negativos deixam as trilhas pretas mais grossas.\n"
            "• Valores positivos afinam as trilhas e limpam mais o fundo."
        ),
        (
            "AreaMin", "area_minima", AREA_MINIMA_PADRAO, 0, 1000,
            "Apaga ilhas isoladas (pretas ou brancas) menores que essa área em pixels.\n"
            "• 0 desativa a limpeza de manchas."
        ),
    ]

    vars_int = {}
    vars_txt = {}
    widgets_por_chave = {}
    var_usar_orig = tk.BooleanVar(value=USAR_FILTRAGEM_ORIGINAL_PADRAO)
    var_bypass_gauss = tk.BooleanVar(value=BYPASS_GAUSS_PADRAO)
    var_recortar = tk.BooleanVar(value=RECORTAR_PLACA_PADRAO)
    var_evitar_inversao = tk.BooleanVar(value=EVITAR_INVERSAO_PADRAO)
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
        "grafica_bgr": None,
        "binaria_bgr": None,
        "graf_disp_bgr": None,
        "bin_disp_bgr": None,
        "painel_bgr": None,
        "p_concluido": None,
        "tempo_ms": 0.0,
        "dispositivo_usado": "CPU",
        "erro": None,
        # Estado da seleção interativa de pontos
        "classe_ativa": None,  # "placa", "trilha", "solda" ou None
        "pontos": {"placa": [], "trilha": [], "solda": []},
        "amostras_lab": {"placa": [], "trilha": [], "solda": []},
        # Estado de zoom e pan sincronizados
        "zoom": 1.0,
        "view_x0": 0.0,
        "view_y0": 0.0,
        "pan_inicio": None,
        "geom_render": None,   # (offset_x, offset_y, escala, w_orig, h_orig, w1_disp)
    }

    # ---------------- Barra superior de ações ----------------
    frame_acoes = tk.Frame(root, padx=10, pady=7, bg="#f3f4f6")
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

    # ---------------- Barra 2: Seleção de Pontos de Cor (Placa / Trilha / Solda) ----------------
    frame_cores = tk.Frame(root, padx=14, pady=5, bg="#dbeafe")
    frame_cores.pack(side=tk.TOP, fill=tk.X)

    chk_orig = tk.Checkbutton(
        frame_cores,
        text="Usar filtragem original (sem seleção de pontos)",
        variable=var_usar_orig,
        font=("Segoe UI", 9, "bold"),
        bg="#dbeafe",
        activebackground="#dbeafe",
        cursor="hand2"
    )
    chk_orig.pack(side=tk.LEFT, padx=(0, 14))

    botoes_classe = {}
    for idx_c, (chave_c, info_c) in enumerate(CLASSES_COR.items(), start=1):
        btn_c = tk.Button(
            frame_cores,
            text=f"{idx_c}. {info_c['nome']} (0)",
            font=("Segoe UI", 9, "bold"),
            bg=info_c["cor_hex"],
            fg="white",
            activebackground="#1f2937",
            activeforeground="white",
            padx=10,
            pady=3,
            relief=tk.RAISED,
            bd=2,
            cursor="hand2",
        )
        btn_c.pack(side=tk.LEFT, padx=(0, 6))
        botoes_classe[chave_c] = btn_c

    btn_finalizar = tk.Button(
        frame_cores,
        text="Finalizar Seleção (Enter)",
        font=("Segoe UI", 9, "bold"),
        bg="#111827",
        fg="white",
        activebackground="#374151",
        activeforeground="white",
        padx=10,
        pady=3,
        relief=tk.FLAT,
        cursor="hand2",
        state=tk.DISABLED,
    )
    btn_finalizar.pack(side=tk.LEFT, padx=(6, 6))

    btn_limpar_pts = tk.Button(
        frame_cores,
        text="Limpar Pontos",
        font=("Segoe UI", 9),
        bg="#e5e7eb",
        fg="#111827",
        activebackground="#d1d5db",
        padx=9,
        pady=3,
        relief=tk.FLAT,
        cursor="hand2",
    )
    btn_limpar_pts.pack(side=tk.LEFT)

    # ---------------- Barra 3: Checkboxes + Seleção de GPU ----------------
    frame_checks = tk.Frame(root, padx=14, pady=5, bg="#e5e7eb")
    frame_checks.pack(side=tk.TOP, fill=tk.X)

    chk_gauss = tk.Checkbutton(
        frame_checks,
        text="Bypass Gaussiano",
        variable=var_bypass_gauss,
        font=("Segoe UI", 9, "bold"),
        bg="#e5e7eb",
        activebackground="#e5e7eb",
        cursor="hand2"
    )
    chk_gauss.pack(side=tk.LEFT, padx=(0, 14))

    chk_recorte = tk.Checkbutton(
        frame_checks,
        text="Recorte automático da placa",
        variable=var_recortar,
        font=("Segoe UI", 9, "bold"),
        bg="#e5e7eb",
        activebackground="#e5e7eb",
        cursor="hand2"
    )
    chk_recorte.pack(side=tk.LEFT, padx=(0, 14))

    chk_evitar_inv = tk.Checkbutton(
        frame_checks,
        text="Evitar inversão (imagem já binarizada)",
        variable=var_evitar_inversao,
        font=("Segoe UI", 9, "bold"),
        fg="#9a3412",
        bg="#e5e7eb",
        activebackground="#e5e7eb",
        cursor="hand2"
    )
    chk_evitar_inv.pack(side=tk.LEFT, padx=(0, 18))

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
            btn_reset_zoom,
            "Reset Zoom (Z ou 0)\n"
            "• Volta o zoom dos 3 painéis para 1.0x (visão completa da placa).\n"
            "• Dica: use a roda do mouse sobre qualquer imagem para ampliar e arraste para mover."
        ),
        ToolTip(
            chk_orig,
            "Usar filtragem original\n"
            "• Marcado: usa os filtros originais (Bilateral + Mean Shift ou Gaussiano) sem depender de cliques.\n"
            "• Desmarcado: classifica os pixels pelas amostras de cor clicadas (Placa, Trilha e Solda)."
        ),
        ToolTip(
            botoes_classe["placa"],
            "Amostrar Placa (Substrato)\n"
            "Clique aqui e depois clique em vários pontos limpos do verniz da placa (verde/marrom/azul). "
            "Aperte ENTER quando terminar."
        ),
        ToolTip(
            botoes_classe["trilha"],
            "Amostrar Trilha (Cobre)\n"
            "Clique aqui e depois clique em vários pontos das trilhas (evite reflexo branco estourado). "
            "Aperte ENTER quando terminar."
        ),
        ToolTip(
            botoes_classe["solda"],
            "Amostrar Solda (Estanho)\n"
            "Clique aqui e depois clique em vários pontos de solda (estanho prateado). "
            "Aperte ENTER quando terminar."
        ),
        ToolTip(
            chk_gauss,
            "Bypass Gaussiano\n"
            "• Marcado: usa apenas um filtro Gaussiano simples (muito mais rápido).\n"
            "• Desmarcado: usa Bilateral + Mean Shift (uniformiza melhor reflexos)."
        ),
        ToolTip(
            chk_recorte,
            "Recorte automático da placa\n"
            "• Marcado: localiza as bordas da placa verde/fenolite e alinha a perspectiva.\n"
            "• Desmarcado: processa a foto inteira sem recortar."
        ),
        ToolTip(
            chk_evitar_inv,
            "Evitar inversão (imagem já binarizada)\n"
            "• Marcado: não inverte preto e branco — ideal quando você importa uma imagem já binarizada "
            "e quer apenas suavizar bordas ou remover ruídos com AreaMin."
        ),
        ToolTip(
            chk_gpu,
            "Usar GPU\n"
            "• Acelera os filtros, conversões de cor e morfologia usando a GPU selecionada ao lado (OpenCL / CUDA)."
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

    def atualizar_ui_zoom():
        z = estado["zoom"]
        lbl_zoom.config(text=f"Zoom: {z:.1f}x")
        if z > 1.001:
            btn_reset_zoom.config(state=tk.NORMAL)
        else:
            btn_reset_zoom.config(state=tk.DISABLED)

        if estado["classe_ativa"] is not None:
            lbl_img.config(cursor="tcross")
        elif z > 1.001:
            lbl_img.config(cursor="fleur")
        else:
            lbl_img.config(cursor="")

    def atualizar_botoes_cores():
        classe_ativa = estado["classe_ativa"]
        for idx_c, (chave_c, info_c) in enumerate(CLASSES_COR.items(), start=1):
            qtd = len(estado["pontos"][chave_c])
            eh_ativa = (classe_ativa == chave_c)
            prefixo = "▶ " if eh_ativa else ""
            botoes_classe[chave_c].config(
                text=f"{prefixo}{idx_c}. {info_c['nome']} ({qtd})",
                relief=tk.SUNKEN if eh_ativa else tk.RAISED,
            )

        if classe_ativa is not None:
            btn_finalizar.config(state=tk.NORMAL, bg="#dc2626")
        else:
            btn_finalizar.config(state=tk.DISABLED, bg="#111827")
        atualizar_ui_zoom()

    def atualizar_estado_controles():
        """Habilita Gauss ou SP/SR e atualiza estado do seletor de GPU e modo de pontos."""
        usar_orig = var_usar_orig.get()
        usar_gauss = var_bypass_gauss.get()

        for chave in ("kernel_gauss", "raio_espacial", "raio_cor", "bloco_adapt"):
            if usar_orig:
                if chave == "kernel_gauss":
                    ativo = usar_gauss
                elif chave in ("raio_espacial", "raio_cor"):
                    ativo = not usar_gauss
                else:
                    ativo = True
            else:
                ativo = (chave == "kernel_gauss" and usar_gauss)

            st = tk.NORMAL if ativo else tk.DISABLED
            cor_lbl = "#111827" if ativo else "#9ca3af"
            w_dict = widgets_por_chave[chave]
            w_dict["label"].config(fg=cor_lbl)
            w_dict["slider"].config(state=st)
            w_dict["entry"].config(state=st)

        if tem_gpu and var_usar_gpu.get():
            combo_gpu.config(state="readonly")
            lbl_gpu.config(fg="#111827")
        else:
            combo_gpu.config(state="disabled")
            lbl_gpu.config(fg="#9ca3af")

        atualizar_botoes_cores()

    def ler_parametros():
        p = {chave: vars_int[chave].get() for _, chave, _, _, _, _ in controles_config}
        p["usar_filtragem_original"] = var_usar_orig.get()
        p["amostras_lab"] = {
            k: [arr.copy() for arr in v]
            for k, v in estado["amostras_lab"].items()
        }
        p["bypass_gauss"] = var_bypass_gauss.get()
        p["recortar"] = var_recortar.get()
        p["evitar_inversao"] = var_evitar_inversao.get()
        p["usar_gpu"] = bool(tem_gpu and var_usar_gpu.get())
        p["gpu_info"] = obter_gpu_escolhida()
        return p

    def montar_painel_completo(img_orig, graf_disp, bin_disp, p_job, pontos_snapshot, zoom, view_x0, view_y0):
        orig_marcada = desenhar_marcadores_pontos(img_orig, pontos_snapshot)

        orig_zoom = recortar_viewport_zoom(orig_marcada, view_x0, view_y0, zoom)
        graf_zoom = recortar_viewport_zoom(graf_disp, view_x0, view_y0, zoom)
        bin_zoom = recortar_viewport_zoom(bin_disp, view_x0, view_y0, zoom)

        orig_zoom = desenhar_minimapa_zoom(orig_zoom, orig_marcada, view_x0, view_y0, zoom)

        if not p_job["usar_filtragem_original"]:
            am = p_job["amostras_lab"]
            tem_p = len(am.get("placa", [])) > 0
            tem_m = (len(am.get("trilha", [])) + len(am.get("solda", []))) > 0
            if tem_p and tem_m:
                centro_titulo = (
                    f"Pontos LAB (P:{len(am['placa'])} T:{len(am['trilha'])} S:{len(am['solda'])})"
                )
            else:
                centro_titulo = "Aguardando amostras de Placa + Trilha/Solda"
        elif p_job["bypass_gauss"]:
            centro_titulo = f"Apenas-Grafica (Gauss {p_job['kernel_gauss']})"
        else:
            centro_titulo = f"Apenas-Grafica (MeanShift SP={p_job['raio_espacial']} SR={p_job['raio_cor']})"

        inv_sufixo = " [Sem Inv]" if p_job.get("evitar_inversao") else ""
        zoom_sufixo = f" [{zoom:.1f}x]" if zoom > 1.01 else ""
        return np.hstack([
            rotular_imagem(orig_zoom, f"Original{zoom_sufixo}"),
            rotular_imagem(graf_zoom, f"{centro_titulo}{inv_sufixo}{zoom_sufixo}"),
            rotular_imagem(bin_zoom, f"Binarizada (C={p_job['c_adapt']}){inv_sufixo}{zoom_sufixo}"),
        ])

    def atualizar_preview_rapido():
        """Reconstrói o painel imediatamente (zoom, pan ou pontos) sem reprocessar os filtros."""
        with lock:
            img_orig = estado["img_original"]
            graf_disp = estado["graf_disp_bgr"]
            bin_disp = estado["bin_disp_bgr"]
            p_conc = estado["p_concluido"]
            pts_snap = {k: list(v) for k, v in estado["pontos"].items()}
            zoom = estado["zoom"]
            vx0 = estado["view_x0"]
            vy0 = estado["view_y0"]

        if img_orig is None or graf_disp is None or bin_disp is None or p_conc is None:
            return
        painel = montar_painel_completo(img_orig, graf_disp, bin_disp, p_conc, pts_snap, zoom, vx0, vy0)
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
                grafica_bgr, binaria_bgr = processar_pcb_completo(img_job, **p_job)
                duracao_ms = (time.perf_counter() - t0) * 1000.0

                h0 = img_job.shape[0]
                h1, w1 = grafica_bgr.shape[:2]
                if h1 != h0 and h1 > 0:
                    novo_w1 = max(1, int(w1 * (h0 / h1)))
                    graf_disp = cv2.resize(grafica_bgr, (novo_w1, h0), interpolation=cv2.INTER_AREA)
                    bin_disp = cv2.resize(binaria_bgr, (novo_w1, h0), interpolation=cv2.INTER_AREA)
                else:
                    graf_disp = grafica_bgr
                    bin_disp = binaria_bgr

                disp_nome = (
                    f"GPU: {p_job['gpu_info']['nome']}"
                    if p_job["usar_gpu"] and p_job["gpu_info"]
                    else "CPU"
                )

                with lock:
                    estado["resultado_pronto"] = (
                        jid, grafica_bgr, binaria_bgr, graf_disp, bin_disp, p_job, duracao_ms, disp_nome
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

        lbl_nome = tk.Label(celula, text=f"{rotulo}:", width=11, anchor="w")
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

        passo = 10 if chave == "area_minima" else 1

        def ao_rodar_mouse(event, c=chave, vi=v_int, vt=v_txt, mn=minimo, mx=maximo, st=passo,
                           t1=tt_slider, t2=tt_label):
            if str(widgets_por_chave[c]["slider"].cget("state")) == "disabled":
                return "break"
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
        frame_status, text="Aguardando imagem",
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
        text="Scroll = Zoom Comparativo | Arrastar = Mover | Z = Reset Zoom | Enter = Finalizar Pontos | S = Salvar",
        fg="#555555"
    ).pack(side=tk.LEFT)

    # ---------------- Área de exibição das 3 imagens ----------------
    lbl_img = tk.Label(
        root,
        text="Clique em 'Importar Imagem (PNG / JPG)' acima para selecionar a foto da placa",
        font=("Segoe UI", 11),
        bg="#1e1e1e",
        fg="#9ca3af"
    )
    lbl_img.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(2, 8))

    def mapear_evento_para_painel(event_x, event_y):
        """
        Retorna (indice_painel, u_viewport, v_viewport) onde:
        - indice_painel: 0 (Original), 1 (Gráfica/Negativa), 2 (Binarizada) ou None se fora
        - u_viewport, v_viewport: posição normalizada [0, 1] dentro da área visível do painel
        """
        geom = estado["geom_render"]
        if geom is None:
            return None, 0.0, 0.0
        offset_x, offset_y, escala, w0, h0, w1_disp = geom
        px = (event_x - offset_x) / escala
        py = (event_y - offset_y) / escala

        if py < 0 or py >= h0 or px < 0:
            return None, 0.0, 0.0

        v = min(1.0, max(0.0, py / float(h0)))
        if px < w0:
            return 0, min(1.0, max(0.0, px / float(w0))), v
        if px < w0 + w1_disp:
            return 1, min(1.0, max(0.0, (px - w0) / float(w1_disp))), v
        if px < w0 + 2 * w1_disp:
            return 2, min(1.0, max(0.0, (px - w0 - w1_disp) / float(w1_disp))), v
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
        _, _, escala, w0, h0, w1_disp = estado["geom_render"]
        largura_painel_tela = (w0 if painel_idx == 0 else w1_disp) * escala
        altura_painel_tela = h0 * escala
        estado["pan_inicio"] = (
            event.x,
            event.y,
            estado["view_x0"],
            estado["view_y0"],
            max(1.0, largura_painel_tela),
            max(1.0, altura_painel_tela),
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

    def iniciar_selecao_classe(chave_classe):
        if estado["img_original"] is None:
            messagebox.showinfo("Aviso", "Importe uma imagem antes de selecionar os pontos de cor.")
            return
        root.focus_set()
        estado["classe_ativa"] = chave_classe
        var_usar_orig.set(False)
        atualizar_estado_controles()
        nome_c = CLASSES_COR[chave_classe]["nome"]
        lbl_status.config(
            text=f"Selecionando [{nome_c.upper()}]: clique em vários pontos à esquerda e aperte ENTER (Botão direito desfaz)",
            fg="#1d4ed8",
        )

    def finalizar_selecao_pontos(*_):
        if estado["classe_ativa"] is None:
            return
        estado["classe_ativa"] = None
        atualizar_estado_controles()

        n_p = len(estado["pontos"]["placa"])
        n_t = len(estado["pontos"]["trilha"])
        n_s = len(estado["pontos"]["solda"])
        if n_p == 0 or (n_t + n_s) == 0:
            lbl_status.config(
                text=f"Amostras: Placa={n_p}, Trilha={n_t}, Solda={n_s} (selecione ao menos Placa e Trilha ou Solda)",
                fg="#d97706",
            )
            atualizar_preview_rapido()
            return

        agendar_processamento()

    def limpar_pontos_cor():
        estado["classe_ativa"] = None
        estado["pontos"] = {"placa": [], "trilha": [], "solda": []}
        estado["amostras_lab"] = {"placa": [], "trilha": [], "solda": []}
        atualizar_estado_controles()
        atualizar_preview_rapido()
        if not var_usar_orig.get():
            agendar_processamento()
        lbl_status.config(text="Pontos de cor removidos", fg="#6b7280")

    def ao_pressionar_botao_esquerdo(event):
        root.focus_set()
        classe_ativa = estado["classe_ativa"]
        if classe_ativa is None:
            iniciar_pan(event)
            return

        if estado["img_original"] is None or estado["geom_render"] is None:
            return

        painel_idx, u, v = mapear_evento_para_painel(event.x, event.y)
        if painel_idx != 0:
            lbl_status.config(
                text="Clique sobre a imagem ORIGINAL (painel da esquerda) e aperte ENTER para finalizar",
                fg="#dc2626",
            )
            return

        _, _, _, w_orig, h_orig, _ = estado["geom_render"]
        zoom = estado["zoom"]
        nx = estado["view_x0"] + u * (1.0 / zoom)
        ny = estado["view_y0"] + v * (1.0 / zoom)

        ix = min(w_orig - 1, max(0, int(nx * w_orig)))
        iy = min(h_orig - 1, max(0, int(ny * h_orig)))
        mediana_lab, _ = extrair_amostra_lab(estado["img_original"], ix, iy, raio=3)

        estado["pontos"][classe_ativa].append((ix, iy))
        estado["amostras_lab"][classe_ativa].append(mediana_lab)
        atualizar_botoes_cores()
        atualizar_preview_rapido()

        nome_c = CLASSES_COR[classe_ativa]["nome"]
        qtd = len(estado["pontos"][classe_ativa])
        lbl_status.config(
            text=f"[{nome_c}] {qtd} ponto(s) marcado(s) — continue clicando ou aperte ENTER para finalizar",
            fg="#1d4ed8",
        )

    def ao_arrastar_botao_esquerdo(event):
        if estado["classe_ativa"] is None:
            mover_pan(event)

    def ao_clicar_direito_imagem(event):
        classe_ativa = estado["classe_ativa"]
        if classe_ativa is None:
            return
        if estado["pontos"][classe_ativa]:
            estado["pontos"][classe_ativa].pop()
            estado["amostras_lab"][classe_ativa].pop()
            atualizar_botoes_cores()
            atualizar_preview_rapido()
            nome_c = CLASSES_COR[classe_ativa]["nome"]
            qtd = len(estado["pontos"][classe_ativa])
            lbl_status.config(
                text=f"[{nome_c}] último ponto desfeito ({qtd} restante(s)) — aperte ENTER para finalizar",
                fg="#1d4ed8",
            )

    def renderizar_painel(*_):
        with lock:
            painel = estado["painel_bgr"]
            img_orig = estado["img_original"]
            graf_disp = estado["graf_disp_bgr"]
        if painel is None or img_orig is None:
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
        h0, w0 = img_orig.shape[:2]
        w1_disp = graf_disp.shape[1] if graf_disp is not None else w0
        estado["geom_render"] = (offset_x, offset_y, escala, w0, h0, w1_disp)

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
                jid, grafica_bgr, binaria_bgr, graf_disp, bin_disp, p_job, dur_ms, disp_nome = res
                estado["resultado_pronto"] = None
                if jid > estado["exibido_id"]:
                    estado["exibido_id"] = jid
                    estado["grafica_bgr"] = grafica_bgr
                    estado["binaria_bgr"] = binaria_bgr
                    estado["graf_disp_bgr"] = graf_disp
                    estado["bin_disp_bgr"] = bin_disp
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

        if tem_img and concluido and not erro and estado["classe_ativa"] is None:
            if lbl_status.cget("text") == "Processando":
                lbl_status.config(text=f"Ok ({t_ms:.0f} ms | {d_nome})", fg="#15803d")

        root.after(40, verificar_fila)

    def reset_parametros():
        estado["classe_ativa"] = None
        var_usar_orig.set(USAR_FILTRAGEM_ORIGINAL_PADRAO)
        var_bypass_gauss.set(BYPASS_GAUSS_PADRAO)
        var_recortar.set(RECORTAR_PLACA_PADRAO)
        var_evitar_inversao.set(EVITAR_INVERSAO_PADRAO)
        var_usar_gpu.set(tem_gpu)
        if tem_gpu:
            var_gpu_selecionada.set(opcoes_gpu[0])
        for _, chave, inicial, _, _, _ in controles_config:
            vars_int[chave].set(inicial)
            vars_txt[chave].set(str(inicial))
        agendar_processamento()

    def abrir_help():
        win = tk.Toplevel(root)
        win.title("Ajuda — Zoom Comparativo, Seleção de Cores e Parâmetros")
        win.geometry("720x740")
        win.resizable(False, False)
        win.transient(root)

        texto_ajuda = (
            "1. Zoom e Pan Comparativos (Sincronizados nos 3 painéis):\n"
            "• Roda do mouse (Scroll) sobre qualquer uma das 3 imagens amplia ou reduz (1.0x a 20.0x) "
            "na mesma região da Original, Negativa/Gráfica e Binarizada simultaneamente.\n"
            "• Clique e arraste (botão esquerdo ou botão do meio) para deslocar a região ampliada.\n"
            "• Clique em 'Reset Zoom (Z)' ou aperte Z / 0 para voltar à visão completa (1.0x).\n\n"
            "2. Seleção de Pontos de Cor (Placa / Trilha / Solda):\n"
            "• Clique em '1. Placa', '2. Trilha' ou '3. Solda' e clique em vários locais correspondentes "
            "na imagem ORIGINAL (à esquerda) — funciona normalmente mesmo com zoom ativo.\n"
            "• Cada clique lê uma vizinhança 7x7 em CIE LAB ignorando reflexos brancos estourados.\n"
            "• Aperte ENTER (ou 'Finalizar Seleção') para concluir os cliques daquela classe.\n"
            "• Botão direito do mouse desfaz o último ponto marcado na classe ativa.\n\n"
            "3. Evitar inversão (imagem já binarizada):\n"
            "• Marque esta opção quando abrir uma imagem que já está em preto e branco (trilhas pretas e "
            "fundo branco) e desejar apenas suavizar bordas (Gauss) e apagar ruídos (AreaMin) sem inverter as cores.\n\n"
            "4. Checkbox 'Usar filtragem original (sem seleção de pontos)':\n"
            "• Quando marcado, ignora os pontos clicados e usa a filtragem automática original "
            "(Bilateral + Mean Shift ou Bypass Gaussiano + binarização adaptativa).\n"
            "• Desmarque para voltar a usar os pontos de cor amostrados.\n\n"
            "5. Parâmetros Numéricos e GPU:\n"
            "• Gauss: tamanho do kernel Gaussiano.\n"
            "• SP / SR: raios espacial e de cor do Mean Shift (filtragem original).\n"
            "• Bloco: janela da binarização adaptativa (filtragem original).\n"
            "• C (Limiar): valores negativos engrossam trilhas e soldas; positivos afinam.\n"
            "• AreaMin: apaga ilhas de ruído menores que N pixels."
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
            estado["grafica_bgr"] = None
            estado["binaria_bgr"] = None
            estado["graf_disp_bgr"] = None
            estado["bin_disp_bgr"] = None
            estado["classe_ativa"] = None
            estado["pontos"] = {"placa": [], "trilha": [], "solda": []}
            estado["amostras_lab"] = {"placa": [], "trilha": [], "solda": []}
            estado["zoom"] = 1.0
            estado["view_x0"] = 0.0
            estado["view_y0"] = 0.0
            estado["pan_inicio"] = None

        var_usar_orig.set(True)
        atualizar_ui_zoom()
        btn_salvar.config(state=tk.DISABLED)
        lbl_arquivo.config(text=str(caminho))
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
            if estado["processando"] or estado["binaria_bgr"] is None or estado["caminho_entrada"] is None:
                return
            img_salvar = estado["binaria_bgr"].copy()
            p_salvar = estado["p_concluido"].copy()
            caminho_orig = estado["caminho_entrada"]

        saida_path = gerar_caminho_saida(
            caminho_orig,
            usar_filtragem_original=p_salvar["usar_filtragem_original"],
            bypass_gauss=p_salvar["bypass_gauss"],
            gauss=p_salvar["kernel_gauss"],
            sp=p_salvar["raio_espacial"],
            sr=p_salvar["raio_cor"],
            c=p_salvar["c_adapt"],
        )
        try:
            salvar_imagem(saida_path, img_salvar)
        except Exception as exc:
            messagebox.showerror("Erro ao salvar", str(exc))
            return

        lbl_status.config(text=f"Ok — Salvo: {saida_path.name}", fg="#15803d")
        print(f"Imagem salva em: {saida_path}")

    def ao_alternar_checkbox_orig():
        estado["classe_ativa"] = None
        if not var_usar_orig.get():
            n_p = len(estado["pontos"]["placa"])
            n_m = len(estado["pontos"]["trilha"]) + len(estado["pontos"]["solda"])
            if n_p == 0 or n_m == 0:
                atualizar_estado_controles()
                lbl_status.config(
                    text="Selecione pontos de '1. Placa' e '2. Trilha' / '3. Solda' e aperte ENTER",
                    fg="#d97706",
                )
                return
        agendar_processamento()

    def on_key(event):
        if event.keysym == "Escape":
            if estado["classe_ativa"] is not None:
                finalizar_selecao_pontos()
            else:
                root.destroy()
        elif event.keysym in ("Return", "KP_Enter") and not isinstance(root.focus_get(), tk.Entry):
            if estado["classe_ativa"] is not None:
                finalizar_selecao_pontos()
        elif event.char in ("z", "Z", "0") and not isinstance(root.focus_get(), tk.Entry):
            resetar_zoom()
        elif event.char in ("s", "S") and not isinstance(root.focus_get(), tk.Entry):
            salvar_atual()

    for chave_c, btn_c in botoes_classe.items():
        btn_c.config(command=lambda c=chave_c: iniciar_selecao_classe(c))

    btn_finalizar.config(command=finalizar_selecao_pontos)
    btn_limpar_pts.config(command=limpar_pontos_cor)
    chk_orig.config(command=ao_alternar_checkbox_orig)
    chk_gauss.config(command=agendar_processamento)
    chk_recorte.config(command=agendar_processamento)
    chk_evitar_inv.config(command=agendar_processamento)
    chk_gpu.config(command=agendar_processamento)
    combo_gpu.bind("<<ComboboxSelected>>", agendar_processamento)

    btn_importar.config(command=importar_imagem)
    btn_salvar.config(command=salvar_atual)
    btn_reset.config(command=reset_parametros)
    btn_reset_zoom.config(command=resetar_zoom)
    btn_help.config(command=abrir_help)

    lbl_img.bind("<ButtonPress-1>", ao_pressionar_botao_esquerdo)
    lbl_img.bind("<B1-Motion>", ao_arrastar_botao_esquerdo)
    lbl_img.bind("<ButtonRelease-1>", encerrar_pan)
    lbl_img.bind("<ButtonPress-2>", iniciar_pan)
    lbl_img.bind("<B2-Motion>", mover_pan)
    lbl_img.bind("<ButtonRelease-2>", encerrar_pan)
    lbl_img.bind("<Button-3>", ao_clicar_direito_imagem)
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