"""
Contornos das trilhas de uma PCB caseira (cobre + substrato amarelo + solda).

Por que cinza + limiar 127 não funciona nessa placa:
  no cinza, o substrato (~115-130) e o cobre mais escuro/alaranjado (~120-170) se misturam,
  e o 127 cai bem em cima do substrato. O que separa de verdade é a COR:
    substrato amarelo -> saturação ALTA   (S ~ 190-215 no HSV)
    cobre             -> saturação média/baixa (S ~ 25-145)
    solda (estanho)   -> cinza-azulado: b* baixo no Lab (~120-128; cobre ~135-155)

Pipeline:
  HSV/Lab -> mediana -> substrato = S >= limiar (vale do histograma)
  -> circuito = não-substrato; solda = b* baixo (ou sombra escura)
  -> morfologia -> findContours (RETR_CCOMP) -> filtro por área

Uso:
  python contornos_pcb.py                       # usa CAMINHO
  python contornos_pcb.py foto.png              # outra imagem
  python contornos_pcb.py foto.png --ajustar    # trackbars para calibrar ao vivo
"""
import sys

import cv2 as cv
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt

#colocar caminhio do modelo
modelo = YOLO(r"C:\Users\danie\Desktop\Programados\IA\runs\yolo26n_cpu_max\weights\best.pt")   # caminho do seu modelo


#colocar caminhio da imagem que deseja testar'
CAMINHO = r"C:\Users\danie\Pictures\Screenshots\Captura de tela 2026-11-16 092157.png"

# ---------------- Parâmetros (ou calibre com --ajustar) ----------------
LIMIAR_S = 0          # 0 = automático (vale do histograma); ou fixo, ex.: 156
LIMIAR_SOLDA_B = 130  # b* (Lab) abaixo disso = solda (o estanho puxa pro azul)
SOMBRA_V = 70         # brilho (V) abaixo disso = sombra em volta da solda (conta como solda)
MEDIANA = 7           # filtro de mediana (ímpar): apaga riscos/textura do cobre
KERNEL = 5            # morfologia; tem que ser MENOR que a largura do canal de isolação
AREA_MIN = 300        # descarta manchas menores que isso (px²)


def carregar(caminho):
    # fromfile + imdecode abre mesmo com acento/ç no caminho (cv.imread falha nisso no Windows)
    img = cv.imdecode(np.fromfile(caminho, dtype=np.uint8), cv.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Não consegui abrir a imagem: {caminho}")
    return img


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
    CUIDADO na inspeção: kernel grande pode 'consertar' uma trilha rompida de verdade
    (ou fechar um canal estreito) e esconder justamente o defeito que você quer achar."""
    if k < 2:
        return mascara
    el = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    mascara = cv.morphologyEx(mascara, cv.MORPH_OPEN, el)
    return cv.morphologyEx(mascara, cv.MORPH_CLOSE, el)


def segmentar(img, limiar_s=LIMIAR_S, solda_b=LIMIAR_SOLDA_B, sombra_v=SOMBRA_V,
              mediana=MEDIANA, kernel=KERNEL):
    """Devolve (circuito, solda, limiar_usado). Máscaras uint8 0/255.
    circuito = cobre + solda (tudo que é metal); solda é um subconjunto dele."""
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


def achar_contornos(mascara, area_min=AREA_MIN):
    # RETR_CCOMP: borda externa E bordas internas (furos). RETR_EXTERNAL só pegaria a moldura.
    # CHAIN_APPROX_NONE: guarda todos os pontos da borda (SIMPLE resume retas em 2 pontos).
    contornos, hier = cv.findContours(mascara, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE)
    externos, internos = [], []
    if hier is None:
        return externos, internos
    for cnt, h in zip(contornos, hier[0]):
        if cv.contourArea(cnt) < area_min:
            continue  # ruído
        (internos if h[3] != -1 else externos).append(cnt)
    return externos, internos


def processar(img, limiar_s=LIMIAR_S, solda_b=LIMIAR_SOLDA_B, sombra_v=SOMBRA_V,
              mediana=MEDIANA, kernel=KERNEL, area_min=AREA_MIN):
    circuito, solda, t = segmentar(img, limiar_s, solda_b, sombra_v, mediana, kernel)
    externos, internos = achar_contornos(circuito, area_min)
    soldas, _ = achar_contornos(solda, area_min)
    return dict(circuito=circuito, solda=solda, limiar=t,
                externos=externos, internos=internos, soldas=soldas)


def desenhar(img, r):
    saida = img.copy()
    cv.drawContours(saida, r["externos"], -1, (0, 0, 255), 2, cv.LINE_AA)  # vermelho
    cv.drawContours(saida, r["internos"], -1, (255, 0, 0), 2, cv.LINE_AA)  # azul
    cv.drawContours(saida, r["soldas"], -1, (0, 255, 255), 1, cv.LINE_AA)  # amarelo
    texto = (f"S>={r['limiar']} | {len(r['externos'])} ext, {len(r['internos'])} int, "
             f"{len(r['soldas'])} soldas")
    (tw, th), _ = cv.getTextSize(texto, cv.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv.rectangle(saida, (5, 5), (15 + tw, 15 + th), (0, 0, 0), -1)
    cv.putText(saida, texto, (10, 10 + th), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
               cv.LINE_AA)
    return saida


def remover_pequenos(mascara, area_min):
    """Apaga componentes brancos com área < area_min (ruído)."""
    n, rotulos, stats, _ = cv.connectedComponentsWithStats(mascara, connectivity=8)
    manter = stats[:, cv.CC_STAT_AREA] >= area_min
    manter[0] = False  # rótulo 0 é o fundo
    return np.where(manter[rotulos], 255, 0).astype(np.uint8)


def circuito_pb(r, area_min=AREA_MIN):
    """Circuito (cobre + solda) em PRETO, resto (substrato) em BRANCO."""
    circ = remover_pequenos(r["circuito"], area_min)                       # tira manchas de cobre soltas
    circ = cv.bitwise_not(remover_pequenos(cv.bitwise_not(circ), area_min))  # tapa furinhos no cobre
    return cv.bitwise_not(circ)  # inverte: circuito preto, fundo branco


def salvar(caminho, imagem):
    # imencode + tofile salva mesmo com acento/ç no caminho (cv.imwrite falha nisso no Windows)
    ext = "." + caminho.rsplit(".", 1)[-1]
    ok, buf = cv.imencode(ext, imagem)
    if not ok:
        raise IOError(f"Não consegui salvar: {caminho}")
    buf.tofile(caminho)


def ajustar(img, saida_pb):
    janela = "Ajuste - ESC sai, S salva e imprime parametros"
    cv.namedWindow(janela, cv.WINDOW_NORMAL)
    barras = {  # nome: (inicial, máximo)
        "LimiarS": (LIMIAR_S, 255),  # 0 = automático
        "SoldaB": (LIMIAR_SOLDA_B, 255),
        "SombraV": (SOMBRA_V, 255),
        "Mediana": (MEDIANA, 15),
        "Kernel": (KERNEL, 15),
        "AreaMin": (AREA_MIN, 3000),
    }
    for nome, (ini, maximo) in barras.items():
        cv.createTrackbar(nome, janela, ini, maximo, lambda _: None)
    print("Esquerda = contornos | direita = circuito em preto e branco")
    print("LimiarS = 0 usa o automático (vale do histograma)")

    while True:
        v = {nome: cv.getTrackbarPos(nome, janela) for nome in barras}
        p = dict(limiar_s=v["LimiarS"], solda_b=v["SoldaB"], sombra_v=v["SombraV"],
                 mediana=v["Mediana"], kernel=v["Kernel"], area_min=v["AreaMin"])
        r = processar(img, **p)
        pb = circuito_pb(r, p["area_min"])
        cv.imshow(janela, np.hstack([desenhar(img, r), cv.cvtColor(pb, cv.COLOR_GRAY2BGR)]))

        tecla = cv.waitKey(80) & 0xFF
        if tecla == 27:  # ESC
            break
        if tecla in (ord("s"), ord("S")):
            salvar(saida_pb, pb)
            print(f"\nSalvo em: {saida_pb}")
            print("# Cole no topo do script:")
            nomes = dict(limiar_s="LIMIAR_S", solda_b="LIMIAR_SOLDA_B", sombra_v="SOMBRA_V",
                         mediana="MEDIANA", kernel="KERNEL", area_min="AREA_MIN")
            for chave, var in nomes.items():
                print(f"{var} = {p[chave]}")
    cv.destroyAllWindows()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    entrada = args[0] if args else CAMINHO
    saida_pb = entrada.rsplit(".", 1)[0] + "_circuito_pb.png"  # salva ao lado da imagem original
    img = carregar(entrada)

    if "--ajustar" in sys.argv:
        ajustar(img, saida_pb)
    else:
        r = processar(img)
        pb = circuito_pb(r)
        salvar(saida_pb, pb)
        print(f"limiar S = {r['limiar']} | {len(r['externos'])} contornos externos, "
              f"{len(r['internos'])} internos, {len(r['soldas'])} soldas")
        print(f"Circuito P&B salvo em: {saida_pb}")
        for nome, imagem in [("Contornos", desenhar(img, r)), ("Circuito P&B", pb)]:
            cv.namedWindow(nome, cv.WINDOW_NORMAL)  # janela redimensionável
            cv.imshow(nome, imagem)
            cv.destroyAllWindows()
       
resultados=modelo.predict(imagem, conf=0.25, imgsz=640)

r = resultados[0]

# Lista as detecções
print(f"{len(r.boxes)} detecções")
for box in r.boxes:
    print(modelo.names[int(box.cls)], f"{float(box.conf):.2f}")

# Mostra a imagem com as caixas
plt.figure(figsize=(10, 10))
plt.imshow(r.plot())
plt.axis("off")
plt.show()
