#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gera figuras de previsão do ECMWF (Open Data) no estilo do painel "Total (mm)"
— colorbar à direita, título e período —, FOCANDO a imagem em um ESTADO ou
MESORREGIÃO lido de arquivo(s) KML.

Variáveis (escolha com --vars):
  chuva : precipitação — acumulado desde hoje 00 h e total de cada dia
  tmin  : temperatura mínima estimada do dia a 2 m (°C)
  tmax  : temperatura máxima estimada do dia a 2 m (°C)
  nuvem : média diária da cobertura total de nuvens (%)

Todos os dias usam 00 h a 00 h seguinte em America/Sao_Paulo (Brasília).
--dias 0 1 2 3 4 5 6 7 inclui hoje e os sete dias seguintes. Os estados são
sempre gerados. As mesorregiões mostram as cidades do CSV informado.

Estratégia: para cada horizonte (dia), o dado do ECMWF é baixado UMA vez e
depois recortado para TODAS as regiões pedidas. Mín e máx de temperatura saem
dos mesmos sub-passos de 2t (baixados uma vez).

USO
    pip install ecmwf-opendata xarray cfgrib numpy matplotlib
    # (sistema) eccodes p/ o cfgrib ler GRIB:  apt-get install libeccodes0

    python gerar_previsao_regiao.py --regioes "SP;MG;3105" \
        --kml estados.kml mesorregioes.kml --vars chuva tmin tmax nuvem
    python gerar_previsao_regiao.py --regiao SP --kml estados.kml --vars chuva
    python gerar_previsao_regiao.py --kml estados.kml --dias 1 2 3
    python gerar_previsao_regiao.py --todas-meso --todos-estados \
        --kml estados.kml mesorregioes.kml --fundo estados.kml \
        --kml-meso mesorregioes.kml --somente-estrutura

A busca da região casa (sem acento/caixa) contra o <name> do Placemark e
contra qualquer campo de ExtendedData (SimpleData/Data) — então nome, sigla
ou CÓDIGO IBGE funcionam se estiverem no KML.
"""

import os
import sys
import time
import json
import hashlib
import math
import argparse
import re
import unicodedata
import datetime as dt
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

import numpy as np

# =========================================================================
# CONFIGURAÇÕES
# =========================================================================
BRASILIA = ZoneInfo("America/Sao_Paulo")
UTC = dt.timezone.utc
DIAS_SEMANA = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]
STEPS_ECMWF = tuple(range(0, 145, 3)) + tuple(range(150, 361, 6))
CIDADES_PADRAO = "Cidades_principais_137_mesorregioes_Brasil.csv"
# Sedes dos 5.570 municípios (IBGE), para as cidades de referência no mapa de um ponto.
# Base: github.com/kelvins/Municipios-Brasileiros (licença MIT).
MUNICIPIOS_PADRAO = "municipios_brasil.csv"
# Cidades que devem aparecer nos mapas (nome,uf). As coordenadas vêm dos municípios.
CIDADES_MAPA_PADRAO = "cidades_mapa.csv"

# Domínio de reserva. O domínio efetivo cobre todos os enquadramentos + borda.
# Os campos globais são baixados uma vez por parâmetro/passo e recortados ao ler.
LON_MIN, LON_MAX = -82.0, -25.0
LAT_MIN, LAT_MAX = -60.0, 15.0

MESES_PT = ["jan", "fev", "mar", "abr", "mai", "jun",
            "jul", "ago", "set", "out", "nov", "dez"]

SUBNIVEIS = 6  # sub-faixas por faixa de cor (suaviza o degradê)

# ---- Paletas por variável: (limite_inf, limite_sup, cor_inicial, cor_final).
#      Dentro da faixa o degradê é linear; a borda (5, 10, 25...) é o "salto".

# Chuva (mm)
FAIXAS_CHUVA = [
    (0,   5,   "#ffffff", "#8f8f8f"),
    (5,   10,  "#7be07b", "#238b3a"),
    (10,  25,  "#63b1ff", "#123fb0"),
    (25,  50,  "#fff23f", "#f07a00"),
    (50,  75,  "#ff4a1a", "#7a0000"),
    (75,  100, "#8a5a3c", "#caa07a"),
    (100, 150, "#c8bce0", "#8f7fc0"),
    (150, 200, "#a020b0", "#e83ce8"),
]
CHUVA_ACIMA = "#f3ddf3"

# Temperatura (°C) — frio (roxo/azul) -> calor (laranja/vermelho)
FAIXAS_TEMP = [
    (-5,  0,  "#5e4fa2", "#3288bd"),
    (0,   5,  "#3288bd", "#66c2a5"),
    (5,   10, "#66c2a5", "#abdda4"),
    (10,  15, "#abdda4", "#e6f598"),
    (15,  20, "#e6f598", "#fee08b"),
    (20,  25, "#fee08b", "#fdae61"),
    (25,  30, "#fdae61", "#f46d43"),
    (30,  35, "#f46d43", "#d53e4f"),
    (35,  40, "#d53e4f", "#9e0142"),
]
TEMP_ACIMA = "#5a0028"
TEMP_ABAIXO = "#40004b"

# Cobertura de nuvens (%) — céu limpo (branco) -> encoberto (cinza-azulado)
FAIXAS_NUVEM = [
    (0,   20,  "#ffffff", "#cfdae6"),
    (20,  40,  "#cfdae6", "#9fb2c6"),
    (40,  60,  "#9fb2c6", "#7288a0"),
    (60,  80,  "#7288a0", "#4c6076"),
    (80,  100, "#4c6076", "#2b3a4a"),
]


# =========================================================================
# PALETA / COLORMAP
# =========================================================================
def _hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def construir_colormap(faixas, cor_acima=None, cor_abaixo=None, subniveis=SUBNIVEIS):
    """(levels, cmap, norm, ticks) a partir das faixas. Cada faixa vira
    'subniveis' degraus com cor interpolada; os rótulos são as bordas das
    faixas (igualmente espaçados no colorbar)."""
    from matplotlib.colors import ListedColormap, BoundaryNorm
    levels, cores = [], []
    for (a, b, c0, c1) in faixas:
        r0, g0, bl0 = _hex_rgb(c0)
        r1, g1, bl1 = _hex_rgb(c1)
        for k in range(subniveis):
            lv0 = a + (b - a) * (k / subniveis)
            if not levels or abs(levels[-1] - lv0) > 1e-9:
                levels.append(lv0)
            fm = (k + 0.5) / subniveis
            cores.append((r0 + (r1 - r0) * fm,
                          g0 + (g1 - g0) * fm,
                          bl0 + (bl1 - bl0) * fm))
        levels.append(b)
    levels = np.array(sorted(set(levels)), dtype="float64")
    cmap = ListedColormap(cores)
    if cor_acima:
        cmap.set_over(_hex_rgb(cor_acima))
    if cor_abaixo:
        cmap.set_under(_hex_rgb(cor_abaixo))
    norm = BoundaryNorm(levels, cmap.N)
    ticks = [a for (a, _b, _c0, _c1) in faixas] + [faixas[-1][1]]
    return levels, cmap, norm, ticks


# =========================================================================
# KML: leitura de polígonos e seleção da região
# =========================================================================
def _sem_acento(s):
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.strip().lower()


def _parse_coords(texto):
    pontos = []
    for token in (texto or "").replace("\n", " ").split():
        partes = token.split(",")
        if len(partes) >= 2:
            try:
                pontos.append((float(partes[0]), float(partes[1])))
            except ValueError:
                pass
    return pontos


def _caminho_kml(caminho):
    return os.path.normcase(os.path.realpath(os.path.expanduser(caminho)))


def ler_kml(caminho):
    """Lista de regiões: {'nome','chaves'(set),'poligonos'(list),'arquivo'}."""
    tree = ET.parse(caminho)
    root = tree.getroot()

    def tag(e):
        return e.tag.split("}")[-1]

    def achar(e, nome):
        return [x for x in e.iter() if tag(x) == nome]

    regioes = []
    for pm in achar(root, "Placemark"):
        nome = ""
        for filho in list(pm):
            if tag(filho) == "name" and filho.text:
                nome = filho.text.strip()
                break
        chaves = set()
        campos = {}
        if nome:
            chaves.add(_sem_acento(nome))
        for sd in achar(pm, "SimpleData"):
            if sd.text:
                chaves.add(_sem_acento(sd.text))
                nm = sd.get("name")
                if nm:
                    campos[_sem_acento(nm)] = sd.text.strip()
        for d in achar(pm, "Data"):
            nm = d.get("name")
            val = None
            for v in d:
                if tag(v) == "value" and v.text:
                    val = v.text.strip()
            if val:
                chaves.add(_sem_acento(val))
                if nm:
                    campos[_sem_acento(nm)] = val

        poligonos = []
        for poly in achar(pm, "Polygon"):
            for ob in achar(poly, "outerBoundaryIs"):
                for coords in achar(ob, "coordinates"):
                    pts = _parse_coords(coords.text)
                    if len(pts) >= 3:
                        poligonos.append(pts)
        if not poligonos:
            for coords in achar(pm, "coordinates"):
                pts = _parse_coords(coords.text)
                if len(pts) >= 3:
                    poligonos.append(pts)

        if poligonos:
            # Exportações do QGIS/IBGE podem ter um nome genérico no Placemark.
            # O nome oficial da mesorregião evita pastas repetidas/sem nome.
            for campo in ("nm_meso", "nm_mesorregiao", "nome_meso", "mesorregiao"):
                if campos.get(campo):
                    nome = campos[campo]
                    break
            if not nome:
                for campo in ("nm_uf", "nome", "name", "cd_meso", "cd_geocme"):
                    if campos.get(campo):
                        nome = campos[campo]
                        break
            if not nome:
                raise ValueError(f"Polígono sem nome ou código em {caminho}. "
                                 "Preencha o nome de cada região no KML.")
            chaves.add(_sem_acento(nome))
            regioes.append({"nome": nome, "chaves": chaves,
                            "campos": campos, "poligonos": poligonos,
                            "arquivo": os.path.basename(caminho),
                            "caminho": _caminho_kml(caminho)})
    return regioes


def ler_kmls(caminhos):
    todas = []
    for c in caminhos:
        lidas = ler_kml(c)
        print(f"KML: {len(lidas)} região(ões) em {c}")
        if not lidas:
            raise ValueError(f"Nenhum polígono de região encontrado em {c}. "
                             "Use um KML com Placemarks e polígonos; "
                             "pontos ou links para outros arquivos não bastam.")
        todas.extend(lidas)
    return todas


def carregar_geografia(caminhos, caminhos_fundo=None, caminhos_meso=None):
    """Valida os arquivos e identifica estados/mesorregiões independentemente."""
    fundo = {_caminho_kml(c) for c in (caminhos_fundo or [])}
    meso = {_caminho_kml(c) for c in (caminhos_meso or [])}
    if fundo & meso:
        raise ValueError("O mesmo KML foi indicado em --fundo e --kml-meso. "
                         "Informe arquivos separados para estados e mesorregiões.")
    arquivos = list(dict.fromkeys(_caminho_kml(c) for c in
                    list(caminhos) + list(caminhos_fundo or []) +
                    list(caminhos_meso or [])))
    ausentes = [c for c in arquivos if not os.path.isfile(c)]
    if ausentes:
        raise ValueError("KML não encontrado: " + "; ".join(ausentes) +
                         ". Confira o caminho e as letras maiúsculas/minúsculas "
                         "no repositório. Nenhuma região será ignorada.")
    regioes = ler_kmls(arquivos)
    estados, mesos = [], []
    campos_meso = ("cd_meso", "cd_geocme", "cd_mesorregiao", "nm_meso",
                   "nm_mesorregiao", "nome_meso", "mesorregiao")
    for r in regioes:
        origem = r["caminho"]
        nome = _sem_acento(r["nome"])
        arquivo = _sem_acento(r["arquivo"])
        if origem in meso:
            tipo = "mesorregiao"
        elif origem in fundo:
            tipo = "estado"
        elif any(r["campos"].get(c) for c in campos_meso) or "meso" in arquivo:
            tipo = "mesorregiao"
        elif ("estado" in arquivo or nome in UF_NOME2SIGLA or
              r["nome"].upper() in UF_COD2SIGLA.values()):
            tipo = "estado"
        else:
            tipo = "mesorregiao"
        r["tipo"] = tipo
        (estados if tipo == "estado" else mesos).append(r)
    print(f"Geografia: {len(estados)} estado(s), {len(mesos)} mesorregião(ões).")
    return regioes, estados, mesos


def selecionar_regiao(regioes, alvo, avisar=True):
    a = _sem_acento(alvo)
    exatos = [r for r in regioes if a in r["chaves"]]
    if exatos:
        if len(exatos) > 1 and avisar:
            fontes = ", ".join(f"{r['nome']} ({r['arquivo']})" for r in exatos)
            print(f"  AVISO: '{alvo}' casou com {len(exatos)} regiões: {fontes}. "
                  f"Usando a primeira. Para desambiguar, use o código IBGE.")
        return exatos[0]
    # Busca aproximada. Siglas e códigos curtos (SP, MA, 31...) só valem exatos:
    # antes, qualquer nome começando com "ma" virava Maranhão sem aviso.
    if len(a) < 3:
        return None
    achado = next((r for r in regioes if any(len(k) >= 3 and (k.startswith(a) or a.startswith(k))
                                              for k in r["chaves"] if k)), None)
    if achado is None:
        achado = next((r for r in regioes if any(len(k) >= 3 and a in k for k in r["chaves"] if k)), None)
    if achado is not None and avisar:
        print(f"  AVISO: '{alvo}' não é um nome exato; usando {achado['nome']} ({achado['arquivo']}).")
    return achado


def bbox_regiao(regiao):
    xs, ys = [], []
    for poly in regiao["poligonos"]:
        for (lon, lat) in poly:
            xs.append(lon); ys.append(lat)
    return min(xs), min(ys), max(xs), max(ys)


def bbox_enquadramento(regiao):
    """bbox para enquadrar o mapa, ignorando ilhas pequenas e distantes
    (Trindade no ES, Fernando de Noronha em PE). As ilhas perto da costa entram."""
    polys = [p for p in regiao["poligonos"] if len(p) >= 3]
    if len(polys) < 2:
        return bbox_regiao(regiao)
    areas = [_area_anel(p) for p in polys]
    limite = 0.01 * max(areas)
    grandes = [p for p, a in zip(polys, areas) if a >= limite]
    x0 = min(x for p in grandes for x, _ in p); x1 = max(x for p in grandes for x, _ in p)
    y0 = min(y for p in grandes for _, y in p); y1 = max(y for p in grandes for _, y in p)
    for p, a in zip(polys, areas):
        if a >= limite:
            continue
        px0, px1 = min(x for x, _ in p), max(x for x, _ in p)
        py0, py1 = min(y for _, y in p), max(y for _, y in p)
        if px0 > x1 + 1 or px1 < x0 - 1 or py0 > y1 + 1 or py1 < y0 - 1:
            continue  # ilha distante: fica fora do quadro
        x0, x1, y0, y1 = min(x0, px0), max(x1, px1), min(y0, py0), max(y1, py1)
    return x0, y0, x1, y1


def bbox_uniao(regioes):
    """bbox que cobre todas as regiões (usado p/ enquadrar a vista Brasil)."""
    xs, ys = [], []
    for r in regioes:
        for poly in r["poligonos"]:
            for (lon, lat) in poly:
                xs.append(lon); ys.append(lat)
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


# ---- UF: código IBGE / nome -> sigla, para montar as pastas por estado ----
UF_COD2SIGLA = {
    11: "RO", 12: "AC", 13: "AM", 14: "RR", 15: "PA", 16: "AP", 17: "TO",
    21: "MA", 22: "PI", 23: "CE", 24: "RN", 25: "PB", 26: "PE", 27: "AL",
    28: "SE", 29: "BA", 31: "MG", 32: "ES", 33: "RJ", 35: "SP",
    41: "PR", 42: "SC", 43: "RS", 50: "MS", 51: "MT", 52: "GO", 53: "DF",
}
UF_NOME2SIGLA = {
    "rondonia": "RO", "acre": "AC", "amazonas": "AM", "roraima": "RR",
    "para": "PA", "amapa": "AP", "tocantins": "TO", "maranhao": "MA",
    "piaui": "PI", "ceara": "CE", "rio grande do norte": "RN", "paraiba": "PB",
    "pernambuco": "PE", "alagoas": "AL", "sergipe": "SE", "bahia": "BA",
    "minas gerais": "MG", "espirito santo": "ES", "rio de janeiro": "RJ",
    "sao paulo": "SP", "parana": "PR", "santa catarina": "SC",
    "rio grande do sul": "RS", "mato grosso do sul": "MS", "mato grosso": "MT",
    "goias": "GO", "distrito federal": "DF",
}
UF_NOMES = {
    "RO": "Rondônia", "AC": "Acre", "AM": "Amazonas", "RR": "Roraima",
    "PA": "Pará", "AP": "Amapá", "TO": "Tocantins", "MA": "Maranhão",
    "PI": "Piauí", "CE": "Ceará", "RN": "Rio Grande do Norte", "PB": "Paraíba",
    "PE": "Pernambuco", "AL": "Alagoas", "SE": "Sergipe", "BA": "Bahia",
    "MG": "Minas Gerais", "ES": "Espírito Santo", "RJ": "Rio de Janeiro",
    "SP": "São Paulo", "PR": "Paraná", "SC": "Santa Catarina",
    "RS": "Rio Grande do Sul", "MS": "Mato Grosso do Sul", "MT": "Mato Grosso",
    "GO": "Goiás", "DF": "Distrito Federal",
}


def _centro_bbox(regiao):
    lo0, la0, lo1, la1 = bbox_regiao(regiao)
    return (lo0 + lo1) / 2.0, (la0 + la1) / 2.0


def uf_sigla(regiao, estados=None):
    """Descobre a sigla da UF de uma região, em cascata:
    1) campo de sigla no KML; 2) nome do estado; 3) código IBGE (2 primeiros
    dígitos); 4) geometria: centro dentro de qual estado do fundo."""
    if regiao.get("tipo") == "regiao":  # região do Brasil: vários estados
        return None
    if regiao.get("tipo") == "ponto":   # mapa em volta de um ponto: UF onde ele cai
        return regiao.get("uf")
    c = regiao.get("campos", {})
    for k in ("sigla_uf", "sigla", "uf", "cd_uf_sigla"):
        v = c.get(k, "").strip()
        if v.upper() in UF_COD2SIGLA.values():
            return v.upper()
    for k in ("nm_uf", "nome_uf", "estado", "nm_estado", "name_uf"):
        s = UF_NOME2SIGLA.get(_sem_acento(c.get(k, "")))
        if s:
            return s
    for k in ("cd_uf", "uf", "cd_geocuf", "cd_meso", "geocodigo", "codigo",
              "cd_geocme", "cd_mesorregiao", "cd_rgint"):
        v = c.get(k, "").strip()
        if len(v) >= 2 and v[:2].isdigit():
            s = UF_COD2SIGLA.get(int(v[:2]))
            if s:
                return s
    # nome da própria região casa com um estado?
    s = UF_NOME2SIGLA.get(_sem_acento(regiao.get("nome", "")))
    if s:
        return s
    if regiao.get("nome", "").upper() in UF_COD2SIGLA.values():
        return regiao["nome"].upper()
    # geometria: centro da região dentro de um estado do fundo
    if estados:
        clon, clat = _centro_bbox(regiao)
        for st in estados:
            if ponto_na_regiao(clon, clat, st):
                return uf_sigla(st) or None
    return None


def _pasta_segura(nome):
    """Nome de pasta legível e válido também no Windows: troca / \\ : * ? " < > | #
    por -, tira pontas ruins e evita nomes reservados (CON, PRN, NUL, COM1...)."""
    s = re.sub(r'[<>:"/\\|?*#\x00-\x1f]', "-", nome or "")
    s = re.sub(r"\s+", " ", s).strip().strip(".").strip()
    if re.fullmatch(r"(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])", s):
        s += "_"
    return s or "sem_nome"


def subdir_do_alvo(regiao, estados):
    """Caminho relativo do alvo: 'brasil', ou '<UF>' p/ estado, ou
    '<UF>/<mesorregião>' p/ mesorregião."""
    if regiao is None:
        return "brasil"
    ids_estados = {id(r) for r in (estados or [])}
    if (regiao.get("tipo") == "estado" or
            (not regiao.get("tipo") and id(regiao) in ids_estados)):
        return uf_sigla(regiao, estados) or _pasta_segura(regiao["nome"])
    uf = uf_sigla(regiao, estados) or "SEM_UF"  # é mesorregião
    return os.path.join(uf, _pasta_segura(regiao["nome"]))


def preparar_pastas(alvos, saida, estados):
    """Deduplica alvos, detecta colisões e registra as pastas antes do download."""
    unicos = {}
    for alvo in alvos:
        sub, regiao, _extent, _cidades = alvo
        chave = unicodedata.normalize("NFC", sub).casefold()
        anterior = unicos.get(chave)
        if anterior is not None:
            if anterior[1] is regiao:
                continue
            raise ValueError(f"Regiões diferentes gerariam a mesma pasta: {sub}. "
                             "Use nomes únicos para as mesorregiões no KML.")
        unicos[chave] = alvo
    registros = []
    for sub, regiao, _extent, _cidades in unicos.values():
        pasta = os.path.join(saida, sub)
        os.makedirs(pasta, exist_ok=True)
        registro = {
            "nome": regiao["nome"] if regiao else "Brasil",
            "tipo": regiao["tipo"] if regiao else "brasil",
            "uf": uf_sigla(regiao, estados) if regiao else None,
            "arquivo_kml": regiao["arquivo"] if regiao else None,
            "pasta": sub.replace(os.sep, "/"),
        }
        if regiao and regiao.get("tipo") == "regiao":
            registro["ufs"] = regiao.get("ufs") or []
        if regiao and regiao.get("tipo") == "ponto":
            registro.update(lat=regiao["pontos"][0]["lat"], lon=regiao["pontos"][0]["lon"],
                            raio_km=regiao["raio_km"])
        if regiao and regiao.get("tipo") == "grupo":
            registro["grupo"] = regiao.get("grupo") or regiao["nome"]
            registro["pontos"] = regiao.get("pontos") or []
        # O Git não versiona pastas vazias. Este arquivo identifica a região;
        # sua presença não significa que os mapas já foram atualizados.
        with open(os.path.join(pasta, "regiao.json"), "w", encoding="utf-8") as fp:
            json.dump(registro, fp, ensure_ascii=False, indent=2)
            fp.write("\n")
        registros.append(registro)
        print(f"Pasta: {registro['tipo']} | {registro['nome']} -> {pasta}")
    with open(os.path.join(saida, "regioes.json"), "w", encoding="utf-8") as fp:
        json.dump({"total": len(registros), "regioes": registros}, fp,
                  ensure_ascii=False, indent=2)
        fp.write("\n")
    return list(unicos.values())


# =========================================================================
# CIDADES (pontos de referência)
# =========================================================================
def ler_cidades(caminho):
    """Lê pontos de cidade de um CSV (nome,lat,lon) ou de um KML de pontos.
    Retorna dicionários com nome, lat, lon e identificação da mesorregião."""
    if caminho.lower().endswith(".kml"):
        return _ler_cidades_kml(caminho)
    return _ler_cidades_csv(caminho)


def _ler_cidades_kml(caminho):
    tree = ET.parse(caminho)
    root = tree.getroot()

    def tag(e):
        return e.tag.split("}")[-1]

    def achar(e, nome):
        return [x for x in e.iter() if tag(x) == nome]

    cidades = []
    for pm in achar(root, "Placemark"):
        nome = ""
        for filho in list(pm):
            if tag(filho) == "name" and filho.text:
                nome = filho.text.strip()
                break
        for pt in achar(pm, "Point"):
            for coords in achar(pt, "coordinates"):
                pts = _parse_coords(coords.text)
                if pts:
                    lon, lat = pts[0]
                    cidades.append({"nome": nome or "(cidade)", "lat": lat, "lon": lon})
    return cidades


def _cabecalho_cidade(nome):
    return "".join(c for c in _sem_acento(nome) if c.isalnum())


def _ler_cidades_csv(caminho):
    import csv
    with open(caminho, encoding="utf-8-sig", newline="") as fp:
        amostra = fp.read(4096)
        fp.seek(0)
        delim = ";" if amostra.count(";") > amostra.count(",") else ","
        linhas = [ln for ln in csv.reader(fp, delimiter=delim) if any(v.strip() for v in ln)]
    if not linhas:
        raise ValueError(f"CSV de cidades vazio: {caminho}")
    cab = [_cabecalho_cidade(c) for c in linhas[0]]
    def indice(*nomes):
        return next((i for i, c in enumerate(cab) if c in nomes), None)
    i_lat = indice("lat", "latitude", "y")
    i_lon = indice("lon", "lng", "long", "longitude", "x")
    tem_cab = i_lat is not None and i_lon is not None
    i_nome = indice("nome", "name", "cidade", "municipio", "cidadeprincipal") if tem_cab else 0
    i_cod = indice("cdmeso", "codmesorregiao", "codigomesorregiao", "cdgeocme", "cdmesorregiao", "idmesorregiao") if tem_cab else None
    i_meso = indice("mesorregiao", "nmmeso", "nomemesorregiao") if tem_cab else None
    i_uf = indice("uf", "siglauf") if tem_cab else None
    if not tem_cab:
        i_lat, i_lon = 1, 2
    def celula(linha, i):
        return linha[i].strip() if i is not None and i < len(linha) else ""
    cidades = []
    for num, ln in enumerate(linhas[1:] if tem_cab else linhas, 2 if tem_cab else 1):
        try:
            lat = float(celula(ln, i_lat).replace(",", "."))
            lon = float(celula(ln, i_lon).replace(",", "."))
            nome = celula(ln, i_nome)
            if not nome or not -90 <= lat <= 90 or not -180 <= lon <= 180:
                raise ValueError("nome ou coordenadas inválidos")
        except (ValueError, IndexError) as e:
            raise ValueError(f"Cidade inválida na linha {num} de {caminho}: {e}") from e
        codigo = celula(ln, i_cod)
        if codigo.endswith(".0"):
            codigo = codigo[:-2]
        cidades.append({"nome": nome, "lat": lat, "lon": lon, "cd_meso": codigo,
                        "mesorregiao": celula(ln, i_meso), "uf": celula(ln, i_uf).upper()})
    return cidades


def codigo_mesorregiao(regiao):
    for chave in ("cd_meso", "cd_geocme", "cd_mesorregiao", "codigo_mesorregiao", "geocodigo", "codigo"):
        codigo = regiao.get("campos", {}).get(chave, "").strip()
        if codigo.endswith(".0"):
            codigo = codigo[:-2]
        if len(codigo) == 4 and codigo.isdigit():
            return codigo
    nome = regiao.get("nome", "").strip()
    return nome if len(nome) == 4 and nome.isdigit() else None


def cidades_da_mesorregiao(regiao, cidades, estados):
    if regiao.get("tipo") != "mesorregiao":
        return []
    codigo = codigo_mesorregiao(regiao)
    candidatas = [c for c in cidades if codigo and c.get("cd_meso") == codigo]
    if not candidatas:
        uf = uf_sigla(regiao, estados)
        candidatas = [c for c in cidades if c.get("mesorregiao") and
                      _sem_acento(c["mesorregiao"]) == _sem_acento(regiao["nome"]) and
                      (not uf or not c.get("uf") or c["uf"] == uf)]
    if not candidatas:
        candidatas = [c for c in cidades if ponto_na_regiao(c["lon"], c["lat"], regiao)]
    if not candidatas:
        raise ValueError(f"Nenhuma cidade de referência para {regiao['nome']} "
                         f"(código {codigo or 'não informado'}). Confira o CSV de cidades.")
    return list({(c["nome"], c["lat"], c["lon"]): c for c in candidatas}.values())


def _parse_cidade_cli(txt):
    """'Nome,lat,lon' -> dicionário de cidade. Nome pode ter vírgula: os DOIS
    últimos campos são lat e lon."""
    partes = [p.strip() for p in txt.split(",")]
    if len(partes) < 3:
        raise ValueError(f"--cidade inválido: '{txt}' (use Nome,lat,lon)")
    lon = float(partes[-1].replace(",", "."))
    lat = float(partes[-2].replace(",", "."))
    nome = ",".join(partes[:-2]).strip() or "(cidade)"
    return {"nome": nome, "lat": lat, "lon": lon}


def ponto_na_regiao(lon, lat, regiao):
    """True se (lon,lat) cai dentro de algum polígono da região."""
    from matplotlib.path import Path
    for poly in regiao["poligonos"]:
        if len(poly) >= 3 and Path(poly).contains_point((lon, lat)):
            return True
    return False


# =========================================================================
# GRUPOS DE PONTOS (ex.: AMAGGI) — definidos em grupos.json
# =========================================================================
REGIOES_BRASIL = {  # regiões do IBGE, na ordem em que aparecem nas ferramentas
    "Norte": ["AC", "AP", "AM", "PA", "RO", "RR", "TO"],
    "Nordeste": ["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"],
    "Centro-Oeste": ["DF", "GO", "MT", "MS"],
    "Sudeste": ["ES", "MG", "RJ", "SP"],
    "Sul": ["PR", "RS", "SC"],
}

RAIO_PONTO_KM = 150  # mapas em volta de um ponto: quadro de 150 km para cada lado

GRUPOS_PADRAO = "grupos.json"
POSICOES_LOGO = ("inferior-esquerda", "inferior-direita", "superior-esquerda", "superior-direita")


def ler_grupos(caminho):
    """{"AMAGGI": {"estado": "MT", "logo": "logoamaggi.png", "pontos": [{nome, lat, lon}]}}"""
    try:
        with open(caminho, encoding="utf-8") as fp:
            dados = json.load(fp)
    except json.JSONDecodeError as e:
        raise ValueError(f"{caminho} não é um JSON válido (linha {e.lineno}): {e.msg}")
    if not isinstance(dados, dict) or not dados:
        raise ValueError(f"{caminho} deve ter o formato {{\"NOME\": {{\"estado\": \"MT\", \"pontos\": [...]}}}}")
    grupos = {}
    for nome, cfg in dados.items():
        nome = str(nome).strip()
        if not nome or not isinstance(cfg, dict):
            raise ValueError(f"{caminho}: grupo '{nome}' precisa ser um objeto com estado e pontos")
        uf = str(cfg.get("estado", "")).strip().upper()
        if uf not in UF_NOMES:
            raise ValueError(f"grupo {nome}: 'estado' deve ser a sigla da UF (ex.: MT), veio '{uf}'")
        pontos, vistos = [], set()
        for i, p in enumerate(cfg.get("pontos") or [], 1):
            try:
                rotulo, lat, lon = str(p["nome"]).strip(), float(p["lat"]), float(p["lon"])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"grupo {nome}: o ponto {i} precisa de nome, lat e lon numéricos")
            if not rotulo:
                raise ValueError(f"grupo {nome}: o ponto {i} está sem nome")
            if not (-35 <= lat <= 6 and -75 <= lon <= -28):
                raise ValueError(f"grupo {nome}: {rotulo} fora do Brasil (lat {lat}, lon {lon}); "
                                 "confira se lat e lon não estão trocadas")
            if rotulo.casefold() in vistos:
                raise ValueError(f"grupo {nome}: o ponto {rotulo} aparece duas vezes")
            vistos.add(rotulo.casefold())
            pontos.append({"nome": rotulo, "lat": lat, "lon": lon})
        if not pontos:
            raise ValueError(f"grupo {nome}: nenhum ponto informado")
        logo = str(cfg.get("logo") or "").strip() or None
        logo_pos = str(cfg.get("logo_posicao") or "inferior-esquerda").strip()
        if logo_pos not in POSICOES_LOGO:
            raise ValueError(f"grupo {nome}: logo_posicao deve ser uma de {', '.join(POSICOES_LOGO)}")
        grupos[nome] = {"nome": nome, "uf": uf, "pontos": pontos, "logo": logo, "logo_pos": logo_pos,
                        "mesorregioes": bool(cfg.get("mesorregioes", True)),
                        # além do mapa do estado, um mapa do grupo para cada mesorregião da UF
                        "mapas_mesorregioes": bool(cfg.get("mapas_mesorregioes", False)),
                        # nomes escritos dentro das mesorregiões: desligado por padrão
                        "nomes_mesorregioes": bool(cfg.get("nomes_mesorregioes", False))}
    return grupos


def _ler_regiao_json(pasta):
    try:
        with open(os.path.join(pasta, "regiao.json"), encoding="utf-8") as fp:
            info = json.load(fp)
        return info if isinstance(info, dict) else None
    except (OSError, ValueError):
        return None


def ler_coordenada(texto):
    """Aceita '-15.601, -56.097' (como o Google Maps copia), '-15,601 -56,097' ou
    '-15.601;-56.097'. Devolve (lat, lon, trocou): trocou=True se veio lon, lat."""
    t = re.sub(r"[^\d.,;\s+-]+", " ", str(texto)).strip()  # ignora "LOC", "Lat:", "°"...
    if ";" in t:
        partes = t.split(";")
    elif "." in t:
        partes = re.split(r"[,\s]+", t)
    else:
        partes = t.split()
    try:
        nums = [float(p.strip().replace(",", ".")) for p in partes if re.search(r"\d", p)]
    except ValueError:
        nums = []
    if len(nums) != 2:
        raise ValueError(f"coordenada inválida: '{texto}'. Use latitude e longitude, ex.: -15.601, -56.097")
    lat, lon = nums
    trocou = not (-35 <= lat <= 7) and (-35 <= lon <= 7)  # no Brasil a latitude fica entre -34 e 6
    if trocou:
        lat, lon = lon, lat
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"coordenada fora do globo: '{texto}'")
    return lat, lon, trocou


def enquadramento_ponto(lat, lon, raio_km):
    """Quadro com raio_km para cada lado do ponto (lon, lon, lat, lat)."""
    dlat = raio_km / 111.32
    dlon = raio_km / (111.32 * max(math.cos(math.radians(lat)), 0.05))
    return (lon - dlon, lon + dlon, lat - dlat, lat + dlat)


def siglas_no_quadro(estados, extent, centro):
    """Sigla de cada estado que aparece no quadro, no ponto livre mais longe da
    divisa: fora do nome do ponto e do canto da logo."""
    from matplotlib.path import Path
    x0, x1, y0, y1 = extent
    gx, gy = np.meshgrid(np.linspace(x0, x1, 40)[2:-2], np.linspace(y0, y1, 40)[2:-2])
    cand = np.c_[gx.ravel(), gy.ravel()]
    fx, fy = (cand[:, 0] - x0) / (x1 - x0), (cand[:, 1] - y0) / (y1 - y0)
    cx, cy = (centro[0] - x0) / (x1 - x0), (centro[1] - y0) / (y1 - y0)
    livre = ~((fx > 0.68) & (fy < 0.2))                                   # logo no canto inferior direito
    livre &= ~((fx > cx - 0.06) & (fx < cx + 0.36) & (np.abs(fy - cy) < 0.08))  # triângulo e nome do ponto
    escala = np.array([1 / (x1 - x0), 1 / (y1 - y0)])
    rotulos = []
    for r in estados:
        uf = uf_sigla(r, estados)
        dentro, bordas = np.zeros(len(cand), bool), []
        for xy, a0, a1, b0, b1 in _arrays_poligonos(r):
            if not (a1 < x0 or a0 > x1 or b1 < y0 or b0 > y1) and len(xy) >= 3:
                dentro |= Path(xy).contains_points(cand)
                bordas.append(xy[:: max(1, len(xy) // 1500)] * escala)
        if not uf or dentro.sum() < 0.04 * len(cand) or not (dentro & livre).any():
            continue
        ok = cand[dentro & livre]
        pts, borda = ok * escala, np.vstack(bordas)
        a_, b_ = borda[:-1], borda[1:]
        ab = b_ - a_
        t = np.clip(((pts[:, None, :] - a_) * ab).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-12), 0, 1)
        dist = np.sqrt((((a_ + t[..., None] * ab) - pts[:, None, :]) ** 2).sum(-1)).min(1)
        lon, lat = ok[int(np.argmax(dist))]
        rotulos.append((uf, float(lon), float(lat)))
    return rotulos


def achar_arquivo(nome):
    """Acha um arquivo de apoio (ex.: cidades_mapa.csv) na pasta atual ou na do script.
    Aceita também cópias renomeadas pelo navegador ("cidades_mapa (1).csv") e uma
    subpasta. Devolve (caminho ou None, observação para o log)."""
    import glob
    if not nome:
        return None, ""
    if os.path.isabs(nome):
        return (nome, "") if os.path.isfile(nome) else (None, "")
    pastas = list(dict.fromkeys([os.getcwd(), os.path.dirname(os.path.abspath(__file__))]))
    for pasta in pastas:
        if os.path.isfile(os.path.join(pasta, nome)):
            return os.path.join(pasta, nome), ""
    base, ext = os.path.splitext(os.path.basename(nome))
    alvo = _sem_acento(base).replace(" ", "_")
    candidatos = []
    for pasta in pastas:
        for c in glob.glob(os.path.join(pasta, "*" + ext)) + glob.glob(os.path.join(pasta, "*", "*" + ext)):
            nb = _sem_acento(os.path.splitext(os.path.basename(c))[0]).replace(" ", "_")
            if nb == alvo or re.fullmatch(re.escape(alvo) + r"_?\(\d+\)|" + re.escape(alvo) + r"_?-_?c[oó]pia.*", nb):
                candidatos.append(c)
    if not candidatos:
        return None, ""
    achado = max(candidatos, key=os.path.getmtime)
    if os.path.basename(achado) == os.path.basename(nome):
        return achado, f"usando {os.path.relpath(achado)}: mova o arquivo para a pasta principal"
    return achado, f"usando {os.path.relpath(achado)} no lugar de {nome} (renomeie para {nome})"


def aviso_alto(texto):
    """Aviso que precisa ser visto: no GitHub vira anotação amarela na página da execução."""
    print(f"  AVISO: {texto}")
    if os.environ.get("GITHUB_ACTIONS"):
        print(f"::warning::{texto}")


def ler_municipios(caminho):
    """CSV codigo_ibge,nome,uf,lat,lon,capital -> lista de dicionários."""
    import csv
    saida = []
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            try:
                saida.append({"nome": r["nome"].strip(), "uf": r.get("uf", "").strip(), "lat": float(r["lat"]),
                              "lon": float(r["lon"]), "capital": str(r.get("capital", "0")).strip() == "1"})
            except (KeyError, ValueError):
                continue
    if not saida:
        raise ValueError(f"nenhum município lido de {caminho}")
    return saida


def _km(lat1, lon1, lat2, lon2):
    f1, f2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((f2 - f1) / 2) ** 2 + math.cos(f1) * math.cos(f2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 12742 * math.asin(min(1.0, math.sqrt(a)))


SIM_REMOVER = {"sim", "s", "x", "1", "yes", "y", "true", "remover", "tirar"}


def _linha_remover(r):
    return _sem_acento((r.get("remover") or "").strip()) in SIM_REMOVER


def ler_cidades_fora(caminho, municipios):
    """Linhas do cidades_mapa.csv com remover=sim: cidades que não aparecem em mapa nenhum,
    mesmo vindas do CSV das cidades principais ou da base de municípios."""
    import csv
    fora = []
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            nome, uf = (r.get("nome") or "").strip(), (r.get("uf") or "").strip().upper()
            if not nome or not _linha_remover(r):
                continue
            chave = _sem_acento(nome)
            sedes = [m for m in municipios if _sem_acento(m["nome"]) == chave and (not uf or m["uf"] == uf)]
            fora.append({"nome": nome, "chave": chave, "uf": uf, "sedes": sedes})
    return fora


def fora_do_mapa(cidade, fora):
    """A cidade está na lista de remoção? Mesmo nome (sem acento e maiúsculas) e, quando
    a remoção indica a UF, a mesma UF ou até 30 km da sede (o CSV principal não tem UF)."""
    chave = _sem_acento(cidade.get("nome", ""))
    for f in fora:
        if chave != f["chave"]:
            continue
        if not f["uf"] or cidade.get("uf") == f["uf"]:
            return True
        if not cidade.get("uf") and (not f["sedes"] or any(
                _km(cidade["lat"], cidade["lon"], m["lat"], m["lon"]) < 30 for m in f["sedes"])):
            return True
    return False


def ler_cidades_mapa(caminho, municipios):
    """cidades_mapa.csv (nome,uf[,lat,lon][,remover]) -> cidades com coordenadas. O nome é
    procurado nos municípios sem acento; aceita abreviação se só houver uma cidade assim no
    estado. Se a cidade não estiver no estado indicado, mas existir em um só outro, usa esse.
    Linhas com remover=sim ficam de fora (ver ler_cidades_fora)."""
    import csv
    saida = []
    with open(caminho, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            nome, uf = (r.get("nome") or "").strip(), (r.get("uf") or "").strip().upper()
            if not nome or _linha_remover(r):
                continue
            if (r.get("lat") or "").strip() and (r.get("lon") or "").strip():
                try:
                    saida.append({"nome": nome, "uf": uf, "lat": float(r["lat"].replace(",", ".")),
                                  "lon": float(r["lon"].replace(",", "."))})
                    continue
                except ValueError:
                    pass
            chave = _sem_acento(nome)
            achou = [m for m in municipios if m["uf"] == uf and _sem_acento(m["nome"]) == chave]
            if not achou:
                achou = [m for m in municipios if m["uf"] == uf and _sem_acento(m["nome"]).startswith(chave)]
            if not achou:
                fora = [m for m in municipios if _sem_acento(m["nome"]) == chave]
                if len(fora) == 1:
                    print(f"  AVISO: cidades_mapa: {nome} não está em {uf or '?'}; usando {fora[0]['nome']} ({fora[0]['uf']}).")
                    achou = fora
            if len(achou) != 1:
                print(f"  AVISO: cidades_mapa: {nome} ({uf}) "
                      + ("não encontrada" if not achou else "é ambígua: " + ", ".join(m["nome"] for m in achou[:4]))
                      + "; escreva o nome completo ou informe lat e lon.")
                continue
            m = achou[0]
            saida.append({"nome": m["nome"], "uf": m["uf"], "lat": m["lat"], "lon": m["lon"]})
    return saida


def cidades_do_estado(estado, cidades, municipios, estados, maximo=20, fixas=()):
    """Capital, cidades do cidades_mapa.csv e cidades principais (uma por mesorregião) do estado.
    Capital e cidades do cidades_mapa.csv sempre aparecem; as principais, se couberem."""
    uf = uf_sigla(estado, estados)
    capitais = [dict(m, obrigatoria=True) for m in municipios if m["capital"] and m["uf"] == uf]
    minhas = [dict(c, obrigatoria=True) for c in fixas if c.get("uf") == uf or (not c.get("uf") and ponto_na_regiao(c["lon"], c["lat"], estado))]
    principais = [c for c in cidades if (uf and c.get("uf") == uf) or ponto_na_regiao(c["lon"], c["lat"], estado)]
    escolhidas = []
    for c in capitais + minhas + principais:  # nesta ordem de prioridade
        if all(_km(c["lat"], c["lon"], e["lat"], e["lon"]) > 15 for e in escolhidas):
            escolhidas.append({"nome": c["nome"], "lat": c["lat"], "lon": c["lon"], "capital": bool(c.get("capital")),
                               "obrigatoria": bool(c.get("obrigatoria"))})
    return escolhidas[:maximo]


def capitais_da_regiao(ufs, municipios, fixas=()):
    """Capitais (sempre) e, se couberem, as cidades do cidades_mapa.csv da região."""
    capitais = [{"nome": m["nome"], "lat": m["lat"], "lon": m["lon"], "capital": True}
                for m in municipios if m["capital"] and m["uf"] in ufs]
    extras = [{"nome": c["nome"], "lat": c["lat"], "lon": c["lon"]} for c in fixas
              if c.get("uf") in ufs and all(_km(c["lat"], c["lon"], k["lat"], k["lon"]) > 15 for k in capitais)]
    return capitais + extras


def cidades_perto_do_ponto(lat, lon, extent, municipios, principais=(), minimo=2, fixas=()):
    """Cidades de referência para o mapa de um ponto: até 2 referências grandes do
    quadro (capital ou cidade principal) e as sedes mais próximas do ponto, bem
    espaçadas, somando 3 ou 4. Fora das bordas, para o nome não sair cortado."""
    x0, x1, y0, y1 = extent
    mx, my = 0.07 * (x1 - x0), 0.06 * (y1 - y0)
    dentro = [dict(m, dist=_km(lat, lon, m["lat"], m["lon"])) for m in municipios
              if x0 + mx <= m["lon"] <= x1 - mx and y0 + my <= m["lat"] <= y1 - my]
    grandes = {_sem_acento(c["nome"]): c for c in principais}
    for m in dentro:
        c = grandes.get(_sem_acento(m["nome"]))
        minha = any(_km(f["lat"], f["lon"], m["lat"], m["lon"]) < 3 for f in fixas)  # do cidades_mapa.csv
        m["peso"] = 2 if m["capital"] or minha else 1 if c and _km(c["lat"], c["lon"], m["lat"], m["lon"]) < 30 else 0
    escolhidas = []
    livre = lambda m, espaco, perto: (m not in escolhidas and m["dist"] >= perto and
                                      all(_km(m["lat"], m["lon"], e["lat"], e["lon"]) >= espaco for e in escolhidas))
    for m in sorted((m for m in dentro if m["peso"]), key=lambda m: (-m["peso"], m["dist"])):
        if len(escolhidas) < 2 and livre(m, 40, 3):  # capital ou cidade principal: vale mesmo bem perto
            escolhidas.append(m)
    alvo = 4 if escolhidas else 3
    for espaco, perto in ((40, 8), (25, 8), (12, 3), (0, 0)):  # afrouxa até ter o mínimo
        for m in sorted(dentro, key=lambda m: m["dist"]):
            if len(escolhidas) >= alvo:
                break
            if livre(m, espaco, perto):
                escolhidas.append(m)
        if len(escolhidas) >= minimo:
            break
    return [{"nome": m["nome"], "lat": m["lat"], "lon": m["lon"]} for m in escolhidas]


def remover_grupos_orfaos(saida, grupos, gerados=()):
    """Apaga pastas de grupo que não estão mais no grupos.json e, nos grupos
    gerados agora, os mapas por mesorregião que deixaram de ser gerados."""
    import shutil
    validos = {k.casefold() for k in grupos}
    gerados = {os.path.normpath(g) for g in gerados}
    try:
        pastas = sorted(os.listdir(saida))
    except OSError:
        return
    for nome in pastas:
        pasta = os.path.join(saida, nome)
        info = _ler_regiao_json(pasta)
        if not info or info.get("tipo") != "grupo":
            continue
        if str(info.get("nome", "")).casefold() not in validos:
            shutil.rmtree(pasta)
            print(f"Removida a pasta {nome}/: o grupo {info.get('nome')} não está mais em grupos.json.")
            continue
        if os.path.normpath(nome) not in gerados:
            continue  # grupo não gerado nesta execução: não mexe
        for sub in sorted(os.listdir(pasta)):
            caminho = os.path.join(pasta, sub)
            sub_info = _ler_regiao_json(caminho) if os.path.isdir(caminho) else None
            if sub_info and sub_info.get("tipo") == "grupo" and os.path.normpath(os.path.join(nome, sub)) not in gerados:
                shutil.rmtree(caminho)
                print(f"Removida a pasta {nome}/{sub}/: mapa por mesorregião que não é mais gerado.")


def _area_anel(anel):
    xy = np.asarray(anel, dtype=float)
    return 0.5 * abs(np.dot(xy[:, 0], np.roll(xy[:, 1], 1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], 1)))


def ponto_para_rotulo(regiao, evitar=()):
    """Ponto bem dentro do maior polígono, longe da borda e dos pontos do grupo."""
    from matplotlib.path import Path
    anel = np.asarray(max(regiao["poligonos"], key=_area_anel), dtype=float)
    (lo0, la0), (lo1, la1) = anel.min(0), anel.max(0)
    gx, gy = np.meshgrid(np.linspace(lo0, lo1, 48), np.linspace(la0, la1, 48))
    cand = np.c_[gx.ravel(), gy.ravel()]
    cand = cand[Path(anel).contains_points(cand)]
    if not len(cand):
        return float(anel[:, 0].mean()), float(anel[:, 1].mean())
    borda = anel[:: max(1, len(anel) // 400)]
    a, b = borda[:-1], borda[1:]
    ab = b - a
    t = np.clip(((cand[:, None, :] - a) * ab).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-12), 0, 1)
    d_borda = np.sqrt((((a + t[..., None] * ab) - cand[:, None, :]) ** 2).sum(-1)).min(1)
    nota = d_borda
    if len(evitar):
        ev = np.asarray(evitar, dtype=float)
        nota = np.minimum(d_borda, 0.8 * np.sqrt(((cand[:, None, :] - ev) ** 2).sum(-1)).min(1))
    lon, lat = cand[int(np.argmax(nota))]
    return float(lon), float(lat)


# =========================================================================
# ECMWF: download e processamento (genérico por parâmetro)
# =========================================================================
# Fontes do ECMWF Open Data, em ordem inicial de preferência. Os espelhos em
# nuvem (aws/azure/google) não têm o limite de 500 conexões do portal
# principal. 'ecmwf' (a origem) fica por último, como reserva. Ajustável por
# --fonte. Durante a execução, a fonte que entrega um arquivo passa para o
# início da lista e é a primeira tentada no arquivo seguinte.
FONTES = ["aws", "azure", "google", "ecmwf"]

# Política de tentativas. Por padrão, o Client do ecmwf-opendata faz até 500
# tentativas com 120 s de pausa em CADA requisição (o .index consultado antes
# de cada arquivo, o HEAD e o GET). Com "503 Slow Down" o script ficava muitos
# minutos preso na mesma fonte antes de trocar. Agora a biblioteca desiste
# cedo, o script troca de fonte e, se nenhuma entregar, espera e dá outra volta
# — sempre pedindo a MESMA rodada.
TENTATIVAS_POR_REQUISICAO = 3              # por requisição, dentro da biblioteca
PAUSA_REQUISICAO_S = 5                     # pausa entre essas tentativas
PAUSA_FONTE_S = 300                        # fonte com 503/429/erro de rede vai p/ o fim da fila
PAUSAS_ENTRE_VOLTAS_S = (30, 60, 120, 240)  # esperas entre voltas completas nas fontes
TIMEOUT_HTTP_S = (20, 120)                 # (conectar, ficar sem receber bytes)
ORIGEM = "ecmwf"                           # os espelhos só copiam o que a origem publica


class DadoAusente(RuntimeError):
    """O arquivo não existe (404 ou índice sem o campo): rodada ainda não publicada."""


class FontesIndisponiveis(RuntimeError):
    """O arquivo pode existir, mas nenhuma fonte o entregou (503/429/rede)."""


_CLIENTES = {}        # fonte -> Client reaproveitado (sessão HTTP e token SAS do Azure)
_PAUSADA_ATE = {}     # fonte -> time.monotonic() até quando fica no fim da fila
_ULTIMA_FONTE = []    # última fonte que entregou (só para o log)
_AVISOS = set()


def intervalo_brasilia(data):
    """Dia civil [00:00, 00:00 seguinte) sempre em America/Sao_Paulo."""
    inicio = dt.datetime.combine(data, dt.time.min, tzinfo=BRASILIA)
    fim = dt.datetime.combine(data + dt.timedelta(days=1), dt.time.min, tzinfo=BRASILIA)
    return inicio, fim


def _utc(valor):
    if valor.tzinfo is None:
        valor = valor.replace(tzinfo=UTC)
    return valor.astimezone(UTC)


def _horas(rodada, instante):
    return (_utc(instante) - _utc(rodada)).total_seconds() / 3600.0


def vizinhos_step(horas):
    """Limites nativos; após 144 h, a meia-noite de Brasília exige interpolação."""
    if not 0 <= horas <= STEPS_ECMWF[-1]:
        raise ValueError(f"Horário fora da rodada: {horas:g} h")
    pos = int(np.searchsorted(STEPS_ECMWF, horas))
    acima = STEPS_ECMWF[pos]
    if math.isclose(acima, horas, abs_tol=1e-8):
        return acima, acima, 0.0
    abaixo = STEPS_ECMWF[pos - 1]
    return abaixo, acima, (horas - abaixo) / (acima - abaixo)


def _novo_cliente(fonte):
    """Client com tentativas internas curtas e timeout em todas as requisições."""
    import inspect
    import requests
    from ecmwf.opendata import Client

    class _ComTimeout(requests.adapters.HTTPAdapter):
        # A biblioteca não passa timeout: uma conexão parada travaria o job.
        def send(self, request, **kw):
            if kw.get("timeout") is None:
                kw["timeout"] = TIMEOUT_HTTP_S
            return super().send(request, **kw)

    extras = {"maximum_retries": TENTATIVAS_POR_REQUISICAO,
              "retry_after": PAUSA_REQUISICAO_S,
              # Um Retry-After do servidor pode pedir minutos; é melhor trocar de fonte.
              "use_server_retry_after": False}
    aceitos = inspect.signature(Client.__init__).parameters
    faltando = [k for k in extras if k not in aceitos]
    if faltando and "versao" not in _AVISOS:
        _AVISOS.add("versao")
        print(f"  AVISO: ecmwf-opendata sem {', '.join(faltando)}; as tentativas internas "
              "não serão limitadas. Atualize: pip install -U ecmwf-opendata")
    cliente = Client(source=fonte, model="ifs", resol="0p25", infer_stream_keyword=False,
                     **{k: v for k, v in extras.items() if k in aceitos})
    adaptador = _ComTimeout()
    cliente.session.mount("https://", adaptador)
    cliente.session.mount("http://", adaptador)
    return cliente


def _status_http(e):
    return getattr(getattr(e, "response", None), "status_code", None)


def _arquivo_ausente(e):
    """404 ou índice sem o campo: o arquivo não existe (ainda) nesta fonte."""
    if _status_http(e) == 404:
        return True
    return isinstance(e, ValueError) and "Cannot find index entries" in str(e)


def _resumo_erro(e):
    """Mensagem curta para o log, sem URLs com token SAS."""
    status = _status_http(e)
    if status is not None:
        return f"HTTP {status} {getattr(e.response, 'reason', '') or ''}".strip()
    texto = re.sub(r"\?\S*", "?…", str(e))
    return f"{type(e).__name__}: {texto[:160]}"


def _ordem_fontes():
    """Fontes livres na ordem de preferência; as pausadas vão para o fim."""
    agora = time.monotonic()
    livres = [f for f in FONTES if _PAUSADA_ATE.get(f, 0.0) <= agora]
    pausadas = sorted((f for f in FONTES if f not in livres), key=lambda f: _PAUSADA_ATE[f])
    return livres + pausadas


def baixar(param, step, grib_file, data_rodada, hora_rodada):
    """Baixa um campo de UMA rodada fixa (data e hora explícitas, nunca 'latest').

    Todas as fontes recebem exatamente a mesma rodada. A fonte que entrega
    passa a ser a primeira da fila; a que responde 503/429 ou falha na rede vai
    para o fim da fila por PAUSA_FONTE_S. Levanta DadoAusente quando o arquivo
    não existe e FontesIndisponiveis quando ele existe mas nenhuma fonte entregou.
    """
    kw = dict(type="fc", stream="oper", param=param, step=step,
              target=grib_file, date=data_rodada.strftime("%Y%m%d"), time=hora_rodada)
    rotulo = f"{param}/{step} h"
    voltas = len(PAUSAS_ENTRE_VOLTAS_S) + 1
    ultimo = None
    for volta in range(voltas):
        tentadas = _ordem_fontes()
        ausentes = []
        for fonte in tentadas:
            try:
                if fonte not in _CLIENTES:
                    _CLIENTES[fonte] = _novo_cliente(fonte)
                if os.path.exists(grib_file):
                    os.remove(grib_file)  # não retomar download parcial de outra fonte
                _CLIENTES[fonte].retrieve(**kw)
                if not os.path.isfile(grib_file) or os.path.getsize(grib_file) == 0:
                    raise OSError("arquivo baixado vazio")
            except Exception as e:
                ultimo = e
                if _arquivo_ausente(e):
                    ausentes.append(fonte)
                    print(f"    ({rotulo} ainda não está em {fonte}; tentando próxima)")
                else:
                    _PAUSADA_ATE[fonte] = time.monotonic() + PAUSA_FONTE_S
                    _CLIENTES.pop(fonte, None)  # recria sessão (e token SAS) depois
                    print(f"    (fonte {fonte}: {_resumo_erro(e)}; fica no fim da fila "
                          f"por {PAUSA_FONTE_S // 60} min, tentando próxima)")
                continue
            FONTES.remove(fonte)
            FONTES.insert(0, fonte)
            _PAUSADA_ATE.pop(fonte, None)
            if _ULTIMA_FONTE[-1:] != [fonte]:
                _ULTIMA_FONTE[:] = [fonte]
                print(f"    usando fonte {fonte} a partir de {rotulo}")
            return
        # Os espelhos só têm o que a origem publicou: 404 na origem basta.
        if len(ausentes) == len(tentadas) or ORIGEM in ausentes:
            raise DadoAusente(f"{rotulo} não publicado (ausente em "
                              f"{', '.join(ausentes)})") from ultimo
        if volta < voltas - 1:
            espera = PAUSAS_ENTRE_VOLTAS_S[volta]
            print(f"    {rotulo}: nenhuma fonte entregou; nova volta em {espera} s "
                  f"({volta + 2}/{voltas}), mesma rodada")
            time.sleep(espera)
    raise FontesIndisponiveis(f"{rotulo}: nenhuma fonte entregou após {voltas} voltas "
                              f"(último erro: {_resumo_erro(ultimo)})") from ultimo


def ler_grib(grib_file, param, dominio, rodada, step):
    """Valida rodada/horário, normaliza coordenadas e carrega o domínio completo."""
    import xarray as xr
    aliases = {"tp": ("tp",), "2t": ("t2m", "2t"), "tcc": ("tcc",)}
    with xr.open_dataset(grib_file, engine="cfgrib",
                         backend_kwargs={"indexpath": ""}) as ds:
        nome = next((n for n in aliases[param] if n in ds.data_vars), None)
        if nome is None:
            raise ValueError(f"Parâmetro {param} ausente no GRIB: {list(ds.data_vars)}")
        da = ds[nome].squeeze(drop=False)
        for coord, esperado in (("time", rodada),
                                ("valid_time", rodada + dt.timedelta(hours=step))):
            if coord not in da.coords:
                raise ValueError(f"GRIB sem {coord}; não é possível validar o período")
            valor = np.asarray(da.coords[coord].values)
            if valor.size != 1:
                raise ValueError(f"Mais de um {coord} no GRIB")
            recebido = valor.reshape(-1)[0].astype("datetime64[s]").astype(dt.datetime)
            if _utc(recebido) != _utc(esperado):
                raise ValueError(f"GRIB incompatível: {coord}={recebido}, esperado={esperado}")
        da = da.assign_coords(longitude=(((da.longitude + 180) % 360) - 180))
        da = da.sortby("longitude").sortby("latitude", ascending=False)
        lo0, lo1, la0, la1 = dominio
        rec = da.sel(latitude=slice(la1, la0), longitude=slice(lo0, lo1))
        rec = rec.transpose("latitude", "longitude")
        lons = np.asarray(rec.longitude.values, dtype="float64")
        lats = np.asarray(rec.latitude.values, dtype="float64")
        arr = np.asarray(rec.values, dtype="float32").copy()
        unidades = str(da.attrs.get("units", "")).lower()
    if lons.size < 2 or lats.size < 2 or not np.isfinite(arr).all():
        raise ValueError("Grade vazia ou com dados ausentes no domínio solicitado")
    if param == "tp":
        if unidades not in ("mm", "kg m**-2", "kg m-2"):
            arr *= 1000.0
    elif param == "2t":
        if unidades not in ("c", "°c", "degc", "celsius"):
            arr -= 273.15
    elif param == "tcc":
        if unidades not in ("%", "percent", "percentage"):
            arr *= 100.0
        arr = np.clip(arr, 0.0, 100.0)
    return lons, lats, arr


def dominio_dos_alvos(alvos):
    """Uma célula extra em cada lado garante preenchimento até a moldura."""
    exts = [alvo[2] for alvo in alvos if alvo[2] is not None]
    if not exts:
        return (LON_MIN, LON_MAX, LAT_MIN, LAT_MAX)
    return (math.floor(min(e[0] for e in exts) * 4) / 4 - 0.5,
            math.ceil(max(e[1] for e in exts) * 4) / 4 + 0.5,
            math.floor(min(e[2] for e in exts) * 4) / 4 - 0.5,
            math.ceil(max(e[3] for e in exts) * 4) / 4 + 0.5)


class CamposECMWF:
    """Cache por rodada, resolução, domínio, parâmetro e passo; campos reutilizados."""
    def __init__(self, rodada, dominio, cache_dir=None):
        self.rodada = _utc(rodada)
        self.dominio = tuple(dominio)
        self.memoria = {}
        self.lons = self.lats = None
        assinatura = hashlib.sha256(json.dumps(self.dominio).encode()).hexdigest()[:12]
        self.pasta = (os.path.join(cache_dir, "brasilia_v1",
                      self.rodada.strftime("%Y%m%dT%H00Z"), assinatura) if cache_dir else None)
        if self.pasta:
            os.makedirs(self.pasta, exist_ok=True)

    def nativo(self, param, step):
        chave = (param, int(step))
        if chave in self.memoria:
            return self.memoria[chave]
        cp = os.path.join(self.pasta, f"{param}_{step:03d}.npz") if self.pasta else None
        campo = None
        if cp and os.path.isfile(cp):
            try:
                with np.load(cp, allow_pickle=False) as c:
                    if (str(c["rodada"]) != self.rodada.isoformat() or
                            int(c["step"]) != step or str(c["param"]) != param):
                        raise ValueError("metadados de cache incompatíveis")
                    campo = (c["lons"].copy(), c["lats"].copy(), c["dados"].copy())
            except (ValueError, OSError, KeyError):
                campo = None
        if campo is None:
            import tempfile
            with tempfile.TemporaryDirectory(prefix="ecmwf_") as tmp:
                grib = os.path.join(tmp, "campo.grib2")
                baixar(param, step, grib, self.rodada.date(), self.rodada.hour)
                campo = ler_grib(grib, param, self.dominio, self.rodada, step)
            if cp:
                temporario = cp + ".tmp.npz"
                np.savez_compressed(temporario, lons=campo[0], lats=campo[1], dados=campo[2],
                                    rodada=self.rodada.isoformat(), step=step, param=param)
                os.replace(temporario, cp)
        lo, la, arr = campo
        if (len(lo) < 2 or len(la) < 2 or arr.shape != (len(la), len(lo)) or
                not np.isfinite(arr).all()):
            raise ValueError(f"Campo inválido: {param}/{step} h")
        if self.lons is not None and (not np.array_equal(lo, self.lons) or
                                      not np.array_equal(la, self.lats)):
            raise ValueError("Grades diferentes na mesma rodada")
        self.lons, self.lats = lo, la
        self.memoria[chave] = arr
        return arr

    def em(self, param, instante):
        h = _horas(self.rodada, instante)
        a, b, peso = vizinhos_step(h)
        primeiro = self.nativo(param, a)
        return primeiro if a == b else primeiro * (1 - peso) + self.nativo(param, b) * peso


def escolher_rodada(hoje, dias, vars_sel, dominio, cache_dir=None, rodada_fixa=None):
    """Mais recente 00/12 UTC iniciada antes de 00 h BRT de hoje e disponível."""
    inicio, _ = intervalo_brasilia(hoje)
    _, fim = intervalo_brasilia(hoje + dt.timedelta(days=max(dias)))
    primeira = dt.datetime.combine(hoje, dt.time.min, tzinfo=UTC)
    candidatas = ([_utc(rodada_fixa)] if rodada_fixa else
                  [primeira - dt.timedelta(hours=12 * i) for i in range(4)])
    parametro = "tp" if "chuva" in vars_sel else ("2t" if set(vars_sel) & {"tmin", "tmax"} else "tcc")
    erros = []
    for rodada in candidatas:
        if rodada > _utc(inicio) or rodada.hour not in (0, 12) or rodada.minute or rodada.second:
            erros.append(f"{rodada.isoformat()}: não cobre o início do dia ou não é rodada 00/12 UTC")
            continue
        print(f"Conferindo rodada {rodada.isoformat()}...")
        try:
            campos = CamposECMWF(rodada, dominio, cache_dir)
            _, ultimo_step, _ = vizinhos_step(_horas(rodada, fim))
            campos.nativo(parametro, ultimo_step)
            return campos
        except FontesIndisponiveis as e:
            # Servidor ocupado não é rodada inexistente: não recua para uma
            # previsão mais antiga. O cache guarda o que já foi baixado.
            raise RuntimeError(f"rodada {rodada.isoformat()} não pôde ser conferida porque "
                               f"as fontes não responderam ({e}). Rode de novo em alguns "
                               "minutos.") from e
        except Exception as e:
            erros.append(f"{rodada.isoformat()}: {e}")
            print(f"  Rodada indisponível: {e}")
    raise RuntimeError("Nenhuma rodada disponível cobre os dias completos de Brasília. " + " | ".join(erros))


def _nos_periodo(rodada, inicio, fim):
    a, b = _horas(rodada, inicio), _horas(rodada, fim)
    return [a] + [s for s in STEPS_ECMWF if a < s < b] + [b]


def calcular_dia(campos, data, hoje, vars_sel):
    """Produtos do dia local completo; precipitação acumulada começa em hoje 00 h BRT."""
    inicio, fim = intervalo_brasilia(data)
    inicio_acum, _ = intervalo_brasilia(hoje)
    nos = _nos_periodo(campos.rodada, inicio, fim)
    chuva_interp = any(vizinhos_step(_horas(campos.rodada, t))[0] !=
                      vizinhos_step(_horas(campos.rodada, t))[1] for t in (inicio, fim))
    resultados = {}
    if "chuva" in vars_sel:
        fim_tp = campos.em("tp", fim)
        resultados["chuva_dia"] = np.maximum(fim_tp - campos.em("tp", inicio), 0)
        resultados["chuva_acumulado"] = np.maximum(fim_tp - campos.em("tp", inicio_acum), 0)
    if set(vars_sel) & {"tmin", "tmax"}:
        # Somente instantes dentro do dia: 00 h do dia seguinte é excluída.
        valores = [campos.em("2t", campos.rodada + dt.timedelta(hours=h)) for h in nos[:-1]]
        if "tmin" in vars_sel:
            resultados["tmin"] = np.minimum.reduce(valores)
        if "tmax" in vars_sel:
            resultados["tmax"] = np.maximum.reduce(valores)
    if "nuvem" in vars_sel:
        valores = [campos.em("tcc", campos.rodada + dt.timedelta(hours=h)) for h in nos]
        integral = sum((valores[i] + valores[i+1]) * (nos[i+1] - nos[i]) / 2
                       for i in range(len(nos) - 1))
        resultados["nuvem"] = np.clip(integral / (nos[-1] - nos[0]), 0, 100)
    metadados = {
        "data": data.isoformat(), "dia_semana": DIAS_SEMANA[data.weekday()],
        "inicio_brasilia": inicio.isoformat(), "fim_brasilia_exclusivo": fim.isoformat(),
        "inicio_utc": _utc(inicio).isoformat(), "fim_utc_exclusivo": _utc(fim).isoformat(),
        "inicio_acumulado_brasilia": inicio_acum.isoformat(),
        "chuva_limites_interpolados": chuva_interp,
        "temperatura": "mínima/máxima estimadas entre amostras dentro do dia",
        "nuvem": "média diária ponderada pelo tempo, integração trapezoidal",
    }
    return resultados, metadados


# =========================================================================
# FIGURA
# =========================================================================
def nome_no_mapa(regiao, estados=None):
    """Nome completo da área e UF, sem repetir uma sigla já presente no KML."""
    if regiao is None:
        return "Brasil"
    if regiao.get("nome_mapa"):  # grupo de pontos: "AMAGGI — Mato Grosso"
        return regiao["nome_mapa"]
    nome = " ".join(regiao["nome"].split())
    uf = uf_sigla(regiao, estados)
    if uf:
        if regiao.get("tipo") == "estado" or nome.upper() == uf:
            nome = UF_NOMES[uf]
        else:
            nome = re.sub(rf"\s*(?:[-–—/]\s*{uf}|\({uf}\))$", "", nome,
                          flags=re.IGNORECASE).strip()
        return f"{nome} — {uf}"
    return nome


def prefixo_png(regiao, estados, tipo, dias):
    """Prefixo estável por área/produto/horizonte, com caracteres portáveis."""
    if regiao is None:
        alvo = "brasil"
    elif regiao.get("tipo") in ("regiao", "ponto"):
        alvo = regiao["tipo"] + "_" + (re.sub(r"[^a-z0-9]+", "_", _sem_acento(regiao["nome"])).strip("_") or "sem_nome")
    else:
        uf = uf_sigla(regiao, estados)
        nome = UF_NOMES.get(uf, regiao["nome"]) if regiao.get("tipo") == "estado" else regiao["nome"]
        slug = re.sub(r"[^a-z0-9]+", "_", _sem_acento(nome)).strip("_") or "regiao"
        alvo = f"{uf}_{slug}" if uf else slug
    return f"ecmwf_{alvo}_{tipo}_{dias}d"


def nome_png(regiao, estados, tipo, dias, hoje):
    data = hoje + dt.timedelta(days=dias)
    periodo = (f"{hoje.isoformat()}_a_{data.isoformat()}" if tipo == "chuva_acumulado"
               else data.isoformat())
    return f"{prefixo_png(regiao, estados, tipo, dias)}_{periodo}.png"


def limpar_png_substituidos(pasta, prefixo, antigo, atual):
    """Retira só versões anteriores deste mapa após concluir toda a geração.

    Reconhece o nome legado exato e o prefixo gerado com datas ISO válidas.
    Outros produtos, horizontes, arquivos e subpastas são preservados.
    """
    removidos = 0
    for item in os.scandir(pasta):
        if item.name == atual or not item.is_file(follow_symlinks=False):
            continue
        substituir = item.name == antigo
        if item.name.startswith(prefixo + "_") and item.name.endswith(".png"):
            datas = item.name[len(prefixo) + 1:-4].split("_a_")
            if len(datas) in (1, 2):
                try:
                    substituir = all(dt.date.fromisoformat(s).isoformat() == s for s in datas)
                except ValueError:
                    pass
        if substituir:
            os.remove(item.path)
            removidos += 1
    return removidos


def _quebrar_texto_mapa(texto, largura_px, renderer, tamanho, peso="normal"):
    """Quebra por palavras conforme a largura renderizada, sem cortar nomes."""
    from matplotlib.font_manager import FontProperties
    fonte = FontProperties(size=tamanho, weight=peso)
    linhas, linha = [], ""
    for palavra in texto.split():
        candidata = f"{linha} {palavra}".strip()
        largura, _, _ = renderer.get_text_width_height_descent(candidata, fonte, False)
        if linha and largura > largura_px:
            linhas.append(linha)
            linha = palavra
        else:
            linha = candidata
    return "\n".join(linhas + [linha])


def _caminho_poligono(regiao):
    from matplotlib.path import Path
    verts, codes = [], []
    for poly in regiao["poligonos"]:
        for i, (lon, lat) in enumerate(poly):
            verts.append((lon, lat))
            codes.append(Path.MOVETO if i == 0 else Path.LINETO)
        codes[-1] = Path.CLOSEPOLY
    return Path(verts, codes)


def _add_logo(fig, ax, caminho, pos, escala, alpha, fundo=True):
    """Sobrepõe a logo (PNG) num canto do mapa, preservando a proporção.
    'escala' = largura da logo como fração da largura do eixo.
    'fundo'  = desenha uma caixa branca atrás (útil p/ logo com transparência)."""
    import matplotlib.image as mpimg
    from matplotlib.offsetbox import OffsetImage, AnnotationBbox
    try:
        img = mpimg.imread(caminho)
    except Exception as e:
        print(f"    (aviso: não consegui ler a logo {caminho}: {e})")
        return None
    ax_w_in = fig.get_size_inches()[0] * ax.get_position().width
    alvo_px = max(escala * ax_w_in * fig.dpi, 1.0)
    zoom = alvo_px / img.shape[1]
    oi = OffsetImage(img, zoom=zoom, alpha=alpha)
    cantos = {
        "inferior-esquerda": (0.02, 0.02, (0.0, 0.0)),
        "inferior-direita":  (0.98, 0.02, (1.0, 0.0)),
        "superior-esquerda": (0.02, 0.98, (0.0, 1.0)),
        "superior-direita":  (0.98, 0.98, (1.0, 1.0)),
    }
    x, y, ba = cantos.get(pos, cantos["inferior-direita"])
    bboxprops = dict(facecolor="white", edgecolor="#c8c8c8", linewidth=0.8) if fundo else None
    ab = AnnotationBbox(oi, (x, y), xycoords="axes fraction",
                        box_alignment=ba, frameon=fundo, pad=0.5,
                        bboxprops=bboxprops, zorder=10)
    ax.add_artist(ab)
    return ab


CANTOS_LOGO = ("inferior-direita", "inferior-esquerda", "superior-direita", "superior-esquerda")


def _colocar_logos(fig, ax, renderer, pedidos, locais, escala, alpha, fundo):
    """Cada logo no canto pedido; se ele cobrir algum local, tenta os outros cantos e
    fica no primeiro livre (ou no que cobre menos). Duas logos nunca dividem o canto."""
    artistas, usados = [], set()
    for caminho, preferido in pedidos:
        melhor = None
        for canto in [preferido] + [c for c in CANTOS_LOGO if c != preferido]:
            if canto in usados:
                continue
            ab = _add_logo(fig, ax, caminho, canto, escala, alpha, fundo=fundo)
            if ab is None:
                break
            bb = ab.get_window_extent(renderer).padded(4)
            cobre = sum(1 for l in locais if bb.overlaps(l))
            if melhor is None or cobre < melhor[1]:
                if melhor:
                    melhor[0].remove()
                melhor = (ab, cobre, canto)
            else:
                ab.remove()
            if cobre == 0:
                break
        if melhor:
            artistas.append(melhor[0]); usados.add(melhor[2])
    return artistas


def _rotular_cidades(ax, renderer, cidades, obstaculos=(), pular=False, siglas=None):
    """Nome de cada cidade à direita (ou à esquerda, acima, abaixo) sem bater em outro
    nome, no ponto de outra cidade, nos obstáculos (ex.: triângulos dos pontos) nem sair
    do mapa. Devolve as caixas do ponto e do nome de cada cidade."""
    import matplotlib.patheffects as pe
    from matplotlib.transforms import Bbox
    halo = [pe.withStroke(linewidth=2.4, foreground="white")]
    eixo, caixas = ax.get_window_extent(renderer), []
    marcas = []
    for c in cidades:
        x, y = ax.transData.transform((c["lon"], c["lat"]))
        marcas.append(Bbox.from_extents(x - 6, y - 6, x + 6, y + 6))
    siglas = siglas if siglas is not None else []
    caixa_sigla = lambda t: t.get_window_extent(renderer).padded(2)
    for i, c in enumerate(cidades):
        x, y = ax.transData.transform((c["lon"], c["lat"]))
        marca = marcas[i]
        obrig = pular and (c.get("capital") or c.get("obrigatoria"))  # sempre entra e passa na frente das siglas
        if pular:  # só o que já entrou bloqueia; o ponto da cidade também precisa estar livre
            bloqueios = caixas + list(obstaculos) + ([] if obrig else [caixa_sigla(t) for t in siglas])
            if not obrig and any(marca.overlaps(o) for o in bloqueios):
                continue
        else:
            bloqueios = caixas + [m for k, m in enumerate(marcas) if k != i] + list(obstaculos)
        opcoes = [((5, 4), "left", "baseline"), ((-5, 4), "right", "baseline"),
                  ((0, 7), "center", "bottom"), ((0, -8), "center", "top")]
        if x > eixo.x0 + 0.7 * eixo.width:  # perto da borda direita: começa pela esquerda (como antes)
            opcoes[0], opcoes[1] = opcoes[1], opcoes[0]
        escolhido = reserva = None
        nota_reserva = None
        for off, ha, va in opcoes:
            t = ax.annotate(c["nome"], (c["lon"], c["lat"]), xytext=off, textcoords="offset points",
                            ha=ha, va=va, fontsize=11.5, fontweight="bold", color="black", zorder=7)
            t.set_path_effects(halo)
            bb = t.get_window_extent(renderer).padded(2)
            dentro = bb.x0 >= eixo.x0 and bb.x1 <= eixo.x1 and bb.y0 >= eixo.y0 and bb.y1 <= eixo.y1
            colisoes = sum(1 for o in bloqueios if bb.overlaps(o))
            if dentro and not colisoes:
                escolhido = (t, bb)
                break
            nota = (not dentro, colisoes)  # capital sem lugar livre: a que menos atrapalha
            if reserva is None or (obrig and nota < nota_reserva):
                if reserva:
                    reserva[0].remove()
                reserva, nota_reserva = (t, bb), nota
            else:
                t.remove()
        if escolhido and reserva:
            reserva[0].remove()
        if pular and not escolhido:  # sem lugar livre: a cidade fica de fora
            if reserva:
                reserva[0].remove()
            continue
        escolhido = escolhido or reserva
        if pular:
            ax.plot(c["lon"], c["lat"], marker="o", markersize=5.5, markerfacecolor="black",
                    markeredgecolor="white", markeredgewidth=0.9, zorder=6)
        if obrig:  # a sigla que ficaria por baixo da capital sai (o nome da capital já diz o estado)
            for t in [t for t in siglas if caixa_sigla(t).overlaps(escolhido[1]) or caixa_sigla(t).overlaps(marca)]:
                t.remove(); siglas.remove(t)
        caixas += [marca, escolhido[1]]
    return caixas


def _cubica_eixo(v, fator, eixo):
    """Catmull-Rom ao longo de um eixo: passa exatamente pelos pontos da grade."""
    n = v.shape[eixo]
    if n < 2 or fator <= 1:
        return v
    pos = np.arange((n - 1) * fator + 1) / fator
    i = np.minimum(pos.astype(int), n - 2)
    t = (pos - i).astype(np.float32)
    forma = [1] * v.ndim
    forma[eixo] = t.size
    t = t.reshape(forma)
    pega = lambda k: np.take(v, np.clip(i + k, 0, n - 1), axis=eixo)
    p0, p1, p2, p3 = pega(-1), pega(0), pega(1), pega(2)
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)


def refinar_grade(lons, lats, dados, extent, px_largura=1000, px_altura=880):
    """Interpola o campo para uma grade mais fina só para desenhar.

    A grade do ECMWF tem 0,25° (~28 km); num mapa de mesorregião cada célula
    ocupa dezenas de pixels e as faixas de cor saem em degraus. A interpolação
    cúbica passa pelos valores do modelo (não cria nem apaga máximos) e deixa
    cada célula com ~4 px. É só visual: o detalhe continua sendo o do modelo.
    """
    if len(lons) < 2 or len(lats) < 2:
        return lons, lats, dados
    largura = (extent[1] - extent[0]) if extent else (lons.max() - lons.min())
    altura = (extent[3] - extent[2]) if extent else (lats.max() - lats.min())
    px_celula = max(px_largura * abs(lons[1] - lons[0]) / max(largura, 1e-6),
                    px_altura * abs(lats[1] - lats[0]) / max(altura, 1e-6))
    fator = int(min(16, max(1, math.ceil(px_celula / 4))))
    if fator == 1:
        return lons, lats, dados
    fino = _cubica_eixo(_cubica_eixo(np.asarray(dados, dtype=np.float32), fator, 1), fator, 0)
    fino = np.clip(fino, float(np.min(dados)), float(np.max(dados)))  # sem valores fora do campo
    novos_lons = np.linspace(lons[0], lons[-1], (len(lons) - 1) * fator + 1)
    novas_lats = np.linspace(lats[0], lats[-1], (len(lats) - 1) * fator + 1)
    return novos_lons, novas_lats, fino


def _arrays_poligonos(regiao):
    """Polígonos como arrays numpy com a caixa de cada um (calculado uma vez por região)."""
    cache = regiao.get("_arrays")
    if cache is None:
        cache = []
        for poly in regiao["poligonos"]:
            xy = np.asarray(poly, dtype=float)
            if len(xy) >= 2:
                cache.append((xy, xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()))
        regiao["_arrays"] = cache
    return cache


def _desenhar_contornos(ax, regioes, extent, tracejado=False, **estilo):
    """Todos os contornos numa só coleção de linhas, só com os polígonos que
    aparecem no quadro. Antes era uma linha por polígono (~260 por mapa)."""
    from matplotlib.collections import LineCollection
    segs = []
    for r in regioes:
        for xy, x0, x1, y0, y1 in _arrays_poligonos(r):
            if extent is None or not (x1 < extent[0] or x0 > extent[1] or y1 < extent[2] or y0 > extent[3]):
                segs.append(xy)
    if segs:
        ax.add_collection(LineCollection(segs, zorder=2, joinstyle="round",
                                         capstyle="butt" if tracejado else "projecting", **estilo),
                          autolim=False)


def _sobreposicao(a, b):
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


def _rotular_grupo(ax, renderer, grupo, obstaculos=()):
    """Triângulos nos pontos do grupo e rótulos que desviam uns dos outros e das logos."""
    import matplotlib.patheffects as pe
    from matplotlib.transforms import Bbox
    eixo = ax.get_window_extent(renderer)
    ocupado, disp = list(obstaculos), []
    for p in grupo["pontos"]:
        ax.plot(p["lon"], p["lat"], linestyle="none", marker="^", markersize=9,
                markerfacecolor="#111111", markeredgecolor="white", markeredgewidth=1.2, zorder=11)
        x, y = ax.transData.transform((p["lon"], p["lat"]))
        disp.append((x, y))
        ocupado.append(Bbox.from_extents(x - 9, y - 8, x + 9, y + 10))
    for nome, lon, lat in grupo.get("rotulos_contornos") or []:
        t = ax.annotate(nome, (lon, lat), ha="center", va="center", fontsize=8.5, fontstyle="italic",
                        color="#3a454c", zorder=5, linespacing=1.1)
        t.set_path_effects([pe.withStroke(linewidth=2.2, foreground="white")])
        ocupado.append(t.get_window_extent(renderer))
    candidatos = [(7, 4, "left", "bottom"), (7, -4, "left", "top"), (-7, 4, "right", "bottom"),
                  (-7, -4, "right", "top"), (0, 10, "center", "bottom"), (0, -10, "center", "top"),
                  (12, 0, "left", "center"), (-12, 0, "right", "center")]
    halo = [pe.withStroke(linewidth=2.8, foreground="white")]
    # Os pontos com vizinhos mais próximos escolhem posição primeiro.
    xy = np.asarray(disp)
    vizinhos = ((np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1)) < 60).sum(1)
                if len(xy) else [])
    for i in sorted(range(len(disp)), key=lambda k: -vizinhos[k]):
        p, melhor = grupo["pontos"][i], None
        for dx, dy, ha, va in candidatos:
            t = ax.annotate(p["nome"], (p["lon"], p["lat"]), xytext=(dx, dy), textcoords="offset points",
                            ha=ha, va=va, fontsize=11, fontweight="bold", color="#111111", zorder=12)
            t.set_path_effects(halo)
            bb = t.get_window_extent(renderer).padded(2)
            fora = bb.width * bb.height - _sobreposicao(bb, eixo)
            custo = sum(_sobreposicao(bb, o) for o in ocupado) + 3 * fora
            if melhor is None or custo < melhor[0]:
                if melhor is not None:
                    melhor[1].remove()
                melhor = (custo, t, bb)
            else:
                t.remove()
            if custo == 0:
                break
        ocupado.append(melhor[2])


def plotar(lons, lats, dados, titulo, periodo_txt, png_path, faixas,
           cor_acima=None, cor_abaixo=None, extend="max",
           extent=None, regiao=None, fundo=None, recortar=False, cidades=None,
           logo=None, logo_pos="inferior-direita", logo_escala=0.16, logo_alpha=1.0,
           logo_fundo=True, rodape="", suavizar=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    # Desenha somente a grade necessária, incluindo as células que cobrem
    # a moldura. Não amplia o enquadramento para além dos dados disponíveis.
    if extent is not None:
        if (extent[0] < min(lons) or extent[1] > max(lons) or
                extent[2] < min(lats) or extent[3] > max(lats)):
            raise ValueError("O domínio dos dados não cobre a moldura do mapa")
        ix0 = max(0, int(np.searchsorted(lons, extent[0])) - 1)
        ix1 = min(len(lons), int(np.searchsorted(lons, extent[1], side="right")) + 1)
        dentro = np.flatnonzero((lats >= extent[2]) & (lats <= extent[3]))
        if dentro.size:
            iy0, iy1 = max(0, dentro[0] - 1), min(len(lats), dentro[-1] + 2)
        else:
            meio = int(np.argmin(np.abs(lats - (extent[2] + extent[3]) / 2)))
            iy0, iy1 = max(0, meio - 1), min(len(lats), meio + 2)
        lons, lats, dados = lons[ix0:ix1], lats[iy0:iy1], dados[iy0:iy1, ix0:ix1]
    if suavizar:
        lons, lats, dados = refinar_grade(lons, lats, dados, extent)
    levels, cmap, norm, ticks = construir_colormap(faixas, cor_acima, cor_abaixo)
    lon2d, lat2d = np.meshgrid(lons, lats)

    fig, ax = plt.subplots(figsize=(10, 9), dpi=130)
    cs = ax.contourf(lon2d, lat2d, dados, levels=levels, cmap=cmap, norm=norm,
                     extend=extend, antialiased=True)

    if recortar and regiao is not None and regiao.get("poligonos"):
        clip = _caminho_poligono(regiao)
        patch = mpatches.PathPatch(clip, transform=ax.transData,
                                   facecolor="none", edgecolor="none")
        ax.add_patch(patch)
        if hasattr(cs, "collections"):
            for col in cs.collections:
                col.set_clip_path(patch)
        else:
            cs.set_clip_path(patch)

    # fundo: contorno fino dos ESTADOS (contexto). As outras mesorregiões não
    # entram aqui — só o fundo de estados e a região escolhida em destaque.
    e_ponto = regiao is not None and regiao.get("tipo") == "ponto"
    if fundo:  # no mapa do ponto os estados são a única referência: linha mais forte
        _desenhar_contornos(ax, fundo, extent, colors="black",
                            linewidths=1.1 if e_ponto else 0.5, alpha=0.8 if e_ponto else 0.55)
    # Grupo de pontos (ex.: AMAGGI): mesorregiões do estado em tracejado.
    grupo = regiao if regiao is not None and regiao.get("tipo") in ("grupo", "ponto") else None
    if grupo and grupo.get("contornos"):
        _desenhar_contornos(ax, grupo["contornos"], extent, tracejado=True, colors="#111111",
                            linewidths=1.15, alpha=0.9, linestyles=[(0, (6, 3))])
    if regiao is not None:
        _desenhar_contornos(ax, [regiao], extent, colors="black", linewidths=1.6)
    siglas_txt = []
    if regiao is not None and regiao.get("tipo") in ("regiao", "ponto"):  # sigla de cada estado
        import matplotlib.patheffects as pe
        for sigla, lon, lat in regiao.get("rotulos") or []:
            t = ax.annotate(sigla, (lon, lat), ha="center", va="center", fontsize=11 if e_ponto else 12,
                            fontweight="bold", color="#4a5560" if e_ponto else "#26323a", zorder=6)
            t.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])
            siglas_txt.append(t)

    # pontos de cidade (referência p/ localizar) — sempre por cima do resto
    # Estado e região têm muitas cidades: a que não couber fica de fora (ponto e nome
    # entram juntos, depois do desenho). Mesorregião e ponto: como antes.
    enxuto = regiao is not None and regiao.get("tipo") in ("estado", "regiao")
    for cidade in [] if enxuto else cidades or []:  # o nome entra depois do desenho, desviando dos outros
        ax.plot(cidade["lon"], cidade["lat"], marker="o", markersize=5.5, markerfacecolor="black",
                markeredgecolor="white", markeredgewidth=0.9, zorder=6)

    if extent is not None:
        ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    else:
        ax.set_xlim(float(lons.min()), float(lons.max()))
        ax.set_ylim(float(lats.min()), float(lats.max()))

    lat_med = np.deg2rad((ax.get_ylim()[0] + ax.get_ylim()[1]) / 2.0)
    ax.set_aspect(1.0 / max(np.cos(lat_med), 1e-3))

    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(1.0)

    # A legenda acompanha a altura real do mapa, inclusive em enquadramentos
    # largos/baixos; evita faixas brancas externas impostas pela colorbar.
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    cax = make_axes_locatable(ax).append_axes("right", size="4.5%", pad=0.12)
    cb = fig.colorbar(cs, cax=cax, ticks=ticks, extend=extend)
    cb.ax.tick_params(labelsize=15)
    cb.set_ticklabels(["%g" % t for t in ticks])

    # O aspecto geográfico e a legenda definem a largura útil do cabeçalho.
    # Ajusta nomes compridos em linhas completas, sem cobrir o mapa.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Logos depois do desenho (a posição final do mapa já está definida) e
    # antes dos rótulos do grupo, para os rótulos desviarem delas.
    # Nomes das cidades com as posições finais do mapa; depois as logos, num canto
    # que não cubra os locais (ponto, pontos do grupo, cidades e seus nomes).
    from matplotlib.transforms import Bbox
    marcas_grupo = []
    for p in (grupo or {}).get("pontos") or []:  # triângulos do ponto ou dos pontos do grupo
        x, y = ax.transData.transform((p["lon"], p["lat"]))
        marcas_grupo.append(Bbox.from_extents(x - 10, y - 9, x + 10, y + 11))
    caixas_cidades = _rotular_cidades(ax, renderer, cidades or [], marcas_grupo, pular=enxuto,
                                      siglas=siglas_txt if enxuto else None)
    locais = caixas_cidades + marcas_grupo
    pedidos = []
    if logo:
        pedidos.append((logo, logo_pos))
    logo_grupo = (regiao or {}).get("logo_grupo")
    if logo_grupo:
        pos_grupo = logo_grupo[1]
        if logo and pos_grupo == logo_pos:  # mesmo canto da logo principal: vai para o lado oposto
            pos_grupo = pos_grupo.replace("direita", "X").replace("esquerda", "direita").replace("X", "esquerda")
        pedidos.append((logo_grupo[0], pos_grupo))
    logos = _colocar_logos(fig, ax, renderer, pedidos, locais, logo_escala, logo_alpha, logo_fundo)
    if grupo:
        fig.canvas.draw()
        _rotular_grupo(ax, renderer, grupo, [a.get_window_extent(renderer).padded(4) for a in logos if a]
                       + caixas_cidades)
    largura_px = ax.get_window_extent(renderer).width
    nome_alvo = nome_no_mapa(regiao, fundo)
    cabecalho = _quebrar_texto_mapa(nome_alvo, largura_px, renderer, 14, "bold")
    subtitulo = _quebrar_texto_mapa(f"{titulo} · {periodo_txt}", largura_px,
                                   renderer, 11)
    if "\n" in subtitulo:
        subtitulo = (_quebrar_texto_mapa(titulo, largura_px, renderer, 11) + "\n" +
                     _quebrar_texto_mapa(periodo_txt, largura_px, renderer, 11))
    altura_subtitulo = (subtitulo.count("\n") + 1) * 11 * 1.3
    ax.set_title(cabecalho, fontsize=14, fontweight="bold",
                 pad=altura_subtitulo + 16, linespacing=1.15)
    ax.annotate(subtitulo, xy=(0.5, 1), xycoords="axes fraction",
                xytext=(0, 10), textcoords="offset points", ha="center", va="bottom",
                fontsize=11, color="#303844", linespacing=1.3)

    if rodape:
        ax.annotate(rodape, xy=(0, 0), xycoords="axes fraction",
                    xytext=(0, -13), textcoords="offset points",
                    fontsize=8, va="top", ha="left", linespacing=1.5)

    fig.savefig(png_path, bbox_inches="tight", facecolor="white",
                metadata={"Title": f"{nome_alvo} | {titulo} | {periodo_txt}",
                          "Source": "ECMWF", "Software": "gerar_previsao_regiao.py"})
    plt.close(fig)


# =========================================================================
# PERÍODO / RÓTULOS
# =========================================================================
def _fmt_dia(d):
    return f"{d.day}/{MESES_PT[d.month - 1]}/{str(d.year)[2:]}"


def periodo_acumulado(base, dias):
    fim = base + dt.timedelta(days=dias)
    return f"{_fmt_dia(base)} a {_fmt_dia(fim)}"


def periodo_diario(base, dias):
    data = base + dt.timedelta(days=dias)
    return f"{DIAS_SEMANA[data.weekday()]} — {_fmt_dia(data)}"


# =========================================================================
# CATÁLOGO DO PAINEL (painel_previsao.html lê <saida>/mapas.json)
# =========================================================================
VARIAVEIS_PAINEL = {  # id do produto -> (nome, unidade), na ordem do seletor
    "chuva_dia": ("Chuva do dia", "mm"),
    "chuva_acumulado": ("Chuva acumulada", "mm"),
    "tmin": ("Temperatura mínima", "°C"),
    "tmax": ("Temperatura máxima", "°C"),
    "nuvem": ("Nuvens — média diária", "%"),
}


def _caminho_painel(caminho):
    """Mesma regra do safePath() do painel: relativo, sem ':?#\\', termina em .png."""
    partes = caminho.split("/")
    return (len(caminho) < 1500 and caminho.lower().endswith(".png") and
            not re.search(r"[:\\?#\x00-\x1f]", caminho) and
            all(p and p not in (".", "..") for p in partes))


def escrever_catalogo(saida, alvos, estados, hoje, dias_dados, rodada, gerado_em):
    """Grava mapas.json só com PNGs que existem (escrita atômica).

    Numa execução parcial (ex.: só o AMAGGI), mantém as áreas que já estavam no
    catálogo do mesmo dia, para o painel não perder o restante.
    """
    regioes, ausentes, ignorados = [], 0, 0
    for subdir, regiao, _extent, _cids in alvos:
        pasta = subdir.replace(os.sep, "/")
        uf = uf_sigla(regiao, estados) if regiao else None
        mapas = {}
        for horizonte, d in dias_dados.items():
            for tipo, *_ in d["produtos"]:
                arquivo = nome_png(regiao, estados, tipo, horizonte, hoje)
                caminho = unicodedata.normalize("NFC", f"{pasta}/{arquivo}")
                if not _caminho_painel(caminho):
                    ignorados += 1
                elif not os.path.isfile(os.path.join(saida, subdir, arquivo)):
                    ausentes += 1
                else:
                    mapas.setdefault(tipo, {})[str(horizonte)] = caminho
        if not mapas:
            continue
        if regiao is None:
            item = {"id": "brasil", "nome": "Brasil", "tipo": "brasil"}
        else:
            nome = UF_NOMES.get(uf, regiao["nome"]) if regiao["tipo"] == "estado" else \
                " ".join(regiao["nome"].split())
            # O painel conhece brasil/estado/mesorregiao: o grupo entra como área da UF.
            tipo_painel = {"grupo": "mesorregiao", "regiao": "brasil", "ponto": "brasil"}.get(regiao["tipo"], regiao["tipo"])
            item = {"id": pasta, "nome": nome, "tipo": tipo_painel,
                    "rotulo": nome_no_mapa(regiao, estados)}
            if regiao["tipo"] in ("regiao", "ponto"):
                item["regiao_brasil"] = True
            if regiao["tipo"] == "grupo":
                item["grupo"] = True
            if uf:
                item.update(uf=uf, estado=UF_NOMES.get(uf, uf))
        item["mapas"] = mapas
        regioes.append(item)
    if ignorados:
        print(f"  AVISO: {ignorados} mapa(s) fora do catálogo por caracteres inválidos no caminho.")
    destino = os.path.join(saida, "mapas.json")
    try:
        with open(destino, encoding="utf-8") as fp:
            anterior = json.load(fp)
    except (OSError, ValueError):
        anterior = None
    mantidas = 0
    if (isinstance(anterior, dict) and anterior.get("versao") == 1
            and anterior.get("data_base") == hoje.isoformat()):
        novos = {r["id"] for r in regioes}
        for r in anterior.get("regioes") or []:
            if not isinstance(r, dict) or r.get("id") in novos or not isinstance(r.get("mapas"), dict):
                continue
            mapas = {}
            for tipo, por_dia in r["mapas"].items():
                if tipo not in VARIAVEIS_PAINEL or not isinstance(por_dia, dict):
                    continue
                ok = {d: c for d, c in por_dia.items() if isinstance(c, str) and _caminho_painel(c)
                      and str(d).isdigit() and os.path.isfile(os.path.join(saida, *c.split("/")))}
                if ok:
                    mapas[tipo] = ok
            if mapas:
                regioes.append(dict(r, mapas=mapas))
                mantidas += 1
    tipos = {t for r in regioes for t in r["mapas"]}
    variaveis = [{"id": k, "nome": n, "unidade": u}
                 for k, (n, u) in VARIAVEIS_PAINEL.items() if k in tipos]
    horizontes = sorted({int(d) for r in regioes for por_dia in r["mapas"].values() for d in por_dia})
    dias = [{"id": str(d), "data": (hoje + dt.timedelta(days=d)).isoformat(),
             "rotulo": periodo_diario(hoje, d), "acumulado": periodo_acumulado(hoje, d)}
            for d in horizontes]
    catalogo = {"versao": 1, "data_base": hoje.isoformat(), "gerado_em": gerado_em,
                "rodada_utc": rodada.isoformat(), "fonte": "ECMWF Open Data (IFS 0,25°)",
                "fuso": "America/Sao_Paulo", "mapas_ausentes": ausentes + ignorados,
                "dias": dias, "variaveis": variaveis, "regioes": regioes}
    temporario = destino + ".tmp"
    with open(temporario, "w", encoding="utf-8") as fp:
        json.dump(catalogo, fp, ensure_ascii=False, separators=(",", ":"))
        fp.write("\n")
    os.replace(temporario, destino)
    extra = f"; {mantidas} já publicadas hoje foram mantidas" if mantidas else ""
    print(f"Catálogo do painel: {destino} ({len(regioes)} áreas, {len(dias)} dias{extra})")


# =========================================================================
# GERAÇÃO EM PARALELO
# =========================================================================
_TRABALHO = {}


def numero_processos(pedido, tarefas):
    """0 = automático: todos os núcleos no GitHub; no computador, deixa um livre."""
    if pedido and pedido > 0:
        n = pedido
    else:
        n = os.cpu_count() or 1
        if not os.environ.get("GITHUB_ACTIONS"):
            n -= 1
    return max(1, min(n, 12, tarefas))


def _iniciar_trabalho(estado):
    """Roda uma vez em cada processo: guarda dados, geografia e opções."""
    global _TRABALHO
    import matplotlib
    matplotlib.use("Agg")
    _TRABALHO = estado


def _gerar_figura(tarefa):
    dias, i_alvo, i_prod = tarefa
    e = _TRABALHO
    d = e["dias_dados"][dias]
    subdir, regiao, extent, cids = e["alvos"][i_alvo]
    tipo, campo, titulo, per, faixas, c_a, c_b, ext_cb, rodape = d["produtos"][i_prod]
    outdir = os.path.join(e["saida"], subdir)
    arquivo_png = nome_png(regiao, e["fundo"], tipo, dias, e["hoje"])
    plotar(d["lons"], d["lats"], campo, titulo, per, os.path.join(outdir, arquivo_png), faixas,
           cor_acima=c_a, cor_abaixo=c_b, extend=ext_cb, extent=extent, regiao=regiao,
           fundo=e["fundo"], cidades=cids, rodape=rodape, **e["opcoes"])
    return outdir, prefixo_png(regiao, e["fundo"], tipo, dias), f"ecmwf_{tipo}_{dias}d.png", arquivo_png


# =========================================================================
# MAIN
# =========================================================================
VARS_VALIDAS = ["chuva", "tmin", "tmax", "nuvem"]


def main():
    # saída sem buffer: no GitHub Actions o log passa a aparecer em tempo real
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Previsão ECMWF por estado/mesorregião")
    ap.add_argument("--regiao", nargs="*", default=[],
                    help="uma ou mais regiões (nome/sigla/código). Ex.: --regiao SP MG")
    ap.add_argument("--regioes", default=None,
                    help="regiões separadas por ; (bom p/ nomes com espaço)")
    ap.add_argument("--sem-brasil", action="store_true",
                    help="NÃO gerar o Brasil inteiro (por padrão ele é sempre gerado)")
    ap.add_argument("--cache", default=".cache_ecmwf",
                    help="pasta de cache do dia (evita rebaixar). Padrão: .cache_ecmwf")
    ap.add_argument("--sem-cache", action="store_true",
                    help="desliga o cache (baixa sempre)")
    ap.add_argument("--kml", required=True, nargs="+",
                    help="um ou mais KML (ex.: estados.kml mesorregioes.kml)")
    ap.add_argument("--kml-meso", nargs="+", default=None,
                    help="KML(s) que contêm as mesorregiões; identificação explícita")
    ap.add_argument("--fundo", nargs="*", default=None,
                    help="KML(s) usados como contorno de fundo. Padrão: os que "
                         "tiverem 'estado' no nome do arquivo.")
    ap.add_argument("--fonte", nargs="+", default=None,
                    choices=["aws", "azure", "google", "ecmwf"],
                    help="fonte(s) do ECMWF, em ordem inicial de preferência "
                         "(padrão: aws azure google ecmwf — espelhos primeiro). "
                         "A fonte que responder passa a ser a primeira.")
    ap.add_argument("--vars", nargs="+", default=VARS_VALIDAS, choices=VARS_VALIDAS,
                    help="variáveis a gerar (padrão: todas)")
    ap.add_argument("--dias", nargs="+", type=int, default=list(range(8)),
                    help="dias a partir de hoje em Brasília: 0=hoje, 1=amanhã, até 7")
    ap.add_argument("--data-base", type=dt.date.fromisoformat, default=None,
                    help="data local de referência AAAA-MM-DD; padrão: hoje em Brasília")
    ap.add_argument("--rodada", default=None,
                    help="rodada UTC opcional, ex.: 2026-09-23T00:00:00Z; padrão: automática")
    ap.add_argument("--saida", default="saida_previsao", help="pasta de saída")
    ap.add_argument("--margem", type=float, default=1.0,
                    help="folga em graus ao redor da região no recorte da imagem")
    ap.add_argument("--processos", type=int, default=0,
                    help="mapas gerados ao mesmo tempo (padrão 0 = automático: um por núcleo; "
                         "no computador deixa um núcleo livre). 1 = um de cada vez")
    ap.add_argument("--sem-suavizar", action="store_true",
                    help="desenha a grade crua de 0,25° (por padrão o campo é interpolado só para ficar menos pixelado)")
    ap.add_argument("--recortar", action="store_true",
                    help="limita o preenchimento ao polígono da região")
    ap.add_argument("--todas-meso", action="store_true",
                    help="gera TODAS as mesorregiões identificadas, "
                         "em pastas <saida>/<UF>/<mesorregião>/")
    ap.add_argument("--todos-estados", action="store_true", default=True,
                    help="compatibilidade: os estados são sempre gerados em <saida>/<UF>/")
    ap.add_argument("--ponto", nargs=2, action="append", metavar=("NOME", "COORDENADA"),
                    help="mapas só em volta de um ponto, separados dos outros (pode repetir). "
                         "Ex.: --ponto \"Fazenda Boa Vista\" \"-15.601, -56.097\"")
    ap.add_argument("--cidades-mapa", default=CIDADES_MAPA_PADRAO,
                    help=f"CSV (nome,uf) com cidades que devem aparecer nos mapas (padrão: {CIDADES_MAPA_PADRAO})")
    ap.add_argument("--municipios", default=MUNICIPIOS_PADRAO,
                    help=f"CSV das sedes dos municípios, para as cidades de referência do mapa de um ponto "
                         f"(padrão: {MUNICIPIOS_PADRAO})")
    ap.add_argument("--raio", type=float, default=RAIO_PONTO_KM,
                    help=f"km para cada lado do ponto no modo --ponto (padrão: {RAIO_PONTO_KM})")
    ap.add_argument("--regioes-brasil", action="store_true",
                    help="gera também as 5 regiões do Brasil (Norte, Nordeste, Centro-Oeste, "
                         "Sudeste e Sul) em <saida>/regioes/<região>/")
    ap.add_argument("--sem-estados", action="store_true",
                    help="NÃO gerar os 27 estados (útil para rodar só um grupo, ex.: AMAGGI)")
    ap.add_argument("--grupo", nargs="+", default=None,
                    help="grupo(s) de pontos do grupos.json: nomes (ex.: AMAGGI), 'todos' ou 'nenhum'")
    ap.add_argument("--grupos", default=GRUPOS_PADRAO,
                    help=f"arquivo que define os grupos de pontos (padrão: {GRUPOS_PADRAO})")
    ap.add_argument("--somente-estrutura", action="store_true",
                    help="valida os KMLs e cria as pastas com sua identificação, "
                         "sem baixar previsão nem gerar mapas")
    ap.add_argument("--cidades", default=CIDADES_PADRAO,
                    help="arquivo de cidades (CSV nome,lat,lon ou KML de pontos); "
                         "mostra as que caem dentro da região focada")
    ap.add_argument("--cidade", action="append", default=[],
                    help="ponto avulso 'Nome,lat,lon' (repetível); sempre desenhado")
    ap.add_argument("--logo", default=None, help="PNG de logo para sobrepor ao mapa")
    ap.add_argument("--logo-pos", default="inferior-direita",
                    choices=["inferior-esquerda", "inferior-direita",
                             "superior-esquerda", "superior-direita"],
                    help="canto da logo (padrão: inferior-direita)")
    ap.add_argument("--logo-escala", type=float, default=0.16,
                    help="largura da logo como fração da largura do mapa (0..1)")
    ap.add_argument("--logo-alpha", type=float, default=1.0,
                    help="opacidade da logo (0..1)")
    ap.add_argument("--logo-sem-fundo", action="store_true",
                    help="não desenhar a caixa branca atrás da logo")
    args = ap.parse_args()

    vars_sel = list(dict.fromkeys(args.vars))  # únicas, mantendo ordem
    dias_sel = sorted(set(args.dias))
    if any(d < 0 or d > 7 for d in dias_sel):
        ap.error("--dias aceita 0 (hoje) a 7, sempre pelo horário de Brasília")
    if not math.isfinite(args.margem) or args.margem < 0:
        ap.error("--margem deve ser um número maior ou igual a zero")
    hoje = args.data_base or dt.datetime.now(BRASILIA).date()
    rodada_fixa = None
    if args.rodada:
        try:
            rodada_fixa = _utc(dt.datetime.fromisoformat(args.rodada.replace("Z", "+00:00")))
        except ValueError:
            ap.error("--rodada inválida; use AAAA-MM-DDTHH:00:00Z")

    global FONTES
    if args.fonte:
        FONTES = list(dict.fromkeys(args.fonte))
    print(f"Fontes ECMWF (ordem de tentativa): {', '.join(FONTES)}")

    pedidos = list(args.regiao)
    if args.regioes:
        pedidos += [p.strip() for p in args.regioes.split(";") if p.strip()]
    # Áreas escolhidas pela pasta, como a ferramenta manda: "pasta:SP/Campinas",
    # "pasta:SP", "pasta:regioes/Sul" ou "pasta:brasil". Sem ambiguidade de nome.
    pastas_escolhidas, regioes_escolhidas = [], []
    for p in [x for x in pedidos if x.lower().startswith("pasta:")]:
        pedidos.remove(p)
        v = unicodedata.normalize("NFC", p[6:].strip().strip("/"))
        if v.casefold() == "brasil":
            args.sem_brasil = False
        elif v.casefold().startswith("regioes/"):
            regioes_escolhidas.append(v.split("/", 1)[1].casefold())
        elif v:
            pastas_escolhidas.append(v)
    pedidos_grupo = [g.strip() for item in (args.grupo or []) for g in re.split(r"[;,\s]+", item) if g.strip()]
    if all(g.casefold() == "nenhum" for g in pedidos_grupo):
        pedidos_grupo = []
    if args.ponto:  # modo à parte: só os mapas em volta dos pontos
        if not 20 <= args.raio <= 1000:
            sys.exit("ERRO: --raio deve ficar entre 20 e 1000 km.")
        if pedidos or pedidos_grupo or args.todas_meso or args.regioes_brasil:
            print("  AVISO: com --ponto, só os mapas dos pontos são gerados; as outras áreas ficam de fora.")
        pedidos, pedidos_grupo = [], []
        args.sem_brasil, args.sem_estados, args.todas_meso, args.regioes_brasil = True, True, False, False
    caminho_grupos = args.grupos
    if not os.path.isfile(caminho_grupos) and not os.path.isabs(caminho_grupos):
        caminho_grupos = os.path.join(os.path.dirname(__file__), caminho_grupos)
    grupos = None
    if pedidos_grupo or (pedidos and os.path.isfile(caminho_grupos)):
        if not os.path.isfile(caminho_grupos):
            sys.exit(f"ERRO: {args.grupos} não encontrado. Ele define os grupos de pontos (ex.: AMAGGI); "
                     "coloque-o na raiz do repositório ou ajuste --grupos.")
        try:
            grupos = ler_grupos(caminho_grupos)
        except (ValueError, OSError) as e:
            if pedidos_grupo:
                sys.exit(f"ERRO em {args.grupos}: {e}")
            print(f"  AVISO: {args.grupos} ignorado ({e}).")
    if grupos and pedidos:
        # Nome de grupo digitado em Regiões (ex.: AMAGGI) vale como grupo.
        nomes_grupo = {k.casefold() for k in grupos}
        em_regioes = [p for p in pedidos if p.strip().casefold() in nomes_grupo]
        if em_regioes:
            print(f"'{'; '.join(em_regioes)}' é grupo de pontos: gerando como grupo, não como região.")
            pedidos = [p for p in pedidos if p.strip().casefold() not in nomes_grupo]
            pedidos_grupo += [p.strip() for p in em_regioes]
    if (not pedidos and args.sem_brasil and not args.todas_meso and args.sem_estados and not pedidos_grupo
            and not args.ponto and not pastas_escolhidas and not regioes_escolhidas):
        sys.exit("Nada a gerar: sem regiões, grupos, Brasil, estados ou mesorregiões.")

    try:
        regioes, fundo_regioes, mesos = carregar_geografia(
            args.kml, args.fundo, args.kml_meso)
    except (ValueError, OSError, ET.ParseError) as e:
        sys.exit(f"ERRO nos KMLs: {e}")
    print(f"Total: {len(regioes)} região(ões) disponível(is) para busca")
    if args.todas_meso and not mesos:
        sys.exit("ERRO: nenhuma mesorregião identificada. Confira o conteúdo de "
                 "mesorregioes.kml e use --kml-meso mesorregioes.kml. "
                 "O arquivo deve conter um Placemark com polígono por região.")
    if args.todos_estados and not fundo_regioes:
        sys.exit("ERRO: nenhum estado identificado. Informe --fundo estados.kml.")
    if fundo_regioes:
        arqs = sorted({r["arquivo"] for r in fundo_regioes})
        print(f"Fundo (contorno de estados): {', '.join(arqs)} "
              f"({len(fundo_regioes)} polígono(s))")
    else:
        print("Fundo: sem estados. As mesorregiões mantêm sua classificação.")

    # cidades de referência
    cidades_arquivo = []
    if args.cidades:
        caminho_cidades = args.cidades
        if not os.path.isfile(caminho_cidades) and not os.path.isabs(caminho_cidades):
            caminho_cidades = os.path.join(os.path.dirname(__file__), caminho_cidades)
        if os.path.isfile(caminho_cidades):
            try:
                cidades_arquivo = ler_cidades(caminho_cidades)
            except (ValueError, OSError) as e:
                sys.exit(f"ERRO nas cidades: {e}")
            print(f"Cidades: {len(cidades_arquivo)} ponto(s) de {caminho_cidades}")
        elif args.todas_meso or any("/" in p for p in pastas_escolhidas) or any(
                r["tipo"] == "mesorregiao" for r in (selecionar_regiao(regioes, p, avisar=False) for p in pedidos) if r):
            sys.exit(f"ERRO: arquivo de cidades não encontrado: {args.cidades}. "
                     "Coloque o CSV de cidades no repositório ou ajuste --cidades.")
    cidades_cli = []
    for txt in args.cidade:
        try:
            cidades_cli.append(_parse_cidade_cli(txt))
        except ValueError as e:
            print(f"  AVISO: {e}")

    municipios = []
    # Sedes dos municípios: capitais nos mapas de estado e região; cidades do mapa de um ponto.
    precisa_cidades = not args.sem_estados or args.regioes_brasil or bool(args.ponto) or bool(pedidos)
    caminho_mun, obs = achar_arquivo(args.municipios)
    if obs:
        aviso_alto(obs)
    if caminho_mun:
        try:
            municipios = ler_municipios(caminho_mun)
            print(f"Municípios: {len(municipios)} de {caminho_mun}")
        except (ValueError, OSError) as e:
            aviso_alto(f"não consegui ler {caminho_mun} ({e}); os mapas ficam sem capitais e sem as cidades do {args.cidades_mapa}.")
    elif precisa_cidades:
        aviso_alto(f"{args.municipios} não encontrado (nem na pasta do script): os mapas de estado e região ficam "
                   f"sem as capitais e sem as cidades do {args.cidades_mapa}. Coloque o arquivo na raiz do repositório.")
    fixas = []  # cidades que devem aparecer nos mapas (cidades_mapa.csv)
    fora = []   # cidades que não aparecem em mapa nenhum (remover=sim no cidades_mapa.csv)
    caminho_fixas, obs = achar_arquivo(args.cidades_mapa)
    if obs:
        aviso_alto(obs)
    if caminho_fixas:
        if not municipios:
            aviso_alto(f"{args.cidades_mapa} precisa do {args.municipios} para achar as coordenadas; "
                       "só entram as cidades com lat e lon no próprio arquivo.")
        try:
            fixas = ler_cidades_mapa(caminho_fixas, municipios)
            fora = ler_cidades_fora(caminho_fixas, municipios)
            print(f"Cidades do mapa: {len(fixas)} de {caminho_fixas}")
            if fora:
                print("Cidades tiradas dos mapas: " + ", ".join(f"{c['nome']}{' (' + c['uf'] + ')' if c['uf'] else ''}" for c in fora))
        except (ValueError, OSError, KeyError) as e:
            aviso_alto(f"não consegui ler {caminho_fixas}: {e}")
    elif args.cidades_mapa and precisa_cidades:
        aviso_alto(f"{args.cidades_mapa} não encontrado (nem na pasta do script): as cidades da sua lista não "
                   "aparecem nos mapas. Coloque o arquivo na raiz do repositório.")
    # logo (opcional): resolve uma vez; se faltar, segue sem
    logo = None
    if args.logo:
        if os.path.exists(args.logo):
            logo = args.logo
            print(f"Logo: {args.logo} ({args.logo_pos})")
        else:
            print(f"  AVISO: logo não encontrada, seguindo sem: {args.logo}")

    grupos_sel = []
    if pedidos_grupo:
        if any(g.casefold() == "todos" for g in pedidos_grupo):
            grupos_sel = list(grupos.values())
        else:
            por_nome = {k.casefold(): v for k, v in grupos.items()}
            faltam = [g for g in pedidos_grupo if g.casefold() not in por_nome and g.casefold() != "nenhum"]
            if faltam:
                sys.exit(f"ERRO: grupo(s) {', '.join(faltam)} não existe(m) em {args.grupos}. "
                         f"Disponíveis: {', '.join(grupos)}.")
            grupos_sel = list({por_nome[g.casefold()]["nome"]: por_nome[g.casefold()]
                               for g in pedidos_grupo if g.casefold() in por_nome}.values())
        print(f"Grupos de pontos: {', '.join(g['nome'] for g in grupos_sel)} ({caminho_grupos})")

    alvos = []  # (subdir, regiao|None, extent|None, cidades)

    def _alvo_de_regiao(r):
        lo0, la0, lo1, la1 = bbox_enquadramento(r)
        m = args.margem
        ext = (lo0 - m, lo1 + m, la0 - m, la1 + m)
        cids = list(cidades_cli)
        try:
            if r.get("tipo") == "estado":
                cids += cidades_do_estado(r, cidades_arquivo, municipios, fundo_regioes, fixas=fixas)
            else:
                cids += cidades_da_mesorregiao(r, cidades_arquivo, fundo_regioes)
                if r.get("tipo") == "mesorregiao":  # cidades do cidades_mapa.csv que caem nela
                    cids += [{"nome": f["nome"], "lat": f["lat"], "lon": f["lon"]} for f in fixas
                             if ponto_na_regiao(f["lon"], f["lat"], r)
                             and all(_km(f["lat"], f["lon"], c["lat"], c["lon"]) > 15 for c in cids)]
        except ValueError as e:
            sys.exit(f"ERRO nas cidades: {e}")
        cids = [c for c in cids if not fora_do_mapa(c, fora)]  # remover=sim no cidades_mapa.csv
        sub = subdir_do_alvo(r, fundo_regioes)
        return (sub, r, ext, cids)

    if not args.sem_brasil:
        # enquadra o Brasil no bbox dos estados (fundo) + margem, em vez do
        # domínio inteiro que é baixado (que vai muito além do Brasil).
        caixas = [bbox_enquadramento(r) for r in (fundo_regioes or regioes)]
        ext_br = None
        if caixas:
            lo0, la0 = min(c[0] for c in caixas), min(c[1] for c in caixas)
            lo1, la1 = max(c[2] for c in caixas), max(c[3] for c in caixas)
            mb = min(max(args.margem, 0.15), 0.5)
            ext_br = (lo0 - mb, lo1 + mb, la0 - mb, la1 + mb)
        alvos.append(("brasil", None, ext_br, list(cidades_cli)))
        print("Alvo: Brasil inteiro")

    if args.regioes_brasil or regioes_escolhidas:
        por_uf = {uf_sigla(r, fundo_regioes): r for r in fundo_regioes}
        for nome_reg, ufs in REGIOES_BRASIL.items():
            if not args.regioes_brasil and _pasta_segura(nome_reg).casefold() not in regioes_escolhidas:
                continue
            presentes = [u for u in ufs if u in por_uf]
            if len(presentes) < len(ufs):
                print(f"  AVISO: região {nome_reg}: faltam no KML de estados {', '.join(sorted(set(ufs) - set(presentes)))}")
            if not presentes:
                continue
            estados_reg = [por_uf[u] for u in presentes]
            caixas = [bbox_enquadramento(e) for e in estados_reg]
            m = args.margem
            ext_reg = (min(c[0] for c in caixas) - m, max(c[2] for c in caixas) + m,
                       min(c[1] for c in caixas) - m, max(c[3] for c in caixas) + m)
            reg = {"nome": nome_reg, "tipo": "regiao", "ufs": presentes, "campos": {}, "chaves": [],
                   "arquivo": estados_reg[0]["arquivo"], "nome_mapa": f"Região {nome_reg}",
                   "poligonos": [p for e in estados_reg for p in e["poligonos"]],
                   "rotulos": [(u, *ponto_para_rotulo(por_uf[u])) for u in presentes]}
            sub_reg = os.path.join("regioes", _pasta_segura(nome_reg))
            alvos.append((sub_reg, reg, ext_reg, capitais_da_regiao(presentes, municipios, fixas)))
            print(f"Alvo: Região {nome_reg} -> {sub_reg}  ({', '.join(presentes)})")

    for pedido in pedidos:
        r = selecionar_regiao(regioes, pedido)
        if r is None:
            exemplos = ", ".join(sorted(x["nome"] for x in regioes)[:12])
            print(f"  AVISO: região '{pedido}' não encontrada, pulando. Ex.: {exemplos} ...")
            continue
        sub, r, ext, cids = _alvo_de_regiao(r)
        alvos.append((sub, r, ext, cids))
        print(f"Alvo: {r['nome']} -> {sub}  cidades={len(cids)}")

    if pastas_escolhidas:  # estado ou mesorregião pela pasta em que os mapas ficam
        por_pasta = {}
        for r in regioes:
            por_pasta.setdefault(_sem_acento(subdir_do_alvo(r, fundo_regioes).replace(os.sep, "/")), r)
        for v in pastas_escolhidas:
            r = por_pasta.get(_sem_acento(v))
            if r is None:
                print(f"  AVISO: nenhuma área gera a pasta '{v}'; pulando.")
                continue
            sub, r, ext, cids = _alvo_de_regiao(r)
            alvos.append((sub, r, ext, cids))
            print(f"Alvo: {r['nome']} -> {sub}  cidades={len(cids)}")

    if args.todos_estados and not args.sem_estados:
        print(f"Todos os estados: {len(fundo_regioes)}")
        for r in fundo_regioes:
            sub, r, ext, cids = _alvo_de_regiao(r)
            alvos.append((sub, r, ext, cids))

    if args.todas_meso:
        print(f"Todas as mesorregiões: {len(mesos)}")
        sem_uf = 0
        for r in mesos:
            sub, r, ext, cids = _alvo_de_regiao(r)
            if sub.startswith("SEM_UF" + os.sep) or sub.startswith("SEM_UF/"):
                sem_uf += 1
            alvos.append((sub, r, ext, cids))
        if sem_uf:
            print(f"  AVISO: {sem_uf} mesorregião(ões) sem UF identificada "
                  f"(foram para a pasta SEM_UF/).")

    for g in grupos_sel:
        uf = g["uf"]
        estado = next((r for r in fundo_regioes if uf_sigla(r, fundo_regioes) == uf), None)
        if estado is None:
            sys.exit(f"ERRO: grupo {g['nome']}: o estado {uf} não está no KML de estados.")
        mesos_uf = [r for r in mesos if uf_sigla(r, fundo_regioes) == uf]
        contornos = mesos_uf if g["mesorregioes"] else []
        if (g["mesorregioes"] or g["mapas_mesorregioes"]) and not mesos_uf:
            print(f"  AVISO: grupo {g['nome']}: nenhuma mesorregião de {uf} no KML; sai só o contorno do estado.")
        evitar = [(p["lon"], p["lat"]) for p in g["pontos"]]
        rotulos = []
        for r in contornos if g["nomes_mesorregioes"] else []:
            nome = re.sub(rf"\s*(?:[-–—/]\s*{uf}|\({uf}\))$", "", " ".join(r["nome"].split()), flags=re.I)
            if len(nome) > 14 and " " in nome:  # duas linhas, quebrando no espaço mais central
                meio = min((i for i, c in enumerate(nome) if c == " "), key=lambda i: abs(i - len(nome) / 2))
                nome = nome[:meio] + "\n" + nome[meio + 1:]
            rotulos.append((nome, *ponto_para_rotulo(r, evitar)))
        logo_grupo = None
        if g["logo"]:
            caminho_logo = g["logo"]
            if not os.path.isfile(caminho_logo) and not os.path.isabs(caminho_logo):
                caminho_logo = os.path.join(os.path.dirname(caminho_grupos) or ".", g["logo"])
            if os.path.isfile(caminho_logo):
                logo_grupo = (caminho_logo, g["logo_pos"])
                print(f"Logo do grupo {g['nome']}: {caminho_logo} ({g['logo_pos']})")
            else:
                print(f"  AVISO: logo do grupo {g['nome']} não encontrada ({g['logo']}); seguindo sem ela. "
                      "Coloque o arquivo na raiz do repositório.")
        reg = dict(estado, nome=g["nome"], tipo="grupo", grupo=g["nome"], campos=dict(estado["campos"], sigla=uf),
                   logo_grupo=logo_grupo,
                   pontos=g["pontos"], contornos=contornos, rotulos_contornos=rotulos,
                   nome_mapa=f"{g['nome']} — {UF_NOMES[uf]}")
        xs = [lon for poly in estado["poligonos"] for lon, _ in poly] + [p["lon"] for p in g["pontos"]]
        ys = [lat for poly in estado["poligonos"] for _, lat in poly] + [p["lat"] for p in g["pontos"]]
        m = args.margem
        ext = (min(xs) - m, max(xs) + m, min(ys) - m, max(ys) + m)
        fora = [p["nome"] for p in g["pontos"] if not ponto_na_regiao(p["lon"], p["lat"], estado)]
        if fora:
            print(f"  AVISO: grupo {g['nome']}: {', '.join(fora)} fica(m) fora do contorno de {uf} "
                  "(entra(m) no mapa mesmo assim).")
        alvos.append((_pasta_segura(g["nome"]), reg, ext, []))
        print(f"Alvo: grupo {g['nome']} -> {_pasta_segura(g['nome'])}/  {UF_NOMES[uf]}, "
              f"{len(g['pontos'])} pontos, {len(contornos)} mesorregiões")
        if g["mapas_mesorregioes"]:
            for meso in mesos_uf:
                nome_meso = re.sub(rf"\s*(?:[-–—/]\s*{uf}|\({uf}\))$", "", " ".join(meso["nome"].split()), flags=re.I)
                lo0, la0, lo1, la1 = bbox_enquadramento(meso)
                ext_m = (lo0 - m, lo1 + m, la0 - m, la1 + m)
                # só os pontos do grupo que ficam dentro desta mesorregião
                pontos_m = [p for p in g["pontos"] if ponto_na_regiao(p["lon"], p["lat"], meso)]
                titulo = f"{g['nome']} — {nome_meso}"
                reg_m = dict(meso, nome=titulo, tipo="grupo", grupo=g["nome"], campos=dict(meso["campos"], sigla=uf),
                             pontos=pontos_m, contornos=mesos_uf, rotulos_contornos=[], nome_mapa=titulo,
                             logo_grupo=logo_grupo)
                sub_m = os.path.join(_pasta_segura(g["nome"]), _pasta_segura(nome_meso))
                alvos.append((sub_m, reg_m, ext_m, []))
                print(f"Alvo: grupo {g['nome']} -> {sub_m}  pontos: {', '.join(p['nome'] for p in pontos_m) or 'nenhum'}")

    base_cidades = [c for c in municipios or [dict(c, capital=False) for c in cidades_arquivo] if not fora_do_mapa(c, fora)]
    for nome_ponto, coordenada in args.ponto or []:
        nome_ponto = " ".join(str(nome_ponto).split())
        if not nome_ponto:
            sys.exit("ERRO: informe o nome do ponto.")
        try:
            lat, lon, trocou = ler_coordenada(coordenada)
        except ValueError as e:
            sys.exit(f"ERRO no ponto {nome_ponto}: {e}")
        if trocou:
            print(f"  AVISO: {nome_ponto}: a coordenada parecia estar como longitude, latitude; "
                  f"usando latitude {lat} e longitude {lon}.")
        uf = next((uf_sigla(r, fundo_regioes) for r in fundo_regioes if ponto_na_regiao(lon, lat, r)), None)
        if fundo_regioes and not uf:
            print(f"  AVISO: {nome_ponto} ({lat}, {lon}) fica fora dos estados do KML; o mapa sai mesmo assim.")
        ext_p = enquadramento_ponto(lat, lon, args.raio)
        reg_p = {"nome": nome_ponto, "tipo": "ponto", "uf": uf, "raio_km": args.raio,
                 "nome_mapa": f"{nome_ponto} — {uf}" if uf else nome_ponto,
                 "pontos": [{"nome": nome_ponto, "lat": lat, "lon": lon}], "poligonos": [],
                 "campos": {}, "chaves": [], "arquivo": "", "contornos": [], "rotulos_contornos": [],
                 "rotulos": siglas_no_quadro(fundo_regioes, ext_p, (lon, lat))}
        cids = cidades_perto_do_ponto(lat, lon, ext_p, base_cidades,
                                      [c for c in cidades_arquivo if not fora_do_mapa(c, fora)], fixas=fixas)
        alvos.append((_pasta_segura(nome_ponto), reg_p, ext_p, cids))
        print(f"Alvo: ponto {nome_ponto} ({lat:.5f}, {lon:.5f}) -> {_pasta_segura(nome_ponto)}/  "
              f"{args.raio:g} km para cada lado{', ' + uf if uf else ''} | cidades: "
              + (", ".join(c["nome"] for c in cids) or "nenhuma"))
        if len(cids) < 2:
            print(f"  AVISO: {nome_ponto}: menos de 2 cidades no quadro (ponto isolado ou sem o {MUNICIPIOS_PADRAO}).")

    if fora:  # remoções valem para todos os mapas, de qualquer origem
        alvos = [(sub, r, ext, [c for c in cids if not fora_do_mapa(c, fora)]) for sub, r, ext, cids in alvos]
    resumo_cidades = [(sub, cids) for sub, r, _, cids in alvos if r is not None and r.get("tipo") in ("estado", "regiao")]
    if resumo_cidades:
        print("Cidades enviadas aos mapas de estado e região (capitais e as da sua lista sempre aparecem; "
              "as outras, se couberem):")
        for sub, cids in resumo_cidades:
            print(f"  {sub.replace(os.sep, '/')}: " + (", ".join(c["nome"] for c in cids) or "nenhuma"))

    if not alvos:
        sys.exit("Nenhum alvo válido — nada a gerar.")

    try:
        alvos = preparar_pastas(alvos, args.saida, fundo_regioes)
    except (ValueError, OSError) as e:
        sys.exit(f"ERRO ao preparar pastas: {e}")
    total_mesos = sum(1 for _, r, _, _ in alvos if r and r["tipo"] == "mesorregiao")
    print(f"Estrutura validada: {len(alvos)} pasta(s), "
          f"incluindo {total_mesos} mesorregião(ões).")
    if args.somente_estrutura:
        print("Somente estrutura: nenhum download ou mapa foi gerado.")
        return
    cache_dir = None if args.sem_cache else args.cache
    dominio = dominio_dos_alvos(alvos)
    if args.ponto and fundo_regioes:
        # Mesmo domínio da execução diária (estados com margem): reaproveita o cache do dia.
        m = args.margem
        diario = [(None, None, (b[0] - m, b[2] + m, b[1] - m, b[3] + m), None)
                  for b in (bbox_enquadramento(r) for r in fundo_regioes)]
        dominio = dominio_dos_alvos(alvos + diario)
    print(f"Períodos: hoje={hoje.isoformat()}, dias={dias_sel}, fuso=America/Sao_Paulo")
    print("=== Fase 1: download e cálculo dos dias completos em Brasília ===")
    try:
        campos = escolher_rodada(hoje, dias_sel, vars_sel, dominio, cache_dir, rodada_fixa)
    except Exception as e:
        sys.exit(f"ERRO ao selecionar rodada: {e}")
    rodada_brt = campos.rodada.astimezone(BRASILIA)
    print(f"Rodada selecionada: {rodada_brt.isoformat()} (Brasília)")
    dias_dados = {}
    periodos = []
    definicoes = {
        "chuva_acumulado": ("Chuva acumulada (mm)", FAIXAS_CHUVA, CHUVA_ACIMA, None, "max"),
        "chuva_dia": ("Chuva do dia (mm)", FAIXAS_CHUVA, CHUVA_ACIMA, None, "max"),
        "tmin": ("Temperatura mínima (°C)", FAIXAS_TEMP, TEMP_ACIMA, TEMP_ABAIXO, "both"),
        "tmax": ("Temperatura máxima (°C)", FAIXAS_TEMP, TEMP_ACIMA, TEMP_ABAIXO, "both"),
        "nuvem": ("Nuvens — média diária (%)", FAIXAS_NUVEM, None, None, "neither"),
    }
    for dias in dias_sel:
        data = hoje + dt.timedelta(days=dias)
        print(f"[{dias}d] {periodo_diario(hoje, dias)}")
        try:
            valores, metadados = calcular_dia(campos, data, hoje, vars_sel)
        except Exception as e:
            # Falhar impede publicar somente parte dos dias solicitados.
            sys.exit(f"ERRO no dia {data}: {e}. Publicação interrompida.")
        produtos = []
        for tipo in definicoes:
            if tipo not in valores:
                continue
            titulo, faixas, c_a, c_b, ext_cb = definicoes[tipo]
            periodo = (periodo_acumulado(hoje, dias) if tipo == "chuva_acumulado"
                       else periodo_diario(hoje, dias))
            # O usuário pediu apenas o dia no mapa. Métodos e horários ficam
            # nos metadados de previsao.json, sem notas no rodapé das imagens.
            produtos.append((tipo, valores[tipo], titulo, periodo, faixas, c_a, c_b, ext_cb, ""))
        dias_dados[dias] = {"lons": campos.lons, "lats": campos.lats, "produtos": produtos}
        periodos.append(dict(metadados, horizonte_dias=dias, produtos=list(valores)))

    print("=== Fase 2: recortes e figuras (sem rede) ===")
    total_esperado = sum(len(alvos) * len(d["produtos"]) for d in dias_dados.values())
    por_tipo = {}
    for _, r, _, _ in alvos:
        t = "brasil" if r is None else r["tipo"]
        por_tipo[t] = por_tipo.get(t, 0) + 1
    rotulos_tipo = {"brasil": "Brasil", "regiao": "regiões", "estado": "estados", "mesorregiao": "mesorregiões",
                    "grupo": "grupos", "ponto": "pontos"}
    partes = ", ".join(f"{rotulos_tipo.get(t, t)} {n}" for t, n in por_tipo.items())
    mapas_dia = len(next(iter(dias_dados.values()))["produtos"]) if dias_dados else 0
    print(f"A gerar {total_esperado} figura(s): {len(alvos)} áreas ({partes}) × {mapas_dia} mapas "
          f"× {len(dias_dados)} dias.")
    inicio = time.time()
    total = 0
    substituicoes = []
    tarefas = [(dias, i, j) for dias in sorted(dias_dados) for i in range(len(alvos))
               for j in range(len(dias_dados[dias]["produtos"]))]
    por_dia = {dias: len(alvos) * len(dias_dados[dias]["produtos"]) for dias in dias_dados}
    estado = {"alvos": alvos, "fundo": fundo_regioes, "dias_dados": dias_dados, "saida": args.saida,
              "hoje": hoje, "opcoes": dict(recortar=args.recortar, logo=logo, logo_pos=args.logo_pos,
                                           logo_escala=args.logo_escala, logo_alpha=args.logo_alpha,
                                           logo_fundo=not args.logo_sem_fundo, suavizar=not args.sem_suavizar)}
    n_proc = numero_processos(args.processos, len(tarefas))
    print(f"Mapas gerados ao mesmo tempo: {n_proc} (núcleos do processador: {os.cpu_count() or 1})")

    def _registrar(tarefa, resultado):
        nonlocal total
        substituicoes.append(resultado)
        total += 1
        por_dia[tarefa[0]] -= 1
        if total % 50 == 0 or total == total_esperado:
            seg = time.time() - inicio
            taxa = total / seg if seg else 0
            restam = (total_esperado - total) / taxa if taxa else 0
            print(f"    {total}/{total_esperado} figuras | {seg:.0f}s | ~{restam:.0f}s restantes")
        if por_dia[tarefa[0]] == 0:
            print(f"  dia {tarefa[0]}d concluído")

    if n_proc == 1:
        _iniciar_trabalho(estado)
        for tarefa in tarefas:
            _registrar(tarefa, _gerar_figura(tarefa))
    else:
        from concurrent.futures import ProcessPoolExecutor
        try:
            with ProcessPoolExecutor(max_workers=n_proc, initializer=_iniciar_trabalho,
                                     initargs=(estado,)) as pool:
                for tarefa, resultado in zip(tarefas, pool.map(_gerar_figura, tarefas, chunksize=4)):
                    _registrar(tarefa, resultado)
        except Exception as e:
            sys.exit(f"ERRO ao gerar as figuras: {type(e).__name__}: {e}")
    if grupos:
        remover_grupos_orfaos(args.saida, grupos, {sub for sub, r, _, _ in alvos if r and r.get("tipo") == "grupo"})
    # Catálogo primeiro: aponta só para os mapas novos, que já existem.
    gerado_em = dt.datetime.now(BRASILIA).isoformat(timespec="seconds")
    escrever_catalogo(args.saida, alvos, fundo_regioes, hoje, dias_dados,
                      campos.rodada, gerado_em)
    # Só substitui arquivos antigos depois de todos os novos mapas estarem prontos.
    removidos = sum(limpar_png_substituidos(*item) for item in substituicoes)
    if removidos:
        print(f"Substituídas {removidos} versões anteriores dos mapas gerados.")
    resumo = {"fuso": "America/Sao_Paulo", "data_base_brasilia": hoje.isoformat(),
              "rodada_utc": campos.rodada.isoformat(), "rodada_brasilia": rodada_brt.isoformat(),
              "gerado_em_brasilia": gerado_em,
              "total_mapas": total, "periodos": periodos,
              "identificacao_mapas": "Região/UF, variável/unidade, data e fonte ECMWF",
              "nota": "São previsões do modelo, inclusive para as horas de hoje já transcorridas."}
    with open(os.path.join(args.saida, "previsao.json"), "w", encoding="utf-8") as fp:
        json.dump(resumo, fp, ensure_ascii=False, indent=2)
        fp.write("\n")
    print(f"Fase 2 concluída: {total} figura(s) em {time.time() - inicio:.0f}s.")
    print("Pronto. Todos os dias calculados no horário de Brasília.")


if __name__ == "__main__":
    main()
