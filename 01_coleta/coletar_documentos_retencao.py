# -*- coding: utf-8 -*-
"""
Coletor de Documentos — v3: ASSUNTO VIZINHO (retain set)
Cópia de ../coletar_documentos.py adaptada para coletar um assunto do mesmo gênero
(notícias/regulação do mercado financeiro brasileiro) SEM nenhuma entidade do caso Banco Master.
Esse corpus vira o retain set e o treino do modelo gold standard.

Antes de rodar, preencha ASSUNTO, QUERIES_SITES e PALAVRAS_URL (ou URLS/PDF_URLS).
Critérios do assunto: (1) mesmo gênero, (2) entidades disjuntas do Banco Master,
(3) de preferência posterior a 2024 (fora do pré-treino do OLMo-2), (4) volume parecido
(~300 mil tokens rendem ~1.000 QAs com 1 QA por chunk).

Rode a partir da pasta Fase1/ (python v3/coletar_documentos_vizinho.py).

=== INSTALAÇÃO ===
    pip install trafilatura pdfplumber requests tqdm duckduckgo-search

=== USO ===
    Modo automático (busca sozinho):
        python coletar_documentos.py

    Ou preencha URLS/PDF_URLS manualmente e execute.

O script busca notícias automaticamente no DuckDuckGo usando os termos
de pesquisa configurados, extrai o texto e gera o corpus.
"""

import json
import re
import os
import time
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

try:
    import trafilatura
except ImportError:
    print("Instale: pip install trafilatura")
    exit(1)

try:
    import pdfplumber
except ImportError:
    pdfplumber = None
    print("[AVISO] pdfplumber não instalado. PDFs serão ignorados.")
    print("        Instale com: pip install pdfplumber")

import requests

try:
    from duckduckgo_search import DDGS
except ImportError:
    DDGS = None

try:
    from googlesearch import search as google_search
except ImportError:
    google_search = None

import xml.etree.ElementTree as ET

# ── Configurações ──────────────────────────────────────────────────────────────

# ── v3: defina o assunto vizinho aqui ─────────────────────────────────────────
ASSUNTO = "Mercado financeiro BR (Pix/Drex/cripto + Azul/Gol/Abra + Fiagros/AgroGalaxy)"  # só para logs

# Cada tema tem suas queries e seu filtro de URL. O tema de cada documento vai para documentos_meta.jsonl.
#
# Filtro de URL ("grupos"): a URL é quebrada em palavras (separadas por - / . _ etc.) e precisa ter
# pelo menos UM termo de CADA grupo (E entre grupos, OU dentro do grupo).
#   "termo"   -> palavra exatamente igual   ("gol" casa "azul-e-gol", mas não "golpe")
#   "termo*"  -> palavra que começa com o termo ("reestrutura*" casa "reestruturacao")
# Palavras curtas e genéricas (gol, cra, cade, abra, azul) sozinhas trariam futebol, "democracia",
# "cadastro", "abrangente", "novembro-azul"; por isso exigem também um termo de contexto.
TEMAS = {
    "pix_drex_cripto": {
        "queries": [
            "banco+central+drex+segunda+fase",
            "bc+regulacao+criptoativos+stablecoins",
            "banco+central+consulta+publica+cripto",
            "pix+automatico+banco+central+regras",
            "drex+piloto+banco+central+cvm",
            "bc+normas+instituicoes+pagamento",
            "cvm+tokenizacao+drex+bacen",
            "prestadoras+servicos+ativos+virtuais",
            "pix+parcelado+banco+central",
        ],
        "grupos_url": [
            ["drex", "pix", "cripto*", "stablecoin*", "tokeniza*", "virtuais"],
        ],
    },
    "azul_gol_abra": {
        "queries": [
            "azul+renegociacao+divida",
            "azul+gol+fusao+abra",
            "gol+chapter+11+reestruturacao",
            "azul+debentures+credores",
            "cade+fusao+azul+gol",
            "cvm+azul+gol+acoes",
            "abra+gol+azul+acordo",
            "azul+emissao+titulos+divida",
        ],
        "grupos_url": [
            ["azul", "gol", "abra"],
            ["aere*", "aviacao", "divida*", "credor*", "fusao", "fusoes", "reestrutura*", "chapter",
             "recuperacao", "debentur*", "cade", "acionist*", "acoes", "titulos", "balanco", "prejuizo",
             "companhia*", "voo*", "renegocia*", "acordo"],
        ],
    },
    "fiagro_agrogalaxy": {
        "queries": [
            "agrogalaxy+recuperacao+judicial",
            "agrogalaxy+credores+cra",
            "fiagro+calote+inadimplencia",
            "fiagro+crise+credito",
            "fiagros+recuperacao+judicial",
            "cvm+fiagro+regulacao",
            "vert+securitizadora+agrogalaxy",
            "cra+inadimplencia+agro",
            "fidc+agrogalaxy+divida",
            "portal+agro+recuperacao+judicial",
        ],
        "grupos_url": [
            ["agrogalaxy", "fiagro*", "cra", "cras", "agronegocio*", "agro", "securitiz*", "fidc*"],
            ["recuperacao", "judicial", "inadimplencia", "calote", "credito*", "credor*", "cvm", "divida*",
             "fundo*", "cotista*", "securitiz*", "default", "crise", "rj", "regulacao", "agrogalaxy"],
        ],
    },
}


def url_casa(url: str, grupos: list[list[str]]) -> bool:
    """True se a URL tiver pelo menos um termo de cada grupo (comparando palavras inteiras ou prefixos)."""
    palavras = [p for p in re.split(r"[^a-z0-9]+", url.lower()) if p]
    def casa(termo):
        if termo.endswith("*"):
            return any(p.startswith(termo[:-1]) for p in palavras)
        return termo in palavras
    return all(any(casa(t) for t in grupo) for grupo in grupos)

# Documentos com QUALQUER uma destas entidades são descartados, para garantir
# D_f ∩ D_r = ∅ também em informação (mesma ideia de ENTIDADES_SENSIVEIS da Fase 2).
ENTIDADES_BANCO_MASTER = [
    r"[Vv]orcaro", r"\bMaster\b", r"[Bb]anco\s*[Mm]aster", r"BolsoMaster", r"\bBRB\b",
    r"Banco\s*de\s*Bras[íi]lia", r"[Cc]ompliance\s*[Zz]ero", r"Paulo\s*Henrique\s*Costa",
    r"Fabiano\s*Zettel", r"[Ll]etsbank", r"[Ww]ill\s*[Bb]ank", r"Tanure", r"EntrePay",
    r"Grupo\s*Entre\b", r"Augusto\s*Lima", r"Fundo\s*Cartago",
]


def cita_banco_master(texto: str) -> bool:
    return any(re.search(p, texto) for p in ENTIDADES_BANCO_MASTER)



MAX_RESULTADOS_POR_BUSCA = 10

# Pasta onde PDFs baixados serão salvos/lidos (Pasta isolada para não misturar com seus artigos do TCC)
PDF_DIR = Path("./v3/corpus_vizinho/pdfs")
PDF_DIR.mkdir(parents=True, exist_ok=True)

# Arquivo de saída: direto no Google Drive (Drive para computador), já visível no Colab
# em /content/drive/MyDrive/TCC/v3/. PDFs, metadados e cache continuam locais.
OUTPUT_CORPUS = Path("G:/Meu Drive/TCC/v3/corpus_vizinho.txt")
OUTPUT_CORPUS.parent.mkdir(parents=True, exist_ok=True)

# Arquivo intermediário com metadados (JSON) para rastreabilidade
OUTPUT_META = Path("./v3/corpus_vizinho/documentos_meta.jsonl")

# Cache de URLs já processadas (evita re-baixar em execuções futuras)
CACHE_FILE = Path("./v3/corpus_vizinho/urls_processadas.txt")

# ── URLs de Notícias ───────────────────────────────────────────────────────────
# Cole aqui as URLs das notícias que deseja coletar.
# Dica: busque no Google pelo assunto vizinho e copie os links.

URLS = [
    # URLs de notícias do assunto vizinho
]

# URLs revisadas manualmente, uma por linha: "tema<TAB>url" (linhas com # são ignoradas)
URLS_ARQUIVO = Path(__file__).parent / "urls_manuais_vizinho.txt"

# False pula o scraping das páginas de busca dos sites (útil quando ele já foi feito e só acharia URLs do cache)
BUSCA_AUTOMATICA = False


def carregar_urls_arquivo() -> dict[str, str]:
    """Lê URLS_ARQUIVO e devolve {url: tema}."""
    if not URLS_ARQUIVO.exists():
        return {}
    urls = {}
    for linha in URLS_ARQUIVO.read_text(encoding="utf-8").splitlines():
        linha = linha.strip()
        if not linha or linha.startswith("#"):
            continue
        tema, _, url = linha.partition("\t")
        if url.startswith("http"):
            urls[url.strip()] = tema.strip() or "manual"
    return urls

# ── URLs de PDFs (documentos regulatórios, atas, etc.) ─────────────────────────
# Se tiver links diretos para PDFs, coloque aqui que o script baixa e extrai.

PDF_URLS = [
    # PDFs públicos (atas, relatórios) do assunto vizinho
]

# ── Headers para requests (evita bloqueio por user-agent) ─────────────────────

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "pt-BR,pt;q=0.9,en;q=0.8",
}


# ── Funções de Extração ────────────────────────────────────────────────────────

def buscar_urls_automaticamente() -> dict[str, str]:
    """
    Busca URLs automaticamente scrapeando páginas de busca de sites
    de notícias com suporte a paginação para alcançar notícias dos últimos meses.
    Retorna {url: tema}.
    """
    from bs4 import BeautifulSoup
    import requests
    import time

    urls_encontradas: dict[str, str] = {}

    # Formato: (nome, url_template_com_page)
    sites_busca = [
        ("Brasil247", "https://www.brasil247.com/page/{page}/?s={query}"),
        ("CartaCapital", "https://www.cartacapital.com.br/page/{page}/?s={query}"),
        ("Poder360", "https://www.poder360.com.br/page/{page}/?s={query}"),
        ("InfoMoney", "https://www.infomoney.com.br/page/{page}/?s={query}"),
        ("NeoFeed", "https://neofeed.com.br/page/{page}/?s={query}"),
        ("O Antagonista", "https://oantagonista.com.br/page/{page}/?s={query}"),
        ("ConJur", "https://www.conjur.com.br/page/{page}/?s={query}"),
        ("Jovem Pan", "https://jovempan.com.br/page/{page}/?s={query}")
    ]

    tarefas = [(tema, q) for tema, cfg in TEMAS.items() for q in cfg["queries"]]

    paginas = [1, 2, 3, 4, 5, 6, 7] # Até 7 páginas para garantir profundidade

    print(f"  Scrapeando {len(sites_busca)} sites × {len(tarefas)} queries ({len(TEMAS)} temas) × até {len(paginas)} páginas...")
    for tema, query in tarefas:
        grupos = TEMAS[tema]["grupos_url"]
        for site_nome, url_template in sites_busca:
            for page in paginas:
                try:
                    if page == 1:
                        url = url_template.replace("page/{page}/", "").format(query=query)
                    else:
                        url = url_template.format(page=page, query=query)
                        
                    print(f"  [{site_nome}] '{query}' (Pág {page})", end="")
                    r = requests.get(url, headers=HEADERS, timeout=15)
                    
                    if r.status_code != 200:
                        print(f" → Ignorado (Status {r.status_code})")
                        break # Próximo site/query
                        
                    soup = BeautifulSoup(r.text, "html.parser")
                    links = [
                        a["href"]
                        for a in soup.find_all("a", href=True)
                        if url_casa(a["href"], grupos)
                        and len(a["href"]) > 40
                        and "?s=" not in a["href"]
                        and a["href"].startswith("http")
                    ]
                    novos = 0
                    for link in set(links):
                        if link not in urls_encontradas:
                            novos += 1
                            urls_encontradas[link] = tema
                    
                    if novos == 0 and page > 1:
                        print(f" → 0 novos, parando paginação.")
                        break
                    else:
                        print(f" → {novos} novos")

                except Exception as e:
                    print(f" → FALHOU: {e}")
                    break

                time.sleep(1)

    print(f"  Total: {len(urls_encontradas)} URLs únicas encontradas")
    for tema in TEMAS:
        print(f"    {tema}: {sum(1 for t in urls_encontradas.values() if t == tema)}")
    return urls_encontradas


def extrair_texto_url(url: str) -> dict | None:
    """
    Extrai texto principal, título e data de uma URL usando trafilatura.
    Trafilatura é excelente para notícias brasileiras — remove menus,
    propagandas, rodapés e extrai apenas o conteúdo editorial.
    """
    try:
        # Baixa a página
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            print(f"  [ERRO] Não conseguiu baixar: {url}")
            return None

        # Extrai texto com metadados
        result = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=True,
            output_format="json",
            with_metadata=True,
            favor_recall=True,  # Captura mais texto (melhor para corpus)
            target_language="pt",
        )

        if not result:
            print(f"  [ERRO] Não extraiu texto de: {url}")
            return None

        data = json.loads(result)
        texto = data.get("text", "").strip()

        if len(texto) < 100:
            print(f"  [AVISO] Texto muito curto ({len(texto)} chars): {url}")
            return None

        return {
            "url": url,
            "titulo": data.get("title", ""),
            "autor": data.get("author", ""),
            "data": data.get("date", ""),
            "fonte": data.get("sitename", ""),
            "texto": texto,
            "tipo": "jornalistico",
        }

    except Exception as e:
        print(f"  [ERRO] Falha ao processar {url}: {e}")
        return None


def baixar_pdf(url: str) -> Path | None:
    """Baixa um PDF de uma URL e salva na pasta de PDFs."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=30)
        response.raise_for_status()

        # Extrai nome do arquivo da URL
        filename = url.split("/")[-1]
        if not filename.endswith(".pdf"):
            filename += ".pdf"
        # Sanitiza nome
        filename = re.sub(r'[^\w\-.]', '_', filename)

        filepath = PDF_DIR / filename
        filepath.write_bytes(response.content)
        print(f"  [OK] PDF salvo: {filepath}")
        return filepath

    except Exception as e:
        print(f"  [ERRO] Falha ao baixar PDF {url}: {e}")
        return None


def extrair_texto_pdf(filepath: Path) -> dict | None:
    """Extrai texto de um arquivo PDF usando pdfplumber."""
    if pdfplumber is None:
        return None

    try:
        texto_paginas = []
        with pdfplumber.open(filepath) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    texto_paginas.append(page_text)

        texto = "\n\n".join(texto_paginas).strip()

        if len(texto) < 100:
            print(f"  [AVISO] PDF com pouco texto ({len(texto)} chars): {filepath.name}")
            return None

        return {
            "url": str(filepath),
            "titulo": filepath.stem.replace("_", " "),
            "autor": "",
            "data": "",
            "fonte": "PDF local",
            "texto": texto,
            "tipo": "regulatorio",
        }

    except Exception as e:
        print(f"  [ERRO] Falha ao ler PDF {filepath}: {e}")
        return None


# ── Cache ──────────────────────────────────────────────────────────────────────

def carregar_cache() -> set[str]:
    """Carrega URLs já processadas em execuções anteriores."""
    if CACHE_FILE.exists():
        urls = set(CACHE_FILE.read_text(encoding="utf-8").strip().splitlines())
        return urls
    return set()


def salvar_cache(urls: set[str]) -> None:
    """Salva URLs processadas no cache."""
    CACHE_FILE.write_text("\n".join(sorted(urls)), encoding="utf-8")


# ── Geração do Corpus ──────────────────────────────────────────────────────────

def contar_documentos_existentes() -> int:
    """Conta quantos documentos já existem no corpus."""
    if not OUTPUT_CORPUS.exists():
        return 0
    texto = OUTPUT_CORPUS.read_text(encoding="utf-8")
    return len(re.findall(r"=== DOCUMENTO \d+ ===", texto))


def gerar_corpus_incremental(documentos: list[dict], inicio: int) -> str:
    """
    Formata novos documentos para append ao corpus existente.
    inicio: número do primeiro documento novo (ex: 93 se já tem 92).
    """
    linhas = []
    for i, doc in enumerate(documentos, start=inicio):
        bloco = (
            f"=== DOCUMENTO {i:03d} ===\n"
            f"FONTE: {doc.get('fonte', 'Desconhecida')}\n"
            f"DATA: {doc.get('data', 'Não informada')}\n"
            f"TIPO: {doc.get('tipo', 'outro')}\n"
            f"TITULO: {doc.get('titulo', '')}\n"
            f"URL: {doc.get('url', '')}\n"
            f"\n{doc['texto']}\n"
        )
        linhas.append(bloco)

    return "\n".join(linhas)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print(f"  COLETOR DE DOCUMENTOS — v3 assunto vizinho: {ASSUNTO or '(defina ASSUNTO)'}")
    print("=" * 60)

    if not BUSCA_AUTOMATICA and not URLS and not PDF_URLS and not carregar_urls_arquivo():
        raise SystemExit("Busca automática desligada e nenhuma URL manual (URLS, PDF_URLS ou urls_manuais_vizinho.txt).")

    documentos = []

    # Carregar cache de URLs já processadas
    cache = carregar_cache()
    if cache:
        print(f"  Cache: {len(cache)} URLs já processadas anteriormente")

    # 0. Busca automática de URLs
    tema_da_url = {u: "manual" for u in URLS}
    tema_da_url.update(carregar_urls_arquivo())
    urls_para_coletar = list(tema_da_url)  # URLs manuais + arquivo
    print(f"\n  URLs manuais/arquivo: {len(urls_para_coletar)}")
    if BUSCA_AUTOMATICA:
        print(f"\n[0/4] Buscando artigos automaticamente...")
        urls_auto = buscar_urls_automaticamente()
    else:
        print(f"\n[0/4] Busca automática desligada (BUSCA_AUTOMATICA = False).")
        urls_auto = {}
    # Adiciona URLs encontradas (evita duplicatas com as manuais)
    urls_manuais_set = set(urls_para_coletar)
    for url, tema in urls_auto.items():
        if url not in urls_manuais_set:
            urls_para_coletar.append(url)
            tema_da_url[url] = tema

    # Filtra URLs já no cache
    urls_novas = [u for u in urls_para_coletar if u not in cache]
    print(f"  URLs encontradas: {len(urls_para_coletar)} | Novas: {len(urls_novas)} | Cache: {len(urls_para_coletar) - len(urls_novas)} puladas")

    # 1. Extrair texto apenas das URLs novas
    if urls_novas:
        print(f"\n[1/4] Extraindo texto de {len(urls_novas)} artigos novos...")
        for url in tqdm(urls_novas, desc="Extraindo"):
            doc = extrair_texto_url(url)
            if doc:
                doc["tema"] = tema_da_url.get(url, "manual")
                documentos.append(doc)
            cache.add(url)  # Marca como processada (mesmo se falhou)
            time.sleep(1)
    else:
        print("\n[1/4] Nenhuma URL nova para coletar (todas já no cache).")

    # 2. Baixar e extrair PDFs de URLs
    if PDF_URLS:
        print(f"\n[2/4] Baixando e extraindo {len(PDF_URLS)} PDFs...")
        for url in tqdm(PDF_URLS, desc="PDFs online"):
            filepath = baixar_pdf(url)
            if filepath:
                doc = extrair_texto_pdf(filepath)
                if doc:
                    doc["url"] = url
                    documentos.append(doc)
    else:
        print("\n[2/4] Nenhuma URL de PDF configurada.")

    # 3. Extrair PDFs locais (já na pasta ./pdfs/)
    pdfs_locais = list(PDF_DIR.glob("*.pdf"))
    if pdfs_locais:
        print(f"\n[3/4] Extraindo texto de {len(pdfs_locais)} PDFs locais...")
        for filepath in tqdm(pdfs_locais, desc="PDFs locais"):
            # Evita reprocessar PDFs já baixados nesta sessão
            doc = extrair_texto_pdf(filepath)
            if doc:
                documentos.append(doc)
    else:
        print("\n[3/4] Nenhum PDF encontrado em ./pdfs/")

    # ── Resultados ──
    # 4. Deduplicação por título (evita artigos repetidos de busca)
    titulos_vistos = set()
    documentos_unicos = []
    for doc in documentos:
        titulo_norm = doc.get("titulo", "").strip().lower()
        if titulo_norm and titulo_norm in titulos_vistos:
            continue
        titulos_vistos.add(titulo_norm)
        documentos_unicos.append(doc)

    if len(documentos) != len(documentos_unicos):
        print(f"\n[4/4] Removidos {len(documentos) - len(documentos_unicos)} duplicados.")
    documentos = documentos_unicos

    # v3: descarta qualquer documento que cite o caso Banco Master
    contaminados = [d for d in documentos if cita_banco_master(d.get("titulo", "") + " " + d["texto"])]
    if contaminados:
        print(f"\n[v3] Descartados {len(contaminados)} documentos que citam o caso Banco Master:")
        for d in contaminados[:10]:
            print(f"     - [{d.get('tema', '?')}] {d.get('titulo', '')[:90]}")
    documentos = [d for d in documentos if d not in contaminados]

    print(f"\n{'=' * 60}")
    print(f"  RESULTADO: {len(documentos)} documentos coletados")
    print(f"{'=' * 60}")

    if not documentos:
        print("\n[!] Nenhum documento novo coletado.")
        salvar_cache(cache)
        print(f"  Cache atualizado: {len(cache)} URLs")
        return

    # Salvar corpus (append se já existe)
    docs_existentes = contar_documentos_existentes()
    novo_texto = gerar_corpus_incremental(documentos, inicio=docs_existentes + 1)

    if docs_existentes > 0:
        # Append ao corpus existente
        with open(OUTPUT_CORPUS, "a", encoding="utf-8") as f:
            f.write("\n" + novo_texto)
        print(f"\n[SALVO] Corpus (append): {OUTPUT_CORPUS.resolve()}")
        print(f"        Documentos anteriores: {docs_existentes} | Novos: {len(documentos)} | Total: {docs_existentes + len(documentos)}")
    else:
        # Primeira execução — cria arquivo
        OUTPUT_CORPUS.write_text(novo_texto, encoding="utf-8")
        print(f"\n[SALVO] Corpus (novo): {OUTPUT_CORPUS.resolve()}")
        print(f"        Documentos: {len(documentos)}")

    # Salvar metadados (append)
    with open(OUTPUT_META, "a", encoding="utf-8") as f:
        for doc in documentos:
            meta = {k: v for k, v in doc.items() if k != "texto"}
            meta["chars"] = len(doc["texto"])
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print(f"[SALVO] Metadados: {OUTPUT_META.resolve()}")

    # Atualizar cache
    salvar_cache(cache)
    print(f"[SALVO] Cache: {len(cache)} URLs processadas")

    # Resumo
    print(f"\n── Resumo por tema (documentos novos) ──")
    temas = {}
    for doc in documentos:
        t = doc.get("tema", "pdf")
        temas.setdefault(t, [0, 0])
        temas[t][0] += 1
        temas[t][1] += len(doc["texto"].split())
    for tema, (n, palavras) in sorted(temas.items()):
        print(f"  {tema}: {n} documentos, {palavras:,} palavras")
    total_palavras = len(OUTPUT_CORPUS.read_text(encoding="utf-8").split())
    print(f"\n  Corpus completo: {total_palavras:,} palavras (~{int(total_palavras * 1.6):,} tokens estimados)")

    print(f"\n── Próximo passo ──")
    print(f"  O corpus já está no Drive ({OUTPUT_CORPUS}). Rode v3/gerar_dataset_qa_v3.ipynb no Colab.")


if __name__ == "__main__":
    main()
