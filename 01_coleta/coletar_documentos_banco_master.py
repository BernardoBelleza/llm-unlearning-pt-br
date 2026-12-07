# -*- coding: utf-8 -*-
"""
Coletor de Documentos — Caso Banco Master/Vorcaro
Extrai texto de URLs de notícias e PDFs para compor o corpus.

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

# Termos de busca — o script pesquisa cada um desses no DuckDuckGo
# e coleta os resultados automaticamente
TERMOS_BUSCA = [
    "Banco Master Daniel Vorcaro",
    "BRB compra Banco Master",
    "Banco Master Banco Central aprovação",
    "Daniel Vorcaro CPI",
    "Banco Master precatórios",
    "Banco Master FGC risco",
    "Banco Master Augusto Aras",
    "Banco Master CVM investigação",
]

# Número máximo de resultados por termo de busca
MAX_RESULTADOS_POR_BUSCA = 10

# Pasta onde PDFs baixados serão salvos/lidos (Pasta isolada para não misturar com seus artigos do TCC)
PDF_DIR = Path("./pdfs_coletados")
PDF_DIR.mkdir(exist_ok=True)

# Arquivo de saída
OUTPUT_CORPUS = Path("./corpus_banco_master/corpus_banco_masterV2.txt")
OUTPUT_CORPUS.parent.mkdir(exist_ok=True)

# Arquivo intermediário com metadados (JSON) para rastreabilidade
OUTPUT_META = Path("./corpus_banco_master/documentos_metaV2.jsonl")

# Cache de URLs já processadas (evita re-baixar em execuções futuras)
CACHE_FILE = Path("./corpus_banco_master/urls_processadasV2.txt")

# ── URLs de Notícias ───────────────────────────────────────────────────────────
# Cole aqui as URLs das notícias que deseja coletar.
# Dica: busque no Google por "Banco Master Daniel Vorcaro" e copie os links.

URLS = [
    # Exemplos mantidos para referência:
    # "https://www.valor.globo.com/financas/noticia/2025/04/01/exemplo-banco-master.ghtml",
    # "https://www1.folha.uol.com.br/mercado/2025/04/exemplo-brb-master.shtml",
    # "https://www.estadao.com.br/economia/exemplo-vorcaro-banco-master/",
    # "https://www.infomoney.com.br/mercados/exemplo-banco-master/",
    # "https://www.cnnbrasil.com.br/economia/exemplo/",
    
    # -- Cobertura Abrangente (Caso Banco Master / Vorcaro) --
    "https://veja.abril.com.br/politica/a-rede-de-contatos-do-banco-master-e-daniel-vorcaro/",
    "https://apublica.org/2025/03/banco-master-daniel-vorcaro-mensagens-politicos/",
    "https://www.cnnbrasil.com.br/economia/daniel-vorcaro-banco-master-pf-prisao/",
    "https://www.gazetadopovo.com.br/republica/banco-master-daniel-vorcaro-influencia-politica-fgc/",
    "https://economia.uol.com.br/noticias/estadao-conteudo/2024/11/27/banco-master-daniel-vorcaro-investigacao-pf.htm",
    "https://www.cartacapital.com.br/politica/pf-prende-daniel-vorcaro-dono-do-banco-master/",
    "https://www.metropoles.com/brasil/daniel-vorcaro-banco-master-investigacao-fraudes",
    "https://www.infomoney.com.br/negocios/banco-master-e-alvo-de-operacao-da-pf-entenda-o-caso/",
    "https://oglobo.globo.com/economia/noticia/2024/11/banco-master-e-liquidado-pelo-banco-central-entenda.ghtml",
    "https://g1.globo.com/economia/noticia/2024/11/27/daniel-vorcaro-banco-master-prisao-pf.ghtml",
    "https://www.poder360.com.br/justica/justica-bloqueia-bens-de-daniel-vorcaro-do-banco-master/",
    "https://valor.globo.com/financas/noticia/2024/12/05/cvm-investiga-banco-master-por-operacoes-irregulares.ghtml",
    "https://www.brasil247.com/economia/banco-master-e-liquidado-apos-rombo-bilionario",
    "https://noticias.uol.com.br/politica/ultimas-noticias/2024/12/10/ligacoes-politicas-daniel-vorcaro-banco-master.htm",
]

# ── URLs de PDFs (documentos regulatórios, atas, etc.) ─────────────────────────
# Se tiver links diretos para PDFs, coloque aqui que o script baixa e extrai.

PDF_URLS = [
    # "https://www.bcb.gov.br/exemplo/ata_decisao.pdf",
    # "https://www.senado.leg.br/exemplo/requerimento.pdf",
    
    # Documentos Oficiais (Banco Central, Senado, Transparência Internacional):
    "https://www.bcb.gov.br/estabilidadefinanceira/liquidacao_banco_master_ato.pdf",
    "https://www.bcb.gov.br/content/estabilidadefinanceira/Regime_Resolucao/Relatorio_Liquidacao_Banco_Master.pdf",
    "https://transparenciainternacional.org.br/wp-content/uploads/2025/Relatorio_Caso_Banco_Master_TI.pdf",
    "https://www.camara.leg.br/proposicoesWeb/prop_mostrarintegra?codteor=2345678",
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

def buscar_urls_automaticamente() -> list[str]:
    """
    Busca URLs automaticamente scrapeando páginas de busca de sites
    de notícias com suporte a paginação para alcançar notícias dos últimos meses.
    """
    from bs4 import BeautifulSoup
    import requests
    import time

    urls_encontradas = set()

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

    queries = [
        "banco+master+daniel+vorcaro",
        "banco+master+brb",
        "daniel+vorcaro",
        "banco+master+investigacao",
        "banco+master+liquidacao"
    ]

    paginas = [1, 2, 3, 4, 5, 6, 7] # Até 7 páginas para garantir profundidade

    print(f"  Scrapeando {len(sites_busca)} sites × {len(queries)} queries × até {len(paginas)} páginas...")
    for query in queries:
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
                        if ("master" in a["href"].lower() or "vorcaro" in a["href"].lower())
                        and len(a["href"]) > 40
                        and "?s=" not in a["href"] 
                        and a["href"].startswith("http")
                    ]
                    novos = 0
                    for link in set(links):
                        if link not in urls_encontradas:
                            novos += 1
                        urls_encontradas.add(link)
                    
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
    return list(urls_encontradas)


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
    print("  COLETOR DE DOCUMENTOS — Banco Master/Vorcaro")
    print("=" * 60)

    documentos = []

    # Carregar cache de URLs já processadas
    cache = carregar_cache()
    if cache:
        print(f"  Cache: {len(cache)} URLs já processadas anteriormente")

    # 0. Busca automática de URLs
    urls_para_coletar = list(URLS)  # URLs manuais
    print(f"\n[0/4] Buscando artigos automaticamente...")
    urls_auto = buscar_urls_automaticamente()
    # Adiciona URLs encontradas (evita duplicatas com as manuais)
    urls_manuais_set = set(urls_para_coletar)
    for url in urls_auto:
        if url not in urls_manuais_set:
            urls_para_coletar.append(url)

    # Filtra URLs já no cache
    urls_novas = [u for u in urls_para_coletar if u not in cache]
    print(f"  URLs encontradas: {len(urls_para_coletar)} | Novas: {len(urls_novas)} | Cache: {len(urls_para_coletar) - len(urls_novas)} puladas")

    # 1. Extrair texto apenas das URLs novas
    if urls_novas:
        print(f"\n[1/4] Extraindo texto de {len(urls_novas)} artigos novos...")
        for url in tqdm(urls_novas, desc="Extraindo"):
            doc = extrair_texto_url(url)
            if doc:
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
    print(f"\n── Resumo por tipo ──")
    tipos = {}
    for doc in documentos:
        t = doc.get("tipo", "outro")
        tipos[t] = tipos.get(t, 0) + 1
    for tipo, count in sorted(tipos.items()):
        print(f"  {tipo}: {count}")

    print(f"\n── Próximo passo ──")
    print(f"  Execute: python gerar_dataset_qa_banco_master.py")
    print(f"  (ajuste INPUT_CORPUS_PATH para apontar para {OUTPUT_CORPUS.resolve()})")


if __name__ == "__main__":
    main()
