import re
from pathlib import Path

def parse_corpus(filepath):
    content = Path(filepath).read_text(encoding='utf-8')
    docs_raw = re.split(r'=== DOCUMENTO \d+ ===\n', content)
    
    parsed_docs = []
    for doc in docs_raw:
        if not doc.strip(): continue
        lines = doc.split('\n')
        metadata = {}
        text_start = 0
        for i, line in enumerate(lines):
            if line.startswith('FONTE: '): metadata['fonte'] = line.replace('FONTE: ', '').strip()
            elif line.startswith('DATA: '): metadata['data'] = line.replace('DATA: ', '').strip()
            elif line.startswith('TIPO: '): metadata['tipo'] = line.replace('TIPO: ', '').strip()
            elif line.startswith('TITULO: '): metadata['titulo'] = line.replace('TITULO: ', '').strip()
            elif line.startswith('URL: '): metadata['url'] = line.replace('URL: ', '').strip()
            elif line.strip() == '':
                text_start = i + 1
                break
        texto = '\n'.join(lines[text_start:]).strip()
        metadata['texto'] = texto
        parsed_docs.append(metadata)
    return parsed_docs

def main():
    p_v1 = Path('corpus_banco_master/corpus_banco_master.txt')
    p_v2 = Path('corpus_banco_master/corpus_banco_masterV2.txt')
    p_final = Path('corpus_banco_master/corpus_banco_master_FINAL.txt')
    
    docs_v1 = parse_corpus(p_v1) if p_v1.exists() else []
    docs_v2 = parse_corpus(p_v2) if p_v2.exists() else []
    
    print(f'Lidos: {len(docs_v1)} documentos do corpus original.')
    print(f'Lidos: {len(docs_v2)} documentos do corpus V2.')
    
    todos_docs = docs_v1 + docs_v2
    vistos = set()
    docs_unicos = []
    
    for doc in todos_docs:
        titulo_norm = doc.get('titulo', '').strip().lower()
        url_norm = doc.get('url', '').strip().lower()
        chave = url_norm if (url_norm and url_norm.startswith('http')) else titulo_norm
        if not chave: chave = doc.get('texto', '')[:50]
            
        if chave and chave not in vistos:
            vistos.add(chave)
            docs_unicos.append(doc)
            
    print(f'Total unico apos mesclagem: {len(docs_unicos)} documentos.')
    
    linhas_saida = []
    for i, doc in enumerate(docs_unicos, start=1):
        bloco = (
            f'=== DOCUMENTO {i:03d} ===\n'
            f'FONTE: {doc.get("fonte", "")}\n'
            f'DATA: {doc.get("data", "")}\n'
            f'TIPO: {doc.get("tipo", "")}\n'
            f'TITULO: {doc.get("titulo", "")}\n'
            f'URL: {doc.get("url", "")}\n\n'
            f'{doc["texto"]}\n'
        )
        linhas_saida.append(bloco)
        
    p_final.write_text('\n'.join(linhas_saida), encoding='utf-8')
    print(f'Arquivo FINAL salvo em: {p_final.resolve()}')

if __name__ == '__main__':
    main()
