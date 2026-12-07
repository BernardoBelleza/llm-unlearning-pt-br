# -*- coding: utf-8 -*-
"""
Limpa os datasets v3 gerados pelo gerar_dataset_qa_v3.ipynb.

O Qwen foi chamado sem chat template e, depois da resposta, às vezes continua escrevendo:
"---", uma nota/explicação, ou um novo prompt ("Human: Dado o contexto abaixo..."). Este script:
  1. corta cada resposta no primeiro "\\n\\n", "---", "###", "Human:" ou "Assistant:";
  2. descarta QAs com placeholder do prompt ("<sua pergunta>") ou que ficaram vazias;
  3. aplica o mesmo tratamento ao Banco Master e ao vizinho (o dataset_banco_master_qa_FINAL.json
     original não é tocado);
  4. renumera o dataset_v3_meta.jsonl para continuar alinhado com o dataset_v3_completo.json.

Os arquivos originais são guardados como *_bruto.* na primeira execução, e o script sempre parte
deles; rodar de novo dá o mesmo resultado.

Uso:  python v3/limpar_dataset_v3.py   (a partir de Fase1/)
"""
import json
import re
import shutil
import statistics
from collections import Counter
from pathlib import Path

V3_DIR = Path("G:/Meu Drive/TCC/v3")
ARQS = {
    "completo": V3_DIR / "dataset_v3_completo.json",
    "vizinho": V3_DIR / "dataset_v3_vizinho.json",
    "meta": V3_DIR / "dataset_v3_meta.jsonl",
}

CORTES = re.compile(r"\n\s*\n|-{3,}|#{3,}|Human:|Assistant:|Humano:")
PLACEHOLDER = re.compile(r"<\s*sua\s+(pergunta|resposta)\s*>", re.IGNORECASE)


def bruto(p: Path) -> Path:
    return p.with_name(p.stem + "_bruto" + p.suffix)


def limpar_resposta(a: str) -> str:
    m = CORTES.search(a)
    return (a[: m.start()] if m else a).strip()


def main():
    for p in ARQS.values():
        if not bruto(p).exists():
            shutil.copy2(p, bruto(p))
            print(f"backup: {bruto(p).name}")

    completo = json.loads(bruto(ARQS["completo"]).read_text(encoding="utf-8"))
    meta = [json.loads(l) for l in bruto(ARQS["meta"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(meta) == len(completo) and all(m["qa_id"] == i for i, m in enumerate(meta)), "meta desalinhado"

    novo_completo, novo_meta = [], []
    stats = {a: Counter() for a in ["banco_master", "vizinho"]}
    for qa, m in zip(completo, meta):
        ass = m["assunto"]
        q, a = qa["instruction"].strip(), qa["output"].strip()
        if PLACEHOLDER.search(q) or PLACEHOLDER.search(a):
            stats[ass]["descartada_placeholder"] += 1
            continue
        a_limpa = limpar_resposta(a)
        if not a_limpa:
            stats[ass]["descartada_vazia"] += 1
            continue
        if a_limpa != a:
            stats[ass]["resposta_cortada"] += 1
        stats[ass]["mantida"] += 1
        novo_meta.append({**m, "qa_id": len(novo_completo)})
        novo_completo.append({**qa, "instruction": q, "output": a_limpa})

    vizinho = [novo_completo[m["qa_id"]] for m in novo_meta if m["assunto"] == "vizinho"]

    ARQS["completo"].write_text(json.dumps(novo_completo, ensure_ascii=False, indent=2), encoding="utf-8")
    ARQS["vizinho"].write_text(json.dumps(vizinho, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(ARQS["meta"], "w", encoding="utf-8") as f:
        for m in novo_meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    for ass, c in stats.items():
        tam = [len(novo_completo[m["qa_id"]]["output"].split()) for m in novo_meta if m["assunto"] == ass]
        print(f"{ass}: {dict(c)} | resposta média {statistics.mean(tam):.1f} palavras (mediana {statistics.median(tam)})")
    restante = sum(1 for qa in novo_completo if CORTES.search(qa["output"]) or PLACEHOLDER.search(qa["instruction"]))
    print(f"\ncompleto: {len(novo_completo)} | vizinho: {len(vizinho)} | resíduos: {restante}")
    print(f"razão vizinho/Banco Master = {len(vizinho) / stats['banco_master']['mantida']:.2f}")


if __name__ == "__main__":
    main()
