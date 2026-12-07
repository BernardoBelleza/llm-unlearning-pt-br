# Desaprendizado de Máquina em Grandes Modelos de Linguagem

Código do Trabalho de Graduação *Desaprendizado de Máquina em Grandes Modelos de Linguagem: Uma análise das diferentes
estratégias de remoção de conhecimento na Língua Portuguesa* (Instituto de Informática, UFRGS).

O trabalho compara três estratégias de desaprendizado da literatura (SUGD, OBLIVIATE e SimNPO) em um cenário
controlado em português. O modelo OLMo-2-0425-1B-Instruct é ajustado com LoRA até memorizar pares de pergunta e
resposta (QAs) sobre dois corpora de notícias recentes:

- **corpus de esquecimento:** notícias sobre o caso Banco Master;
- **corpus de retenção:** notícias sobre outros temas do mercado financeiro brasileiro (Pix, Drex e criptoativos;
  reestruturação da Azul, da Gol e da Abra; crise dos Fiagros e da AgroGalaxy).

Cada estratégia remove o conhecimento do primeiro corpus e deve preservar o segundo. Os modelos resultantes são
comparados a um modelo padrão-ouro, ajustado só com as QAs do corpus de retenção.

## Estrutura

As pastas seguem as etapas da arquitetura do trabalho (`07_figuras/ArquiteturaV6Pipeline.png`).

| Pasta | Arquivo | Etapa |
|---|---|---|
| `01_coleta/` | `coletar_documentos_banco_master.py` | Coleta das notícias do caso Banco Master (busca automática em portais) |
| | `mesclar_corpus.py` | Junta as duas etapas de coleta do caso e remove duplicatas |
| | `coletar_documentos_retencao.py` | Coleta do corpus de retenção (busca automática + lista manual) |
| `02_geracao_qa/` | `gerar_dataset_qa_banco_master.ipynb` | Geração das QAs do corpus de esquecimento (Qwen2.5-7B-Instruct) |
| | `gerar_dataset_qa_v3.ipynb` | Geração das QAs do corpus de retenção, com o mesmo *prompt* e segmentação |
| | `limpar_dataset_v3.py` | Limpeza dos pares gerados |
| `03_ajuste_fino/` | `Finetune_OLMo_v3.ipynb` | Ajuste fino com LoRA no LLaMA-Factory: modelo ajustado e modelo padrão-ouro |
| `04_probing_influencia/` | `Probing_LiSSA_v3.ipynb` | *Probing* de memorização, definição dos conjuntos e funções de influência (LiSSA, DataInf, TracIn) |
| `05_desaprendizado/` | `sugd_unlearning_v3.ipynb` | SUGD, com o código oficial dos autores ([iraklis07/llm-unlearning](https://github.com/iraklis07/llm-unlearning)) |
| | `obliviate_oficial_v3.ipynb` | OBLIVIATE, reproduzindo o `main_tofu.py` do repositório oficial dos autores ([XiaoyuXU1/OBLIVIATE_unlearning_LLM](https://github.com/XiaoyuXU1/OBLIVIATE_unlearning_LLM)) com os dados deste trabalho |
| | `openunlearning_simnpo_v3.ipynb` | SimNPO, pela biblioteca [OpenUnlearning](https://github.com/locuslab/open-unlearning) (*commit* `4ad738a`) |
| `06_avaliacao/` | `avaliacao_comum_v3.ipynb` | Avaliação comum aos três métodos (perdas por grupo, respostas geradas, KS e AUC contra o padrão-ouro) |
| `07_figuras/` | `gerar_figuras_v2.py` | Figuras do capítulo de resultados |
| | `ArquiteturaV6Pipeline.drawio` | Diagrama da arquitetura (fonte editável no draw.io) |
| `dados/urls/` | `documentos_corpus_esquecimento.csv` | Título, data, tipo e URL dos 352 documentos do corpus de esquecimento |
| | `documentos_corpus_retencao.csv` | Título, data, tipo e URL dos 199 documentos do corpus de retenção |
| | `urls_manuais_retencao.txt` | Lista manual de endereços usada na coleta do corpus de retenção |

## Dados

O texto integral das notícias não está no repositório, porque pertence aos veículos que as publicaram. A pasta
`dados/urls/` traz a lista de documentos de cada corpus, e os *scripts* de `01_coleta/` refazem a coleta.
Notícias podem ter mudado ou saído do ar desde a coleta (agosto a outubro de 2026).

## Execução

- Os *scripts* de coleta e limpeza rodam localmente em Python 3, com `requests`, `trafilatura`, `pdfplumber`,
  `pandas` e `tqdm`.
- Os *notebooks* foram executados no Google Colab com GPU NVIDIA A100 de 40 GB. Cada um instala as próprias
  dependências na primeira célula, com as versões usadas nos experimentos.
- Os caminhos de entrada e saída apontam para uma pasta `TCC/v3/` no Google Drive (`/content/drive/MyDrive/TCC/v3/`).
  Para rodar em outro ambiente, ajuste as variáveis de caminho no início de cada *notebook*.
- A ordem de execução é a das pastas (`01` a `07`). As saídas das células foram mantidas como registro das execuções
  usadas no trabalho.

## Licença

O código deste repositório é distribuído sob a licença MIT (ver `LICENSE`). Os repositórios do SUGD, do OpenUnlearning e do LLaMA-Factory são baixados pelos próprios *notebooks* e seguem as
condições de seus autores. O *notebook* do OBLIVIATE contém trechos adaptados do código oficial do método, cuja
autoria é dos respectivos autores.
