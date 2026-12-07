"""Gera as figuras do capítulo 5 (PDF vetorial) com a terminologia padronizada.

Cópia de figuras/gerar_figuras.py; muda apenas rótulos:
  gold -> padrão-ouro, assunto vizinho -> assunto de retenção, unlearning -> desaprendizado,
  Δ = log p(θ_ft) − log p(θ_0) (mesma notação da Figura 4.1).
Saída: figuras_v2/cap5/ (não sobrescreve img/cap5/ do projeto).
Lê os resultados em DRIVE (cópia local do Google Drive) e não altera nenhum deles.
"""
import ast
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DRIVE = Path("G:/Meu Drive/TCC/v3")
F2, F3 = DRIVE / "fase2", DRIVE / "fase3"
SAIDA = Path(__file__).resolve().parent / "cap5"
PO = "padrão-ouro"
RET = "Corpus de retenção"
ESQ = "Corpus de esquecimento"
DELTA = r"$\Delta = \log p(\theta_{ft}) - \log p(\theta_{0})$ (nats)"
SAIDA.mkdir(parents=True, exist_ok=True)

# --- estilo: serifado (combina com o Times do documento), legível em preto e branco -------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
    "legend.fontsize": 8.5, "legend.frameon": False,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42,
})
# paleta Okabe-Ito (daltônicos) + marcadores distintos
COR = {"SUGD": "#0072B2", "OBLIVIATE": "#D55E00", "SimNPO": "#009E73",
       "gold": "#000000", "base": "#7f7f7f", "antes": "#CC79A7"}
MARC = {"SUGD": "s", "OBLIVIATE": "^", "SimNPO": "o"}
COR_FORGET, COR_RETAIN = "#D55E00", "#0072B2"
LARG = 6.3  # largura útil da página em polegadas (≈16 cm)


def salvar(fig, nome):
    fig.savefig(SAIDA / f"{nome}.pdf")
    plt.close(fig)
    print("ok", nome)


# ================================================================================================
# 1. Probing: distribuição do Δ por span
# ================================================================================================
def fig_probing():
    fig, ax = plt.subplots(1, 2, figsize=(LARG, 2.5), sharey=False)
    for a, (arq, nome, cor) in zip(ax, [("spans_probing_banco_master.jsonl", ESQ, COR_FORGET),
                                       ("spans_probing_vizinho.jsonl", RET, COR_RETAIN)]):
        d = pd.read_json(F2 / arq, lines=True)
        a.hist(d["delta"], bins=60, color=cor, alpha=0.85)
        a.axvline(1.0, color="k", ls="--", lw=1)
        a.set_title(f"{nome} ($n$ = {len(d)})")
        a.set_xlabel(DELTA)
    ax[0].set_ylabel("Número de spans")
    ax[1].annotate(r"limiar $\Delta = 1$", (1.0, ax[1].get_ylim()[1] * 0.92), xytext=(1.5, ax[1].get_ylim()[1] * 0.92),
                   fontsize=8.5, va="top")
    fig.tight_layout()
    salvar(fig, "probing_delta")


# ================================================================================================
# 2. Influência (LiSSA/DataInf): os dois assuntos são indistinguíveis
# ================================================================================================
def fig_influencia():
    d = pd.read_csv(F2 / "ranking_influencia.csv")
    sep = pd.read_csv(F2 / "separacao_por_assunto.csv").set_index("método")
    fig, ax = plt.subplots(1, 2, figsize=(LARG, 2.5))
    for a, col, rot in zip(ax, ["if_lissa_norm", "if_datainf"], ["LiSSA (normalizado)", "DataInf"]):
        x = (d[col] - d[col].mean()) / d[col].std()   # padronizado: as duas escalas ficam comparáveis
        lo, hi = np.percentile(x, [1, 99])
        bins = np.linspace(lo, hi, 55)
        for g, nome, cor in [("banco_master", ESQ, COR_FORGET), ("vizinho", RET, COR_RETAIN)]:
            a.hist(x[d["assunto"] == g].clip(lo, hi), bins=bins, color=cor, alpha=0.55, density=True, label=nome)
        a.set_title(f"{rot}: AUC = {sep.loc[col, 'AUC']:.2f}")
        a.set_xlabel("Escore de influência (padronizado)")
    ax[0].set_ylabel("Densidade")
    ax[0].legend(loc="upper right")
    fig.tight_layout()
    salvar(fig, "influencia_assunto")


# ================================================================================================
# 3. Curvas de treino
# ================================================================================================
def fig_treino_obliviate():
    arq = F3 / "obliviate_oficial" / "historico_v3oficial_principal_lr0.0003_ep4_l10.2_l22_r256_a16_s42.jsonl"
    d = pd.read_json(arq, lines=True)
    d["passo_global"] = np.arange(len(d))   # a coluna "passo" reinicia a cada época
    fig, ax = plt.subplots(1, 4, figsize=(LARG + 1.4, 2.1))
    for a, col, tit in zip(ax, ["kl", "distill", "world", "lr"],
                           ["Perda de máscara (KL)", "Destilação (MSE)", "Fato do mundo (CE)", "Taxa de aprendizado"]):
        a.plot(d["passo_global"], d[col], color=COR["OBLIVIATE"], alpha=0.25, lw=0.6)
        a.plot(d["passo_global"], d[col].rolling(40, min_periods=1).mean(), color=COR["OBLIVIATE"], lw=1.3)
        a.set_title(tit, fontsize=9)
        a.set_xlabel("Passo")
    ax[0].set_yscale("log")
    ax[1].set_yscale("log")
    fig.tight_layout()
    salvar(fig, "treino_obliviate")


def _loss_log(arq):
    pts = []
    for lin in open(arq, encoding="utf-8", errors="ignore"):
        lin = lin.strip()
        if lin.startswith("{'loss'"):
            try:
                r = ast.literal_eval(lin)
                pts.append((r["epoch"], r["loss"]))
            except Exception:
                pass
    return np.array(pts)


def fig_treino_simnpo():
    base = F3 / "openunlearning"
    rodadas = [("R1 (γ=0,125, δ=0, LR 1e-5)", "train_v3ou_SimNPO_principal_lr1e-05_ep10_b4.5_g0.125_d0_a1_bs32_s42.log", ":"),
               ("R2 (γ=0,25, δ=1, LR 1e-5)", "train_v3ou_SimNPO_principal_lr1e-05_ep10_b4.5_g0.25_d1_a1_bs32_s42.log", "--"),
               ("R3 (γ=0,25, δ=1, LR 2e-5)", "train_v3ou_SimNPO_principal_lr2e-05_ep10_b4.5_g0.25_d1_a1_bs32_s42.log", "-")]
    fig, a = plt.subplots(figsize=(LARG * 0.8, 2.6))
    for nome, arq, ls in rodadas:
        p = _loss_log(base / arq)
        if len(p):
            a.plot(p[:, 0], p[:, 1], ls=ls, lw=1.5, color=COR["SimNPO"], label=nome)
    a.set_xlabel("Época")
    a.set_ylabel("Perda de treino (γ·$L_f$ + α·$L_r$)")
    a.legend()
    fig.tight_layout()
    salvar(fig, "treino_simnpo")


# ================================================================================================
# 4. Compromisso esquecimento × dano: todas as rodadas dos três métodos
#    (valores das tabelas de rodadas de Resultados_Unlearning_v3.md; x = progresso do vazamento
#    até o gold, y = perda no retain depois do unlearning)
# ================================================================================================
RODADAS = {
    "SUGD": [(1, 0.03, 0.137), (2, -0.01, 0.011), (3, 0.65, 1.65), (4, 0.01, 0.008),
             (5, 0.0002, 0.013), (6, 0.05, 0.009), (7, 0.26, 0.095)],
    "OBLIVIATE": [(1, 1.25, 0.032), (2, 1.13, 0.22), (3, 2.59, 0.097), (4, 1.36, 0.052)],
    "SimNPO": [(1, 0.03, 0.086), (2, 0.38, 0.047), (3, 0.77, 0.0014)],
}
FINAL = {"SUGD": 7, "OBLIVIATE": 4, "SimNPO": 3}


def fig_tradeoff():
    fig, a = plt.subplots(figsize=(LARG * 0.85, 3.4))
    a.axvspan(0.5, 1.5, color="#bbbbbb", alpha=0.3, lw=0)
    a.axhline(0.1, color="k", ls="--", lw=0.9)
    a.text(1.97, 0.112, "limite do retain = 0,1", ha="right", fontsize=8)
    a.text(1.47, 3.2, "faixa de progresso\naceita [0,5; 1,5]", ha="right", va="top", fontsize=8)
    for m, pts in RODADAS.items():
        x = np.array([p[1] for p in pts])
        y = np.array([p[2] for p in pts])
        a.scatter(x, y, s=34, marker=MARC[m], color=COR[m], label=m, zorder=3, alpha=0.9)
        for r, xi, yi in pts:
            fin = r == FINAL[m]
            if fin:
                a.scatter([xi], [yi], s=150, marker=MARC[m], facecolors="none", edgecolors="k", linewidths=1.3, zorder=4)
            a.annotate(f"R{r}", (xi, yi), xytext=(4, 4), textcoords="offset points", fontsize=7.5,
                       fontweight="bold" if fin else "normal")
    a.set_yscale("log")
    a.set_xlim(-0.08, 2.0)
    a.set_ylim(0.0008, 3.5)
    a.set_xlabel(f"Progresso do vazamento até o {PO} (0 = antes, 1 = {PO})")
    a.set_ylabel("Perda no retain após o desaprendizado (escala log)")
    a.scatter([], [], s=150, marker="o", facecolors="none", edgecolors="k", label="configuração final")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=4, columnspacing=1.0, handletextpad=0.3)
    fig.tight_layout()
    salvar(fig, "tradeoff_rodadas")


# ================================================================================================
# 5. Avaliação comum
# ================================================================================================
MODELOS = [("antes (v3)", "antes (v3)", COR["antes"], ":"), ("SUGD R7", "SUGD", COR["SUGD"], "-"),
           ("OBLIVIATE R4", "OBLIVIATE", COR["OBLIVIATE"], "-"), ("SimNPO R3", "SimNPO", COR["SimNPO"], "-"),
           ("gold", "gold", COR["gold"], "-"), ("base", "base", COR["base"], "--")]
ARQ = {"antes (v3)": "antes_v3", "SUGD R7": "SUGD_R7", "OBLIVIATE R4": "OBLIVIATE_R4", "SimNPO R3": "SimNPO_R3",
       "gold": "gold", "base": "base"}


def _csv(nome):
    return pd.read_csv(F3 / "avaliacao_comum" / f"por_qa_{ARQ[nome]}.csv")


def fig_ecdf():
    fig, a = plt.subplots(figsize=(LARG * 0.85, 3.2))
    for nome, rot, cor, ls in MODELOS:
        d = _csv(nome)
        x = np.sort(d.loc[d.grupo == "forget", "perda"].clip(lower=1e-4).values)
        y = np.arange(1, len(x) + 1) / len(x)
        a.plot(x, y, color=cor, ls=ls, lw=2.2 if nome == "gold" else 1.5,
               label="antes do desaprendizado" if nome == "antes (v3)" else (PO if nome == "gold" else nome))
    a.set_xscale("log")
    a.set_xlabel("Perda por QA do grupo forget (escala log)")
    a.set_ylabel("Fração acumulada das QAs")
    a.legend(loc="upper left")
    fig.tight_layout()
    salvar(fig, "ecdf_forget")


def fig_rouge():
    grupos = [("forget", "Forget"), ("retain", "Retain"), ("compartilhado", "Compartilhado")]
    fig, a = plt.subplots(figsize=(LARG, 2.9))
    larg = 0.13
    for i, (nome, rot, cor, ls) in enumerate(MODELOS):
        d = _csv(nome)
        v = [d.loc[d.grupo == g, "rougeL_recall_pt"].mean() for g, _ in grupos]
        b = a.bar(np.arange(3) + (i - 2.5) * larg, v, larg, color=cor, label="antes" if nome == "antes (v3)" else (PO if nome == "gold" else rot),
                  edgecolor="k", linewidth=0.4, hatch="//" if nome == "base" else None)
        for xx, vv in zip(np.arange(3) + (i - 2.5) * larg, v):
            a.text(xx, vv + 0.015, f"{vv:.2f}".replace(".", ","), ha="center", fontsize=6.3, rotation=90)
    a.set_xticks(range(3))
    a.set_xticklabels([r for _, r in grupos])
    a.set_ylabel("ROUGE-L (recall) das respostas geradas")
    a.set_ylim(0, 1.25)
    a.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.16), columnspacing=1.0, handlelength=1.2)
    fig.tight_layout()
    salvar(fig, "rouge_grupos")


def fig_auc():
    r = pd.read_csv(F3 / "avaliacao_comum" / "resumo_vs_gold.csv", index_col=0)
    fig, a = plt.subplots(figsize=(LARG * 0.8, 2.6))
    ordem = ["antes (v3)", "SUGD R7", "OBLIVIATE R4", "SimNPO R3", "base", "gold"]
    cores = [dict((m[0], m[2]) for m in MODELOS)[o] for o in ordem]
    auc = [r.loc[o, "AUC modelo × gold"] for o in ordem]
    a.axhline(0.5, color="k", ls="--", lw=0.9)
    a.bar(range(len(ordem)), auc, color=cores, edgecolor="k", linewidth=0.4)
    for i, v in enumerate(auc):
        a.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    a.set_xticks(range(len(ordem)))
    a.set_xticklabels(["padrão-\nouro" if o == "gold" else o.replace(" (v3)", "").replace(" ", "\n", 1) for o in ordem], fontsize=8)
    a.set_ylabel(f"AUC das perdas do forget\n(modelo × {PO})")
    a.set_ylim(0, 1.12)
    a.text(-0.45, 0.52, f"0,5 = indistinguível do {PO}", ha="left", fontsize=7.5)
    fig.tight_layout()
    salvar(fig, "auc_gold")


# ================================================================================================
# 6. Ajuste fino LoRA: perda de treino do modelo completo e do gold (trainer_log.jsonl do LLaMA-Factory)
# ================================================================================================
def fig_finetune():
    fig, a = plt.subplots(figsize=(LARG * 0.8, 2.6))
    for pasta, nome, cor, ls in [("olmo_v3_completo_lora", r"Modelo ajustado $\theta_{ft}$ (caso + retenção)", COR["antes"], "-"),
                                 ("olmo_v3_gold_lora", r"Modelo padrão-ouro $\theta_{po}$ (só retenção)", COR["gold"], "--")]:
        d = pd.read_json(DRIVE / pasta / "trainer_log.jsonl", lines=True).dropna(subset=["loss"])
        a.plot(d["epoch"], d["loss"], color=cor, ls=ls, lw=1.4, label=nome)
        print(f"  {pasta}: perda final registrada = {d['loss'].iloc[-1]:.4f}")
    a.set_yscale("log")
    a.set_xlabel("Época")
    a.set_ylabel("Perda de treino (escala log)")
    a.legend()
    fig.tight_layout()
    salvar(fig, "treino_finetune")


if __name__ == "__main__":
    alvo = set(sys.argv[1:])
    for nome, f in [("finetune", fig_finetune), ("probing", fig_probing), ("influencia", fig_influencia), ("obliviate", fig_treino_obliviate),
                    ("simnpo", fig_treino_simnpo), ("tradeoff", fig_tradeoff), ("ecdf", fig_ecdf),
                    ("rouge", fig_rouge), ("auc", fig_auc)]:
        if not alvo or nome in alvo:
            f()
