"""E6 (analises/e6_protocolo.md): reprodução do R0, decisão nas 4 com professor, preservação pelo guarda-corpo e as
regras registradas para escolher a receita e o ponto do treino.

    python scripts/analise_e6.py <pasta> [--guarda analises/guarda_corpo] [--saida analises/e6_resultados.json]

- <pasta> espelha o `runs/` do cluster: `profdev_<nome>_r3` e `profdev_<nome>_r2` de cada checkpoint
  (slurm/m3_prof.sbatch; o adaptador de NN% vira `<treino>_adapter_pNN`) e `<treino>/treino_meta.json` de cada
  treino, inclusive `e3b_eikos_s0` e `e3b_eikos_s1`. `profdev_congelado_*` (Lumi-4B), se houver, entra só na tabela.
- --guarda: os vereditos de scripts/guarda_corpo.py na parte dev (`dev_<job>.json`), com rótulos `<treino>-adapter`
  e `<treino>-adapter_pNN`.

O que falta sai como `null` ou "falta" e deixa incompletas só as conclusões que dependem dele.

Escrito em 29/11/2026, antes de qualquer resultado do R1 e do R2 (Emenda 2 do protocolo). Onde o protocolo não
dizia, as escolhas são:
- o IC da decisão é o da M3 (metrics.family_mean_bootstrap, 2.000 réplicas, semente 0), arredondado a 2 casas antes
  de comparar com −1,5, como o guarda-corpo faz com as margens dele;
- a reprodução compara as médias pontuais (|R0 − E3b| ≤ 1 ponto) e confere também a exposição casada: R0, R1 e R2
  com o mesmo número de atualizações do E3b na mesma semente;
- a "média de decisão nas 2 sementes" é a média simples das duas médias das 4 com professor;
- empate exato nessa média não escolhe ninguém;
- se um braço passa na preservação mas não é não inferior, e nenhum passa nas duas coisas, nenhuma receita é adotada
  e o R3 não entra: o protocolo só prevê o R3 quando nenhum passa na preservação.
"""
import argparse
import json
import sys
from pathlib import Path

from lumi_decision import metrics

PROF = ["postura_alvo", "inferencia_pt", "resposta_indireta", "correferencia"]
SEMENTES = (0, 1)
BRACOS = ("r0", "r1", "r2")
CANDIDATOS = ("r1", "r2")  # o R0 é a referência da decisão
PONTOS = (25, 50, 75, 100)
MARGEM_DECISAO = 1.5  # pontos: não inferior se o limite inferior do IC 95% for no mínimo −1,5
TOLERANCIA_R0 = 1.0  # pontos: |média do R0 − média do E3b| na mesma semente
MEDIDAS_GUARDA = ("A_direct", "A_cot", "ENEM_cot", "B")
MARGEM_GUARDA = 2.0  # a de scripts/guarda_corpo.py; vereditos com outra margem são ignorados


def treino(braco: str, s: int) -> str:
    return f"e6_{braco}_s{s}"


def e3b(s: int) -> str:
    return f"e3b_eikos_s{s}"


def nomes(braco: str, s: int, p: int) -> tuple[str, str]:
    """(nome no M3, rótulo no guarda-corpo) do adaptador de p% do treino."""
    t = treino(braco, s)
    return (t, f"{t}-adapter") if p == 100 else (f"{t}_adapter_p{p}", f"{t}-adapter_p{p}")


def todos(valores) -> bool | None:
    """False se algum reprova; None se nenhum reprova e algum falta; True se todos passam."""
    valores = list(valores)
    if any(v is False for v in valores):
        return False
    if any(v is None for v in valores):
        return None
    return True


def _ler_jsonl(arq: Path) -> list[dict]:
    return [json.loads(l) for l in arq.read_text(encoding="utf-8").splitlines() if l.strip()]


def carregar_prof(pasta: Path, nome: str) -> list[dict] | None:
    partes = [pasta / f"profdev_{nome}_{suf}" / "predicoes.jsonl" for suf in ("r3", "r2")]
    if not all(p.exists() for p in partes):
        return None
    return [r for p in partes for r in _ler_jsonl(p)]


def carregar_meta(pasta: Path, nome: str) -> dict | None:
    arq = pasta / nome / "treino_meta.json"
    return json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else None


def carregar_guarda(pasta: Path | None) -> tuple[dict, list[str]]:
    """{rótulo: veredito} da parte dev. Com o mesmo rótulo em mais de um arquivo, vale o do job mais novo."""
    out, avisos = {}, []
    if pasta is None or not pasta.is_dir():
        return out, avisos

    def job(arq: Path) -> int:
        n = arq.stem.removeprefix("dev_")
        return int(n) if n.isdigit() else -1

    for arq in sorted(pasta.glob("dev_*.json"), key=job):
        d = json.loads(arq.read_text(encoding="utf-8"))
        if d.get("parte") != "dev" or d.get("margem") != MARGEM_GUARDA:
            avisos.append(f"{arq.name}: parte {d.get('parte')!r}, margem {d.get('margem')!r}; ignorado")
            continue
        for rot, v in d["candidatos"].items():
            if rot in out and out[rot]["passa"] != v["passa"]:
                avisos.append(f"{rot}: vereditos diferentes em {out[rot]['arquivo']} e {arq.name}; vale {arq.name}")
            out[rot] = {**v, "arquivo": arq.name}
    return out, avisos


def media4(rows: list[dict]) -> float:
    """Média com peso igual das 4 famílias, em pontos."""
    accs = []
    for f in PROF:
        x = [r for r in rows if r["family"] == f]
        accs.append(sum(r["pred"] == r["gold"] for r in x) / len(x))
    return 100 * sum(accs) / len(accs)


def resumo_decisao(rows: list[dict]) -> dict:
    out = {}
    for f in PROF:
        x = [r for r in rows if r["family"] == f]
        out[f] = f"{sum(r['pred'] == r['gold'] for r in x)}/{len(x)}"
    out["media_4"] = round(media4(rows), 2)
    return out


def resumo_guarda(v: dict | None) -> dict | str:
    if v is None:
        return "falta"
    out = {"passa": v["passa"], "arquivo": v["arquivo"]}
    for m in MEDIDAS_GUARDA:
        r = v["medidas"].get(m)
        if r is None:
            out[m] = "falta"
            continue
        out[m] = (f"{r['candidato']} ({r['diferenca']:+.1f} [{r['ic95'][0]:+.1f}; {r['ic95'][1]:+.1f}]) "
                  f"{'ok' if r['passa'] else 'REPROVA'}")
    return out


def comparar(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """B − A na média das 4 com professor, com o IC da M3 (famílias fixas, reamostrando grupos)."""
    m = metrics.family_mean_bootstrap(rows_a, rows_b, require_families=PROF)
    d = {"diferenca": round(100 * m["delta_media_familias"], 2),
         "ic95": [round(100 * m["ic95"][0], 2), round(100 * m["ic95"][1], 2)]}
    d["texto"] = f"{d['diferenca']:+.2f} [{d['ic95'][0]:+.2f}; {d['ic95'][1]:+.2f}]"
    return d


def _media_2(media: dict, chaves: list) -> float | None:
    m = [media.get(k) for k in chaves]
    return None if None in m else sum(m) / len(m)


def adotar(preserva: dict, nao_inf: dict, media: dict) -> dict:
    """Critério 3. As chaves são (braço, semente); valores bool ou float, ausentes ou None quando faltam."""
    por = {}
    for c in CANDIDATOS:
        p = [preserva.get((c, s)) for s in SEMENTES]
        n = [nao_inf.get((c, s)) for s in SEMENTES]
        m2 = _media_2(media, [(c, s) for s in SEMENTES])
        passa = todos(p + n)
        if passa and m2 is None:
            passa = None
        por[c] = {"preservacao": p, "nao_inferior": n, "passa": passa,
                  "media_decisao_2_sementes": None if m2 is None else round(m2, 2)}
    base = {"adotada": None, "por_braco": por}
    if any(v["passa"] is None for v in por.values()):
        return {"veredito": "incompleto", **base}
    passam = [c for c in CANDIDATOS if por[c]["passa"]]
    if passam:
        medias = {c: _media_2(media, [(c, s) for s in SEMENTES]) for c in passam}
        topo = [c for c in passam if medias[c] == max(medias.values())]
        if len(topo) > 1:
            return {"veredito": f"empate exato entre {', '.join(c.upper() for c in topo)}: o protocolo não desempata",
                    **base}
        return {"veredito": f"{topo[0].upper()} adotada", **base, "adotada": topo[0]}
    pres = {c: todos(por[c]["preservacao"]) for c in CANDIDATOS}
    if any(v is None for v in pres.values()):
        return {"veredito": "nenhuma adotada; falta preservação para saber se entra o R3", **base}
    preservam = [c for c in CANDIDATOS if pres[c]]
    if not preservam:
        return {"veredito": "nenhuma passa na preservação: entra o R3, com protocolo próprio", **base}
    return {"veredito": f"nenhuma adotada: {', '.join(c.upper() for c in preservam)} passa na preservação mas não é "
                        "não inferior na decisão (caso não previsto no protocolo)", **base}


def escolher_ponto(braco: str, preserva: dict, media: dict) -> dict:
    """Critério 4. As chaves são (braço, semente, ponto)."""
    pontos = {}
    for p in PONTOS:
        v = [preserva.get((braco, s, p)) for s in SEMENTES]
        m2 = _media_2(media, [(braco, s, p) for s in SEMENTES])
        passa = todos(v)
        if passa and m2 is None:
            passa = None
        pontos[p] = {"preservacao": v, "passa": passa, "media_decisao_2_sementes": None if m2 is None else round(m2, 2)}
    base = {"braco": braco, "ponto": None, "pontos": pontos}
    if any(x["passa"] is None for x in pontos.values()):
        return {"veredito": "incompleto", **base}
    ok = [p for p in PONTOS if pontos[p]["passa"]]
    if not ok:
        return {"veredito": "nenhum ponto passa na preservação nas 2 sementes", **base}
    medias = {p: _media_2(media, [(braco, s, p) for s in SEMENTES]) for p in ok}
    topo = [p for p in ok if medias[p] == max(medias.values())]
    if len(topo) > 1:
        return {"veredito": f"empate exato entre os pontos {topo}: o protocolo não desempata", **base}
    return {"veredito": f"ponto de {topo[0]}%", **base, "ponto": topo[0]}


def _igual(a: dict, b: dict, campo: str) -> bool:
    return a.get(campo) is not None and a.get(campo) == b.get(campo)


def analisar(pasta: Path, guarda: Path | None) -> dict:
    vereditos, avisos = carregar_guarda(guarda)
    tabela = {"Lumi-4B (congelado)": ("congelado", None)}
    tabela |= {f"E3b s{s}": (e3b(s), f"{e3b(s)}-adapter") for s in SEMENTES}
    tabela |= {f"{b.upper()} s{s} {p}%": nomes(b, s, p) for b in BRACOS for s in SEMENTES for p in PONTOS}

    rows, ref = {}, None
    for nome, _ in tabela.values():
        r = carregar_prof(pasta, nome)
        if r is not None and {x["family"] for x in r} != set(PROF):
            avisos.append(f"profdev_{nome}: famílias {sorted({x['family'] for x in r})}; ignorado")
            r = None
        if r is not None:
            chaves = sorted((x["case_id"], x["order"]) for x in r)
            if ref is None:
                ref = (nome, chaves)
            elif chaves != ref[1]:
                avisos.append(f"profdev_{nome}: questões diferentes das de profdev_{ref[0]}; ignorado")
                r = None
        rows[nome] = r
    media = {n: media4(r) for n, r in rows.items() if r is not None}

    checkpoints = {}
    for rotulo, (nome, rot) in tabela.items():
        checkpoints[rotulo] = {"decisao": "falta" if rows[nome] is None else resumo_decisao(rows[nome]),
                               "preservacao": "referência" if rot is None else resumo_guarda(vereditos.get(rot))}

    reproducao, treinos = {}, {}
    for s in SEMENTES:
        ref_meta, item = carregar_meta(pasta, e3b(s)), {}
        for b in BRACOS:
            m = carregar_meta(pasta, treino(b, s))
            ok = ref_meta is not None and m is not None
            item[f"{b}_dados_iguais_ao_e3b"] = _igual(m, ref_meta, "dados_sha256") if ok else None
            item[f"{b}_mesmas_atualizacoes"] = _igual(m, ref_meta, "passos_total") if ok else None
            treinos[treino(b, s)] = None if m is None else {
                k: m.get(k) for k in ("git", "passos_total", "snapshots_passo_pct", "e6") if m.get(k) is not None}
        a, r0 = rows[e3b(s)], rows[treino("r0", s)]
        if a is None or r0 is None:
            item["r0_menos_e3b"], item["r0_a_ate_1_ponto"] = None, None
        else:
            d = comparar(a, r0)
            item["r0_menos_e3b"], item["r0_a_ate_1_ponto"] = d["texto"], abs(d["diferenca"]) <= TOLERANCIA_R0
        item["passa"] = todos(v for k, v in item.items() if k != "r0_menos_e3b")
        reproducao[f"s{s}"] = item
    reproducao["passa"] = todos(reproducao[f"s{s}"]["passa"] for s in SEMENTES)

    nao_inf, decisao_final = {}, {}
    for c in CANDIDATOS:
        for s in SEMENTES:
            a, b = rows[treino("r0", s)], rows[treino(c, s)]
            rotulo = f"{c.upper()} − R0 s{s}"
            if a is None or b is None:
                nao_inf[(c, s)], decisao_final[rotulo] = None, "falta"
                continue
            d = comparar(a, b)
            nao_inf[(c, s)] = d["ic95"][0] >= -MARGEM_DECISAO
            decisao_final[rotulo] = {**d, "nao_inferior": nao_inf[(c, s)]}

    def passa(rot: str) -> bool | None:
        v = vereditos.get(rot)
        return None if v is None else v["passa"]

    preserva_final = {(b, s): passa(nomes(b, s, 100)[1]) for b in BRACOS for s in SEMENTES}
    preserva_ponto = {(b, s, p): passa(nomes(b, s, p)[1]) for b in BRACOS for s in SEMENTES for p in PONTOS}
    media_final = {(b, s): media.get(treino(b, s)) for b in BRACOS for s in SEMENTES}
    media_ponto = {(b, s, p): media.get(nomes(b, s, p)[0]) for b in BRACOS for s in SEMENTES for p in PONTOS}

    receita = adotar(preserva_final, nao_inf, media_final)
    if reproducao["passa"] is False:
        receita = {**receita, "adotada": None,
                   "veredito": "E6 parado: a conferência de reprodução falhou (o protocolo manda investigar)"}
    ponto = escolher_ponto(receita["adotada"], preserva_ponto, media_ponto) if receita["adotada"] else None
    return {"reproducao": reproducao, "treinos": treinos, "checkpoints": checkpoints, "decisao_final": decisao_final,
            "preservacao_final": {f"{b.upper()} s{s}": preserva_final[(b, s)] for b in BRACOS for s in SEMENTES},
            "receita": receita, "ponto": ponto, "avisos": avisos}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pasta")
    ap.add_argument("--guarda", default=str(Path(__file__).resolve().parents[1] / "analises" / "guarda_corpo"))
    ap.add_argument("--saida")
    a = ap.parse_args()
    texto = json.dumps(analisar(Path(a.pasta), Path(a.guarda)), indent=1, ensure_ascii=False)
    print(texto)
    if a.saida:
        Path(a.saida).parent.mkdir(parents=True, exist_ok=True)
        Path(a.saida).write_text(texto + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
