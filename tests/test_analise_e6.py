"""Regras de escolha do E6 (scripts/analise_e6.py; analises/e6_protocolo.md, critérios 1 a 4 e Emenda 2)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analise_e6 as e6  # noqa: E402


def _tudo(valor):
    return {(b, s): valor for b in e6.BRACOS for s in e6.SEMENTES}


def test_adota_quem_passa_nas_duas_sementes():
    preserva = {**_tudo(True), ("r0", 0): False, ("r0", 1): False, ("r1", 1): False}
    media = {("r1", 0): 72.0, ("r1", 1): 72.0, ("r2", 0): 70.0, ("r2", 1): 70.5}
    r = e6.adotar(preserva, _tudo(True), media)
    assert r["adotada"] == "r2"  # o R1 tem média maior, mas reprova na preservação na s1
    assert r["por_braco"]["r1"]["passa"] is False


def test_maior_media_escolhe_e_empate_nao():
    media = {("r1", 0): 72.0, ("r1", 1): 71.0, ("r2", 0): 71.0, ("r2", 1): 71.5}
    assert e6.adotar(_tudo(True), _tudo(True), media)["adotada"] == "r1"  # 71,5 contra 71,25
    media[("r2", 1)] = 72.0
    r = e6.adotar(_tudo(True), _tudo(True), media)
    assert r["adotada"] is None and "empate" in r["veredito"]


def test_r3_so_quando_nenhum_preserva():
    r = e6.adotar(_tudo(False), _tudo(True), {})
    assert r["adotada"] is None and "R3" in r["veredito"]
    preserva = {**_tudo(False), ("r1", 0): True, ("r1", 1): True}
    r = e6.adotar(preserva, {**_tudo(True), ("r1", 1): False}, {})
    assert r["adotada"] is None and "R3" not in r["veredito"] and "não previsto" in r["veredito"]


def test_falta_deixa_incompleto_mas_reprovar_decide():
    preserva = _tudo(True)
    del preserva[("r2", 1)]
    media = {k: 71.0 for k in _tudo(0)}
    r = e6.adotar(preserva, _tudo(True), media)
    assert r["veredito"] == "incompleto" and r["adotada"] is None
    preserva[("r2", 0)] = False  # reprovar numa semente já tira o braço, mesmo faltando a outra
    r = e6.adotar(preserva, _tudo(True), media)
    assert r["por_braco"]["r2"]["passa"] is False and r["adotada"] == "r1"


def test_ponto_passa_nas_duas_sementes_com_maior_media():
    preserva = {("r2", s, p): True for s in e6.SEMENTES for p in e6.PONTOS}
    preserva[("r2", 1, 25)] = False  # o de 25% tem a maior média, mas reprova na s1
    media = {("r2", s, p): {25: 73.0, 50: 72.5, 75: 72.0, 100: 72.2}[p] for s in e6.SEMENTES for p in e6.PONTOS}
    assert e6.escolher_ponto("r2", preserva, media)["ponto"] == 50
    del preserva[("r2", 0, 75)]
    assert e6.escolher_ponto("r2", preserva, media)["veredito"] == "incompleto"


def _escrever_prof(runs, nome, acertos):
    """8 respostas por família (4 casos em 2 ordens); as `acertos` primeiras estão certas."""
    partes = {"r3": [], "r2": []}
    for f in e6.PROF:
        parte = "r3" if f in ("postura_alvo", "inferencia_pt") else "r2"
        for k in range(8):
            partes[parte].append({"case_id": f"{f}{k // 2}", "group_id": f"{f}g{k // 2}", "family": f,
                                  "order": ("canonical", "rot1")[k % 2], "gold": "A",
                                  "pred": "A" if k < acertos else "B"})
    for parte, rows in partes.items():
        d = runs / f"profdev_{nome}_{parte}"
        d.mkdir(parents=True)
        (d / "predicoes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _veredito(passa):
    m = {"candidato": "1/1", "diferenca": 0.0, "ic95": [0.0, 0.0], "passa": passa}
    return {"medidas": {k: m for k in e6.MEDIDAS_GUARDA}, "passa": passa}


def _meta(runs, nome, sha, passos=9):
    (runs / nome).mkdir(parents=True, exist_ok=True)
    (runs / nome / "treino_meta.json").write_text(json.dumps({"dados_sha256": sha, "passos_total": passos}))


def test_analise_com_arquivos(tmp_path):
    runs, guarda = tmp_path / "runs", tmp_path / "guarda"
    guarda.mkdir()
    vereditos = {}
    for s in e6.SEMENTES:
        _escrever_prof(runs, e6.e3b(s), 6)
        _meta(runs, e6.e3b(s), f"x{s}")
        for b in e6.BRACOS:
            _meta(runs, e6.treino(b, s), f"x{s}")
            for p in e6.PONTOS:
                nome, rot = e6.nomes(b, s, p)
                _escrever_prof(runs, nome, {"r0": 6, "r1": 6, "r2": {25: 8, 50: 8, 75: 6, 100: 7}[p]}[b])
                vereditos[rot] = _veredito(b == "r2" and (p, s) != (25, 1))
    # um job mais antigo com veredito diferente para o mesmo rótulo: vale o mais novo
    (guarda / "dev_9.json").write_text(json.dumps(
        {"parte": "dev", "margem": 2.0, "candidatos": {"e6_r2_s0-adapter_p50": _veredito(False)}}))
    (guarda / "dev_10.json").write_text(json.dumps({"parte": "dev", "margem": 2.0, "candidatos": vereditos}))
    out = e6.analisar(runs, guarda)
    assert out["reproducao"]["passa"] is True
    assert out["decisao_final"]["R2 − R0 s0"]["diferenca"] == 12.5
    assert out["receita"]["adotada"] == "r2" and out["ponto"]["ponto"] == 50
    assert out["checkpoints"]["R2 s1 50%"]["decisao"]["media_4"] == 100.0
    assert out["checkpoints"]["Lumi-4B (congelado)"]["decisao"] == "falta"
    assert any("e6_r2_s0-adapter_p50" in a for a in out["avisos"])
    # dados diferentes num braço param o E6
    _meta(runs, e6.treino("r1", 1), "outro")
    out = e6.analisar(runs, guarda)
    assert out["reproducao"]["passa"] is False and out["receita"]["adotada"] is None
    assert "parado" in out["receita"]["veredito"] and out["ponto"] is None
