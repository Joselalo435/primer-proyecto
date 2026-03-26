#!/usr/bin/env python3
"""
Football Odds Analyzer
======================
Analiza cuotas de casas de apuestas para cualquier liga del mundo,
detecta valor estadístico y recomienda la jugada más fundamentada.

Modelo estadístico:
  - Distribución de Poisson para goles esperados
  - Eliminación del margen (vig) de la casa
  - Cálculo de valor esperado (EV) por mercado
  - Criterio de Kelly para tamaño de apuesta
  - Análisis multilinea: 1X2, BTTS, Over/Under, Hándicap Asiático
"""

import math
import json
from dataclasses import dataclass, field
from typing import Optional

# ──────────────────────────────────────────────────────────────────────────────
# Modelos de datos
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class MatchInfo:
    home_team: str
    away_team: str
    league: str
    date: str
    time: str
    home_form: float = 1.0   # factor de forma 0.5-1.5 (1.0 = neutro)
    away_form: float = 1.0
    home_advantage: float = 1.10  # factor ventaja local estándar
    h2h_home_wins: int = 0        # historial H2H
    h2h_draws: int = 0
    h2h_away_wins: int = 0
    injuries_home: int = 0        # número de bajas importantes
    injuries_away: int = 0
    motivation_home: float = 1.0  # 0.8=baja, 1.0=normal, 1.2=alta
    motivation_away: float = 1.0


@dataclass
class OddsLine:
    # Mercado 1X2
    home_win: Optional[float] = None
    draw: Optional[float] = None
    away_win: Optional[float] = None

    # Ambos marcan (BTTS)
    btts_yes: Optional[float] = None
    btts_no: Optional[float] = None

    # Totales (Over/Under 2.5 por defecto)
    over_goals: float = 2.5
    over: Optional[float] = None
    under: Optional[float] = None

    # Hándicap Asiático / Línea alternativa
    asian_handicap: Optional[float] = None  # ej: -0.5, +0.5, -1.0
    ah_home: Optional[float] = None
    ah_away: Optional[float] = None

    # Doble oportunidad
    dc_1x: Optional[float] = None   # 1X
    dc_x2: Optional[float] = None   # X2
    dc_12: Optional[float] = None   # 12


@dataclass
class BetRecommendation:
    market: str
    selection: str
    odds: float
    fair_odds: float
    implied_prob: float
    fair_prob: float
    value_pct: float          # EV en %
    kelly_fraction: float     # fracción Kelly
    confidence: str           # ALTA / MEDIA / BAJA
    reasoning: list[str] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────────────────────
# Motor estadístico
# ──────────────────────────────────────────────────────────────────────────────

class FootballAnalyzer:

    # Promedios globales de referencia (basados en datos históricos internacionales)
    GLOBAL_HOME_GOALS_AVG = 1.45
    GLOBAL_AWAY_GOALS_AVG = 1.10
    GLOBAL_HOME_WIN_RATE  = 0.46
    GLOBAL_DRAW_RATE      = 0.25
    GLOBAL_AWAY_WIN_RATE  = 0.29
    GLOBAL_BTTS_RATE      = 0.52
    GLOBAL_OVER25_RATE    = 0.52

    # Penalización por bajas
    INJURY_PENALTY = 0.04   # -4% de ataque/defensa por baja importante

    def __init__(self, match: MatchInfo, odds: OddsLine):
        self.match = match
        self.odds = odds
        self._compute_fair_probabilities()

    # ── Probabilidades implícitas (sin margen) ──────────────────────────────

    @staticmethod
    def _remove_vig(raw_probs: dict) -> dict:
        """Elimina el margen de la casa para obtener probabilidades justas."""
        total = sum(raw_probs.values())
        if total == 0:
            return raw_probs
        return {k: v / total for k, v in raw_probs.items()}

    @staticmethod
    def _odds_to_prob(odds: float) -> float:
        return 1 / odds if odds and odds > 1 else 0.0

    # ── Modelo Poisson ──────────────────────────────────────────────────────

    @staticmethod
    def _poisson_pmf(k: int, lam: float) -> float:
        """P(X=k) para distribución de Poisson."""
        if lam <= 0:
            return 1.0 if k == 0 else 0.0
        return (math.exp(-lam) * lam**k) / math.factorial(k)

    def _score_matrix(self, mu_home: float, mu_away: float, max_goals: int = 8):
        """Matriz de probabilidades para cada resultado exacto."""
        matrix = {}
        for h in range(max_goals + 1):
            for a in range(max_goals + 1):
                matrix[(h, a)] = (
                    self._poisson_pmf(h, mu_home) *
                    self._poisson_pmf(a, mu_away)
                )
        return matrix

    def _estimate_lambda(self):
        """
        Estima goles esperados por equipo usando:
        1) Probabilidades implícitas del mercado 1X2 (si están disponibles)
        2) Ajustes por forma, lesiones, motivación, H2H
        """
        if all([self.odds.home_win, self.odds.draw, self.odds.away_win]):
            raw = {
                "H": self._odds_to_prob(self.odds.home_win),
                "D": self._odds_to_prob(self.odds.draw),
                "A": self._odds_to_prob(self.odds.away_win),
            }
            fair = self._remove_vig(raw)
            ph, pd, pa = fair["H"], fair["D"], fair["A"]

            # Relación empírica: mayor prob de victoria → más goles esperados
            mu_home = self.GLOBAL_HOME_GOALS_AVG * (ph / self.GLOBAL_HOME_WIN_RATE) ** 0.5
            mu_away = self.GLOBAL_AWAY_GOALS_AVG * (pa / self.GLOBAL_AWAY_WIN_RATE) ** 0.5
        else:
            mu_home = self.GLOBAL_HOME_GOALS_AVG
            mu_away = self.GLOBAL_AWAY_GOALS_AVG

        # Ajustes cualitativos
        m = self.match
        mu_home *= m.home_form * m.home_advantage * m.motivation_home
        mu_away *= m.away_form * m.motivation_away

        # Penalización por bajas
        mu_home *= max(0.5, 1 - m.injuries_home * self.INJURY_PENALTY)
        mu_away *= max(0.5, 1 - m.injuries_away * self.INJURY_PENALTY)

        # Ajuste H2H
        total_h2h = m.h2h_home_wins + m.h2h_draws + m.h2h_away_wins
        if total_h2h >= 3:
            h2h_home_rate = m.h2h_home_wins / total_h2h
            h2h_away_rate = m.h2h_away_wins / total_h2h
            h2h_weight = min(0.20, total_h2h * 0.02)  # máx 20% de influencia
            mu_home *= (1 + h2h_weight * (h2h_home_rate - self.GLOBAL_HOME_WIN_RATE))
            mu_away *= (1 + h2h_weight * (h2h_away_rate - self.GLOBAL_AWAY_WIN_RATE))

        return max(0.1, mu_home), max(0.1, mu_away)

    # ── Cálculo central ────────────────────────────────────────────────────

    def _compute_fair_probabilities(self):
        self.mu_home, self.mu_away = self._estimate_lambda()
        matrix = self._score_matrix(self.mu_home, self.mu_away)

        # 1X2
        self.p_home = sum(v for (h, a), v in matrix.items() if h > a)
        self.p_draw = sum(v for (h, a), v in matrix.items() if h == a)
        self.p_away = sum(v for (h, a), v in matrix.items() if h < a)

        # BTTS
        self.p_btts_yes = sum(v for (h, a), v in matrix.items() if h > 0 and a > 0)
        self.p_btts_no  = 1 - self.p_btts_yes

        # Over/Under
        line = self.odds.over_goals
        self.p_over  = sum(v for (h, a), v in matrix.items() if (h + a) > line)
        self.p_under = sum(v for (h, a), v in matrix.items() if (h + a) < line)
        # Empate exacto en línea entera: split
        self.p_push  = sum(v for (h, a), v in matrix.items() if (h + a) == line)
        if line == int(line):  # línea entera → push posible
            self.p_over  += self.p_push * 0.5
            self.p_under += self.p_push * 0.5

        # Doble oportunidad
        self.p_dc_1x = self.p_home + self.p_draw
        self.p_dc_x2 = self.p_away + self.p_draw
        self.p_dc_12 = self.p_home + self.p_away

        # Hándicap Asiático
        self.p_ah_home = None
        self.p_ah_away = None
        if self.odds.asian_handicap is not None:
            hcap = self.odds.asian_handicap
            self.p_ah_home = sum(
                v for (h, a), v in matrix.items()
                if (h - a + hcap) > 0
            )
            # Split si handicap exacto
            push_ah = sum(
                v for (h, a), v in matrix.items()
                if (h - a + hcap) == 0
            )
            self.p_ah_home += push_ah * 0.5
            self.p_ah_away = 1 - self.p_ah_home

    # ── Valor esperado y Kelly ─────────────────────────────────────────────

    @staticmethod
    def _expected_value(fair_prob: float, odds: float) -> float:
        """EV% = fair_prob * odds - 1"""
        return fair_prob * odds - 1

    @staticmethod
    def _kelly(fair_prob: float, odds: float, fraction: float = 0.25) -> float:
        """Kelly fraccionado (fracción=0.25 = cuarto Kelly, conservador)."""
        if odds <= 1:
            return 0.0
        b = odds - 1
        q = 1 - fair_prob
        k = (b * fair_prob - q) / b
        return max(0, k * fraction)

    @staticmethod
    def _confidence(ev: float, fair_prob: float) -> str:
        if ev >= 0.07 and fair_prob >= 0.55:
            return "ALTA"
        if ev >= 0.03 and fair_prob >= 0.40:
            return "MEDIA"
        return "BAJA"

    # ── Análisis de todos los mercados ────────────────────────────────────

    def analyze(self) -> list[BetRecommendation]:
        recs = []

        def _add(market, selection, odds_val, fair_prob, reasoning_extra=None):
            if not odds_val or odds_val <= 1.0 or fair_prob <= 0:
                return
            implied = self._odds_to_prob(odds_val)
            ev = self._expected_value(fair_prob, odds_val)
            if ev <= -0.20:   # descartamos si pérdida esperada >20%
                return
            fair_o = round(1 / fair_prob, 3) if fair_prob > 0 else 0
            kelly = self._kelly(fair_prob, odds_val)
            conf = self._confidence(ev, fair_prob)
            reasons = self._build_reasoning(market, selection, fair_prob, ev)
            if reasoning_extra:
                reasons.extend(reasoning_extra)
            recs.append(BetRecommendation(
                market=market,
                selection=selection,
                odds=odds_val,
                fair_odds=fair_o,
                implied_prob=round(implied * 100, 2),
                fair_prob=round(fair_prob * 100, 2),
                value_pct=round(ev * 100, 2),
                kelly_fraction=round(kelly * 100, 2),
                confidence=conf,
                reasoning=reasons,
            ))

        m = self.match
        o = self.odds

        # ── 1X2 ──
        _add("1X2", f"Victoria {m.home_team}", o.home_win, self.p_home)
        _add("1X2", "Empate", o.draw, self.p_draw)
        _add("1X2", f"Victoria {m.away_team}", o.away_win, self.p_away)

        # ── BTTS ──
        _add("BTTS", "Ambos Marcan SÍ", o.btts_yes, self.p_btts_yes)
        _add("BTTS", "Ambos Marcan NO", o.btts_no, self.p_btts_no)

        # ── Over/Under ──
        lbl = f"{o.over_goals:.1f}"
        _add(f"Totales {lbl}", f"Más de {lbl}", o.over, self.p_over)
        _add(f"Totales {lbl}", f"Menos de {lbl}", o.under, self.p_under)

        # ── Doble Oportunidad ──
        _add("Doble Oportunidad", f"1X ({m.home_team} o Empate)", o.dc_1x, self.p_dc_1x)
        _add("Doble Oportunidad", f"X2 (Empate o {m.away_team})", o.dc_x2, self.p_dc_x2)
        _add("Doble Oportunidad", f"12 ({m.home_team} o {m.away_team})", o.dc_12, self.p_dc_12)

        # ── Hándicap Asiático ──
        if o.asian_handicap is not None and self.p_ah_home is not None:
            sign = "+" if o.asian_handicap > 0 else ""
            hcap_lbl = f"{sign}{o.asian_handicap}"
            _add(f"Hándicap Asiático {hcap_lbl}",
                 f"{m.home_team} {hcap_lbl}", o.ah_home, self.p_ah_home)
            _add(f"Hándicap Asiático {hcap_lbl}",
                 f"{m.away_team} {-o.asian_handicap:+.1f}", o.ah_away, self.p_ah_away)

        # Ordenar: primero mayor EV, luego mayor confianza
        conf_order = {"ALTA": 0, "MEDIA": 1, "BAJA": 2}
        recs.sort(key=lambda r: (-r.value_pct, conf_order[r.confidence]))
        return recs

    def _build_reasoning(self, market, selection, fair_prob, ev) -> list[str]:
        reasons = []
        m = self.match

        reasons.append(
            f"Goles esperados: {m.home_team} {self.mu_home:.2f} | "
            f"{m.away_team} {self.mu_away:.2f}"
        )

        if fair_prob >= 0.60:
            reasons.append(f"Probabilidad justa elevada ({fair_prob*100:.1f}%) – alta frecuencia histórica")
        elif fair_prob >= 0.45:
            reasons.append(f"Probabilidad justa moderada ({fair_prob*100:.1f}%) – mercado competitivo")
        else:
            reasons.append(f"Probabilidad justa baja ({fair_prob*100:.1f}%) – apuesta de valor/largo plazo")

        if ev > 0:
            reasons.append(f"Valor positivo (+{ev*100:.1f}%): la cuota real supera el riesgo estimado")
        else:
            reasons.append(f"Sin valor estadístico ({ev*100:.1f}%): el mercado valora más este resultado")

        if m.home_form > 1.1:
            reasons.append(f"{m.home_team} en buena forma reciente (factor {m.home_form:.2f})")
        if m.away_form > 1.1:
            reasons.append(f"{m.away_team} en buena forma reciente (factor {m.away_form:.2f})")
        if m.home_form < 0.9:
            reasons.append(f"{m.home_team} en mala forma reciente (factor {m.home_form:.2f})")
        if m.away_form < 0.9:
            reasons.append(f"{m.away_team} en mala forma reciente (factor {m.away_form:.2f})")

        if m.injuries_home >= 2:
            reasons.append(f"Atención: {m.home_team} con {m.injuries_home} bajas importantes")
        if m.injuries_away >= 2:
            reasons.append(f"Atención: {m.away_team} con {m.injuries_away} bajas importantes")

        total_h2h = m.h2h_home_wins + m.h2h_draws + m.h2h_away_wins
        if total_h2h >= 3:
            reasons.append(
                f"H2H ({total_h2h} partidos): "
                f"{m.home_team} {m.h2h_home_wins}V – "
                f"Empate {m.h2h_draws}E – "
                f"{m.away_team} {m.h2h_away_wins}V"
            )

        if m.motivation_home > 1.1:
            reasons.append(f"{m.home_team} con alta motivación (título/descenso)")
        if m.motivation_away > 1.1:
            reasons.append(f"{m.away_team} con alta motivación (título/descenso)")

        return reasons

    # ── Asesor principal ───────────────────────────────────────────────────

    def top_pick(self) -> Optional[BetRecommendation]:
        recs = self.analyze()
        positives = [r for r in recs if r.value_pct > 0]
        return positives[0] if positives else (recs[0] if recs else None)


# ──────────────────────────────────────────────────────────────────────────────
# Presentación en consola
# ──────────────────────────────────────────────────────────────────────────────

def _bar(value: float, max_val: float = 100, width: int = 20) -> str:
    filled = int((value / max_val) * width)
    return "█" * filled + "░" * (width - filled)


def print_report(match: MatchInfo, odds: OddsLine, analyzer: FootballAnalyzer):
    recs = analyzer.analyze()
    best = analyzer.top_pick()

    sep = "═" * 70

    print(f"\n{sep}")
    print(f"  ANALIZADOR DE FÚTBOL – REPORTE ESTADÍSTICO")
    print(sep)
    print(f"  Partido : {match.home_team} vs {match.away_team}")
    print(f"  Liga    : {match.league}")
    print(f"  Fecha   : {match.date}  {match.time}")
    print(f"  Goles esperados: {match.home_team} → {analyzer.mu_home:.2f}  |  {match.away_team} → {analyzer.mu_away:.2f}")
    print(sep)

    print("\n  PROBABILIDADES ESTIMADAS (modelo Poisson + ajustes)\n")
    print(f"  {'Resultado':<30} {'Prob. justa':>12}  {'Visualización'}")
    print(f"  {'-'*60}")
    rows = [
        (f"Victoria {match.home_team}", analyzer.p_home),
        ("Empate", analyzer.p_draw),
        (f"Victoria {match.away_team}", analyzer.p_away),
        ("Ambos marcan SÍ", analyzer.p_btts_yes),
        (f"Más de {odds.over_goals:.1f} goles", analyzer.p_over),
        (f"Menos de {odds.over_goals:.1f} goles", analyzer.p_under),
    ]
    for label, prob in rows:
        print(f"  {label:<30} {prob*100:>10.1f}%  {_bar(prob*100)}")

    print(f"\n{sep}")
    print(f"  ANÁLISIS DE MERCADOS – VALOR ESPERADO")
    print(sep)
    print(f"\n  {'Mercado':<28} {'Selección':<28} {'Cuota':>6}  {'Justa':>6}  {'EV%':>7}  {'Conf'}")
    print(f"  {'-'*85}")

    for r in recs:
        ev_str = f"+{r.value_pct:.1f}%" if r.value_pct >= 0 else f"{r.value_pct:.1f}%"
        marker = " ◀ MEJOR" if r is best else ""
        print(
            f"  {r.market:<28} {r.selection:<28} {r.odds:>6.2f}  {r.fair_odds:>6.2f}  "
            f"{ev_str:>7}  [{r.confidence}]{marker}"
        )

    if best:
        print(f"\n{sep}")
        print(f"  JUGADA RECOMENDADA")
        print(sep)
        print(f"  Mercado   : {best.market}")
        print(f"  Selección : {best.selection}")
        print(f"  Cuota     : {best.odds:.2f}  (cuota justa estimada: {best.fair_odds:.2f})")
        print(f"  Prob. impl: {best.implied_prob:.1f}%  →  Prob. justa: {best.fair_prob:.1f}%")
        ev_str = f"+{best.value_pct:.1f}%" if best.value_pct >= 0 else f"{best.value_pct:.1f}%"
        print(f"  Valor EV  : {ev_str}")
        print(f"  Kelly ¼   : {best.kelly_fraction:.1f}% del bankroll sugerido")
        print(f"  Confianza : {best.confidence}")
        print(f"\n  Fundamentación:")
        for r in best.reasoning:
            print(f"    • {r}")

    print(f"\n{sep}")
    print("  ADVERTENCIA: Este análisis es orientativo. Las apuestas")
    print("  implican riesgo económico. Apuesta con responsabilidad.")
    print(f"{sep}\n")


# ──────────────────────────────────────────────────────────────────────────────
# Entrada interactiva
# ──────────────────────────────────────────────────────────────────────────────

def _ask(prompt: str, default=None, cast=str):
    suffix = f" [{default}]" if default is not None else ""
    while True:
        raw = input(f"  {prompt}{suffix}: ").strip()
        if raw == "" and default is not None:
            return default
        if raw == "":
            continue
        try:
            return cast(raw)
        except (ValueError, TypeError):
            print(f"  ⚠ Valor inválido, intenta de nuevo.")


def _ask_optional_float(prompt: str) -> Optional[float]:
    raw = input(f"  {prompt} [Enter=omitir]: ").strip()
    if raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def interactive_input() -> tuple[MatchInfo, OddsLine]:
    print("\n" + "═" * 70)
    print("  ANALIZADOR DE FÚTBOL – ENTRADA DE DATOS")
    print("═" * 70)

    print("\n── INFORMACIÓN DEL PARTIDO ──")
    home  = _ask("Equipo LOCAL")
    away  = _ask("Equipo VISITANTE")
    league = _ask("Liga / Competición")
    date  = _ask("Fecha (dd/mm/yyyy)")
    time_ = _ask("Hora (HH:MM)")

    print("\n── FACTORES DE AJUSTE (opcional, Enter=valor neutro) ──")
    home_form = _ask("Forma reciente LOCAL (0.7=mala, 1.0=normal, 1.3=buena)", 1.0, float)
    away_form = _ask("Forma reciente VISITANTE", 1.0, float)
    h_adv     = _ask("Factor ventaja local (default 1.10)", 1.10, float)
    inj_h     = _ask("Bajas importantes LOCAL (número)", 0, int)
    inj_a     = _ask("Bajas importantes VISITANTE (número)", 0, int)
    mot_h     = _ask("Motivación LOCAL (0.8=baja,1.0=normal,1.2=alta)", 1.0, float)
    mot_a     = _ask("Motivación VISITANTE", 1.0, float)

    print("\n── H2H (historial directo, Enter=omitir) ──")
    h2h_hv = _ask("Victorias LOCAL en H2H", 0, int)
    h2h_e  = _ask("Empates en H2H", 0, int)
    h2h_av = _ask("Victorias VISITANTE en H2H", 0, int)

    match = MatchInfo(
        home_team=home, away_team=away, league=league, date=date, time=time_,
        home_form=home_form, away_form=away_form, home_advantage=h_adv,
        injuries_home=inj_h, injuries_away=inj_a,
        motivation_home=mot_h, motivation_away=mot_a,
        h2h_home_wins=h2h_hv, h2h_draws=h2h_e, h2h_away_wins=h2h_av,
    )

    print("\n── CUOTAS DE TU CASA DE APUESTAS ──")
    print("  (Introduce la cuota decimal, ej: 2.10 | Enter=mercado no disponible)\n")

    hw  = _ask_optional_float("1X2 – Victoria LOCAL")
    dr  = _ask_optional_float("1X2 – Empate")
    aw  = _ask_optional_float("1X2 – Victoria VISITANTE")

    by  = _ask_optional_float("BTTS – Ambos marcan SÍ")
    bn  = _ask_optional_float("BTTS – Ambos marcan NO")

    og  = _ask("Línea de Totales (ej: 2.5)", 2.5, float)
    ov  = _ask_optional_float(f"Totales – MÁS de {og}")
    un  = _ask_optional_float(f"Totales – MENOS de {og}")

    dc1x = _ask_optional_float("Doble Oportunidad – 1X")
    dcx2 = _ask_optional_float("Doble Oportunidad – X2")
    dc12 = _ask_optional_float("Doble Oportunidad – 12")

    print("\n  Hándicap Asiático (ej: -0.5 para local, +0.5 para visita)")
    ah_line = _ask_optional_float("Línea de Hándicap Asiático")
    ah_h = ah_a = None
    if ah_line is not None:
        ah_h = _ask_optional_float(f"HA – Cuota LOCAL ({ah_line:+.1f})")
        ah_a = _ask_optional_float(f"HA – Cuota VISITANTE ({-ah_line:+.1f})")

    odds = OddsLine(
        home_win=hw, draw=dr, away_win=aw,
        btts_yes=by, btts_no=bn,
        over_goals=og, over=ov, under=un,
        dc_1x=dc1x, dc_x2=dcx2, dc_12=dc12,
        asian_handicap=ah_line, ah_home=ah_h, ah_away=ah_a,
    )
    return match, odds


# ──────────────────────────────────────────────────────────────────────────────
# Modo JSON (para integración con otros sistemas)
# ──────────────────────────────────────────────────────────────────────────────

def from_json(path: str) -> tuple[MatchInfo, OddsLine]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    m = data.get("match", {})
    o = data.get("odds", {})
    match = MatchInfo(
        home_team      = m.get("home_team", "Local"),
        away_team      = m.get("away_team", "Visitante"),
        league         = m.get("league", "-"),
        date           = m.get("date", "-"),
        time           = m.get("time", "-"),
        home_form      = m.get("home_form", 1.0),
        away_form      = m.get("away_form", 1.0),
        home_advantage = m.get("home_advantage", 1.10),
        injuries_home  = m.get("injuries_home", 0),
        injuries_away  = m.get("injuries_away", 0),
        motivation_home= m.get("motivation_home", 1.0),
        motivation_away= m.get("motivation_away", 1.0),
        h2h_home_wins  = m.get("h2h_home_wins", 0),
        h2h_draws      = m.get("h2h_draws", 0),
        h2h_away_wins  = m.get("h2h_away_wins", 0),
    )
    odds = OddsLine(
        home_win      = o.get("home_win"),
        draw          = o.get("draw"),
        away_win      = o.get("away_win"),
        btts_yes      = o.get("btts_yes"),
        btts_no       = o.get("btts_no"),
        over_goals    = o.get("over_goals", 2.5),
        over          = o.get("over"),
        under         = o.get("under"),
        dc_1x         = o.get("dc_1x"),
        dc_x2         = o.get("dc_x2"),
        dc_12         = o.get("dc_12"),
        asian_handicap= o.get("asian_handicap"),
        ah_home       = o.get("ah_home"),
        ah_away       = o.get("ah_away"),
    )
    return match, odds


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    import sys
    if len(sys.argv) > 1:
        # Modo JSON: python football_analyzer.py partido.json
        match, odds = from_json(sys.argv[1])
    else:
        # Modo interactivo
        match, odds = interactive_input()

    analyzer = FootballAnalyzer(match, odds)
    print_report(match, odds, analyzer)


if __name__ == "__main__":
    main()
