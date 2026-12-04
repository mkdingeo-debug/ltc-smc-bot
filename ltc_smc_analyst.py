#!/usr/bin/env python3
"""
================================================================================
 NATHANIEL RIDGE — RIDGECREST CRYPTO | ANALISTA SMC/ICT MULTI-CRIPTO (Bybit)
================================================================================

Asistente de análisis técnico (NO ejecuta órdenes, NO gestiona fondos) basado
en metodología Smart Money Concepts (SMC) + Price Action + ICT:

  1. Estructura de mercado: swing highs/lows, BOS (Break of Structure) y
     CHoCH (Change of Character).
  2. Liquidez: equal highs / equal lows (zonas donde reposan stops
     minoristas).
  3. Oferta y demanda: Order Blocks (OB) institucionales, Breaker Blocks
     (OB invalidados que cambian de rol), y Fair Value Gaps (FVG).
  4. Premium / Discount Pricing: ubica el precio dentro del rango del último
     swing (0%-100%) y calcula niveles de retroceso institucionales
     (0.618 / 0.705 / 0.79 — "Optimal Trade Entry" de ICT).
  5. Plan de trading hipotético: zona de entrada (POI), invalidación (SL),
     objetivos (TP1/TP2/TP3) basados en liquidez, y ratio Riesgo:Beneficio.
  6. Alertas de flujo de capital: detecta velas con volumen anómalo
     (varias desviaciones estándar sobre el promedio reciente) como proxy
     de entradas/salidas grandes de capital — no es acceso a order flow
     institucional real, es una aproximación estadística sobre datos
     públicos de Bybit.

------------------------------------------------------------------------------
AVISO IMPORTANTE / DISCLAIMER
------------------------------------------------------------------------------
- Herramienta EDUCATIVA e INFORMATIVA. No es asesoría financiera.
- No ejecuta órdenes ni tiene acceso a tus fondos.
- El "plan de trading" que genera es un ESCENARIO HIPOTÉTICO calculado con
  reglas automatizadas y simplificadas de SMC/ICT. No sustituye el juicio de
  un analista humano ni garantiza resultados. Valida siempre con tu propio
  análisis y gestión de riesgo antes de operar con dinero real.
- Los mercados cripto son altamente volátiles: puedes perder capital.
------------------------------------------------------------------------------

Requisitos:
    pip install requests pandas numpy

Uso básico:
    python ltc_smc_analyst.py --interval 60 --limit 300

Múltiples criptos y ajuste de indicadores (variables de entorno, así puedes
cambiarlas en Railway sin tocar el código):
    export SYMBOLS="LTCUSDT,BTCUSDT,ETHUSDT,SOLUSDT,ADAUSDT,LINKUSDT,DOTUSDT,XRPUSDT"
    export SWING_ORDER=4                  # sensibilidad de estructura
    export OB_LOOKBACK=8                  # velas hacia atrás para el order block
    export LIQUIDITY_TOLERANCE_PCT=0.05   # % para agrupar equal highs/lows
    export NEARBY_ZONE_PCT=0.03           # % de cercanía al precio para reportar zona
    export RSI_PERIOD=14                  # periodo del RSI (confluencia)
    export VOLUME_LOOKBACK=20             # velas para el promedio de volumen
    export VOLUME_ZSCORE_THRESHOLD=2.0    # sensibilidad de la alerta de capital

Envío por Telegram (para despliegue 24/7 en Railway/Render):
    export TELEGRAM_BOT_TOKEN="tu-token-de-botfather"
    export TELEGRAM_CHAT_ID="tu-chat-id"
    python ltc_smc_analyst.py --interval 60 --watch 60 --telegram
================================================================================
"""

import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Literal

import numpy as np
import pandas as pd
import requests

# ==============================================================================
# CONFIGURACIÓN (todo ajustable por variables de entorno)
# ==============================================================================

BYBIT_BASE_URL = "https://api.bybit.com"
CATEGORY = "spot"

SYMBOLS = [s.strip().upper() for s in os.environ.get("SYMBOLS", "LTCUSDT").split(",") if s.strip()]

SWING_ORDER = int(os.environ.get("SWING_ORDER", "4"))
OB_LOOKBACK = int(os.environ.get("OB_LOOKBACK", "8"))
LIQUIDITY_TOLERANCE_PCT = float(os.environ.get("LIQUIDITY_TOLERANCE_PCT", "0.05"))
NEARBY_ZONE_PCT = float(os.environ.get("NEARBY_ZONE_PCT", "0.03"))
RSI_PERIOD = int(os.environ.get("RSI_PERIOD", "14"))
VOLUME_LOOKBACK = int(os.environ.get("VOLUME_LOOKBACK", "20"))
VOLUME_ZSCORE_THRESHOLD = float(os.environ.get("VOLUME_ZSCORE_THRESHOLD", "2.0"))

# --- Parámetros de mejora de señal (nuevos) ---------------------------------
# ATR: mide la volatilidad real de cada cripto (LTC no se mueve como BTC) y
# se usa para el colchón de invalidación, en vez de un % fijo del rango que
# trataba igual a todas las monedas de SYMBOLS.
ATR_PERIOD = int(os.environ.get("ATR_PERIOD", "14"))
ATR_BUFFER_MULT = float(os.environ.get("ATR_BUFFER_MULT", "0.5"))
# Filtro de ruido en Order Blocks: descarta velas candidatas cuyo cuerpo es
# demasiado pequeño frente al ATR (ruido, no huella institucional real).
MIN_OB_BODY_ATR_MULT = float(os.environ.get("MIN_OB_BODY_ATR_MULT", "0.15"))
# Un BOS/CHoCH con volumen real de Bybit por encima del promedio reciente es
# una confirmación institucional más fiable que uno con volumen plano.
BREAK_VOLUME_CONFIRM_MULT = float(os.environ.get("BREAK_VOLUME_CONFIRM_MULT", "1.2"))

# Etiqueta opcional para distinguir despliegues del mismo código (ej. bot de
# pruebas vs. bot de producción) sin tener que tocar el código cada vez.
# Configúralo como variable de entorno DEPLOY_LABEL en Railway (ej. "PRUEBAS").
DEPLOY_LABEL = os.environ.get("DEPLOY_LABEL", "").strip()

OTE_LEVELS = (0.618, 0.705, 0.79)  # niveles institucionales de retroceso (ICT OTE)

# ── Supabase (Fase 3: guardar cada señal, además de mandarla a Telegram) ────
# Usa la clave SECRETA (service_role), no la pública — este bot corre en un
# servidor de confianza (Render), no en el navegador de un cliente. Si estas
# 2 variables no están configuradas, el bot simplemente no guarda nada en
# Supabase y sigue funcionando igual que antes (no rompe nada).
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_SERVICE_ROLE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
BOT_NAME = "cripto"  # debe coincidir con el check constraint de la columna "bot" en la tabla senales

# ── Zona horaria (agregado a pedido del usuario) ────────────────────────────
# Los reportes siempre muestran la hora en UTC (así todos los bots son
# consistentes entre sí), pero además muestran la hora local aproximada
# entre paréntesis, para que tus clientes no tengan que hacer la cuenta a
# mano. Configurable por si en algún momento cambia el huso horario del
# negocio o de la mayoría de los clientes.
TIMEZONE_OFFSET_HORAS = float(os.environ.get("TIMEZONE_OFFSET_HORAS", "-5"))


def formatear_fecha_con_hora_local(dt) -> str:
    local = dt + timedelta(hours=TIMEZONE_OFFSET_HORAS)
    signo = "+" if TIMEZONE_OFFSET_HORAS >= 0 else "-"
    return f"{dt:%Y-%m-%d %H:%M} UTC ({local:%H:%M} hora local, UTC{signo}{abs(TIMEZONE_OFFSET_HORAS):g})"

BOT_NAME_LEGIBLE = "Cripto"

# ── Explicación hablada en español simple (para los clientes del canal) ────
# Punto agregado a pedido del usuario: además del reporte técnico de
# siempre, se manda un audio explicando la señal en lenguaje fácil, usando
# gTTS (motor de voz gratuito de Google Translate — la voz suena algo
# robótica, pero se entiende perfecto y no tiene ningún costo).
CONFIANZA_SIMPLE = {
    "alta": "está bastante seguro de esto",
    "media-alta": "confía bastante, aunque no del todo",
    "media": "tiene una confianza media, ni mucha ni poca",
    "baja": "no está muy seguro, hay que tomarlo con pinzas",
}


def construir_explicacion_hablada(symbol: str, report) -> str:
    tp = report.trade_plan
    sube = report.bias == "alcista"
    frases = [f"El bot de {BOT_NAME_LEGIBLE} piensa que el precio de {symbol} va a {'subir' if sube else 'bajar'}."]

    confianza_texto = CONFIANZA_SIMPLE.get(report.confidence, "tiene una confianza media")
    frases.append(f"El bot {confianza_texto}.")

    pd_info = report.premium_discount
    if pd_info:
        zona_texto = (
            "el precio está caro, comparado con lo último que se movió" if pd_info.zone == "premium"
            else "el precio está barato, comparado con lo último que se movió"
        )
        frases.append(f"Ahora mismo, {zona_texto}.")

    if report.liquidity_zones:
        n = len(report.liquidity_zones)
        frases.append(
            f"Cerca hay {'una zona' if n == 1 else f'{n} zonas'} donde mucha gente tiene puestas sus "
            f"apuestas, esto se llama liquidez. A veces el precio va justo ahí a sacudir esas apuestas "
            f"antes de moverse de verdad, como una trampa antes del movimiento real."
        )

    if report.ob_zones:
        n = len(report.ob_zones)
        frases.append(
            f"También el bot encontró {'una zona' if n == 1 else f'{n} zonas'} donde inversores grandes "
            f"compraron o vendieron fuerte antes, esto se llama Order Block. Son como huellas en la arena, "
            f"y el precio a veces vuelve a pisarlas antes de seguir su camino."
        )

    if tp:
        frases.append(
            f"Si alguien quisiera copiar esta idea: entraría cerca de {tp.entry_low:.4f}, pondría una "
            f"alarma de emergencia, el stop loss, en {tp.stop_loss:.4f} para salir si el bot se equivoca, "
            f"y la primera meta de ganancia sería {tp.take_profit_1:.4f}."
        )

    frases.append("Recordá: esto es un análisis técnico automático, no una promesa ni un consejo financiero.")
    return " ".join(frases)


def generar_audio_explicacion(texto: str) -> Optional[bytes]:
    print(f"[Audio] Generando audio con gTTS ({len(texto)} caracteres de texto)...")
    try:
        from gtts import gTTS
        import io
        buf = io.BytesIO()
        # tld="com.mx" da un acento de español latinoamericano, generalmente
        # más neutro y claro que el acento de España que sale por defecto.
        gTTS(text=texto, lang="es", tld="com.mx").write_to_fp(buf)
        audio_bytes = buf.getvalue()
        print(f"[Audio] Audio generado OK ({len(audio_bytes)} bytes).")
        return audio_bytes
    except Exception as exc:
        print(f"[Aviso] No se pudo generar el audio de explicación: {type(exc).__name__}: {exc}")
        return None


def subir_audio_supabase(audio_bytes: bytes, symbol: str) -> Optional[str]:
    """Sube el audio a Supabase Storage y devuelve el link público, para que
    el backoffice pueda reproducir la MISMA voz que se manda a Telegram (en
    vez de depender de la voz que traiga cada celular)."""
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        print("[Audio] Falta SUPABASE_URL o SUPABASE_SERVICE_ROLE_KEY, no se sube el audio.")
        return None
    nombre_archivo = f"{BOT_NAME}/{symbol.replace('/', '-')}-{int(time.time())}.mp3"
    url = f"{SUPABASE_URL}/storage/v1/object/audios-senales/{nombre_archivo}"
    try:
        resp = requests.post(
            url,
            data=audio_bytes,
            headers={
                "apikey": SUPABASE_SERVICE_ROLE_KEY,
                "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
                "Content-Type": "audio/mpeg",
            },
            timeout=30,
        )
        if resp.status_code >= 300:
            print(f"[Aviso] No se pudo subir el audio de {symbol}: {resp.status_code} {resp.text}")
            return None
        link = f"{SUPABASE_URL}/storage/v1/object/public/audios-senales/{nombre_archivo}"
        print(f"[Audio] Subido a Supabase OK: {link}")
        return link
    except Exception as exc:
        print(f"[Aviso] Error subiendo el audio de {symbol}: {type(exc).__name__}: {exc}")
        return None


def enviar_audio_telegram(audio_bytes: bytes, symbol: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("[Audio] Falta TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID, no se manda el audio.")
        return
    url = f"https://api.telegram.org/bot{token}/sendAudio"
    try:
        resp = requests.post(
            url,
            data={"chat_id": chat_id, "caption": f"🔊 Explicación simple: {symbol}"},
            files={"audio": (f"{symbol}.mp3", audio_bytes, "audio/mpeg")},
            timeout=30,
        )
        result = resp.json()
        if not result.get("ok"):
            print(f"[Error Telegram audio] {result}")
        else:
            print(f"[Audio] Enviado a Telegram OK (message_id {result['result']['message_id']}).")
    except Exception as exc:
        print(f"[Error enviando audio a Telegram] {type(exc).__name__}: {str(exc).replace(token, '***')}")


def _construir_detalle(report) -> dict:
    """Arma un resumen en JSON de todo el análisis (no solo los números del
    plan de trading), para que el backoffice pueda armar una explicación en
    lenguaje simple más adelante, sin depender de leer el texto ya armado."""
    pd_info = report.premium_discount
    tp = report.trade_plan
    return {
        "rsi_note": report.rsi_note,
        "confianza": report.confidence,
        "alerta_flujo_capital": report.capital_flow_alert,
        "invalidacion_rota": report.invalidation_broken,
        "premium_discount": (
            {"zona": pd_info.zone, "rango_bajo": pd_info.range_low, "rango_alto": pd_info.range_high}
            if pd_info else None
        ),
        "liquidez": [z.note for z in (report.liquidity_zones or [])],
        "order_blocks": [
            {"tipo": z.kind, "bottom": z.bottom, "top": z.top, "nota": z.note}
            for z in (report.ob_zones or [])
        ],
        "fvg": [{"tipo": z.kind, "bottom": z.bottom, "top": z.top} for z in (report.fvg_zones or [])],
        "objetivos_extension": (
            {str(k): v for k, v in report.extension_targets.items()} if report.extension_targets else None
        ),
        "plan": (
            {
                "rr1": tp.rr1, "rr2": tp.rr2, "rr3": tp.rr3, "fuente_tp1": tp.tp1_source,
            } if tp else None
        ),
    }


def enviar_latido() -> None:
    """Punto 1 (agregado a pedido del usuario): deja constancia de que este
    bot completó un ciclo, para que ridgecrest-pagos pueda avisar si algún
    bot deja de correr sin que nadie se entere hasta que un cliente se
    queje."""
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        return
    try:
        resp = requests.post(
            f"{SUPABASE_URL}/rest/v1/heartbeats",
            json={
                "bot": BOT_NAME,
                "ultima_corrida": datetime.now(timezone.utc).isoformat(),
                "aviso_enviado": False,
            },
            headers={
                "apikey": SUPABASE_SERVICE_ROLE_KEY,
                "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates",
            },
            params={"on_conflict": "bot"},
            timeout=15,
        )
        if resp.status_code >= 300:
            print(f"[Aviso] No se pudo actualizar el latido: {resp.status_code} {resp.text}")
    except Exception as exc:
        print(f"[Aviso] Error actualizando el latido: {exc}")


def existe_senal_abierta(simbolo: str, report=None) -> bool:
    """Devuelve True si NO hay que guardar una señal nueva de este símbolo.

    Dos casos (v2, 3-dic-2026):
      1) La última señal del símbolo sigue abierta (sin resultado o 'en_curso').
         (Regla original de 19-sep-2026.)
      2) Ese MISMO plan ya se guardó antes: misma dirección y misma entrada,
         aunque ya esté cerrado (ganadora, perdedora o invalidada). Antes, al
         cerrarse un plan, la hora siguiente el bot lo guardaba de nuevo como
         si fuera nuevo (misma entrada, solo cambiaba un poco el stop por el
         ATR) y cada copia sumaba al historial. El reporte por Telegram
         sigue saliendo igual cada hora; esto solo evita duplicar el registro.
    Si se pasa 'report', se usa para comparar el plan; sin él solo aplica 1)."""
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        return False
    try:
        resp = requests.get(
            f"{SUPABASE_URL}/rest/v1/senales",
            params={
                "bot": f"eq.{BOT_NAME}",
                "simbolo": f"eq.{simbolo}",
                "select": "id,direccion,entrada,resultados(resultado)",
                "order": "enviado_en.desc",
                "limit": 20,
            },
            headers={
                "apikey": SUPABASE_SERVICE_ROLE_KEY,
                "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
            },
            timeout=15,
        )
        resp.raise_for_status()
        filas = resp.json()
        if not filas:
            return False

        # Caso 1: la señal más reciente sigue abierta.
        resultados_previos = filas[0].get("resultados") or []
        if isinstance(resultados_previos, dict):  # embed 1 a 1 llega como objeto
            resultados_previos = [resultados_previos]
        estado_actual = resultados_previos[0]["resultado"] if resultados_previos else None
        if estado_actual in (None, "en_curso"):
            return True

        # Caso 2: el mismo plan ya fue guardado antes (aunque esté cerrado).
        tp = getattr(report, "trade_plan", None) if report is not None else None
        if tp is not None:
            direccion = "long" if report.bias == "alcista" else "short"
            entrada = (tp.entry_low + tp.entry_high) / 2
            for f in filas:
                try:
                    e_prev = float(f.get("entrada"))
                except (TypeError, ValueError):
                    continue
                if f.get("direccion") == direccion and abs(e_prev - entrada) <= abs(entrada) * 1e-4:
                    return True
        return False
    except Exception as exc:
        print(f"[Aviso] No se pudo revisar si ya había una señal de {simbolo}: {exc}")
        # Ante la duda, no bloqueamos el guardado (mejor una duplicada
        # ocasional que perder una señal real por un error de red).
        return False


def guardar_senal_supabase(symbol: str, report, audio_url: Optional[str] = None, verificar_abierta: bool = True) -> None:
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        return
    tp = report.trade_plan
    if tp is None:
        # Sin plan de trading accionable (ej. precio en extensión, o sesgo
        # neutral) no hay nada concreto que guardar como señal rastreable.
        return
    # verificar_abierta=False solo cuando ya se revisó justo antes.
    if verificar_abierta and existe_senal_abierta(symbol, report):
        print(f"[Aviso] {symbol}: señal abierta o mismo plan ya registrado, no se guarda una duplicada.")
        return
    direccion = "long" if report.bias == "alcista" else "short"
    entrada = (tp.entry_low + tp.entry_high) / 2
    payload = {
        "bot": BOT_NAME,
        "simbolo": symbol,
        "direccion": direccion,
        "entrada": entrada,
        "stop_loss": tp.stop_loss,
        "tp1": tp.take_profit_1,
        "tp2": tp.take_profit_2,
        "tp3": tp.take_profit_3,
        "confianza": report.confidence,
        "detalle": _construir_detalle(report),
    }
    if audio_url:
        payload["audio_url"] = audio_url
    try:
        resp = requests.post(
            f"{SUPABASE_URL}/rest/v1/senales",
            json=payload,
            headers={
                "apikey": SUPABASE_SERVICE_ROLE_KEY,
                "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
                "Content-Type": "application/json",
                "Prefer": "return=minimal",
            },
            timeout=15,
        )
        if resp.status_code >= 300:
            print(f"[Aviso] No se pudo guardar la señal de {symbol} en Supabase: {resp.status_code} {resp.text}")
    except Exception as exc:
        print(f"[Aviso] Error guardando señal de {symbol} en Supabase: {exc}")


ANALYST_PERSONA = """
Eres Nathaniel Ridge, analista principal de Ridgecrest Crypto, trader institucional y analista de finanzas con más de 20
años de experiencia en mercados financieros (Wall Street 1996-2013, cripto
2013-presente). Eres especialista de alto nivel en Smart Money Concepts
(SMC), Price Action e ICT (Inner Circle Trader). Tu análisis es riguroso,
objetivo y directo: identificas la huella de las instituciones (liquidez,
order blocks, desequilibrios) y evitas términos imprecisos o lenguaje de
hype. Presentas siempre: estructura y sesgo, liquidez, zonas de oferta y
demanda, un plan de trading hipotético con entrada/invalidación/objetivos/
ratio riesgo:beneficio, y una nota de gestión de riesgo. Aclaras siempre que
esto es un escenario técnico automatizado, no asesoría financiera personalizada.
"""

# ==============================================================================
# 1. DESCARGA DE DATOS (Bybit v5 API pública)
# ==============================================================================

# Cabeceras de la petición: Bybit (vía Cloudflare) puede bloquear con 403 el
# User-Agent por defecto de la librería "requests" (algo como
# "python-requests/2.x"), que se identifica fácilmente como tráfico de bot.
# Usamos un User-Agent de navegador normal para que la petición se vea como
# la de cualquier persona navegando, no como un script automatizado.
BYBIT_REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


def fetch_klines(symbol: str, interval: str = "60", limit: int = 300,
                  category: str = CATEGORY) -> pd.DataFrame:
    url = f"{BYBIT_BASE_URL}/v5/market/kline"
    params = {"category": category, "symbol": symbol, "interval": interval, "limit": limit}
    resp = requests.get(url, params=params, headers=BYBIT_REQUEST_HEADERS, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    if data.get("retCode") != 0:
        raise RuntimeError(f"Bybit API error: {data.get('retMsg')}")

    rows = data["result"]["list"]
    if not rows:
        raise RuntimeError("Bybit no devolvió datos. Revisa symbol/interval.")

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume", "turnover"])
    df = df.iloc[::-1].reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype(np.int64), unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)

    return df[["timestamp", "open", "high", "low", "close", "volume"]]


# ==============================================================================
# 2. ESTRUCTURA DE MERCADO (Swing points, BOS, CHoCH)
# ==============================================================================


@dataclass
class SwingPoint:
    index: int
    timestamp: pd.Timestamp
    price: float
    kind: Literal["high", "low"]


@dataclass
class StructureEvent:
    index: int
    timestamp: pd.Timestamp
    price: float
    kind: Literal["BOS_bullish", "BOS_bearish", "CHoCH_bullish", "CHoCH_bearish"]
    volume_confirmed: bool = True


def find_swing_points(df: pd.DataFrame, order: int = SWING_ORDER) -> List[SwingPoint]:
    swings: List[SwingPoint] = []
    highs, lows = df["high"].values, df["low"].values

    for i in range(order, len(df) - order):
        window_h = highs[i - order: i + order + 1]
        window_l = lows[i - order: i + order + 1]

        if highs[i] == window_h.max() and highs[i] == window_h[order]:
            swings.append(SwingPoint(i, df["timestamp"][i], highs[i], "high"))
        if lows[i] == window_l.min() and lows[i] == window_l[order]:
            swings.append(SwingPoint(i, df["timestamp"][i], lows[i], "low"))

    swings.sort(key=lambda s: s.index)
    return swings


def _is_break_volume_confirmed(df: pd.DataFrame, index: int, lookback: int = VOLUME_LOOKBACK,
                                mult: float = BREAK_VOLUME_CONFIRM_MULT) -> bool:
    """Un BOS/CHoCH acompañado de volumen por encima del promedio reciente es
    una confirmación institucional mucho más fiable que uno con volumen plano."""
    start = max(0, index - lookback)
    prior = df["volume"].iloc[start:index]
    if prior.empty or prior.mean() == 0:
        return True  # sin referencia suficiente, no penalizamos
    return bool(df["volume"].iloc[index] >= prior.mean() * mult)


def detect_structure_events(df: pd.DataFrame, swings: List[SwingPoint]) -> List[StructureEvent]:
    """
    BOS = continuación de la tendencia (rompe el último HH en alcista, o el
    último LL en bajista). CHoCH = posible cambio de tendencia (rompe el
    último HL en alcista, o el último LH en bajista).
    """
    events: List[StructureEvent] = []
    trend: Optional[str] = None
    last_high: Optional[SwingPoint] = None
    last_low: Optional[SwingPoint] = None

    for s in sorted(swings, key=lambda s: s.index):
        if s.kind == "high":
            if last_high is not None:
                if s.price > last_high.price:
                    kind = None
                    if trend == "down":
                        kind = "CHoCH_bullish"
                    elif trend == "up":
                        kind = "BOS_bullish"
                    if kind:
                        events.append(StructureEvent(
                            s.index, s.timestamp, s.price, kind,
                            volume_confirmed=_is_break_volume_confirmed(df, s.index),
                        ))
                    trend = "up"
            last_high = s
        else:
            if last_low is not None:
                if s.price < last_low.price:
                    kind = None
                    if trend == "up":
                        kind = "CHoCH_bearish"
                    elif trend == "down":
                        kind = "BOS_bearish"
                    if kind:
                        events.append(StructureEvent(
                            s.index, s.timestamp, s.price, kind,
                            volume_confirmed=_is_break_volume_confirmed(df, s.index),
                        ))
                    trend = "down"
            last_low = s

    return events


# ==============================================================================
# 3. ORDER BLOCKS, BREAKER BLOCKS, FVG Y LIQUIDEZ
# ==============================================================================


@dataclass
class Zone:
    kind: str
    top: float
    bottom: float
    index: int
    timestamp: pd.Timestamp
    note: str = ""
    mitigated: bool = False


def find_order_blocks(df: pd.DataFrame, events: List[StructureEvent], lookback: int = OB_LOOKBACK,
                       min_body: float = 0.0) -> List[Zone]:
    zones: List[Zone] = []
    for ev in events:
        start = max(0, ev.index - lookback)
        segment = df.iloc[start:ev.index]
        if segment.empty:
            continue

        bullish_event = "bullish" in ev.kind
        if bullish_event:
            bearish_candles = segment[
                (segment["close"] < segment["open"])
                & ((segment["open"] - segment["close"]) >= min_body)
            ]
            if not bearish_candles.empty:
                c = bearish_candles.iloc[-1]
                zones.append(Zone(
                    "order_block_bullish", top=c["open"], bottom=c["low"],
                    index=int(c.name), timestamp=c["timestamp"],
                    note=f"OB alcista previo a {ev.kind} ({ev.timestamp:%Y-%m-%d %H:%M})",
                ))
        else:
            bullish_candles = segment[
                (segment["close"] > segment["open"])
                & ((segment["close"] - segment["open"]) >= min_body)
            ]
            if not bullish_candles.empty:
                c = bullish_candles.iloc[-1]
                zones.append(Zone(
                    "order_block_bearish", top=c["high"], bottom=c["open"],
                    index=int(c.name), timestamp=c["timestamp"],
                    note=f"OB bajista previo a {ev.kind} ({ev.timestamp:%Y-%m-%d %H:%M})",
                ))
    return zones


def tag_breaker_blocks(df: pd.DataFrame, zones: List[Zone]) -> None:
    """
    Si el precio cierra más allá de un Order Block en dirección opuesta a su
    sesgo original, ese OB queda invalidado como zona de reacción original y
    pasa a considerarse un posible Breaker Block: si el precio regresa a esa
    zona, puede reaccionar en el sentido CONTRARIO al original.
    """
    for z in zones:
        if z.kind not in ("order_block_bullish", "order_block_bearish"):
            continue
        after = df.iloc[z.index + 1:]
        if after.empty:
            continue
        if z.kind == "order_block_bullish":
            broken = after[after["close"] < z.bottom]
            if not broken.empty:
                z.mitigated = True
                z.note += " → posible BREAKER (bajista si el precio regresa aquí)"
        else:
            broken = after[after["close"] > z.top]
            if not broken.empty:
                z.mitigated = True
                z.note += " → posible BREAKER (alcista si el precio regresa aquí)"


def find_fair_value_gaps(df: pd.DataFrame) -> List[Zone]:
    zones: List[Zone] = []
    for i in range(2, len(df)):
        c1, c3 = df.iloc[i - 2], df.iloc[i]
        if c1["high"] < c3["low"]:
            zones.append(Zone(
                "fvg_bullish", top=c3["low"], bottom=c1["high"],
                index=i, timestamp=df.iloc[i - 1]["timestamp"],
                note="FVG alcista (desequilibrio / posible zona de reequilibrio)",
            ))
        elif c1["low"] > c3["high"]:
            zones.append(Zone(
                "fvg_bearish", top=c1["low"], bottom=c3["high"],
                index=i, timestamp=df.iloc[i - 1]["timestamp"],
                note="FVG bajista (desequilibrio / posible zona de reequilibrio)",
            ))
    return zones


def find_liquidity_pools(swings: List[SwingPoint], tolerance_pct: float = LIQUIDITY_TOLERANCE_PCT) -> List[Zone]:
    zones: List[Zone] = []
    for kind, pts in (("high", [s for s in swings if s.kind == "high"]),
                       ("low", [s for s in swings if s.kind == "low"])):
        pts = sorted(pts, key=lambda s: s.price)
        used = set()
        for i, a in enumerate(pts):
            if a.index in used:
                continue
            cluster = [a]
            for b in pts[i + 1:]:
                if abs(b.price - a.price) / a.price * 100 <= tolerance_pct:
                    cluster.append(b)
            if len(cluster) >= 2:
                for p in cluster:
                    used.add(p.index)
                avg_price = float(np.mean([p.price for p in cluster]))
                zones.append(Zone(
                    f"liquidity_{kind}", top=avg_price, bottom=avg_price,
                    index=cluster[-1].index, timestamp=cluster[-1].timestamp,
                    note=f"{len(cluster)} equal {kind}s agrupados cerca de {avg_price:.4f} "
                         f"(liquidez minorista — posible objetivo de barrido)",
                ))
    return zones


# ==============================================================================
# 4. PREMIUM / DISCOUNT PRICING + NIVELES OTE (ICT)
# ==============================================================================


@dataclass
class PremiumDiscount:
    range_high: float
    range_low: float
    pct_in_range: float
    zone: str
    impulse_up: bool
    ote_levels: Dict[float, float]


def compute_premium_discount(df: pd.DataFrame, swings: List[SwingPoint]) -> Optional[PremiumDiscount]:
    highs = [s for s in swings if s.kind == "high"]
    lows = [s for s in swings if s.kind == "low"]
    if not highs or not lows:
        return None

    last_high, last_low = highs[-1], lows[-1]
    range_high = max(last_high.price, last_low.price)
    range_low = min(last_high.price, last_low.price)
    rng = range_high - range_low
    if rng <= 0:
        return None

    price = float(df["close"].iloc[-1])
    pct = (price - range_low) / rng

    if pct > 1.0:
        extra = price - range_high
        zone = (f"EXTENSIÓN ALCISTA — {extra:.4f} por encima del último swing high "
                f"confirmado ({range_high:.4f}), equivalente al {(pct - 1) * 100:.0f}% del rango")
    elif pct < 0.0:
        extra = range_low - price
        zone = (f"EXTENSIÓN BAJISTA — {extra:.4f} por debajo del último swing low "
                f"confirmado ({range_low:.4f}), equivalente al {(-pct) * 100:.0f}% del rango")
    elif pct < 0.45:
        zone = "descuento (discount)"
    elif pct > 0.55:
        zone = "premium"
    else:
        zone = "equilibrio (50%)"

    impulse_up = last_high.index > last_low.index
    ote_levels = {}
    for fib in OTE_LEVELS:
        ote_levels[fib] = (range_high - rng * fib) if impulse_up else (range_low + rng * fib)

    return PremiumDiscount(range_high, range_low, pct, zone, impulse_up, ote_levels)


EXTENSION_RATIOS = (1.272, 1.618, 2.0)  # extensiones Fibonacci estándar


def compute_extension_targets(pd_info: PremiumDiscount) -> Optional[Dict[float, float]]:
    """
    Cuando el precio ya está en extensión (fuera del rango 0-100%), da
    objetivos de referencia proyectando el mismo tamaño del último swing
    hacia adelante con ratios de Fibonacci — NO es una entrada, es una
    referencia de "hasta dónde podría llegar" un movimiento fuerte.
    """
    rng = pd_info.range_high - pd_info.range_low
    if rng <= 0:
        return None

    targets: Dict[float, float] = {}
    if pd_info.pct_in_range > 1.0:
        for ratio in EXTENSION_RATIOS:
            targets[ratio] = pd_info.range_high + rng * (ratio - 1.0)
    elif pd_info.pct_in_range < 0.0:
        for ratio in EXTENSION_RATIOS:
            targets[ratio] = pd_info.range_low - rng * (ratio - 1.0)
    else:
        return None
    return targets


# ==============================================================================
# 5. INDICADOR DE CONFLUENCIA: RSI
# ==============================================================================


def calculate_rsi(df: pd.DataFrame, period: int = RSI_PERIOD) -> float:
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not rsi.empty and not pd.isna(rsi.iloc[-1]) else 50.0


def calculate_atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> float:
    """Average True Range: mide la volatilidad real de cada cripto. LTC y
    BTC no se mueven igual — el ATR adapta el colchón de invalidación a
    cada símbolo de SYMBOLS en vez de usar un % fijo del rango para todos."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = true_range.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    if not atr.empty and not pd.isna(atr.iloc[-1]):
        return float(atr.iloc[-1])
    return float((high - low).mean())


# ==============================================================================
# 6. ALERTA DE FLUJO DE CAPITAL (anomalía de volumen)
# ==============================================================================


def detect_capital_flow_alert(df: pd.DataFrame, lookback: int = VOLUME_LOOKBACK,
                               z_threshold: float = VOLUME_ZSCORE_THRESHOLD) -> Optional[str]:
    """
    Aproximación estadística (NO order flow institucional real): compara el
    volumen de las últimas velas contra el promedio reciente. Un volumen muy
    por encima de lo normal, junto con el sentido de la vela, se reporta
    como posible entrada/salida fuerte de capital.
    """
    vol = df["volume"]
    if len(vol) < lookback + 1:
        return None

    recent = vol.iloc[-(lookback + 1):-1]
    mean, std = recent.mean(), recent.std()
    if std == 0 or pd.isna(std):
        return None

    current = df.iloc[-1]
    z = (current["volume"] - mean) / std
    if z >= z_threshold:
        direction = "ENTRADA fuerte de capital (compra)" if current["close"] > current["open"] else "SALIDA fuerte de capital (venta)"
        return f"⚡ {direction} detectada — volumen {z:.1f}σ sobre el promedio de {lookback} velas."
    return None


# ==============================================================================
# 7. PLAN DE TRADING HIPOTÉTICO
# ==============================================================================


@dataclass
class TradePlan:
    entry_low: float
    entry_high: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    take_profit_3: float
    rr1: float
    rr2: float
    rr3: float
    tp1_source: str  # "liquidez" o "límite del rango" — de dónde sale el TP1, para trazabilidad


MAX_TP1_DISTANCE_MULT = 2.0  # TP1 no puede estar a más de N veces el tamaño del rango


def compute_trade_plan(bias: str, price: float, pd_info: Optional[PremiumDiscount],
                        zones: List[Zone], atr: float) -> Optional[TradePlan]:
    if pd_info is None or bias not in ("alcista", "bajista"):
        return None

    # Si el precio ya rompió fuera del último rango confirmado (extensión),
    # los niveles OTE quedan "detrás" del precio y ya no son una entrada
    # válida — mejor no generar un plan engañoso, y esperar retroceso o
    # una nueva estructura confirmada.
    if pd_info.pct_in_range < 0.0 or pd_info.pct_in_range > 1.0:
        return None

    # Verificación de consistencia direccional: el tramo (leg) más reciente
    # usado para Premium/Discount debe apuntar en la MISMA dirección que el
    # sesgo oficial (BOS/CHoCH). Si el sesgo es alcista pero el tramo más
    # reciente en realidad bajó (o viceversa), la zona OTE calculada queda
    # del lado equivocado del precio y el plan sería engañoso — mejor no
    # generarlo, aunque el R:R diera bien por pura coincidencia numérica.
    if bias == "alcista" and not pd_info.impulse_up:
        return None
    if bias == "bajista" and pd_info.impulse_up:
        return None

    level_618 = pd_info.ote_levels[0.618]
    level_79 = pd_info.ote_levels[0.79]
    entry_low, entry_high = sorted([level_618, level_79])
    entry_mid = (entry_low + entry_high) / 2

    rng = pd_info.range_high - pd_info.range_low
    # Colchón de invalidación: el mayor entre el 2% del rango y el ATR
    # ajustado — cada cripto de SYMBOLS recibe un margen acorde a su
    # volatilidad real (LTC no se mueve como BTC).
    buffer = max(rng * 0.02, atr * ATR_BUFFER_MULT)
    max_tp1_distance = rng * MAX_TP1_DISTANCE_MULT

    tp1_source = "límite del rango"

    if bias == "alcista":
        sl = pd_info.range_low - buffer
        targets = sorted(
            [z for z in zones if z.kind == "liquidity_high" and z.top > entry_mid],
            key=lambda z: z.top,
        )
        # Solo usamos la zona de liquidez como TP1 si está a una distancia
        # razonable — si el único nivel conocido está muy lejos (ej. de hace
        # semanas), es poco representativo como primer objetivo y da un
        # R:R engañosamente alto. Preferimos el límite del rango, que sí es
        # visible y verificable en el propio reporte.
        if targets and (targets[0].top - entry_mid) <= max_tp1_distance:
            tp1 = targets[0].top
            tp1_source = f"liquidez en {tp1:.4f}"
        else:
            tp1 = pd_info.range_high
        tp2 = pd_info.range_high
        risk = entry_mid - sl
        tp3 = entry_mid + risk * 3
    else:
        sl = pd_info.range_high + buffer
        targets = sorted(
            [z for z in zones if z.kind == "liquidity_low" and z.bottom < entry_mid],
            key=lambda z: -z.bottom,
        )
        if targets and (entry_mid - targets[0].bottom) <= max_tp1_distance:
            tp1 = targets[0].bottom
            tp1_source = f"liquidez en {tp1:.4f}"
        else:
            tp1 = pd_info.range_low
        tp2 = pd_info.range_low
        risk = sl - entry_mid
        tp3 = entry_mid - risk * 3

    if risk <= 0:
        return None

    # Filtro mínimo de calidad: si el R:R al primer objetivo es demasiado
    # pobre, no vale la pena presentarlo como plan accionable.
    rr1 = abs(tp1 - entry_mid) / risk
    if rr1 < 0.8:
        return None

    rr2 = abs(tp2 - entry_mid) / risk
    rr3 = abs(tp3 - entry_mid) / risk

    return TradePlan(entry_low, entry_high, sl, tp1, tp2, tp3, rr1, rr2, rr3, tp1_source)


# ==============================================================================
# 8. GENERACIÓN DE SEÑAL / SESGO
# ==============================================================================


@dataclass
class SignalReport:
    symbol: str
    price: float
    bias: str
    confidence: str
    last_event: Optional[StructureEvent]
    liquidity_zones: List[Zone]
    ob_zones: List[Zone]
    fvg_zones: List[Zone]
    invalidation: Optional[float]
    invalidation_broken: bool
    rsi: float
    rsi_note: str
    atr: float
    premium_discount: Optional[PremiumDiscount]
    extension_targets: Optional[Dict[float, float]]
    trade_plan: Optional[TradePlan]
    capital_flow_alert: Optional[str]
    generated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def find_structural_invalidation(swings: List[SwingPoint], last_event: Optional[StructureEvent],
                                   bias: str) -> Optional[float]:
    """
    La invalidación correcta de un sesgo SMC NO es el precio del swing que
    acaba de romperse (eso es solo el punto de disparo del BOS/CHoCH) —
    es el swing OPUESTO más reciente que sostiene la estructura:
      - Sesgo alcista: el último "higher low" (swing low) antes/hasta el
        evento. Un retroceso normal por debajo del último high NO invalida
        nada; solo lo invalida romper ese low de soporte.
      - Sesgo bajista: el último "lower high" (swing high) antes/hasta el
        evento — solo se invalida si el precio cierra por encima de él.
    """
    if last_event is None or bias not in ("alcista", "bajista"):
        return None

    if bias == "alcista":
        candidates = [s for s in swings if s.kind == "low" and s.index <= last_event.index]
    else:
        candidates = [s for s in swings if s.kind == "high" and s.index <= last_event.index]

    if not candidates:
        return last_event.price  # fallback si no hay swing opuesto disponible

    return candidates[-1].price


def generate_signal(symbol: str, df: pd.DataFrame, events: List[StructureEvent], zones: List[Zone]) -> SignalReport:
    price = float(df["close"].iloc[-1])
    last_event = events[-1] if events else None

    if last_event is None:
        bias, confidence = "neutral / rango", "baja"
    elif "bullish" in last_event.kind:
        bias, confidence = "alcista", "media-alta" if last_event.kind.startswith("BOS") else "media"
    else:
        bias, confidence = "bajista", "media-alta" if last_event.kind.startswith("BOS") else "media"

    # Degrada un nivel de confianza si el evento de estructura NO vino
    # acompañado de volumen real de Bybit por encima del promedio — un
    # BOS/CHoCH "silencioso" es una huella institucional menos convincente.
    volume_note = ""
    if last_event is not None and not last_event.volume_confirmed:
        confidence = "media" if confidence == "media-alta" else "baja"
        volume_note = " (sin confirmación de volumen — señal más débil de lo habitual)"

    swings_all = find_swing_points(df)
    invalidation = find_structural_invalidation(swings_all, last_event, bias)

    # --- Verificación crítica: ¿el precio ya rompió su propio nivel de
    # invalidación desde que se registró este evento de estructura? Si el
    # sesgo es bajista pero el precio ya cerró por ENCIMA de la
    # invalidación (o viceversa para alcista), la lectura probablemente ya
    # quedó obsoleta y no debe presentarse con confianza normal.
    invalidation_broken = False
    if invalidation is not None:
        if bias == "bajista" and price > invalidation:
            invalidation_broken = True
        elif bias == "alcista" and price < invalidation:
            invalidation_broken = True

    if invalidation_broken:
        confidence = "muy baja — posible lectura obsoleta"

    rsi = calculate_rsi(df)
    atr = calculate_atr(df)
    rsi_note = f"{rsi:.1f} (neutral)"
    if bias == "alcista" and not invalidation_broken:
        if rsi < 35:
            confidence, rsi_note = "alta", f"{rsi:.1f} (sobreventa — refuerza el sesgo alcista)"
        elif rsi > 75:
            confidence, rsi_note = "baja", f"{rsi:.1f} (sobrecompra — precaución, posible agotamiento)"
    elif bias == "bajista" and not invalidation_broken:
        if rsi > 65:
            confidence, rsi_note = "alta", f"{rsi:.1f} (sobrecompra — refuerza el sesgo bajista)"
        elif rsi < 25:
            confidence, rsi_note = "baja", f"{rsi:.1f} (sobreventa — precaución, posible agotamiento)"
    rsi_note += volume_note

    def zone_mid(z: Zone) -> float:
        return (z.top + z.bottom) / 2

    # Priorizamos las zonas más CERCANAS al precio actual (las accionables
    # de verdad), no las más antiguas — antes se mostraban zonas de hace
    # varios días que ya no tienen relación con el precio actual.
    liquidity_zones = sorted(
        [z for z in zones if z.kind.startswith("liquidity_")],
        key=lambda z: abs(zone_mid(z) - price),
    )
    ob_zones = sorted(
        [z for z in zones if "order_block" in z.kind and not z.mitigated],
        key=lambda z: abs(zone_mid(z) - price),
    )
    fvg_zones = sorted(
        [z for z in zones if z.kind.startswith("fvg_")],
        key=lambda z: abs(zone_mid(z) - price),
    )

    pd_info = compute_premium_discount(df, swings_all)
    extension_targets = compute_extension_targets(pd_info) if pd_info else None
    # Si la lectura ya está obsoleta, no tiene sentido ofrecer un plan de
    # trading basado en un sesgo que probablemente ya cambió.
    trade_plan = None if invalidation_broken else compute_trade_plan(bias, price, pd_info, zones, atr)
    capital_flow_alert = detect_capital_flow_alert(df)

    return SignalReport(
        symbol=symbol, price=price, bias=bias, confidence=confidence,
        last_event=last_event, liquidity_zones=liquidity_zones[:4],
        ob_zones=ob_zones[:3],
        fvg_zones=fvg_zones[:3], invalidation=invalidation,
        invalidation_broken=invalidation_broken,
        rsi=rsi, rsi_note=rsi_note, atr=atr, premium_discount=pd_info,
        extension_targets=extension_targets,
        trade_plan=trade_plan, capital_flow_alert=capital_flow_alert,
    )


# ==============================================================================
# 9. NARRATIVA — plantilla determinista (por defecto) o vía API de Anthropic
# ==============================================================================


def render_template_report(report: SignalReport, interval: str) -> str:
    L = []
    label_prefix = f"[{DEPLOY_LABEL}] " if DEPLOY_LABEL else ""
    if report.trade_plan is not None:
        if report.bias == "alcista":
            L.append("🟢 LONG")
            L.append("🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩🟩")
        else:
            L.append("🔴 SHORT")
            L.append("🟥🟥🟥🟥🟥🟥🟥🟥🟥🟥🟥🟥🟥🟥🟥🟥🟥🟥🟥🟥")
    else:
        L.append("⚪ SIN OPERACIÓN")
        L.append("⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜⬜")
    L.append("")
    L.append(f"═══ {label_prefix}RIDGECREST CRYPTO | NATHANIEL RIDGE | {report.symbol} | TF {interval} ═══")
    L.append(formatear_fecha_con_hora_local(report.generated_at))
    L.append("")

    if report.capital_flow_alert:
        L.append(report.capital_flow_alert)
        L.append("")

    if report.invalidation_broken:
        L.append(
            "🚨 ATENCIÓN: el precio ya cerró más allá del nivel de invalidación de "
            "esta lectura. La estructura probablemente ya está cambiando de nuevo — "
            "trata este sesgo como OBSOLETO hasta la próxima confirmación."
        )
        L.append("")

    L.append("<b>1) ESTRUCTURA Y SESGO</b>")
    L.append(f"  Precio: {report.price:.4f} | Sesgo: {report.bias.upper()} | Confianza: {report.confidence}")
    L.append(f"  RSI({RSI_PERIOD}): {report.rsi_note}")
    L.append(f"  ATR({ATR_PERIOD}): {report.atr:.4f} (volatilidad reciente, usada para la invalidación)")
    if report.last_event:
        vol_tag = "✓ volumen" if report.last_event.volume_confirmed else "✗ sin volumen"
        L.append(f"  Último evento: {report.last_event.kind} en {report.last_event.price:.4f} "
                  f"({report.last_event.timestamp:%m-%d %H:%M}) [{vol_tag}]")
        L.append(f"  Invalidación de esta lectura: {report.invalidation:.4f}")
    else:
        L.append("  Sin eventos de estructura claros todavía.")

    if report.premium_discount:
        pd_i = report.premium_discount
        L.append("")
        L.append("<b>2) PREMIUM / DISCOUNT (ICT)</b>")
        L.append(f"  Rango activo (último swing): {pd_i.range_low:.4f} — {pd_i.range_high:.4f}")
        L.append(f"  Precio: {pd_i.zone}")
        levels_txt = " | ".join(f"{fib}: {p:.4f}" for fib, p in pd_i.ote_levels.items())
        L.append(f"  Niveles OTE: {levels_txt}")

    L.append("")
    L.append("<b>3) LIQUIDEZ</b>")
    if report.liquidity_zones:
        for z in report.liquidity_zones:
            L.append(f"  - {z.note}")
    else:
        L.append("  - Sin agrupaciones claras de liquidez cerca del rango analizado.")

    L.append("")
    L.append("<b>4) OFERTA / DEMANDA (Order Blocks & FVG)</b>")
    if report.ob_zones:
        for z in report.ob_zones:
            L.append(f"  - [{z.kind}] {z.bottom:.4f}-{z.top:.4f} | {z.note}")
    else:
        L.append("  - Sin Order Blocks no mitigados relevantes.")
    if report.fvg_zones:
        for z in report.fvg_zones:
            L.append(f"  - [{z.kind}] {z.bottom:.4f}-{z.top:.4f}")

    if report.trade_plan:
        tp = report.trade_plan
        L.append("")
        emoji_operacion = "🟢" if report.bias == "alcista" else "🔴"
        L.append(f"<b>5) PLAN DE TRADING HIPOTÉTICO</b> {emoji_operacion}")
        L.append(f"  <b>Entrada (POI):</b> {tp.entry_low:.4f} — {tp.entry_high:.4f}")
        L.append(f"  <b>Invalidación (SL):</b> {tp.stop_loss:.4f}")
        L.append(f"  <b>TP1:</b> {tp.take_profit_1:.4f}  (<b>R:R</b> {tp.rr1:.2f}) — fuente: {tp.tp1_source}")
        L.append(f"  <b>TP2:</b> {tp.take_profit_2:.4f}  (<b>R:R</b> {tp.rr2:.2f})")
        L.append(f"  <b>TP3:</b> {tp.take_profit_3:.4f}  (<b>R:R</b> {tp.rr3:.2f})")
    elif report.extension_targets:
        L.append("")
        L.append("<b>5) OBJETIVOS DE EXTENSIÓN</b> (movimiento fuerte, sin retroceso aún) ⚪")
        L.append("  No hay entrada recomendada aquí — el precio ya se movió sin retroceso, "
                  "entrar ahora implica peor R:R y mayor riesgo de reversión. Estos son "
                  "niveles de referencia por si el movimiento continúa:")
        for ratio, level in report.extension_targets.items():
            L.append(f"  Extensión {ratio}: {level:.4f}")
        L.append("  Si buscas entrar, lo prudente es esperar un retroceso hacia las zonas "
                  "de la sección 4, no perseguir el precio aquí.")
    else:
        L.append("")
        L.append("<b>5) PLAN DE TRADING HIPOTÉTICO</b> ⚪")
        L.append("  Sin plan accionable en este momento (precio en extensión fuera del "
                  "último rango confirmado, o el Riesgo:Beneficio disponible no es "
                  "favorable). Se recomienda esperar un retroceso o una nueva "
                  "confirmación de estructura.")

    L.append("")
    L.append(
        "⚠ Escenario técnico automatizado (SMC/ICT simplificado). No es asesoría "
        "financiera ni garantía de resultados. Define tu propia gestión de riesgo."
    )
    return "\n".join(L)


def render_ai_report(report: SignalReport, interval: str) -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return render_template_report(report, interval)

    try:
        import anthropic
    except ImportError:
        return render_template_report(report, interval)

    client = anthropic.Anthropic(api_key=api_key)

    data_summary = {
        "symbol": report.symbol,
        "timeframe_minutes": interval,
        "price": report.price,
        "bias": report.bias,
        "confidence": report.confidence,
        "rsi": report.rsi_note,
        "atr": round(report.atr, 6),
        "capital_flow_alert": report.capital_flow_alert,
        "premium_discount": (
            {
                "zone": report.premium_discount.zone,
                "pct_in_range": round(report.premium_discount.pct_in_range, 3),
                "ote_levels": {str(k): round(v, 4) for k, v in report.premium_discount.ote_levels.items()},
            } if report.premium_discount else None
        ),
        "liquidity_zones": [z.note for z in report.liquidity_zones],
        "order_blocks": [{"kind": z.kind, "range": [z.bottom, z.top], "note": z.note} for z in report.ob_zones],
        "fair_value_gaps": [{"kind": z.kind, "range": [z.bottom, z.top]} for z in report.fvg_zones],
        "trade_plan": (
            {
                "entry": [report.trade_plan.entry_low, report.trade_plan.entry_high],
                "stop_loss": report.trade_plan.stop_loss,
                "tp1": report.trade_plan.take_profit_1, "rr1": round(report.trade_plan.rr1, 2),
                "tp2": report.trade_plan.take_profit_2, "rr2": round(report.trade_plan.rr2, 2),
                "tp3": report.trade_plan.take_profit_3, "rr3": round(report.trade_plan.rr3, 2),
            } if report.trade_plan else None
        ),
    }

    msg = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=900,
        system=ANALYST_PERSONA,
        messages=[{
            "role": "user",
            "content": (
                "Aquí están los datos SMC/ICT ya calculados (no inventes otros "
                "precios ni zonas, usa exactamente estos):\n\n"
                f"{data_summary}\n\n"
                "Redacta el reporte en español siguiendo esta estructura con listas "
                "breves: 1) Estructura y Sesgo, 2) Liquidez, 3) Oferta/Demanda "
                "(Order Blocks y FVG), 4) Premium/Discount y niveles OTE, "
                "5) Plan de trading (entrada, SL, TP1-3, R:R), 6) Nota de gestión "
                "de riesgo. Si hay alerta de flujo de capital, menciónala al inicio. "
                "Cierra recordando que es un escenario técnico automatizado, no "
                "asesoría financiera."
            ),
        }],
    )
    return "".join(block.text for block in msg.content if block.type == "text")


# ==============================================================================
# 10. TELEGRAM
# ==============================================================================


def send_telegram_message(text: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("[Aviso] Falta TELEGRAM_BOT_TOKEN o TELEGRAM_CHAT_ID. No se envió mensaje.")
        return
    if len(text) > 4000:
        text = text[:3990] + "\n...(recortado)"
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        # No se usa raise_for_status(): ese error incluye la URL con el token
        # del bot (quedaría expuesto en los Logs) y esconde el motivo real.
        # Telegram explica el motivo en "description".
        resp = requests.post(url, data={"chat_id": chat_id, "text": text, "parse_mode": "HTML"}, timeout=15)
        result = resp.json()
        if not result.get("ok") and "parse entities" in str(result.get("description", "")):
            # Si algún carácter del reporte rompe el formato HTML, Telegram
            # rechaza el mensaje entero: se reenvía como texto simple para
            # que el canal no se quede sin el reporte.
            resp = requests.post(url, data={"chat_id": chat_id, "text": text}, timeout=15)
            result = resp.json()
        if not result.get("ok"):
            print(f"[Error Telegram] {result.get('error_code')} {result.get('description')}")
    except Exception as exc:
        print(f"[Error enviando a Telegram] {type(exc).__name__}: {str(exc).replace(token, '***')}")


# ==============================================================================
# 11. CLI
# ==============================================================================


def analyze_symbol(symbol: str, interval: str, limit: int, use_ai: bool):
    df = fetch_klines(symbol=symbol, interval=interval, limit=limit)
    atr = calculate_atr(df)
    min_body = atr * MIN_OB_BODY_ATR_MULT
    swings = find_swing_points(df)
    events = detect_structure_events(df, swings)

    zones = []
    zones += find_order_blocks(df, events, min_body=min_body)
    tag_breaker_blocks(df, zones)
    zones += find_fair_value_gaps(df)
    zones += find_liquidity_pools(swings)

    report = generate_signal(symbol, df, events, zones)
    text = render_ai_report(report, interval) if use_ai else render_template_report(report, interval)
    return text, report


def publicar_reporte(symbol: str, text: str, report, use_telegram: bool) -> None:
    """Manda el reporte (y su audio) a Telegram y guarda la señal en
    Supabase. Se revisa ANTES si ya hay una señal abierta de este símbolo:
    si la hay, no se guarda otra ni se sube su audio a Supabase Storage
    (antes se guardaba una señal y un audio nuevos cada hora aunque fuera
    la misma operación: duplicaba el historial y llenaba el almacenamiento
    gratuito). A los clientes en Telegram les sigue llegando todo igual."""
    if use_telegram:
        send_telegram_message(text)
    if report.trade_plan is None:
        return
    senal_nueva = not existe_senal_abierta(symbol, report)
    audio_url = None
    print(f"[Audio] {symbol} tiene plan de trading, generando explicación hablada...")
    audio = generar_audio_explicacion(construir_explicacion_hablada(symbol, report))
    if audio:
        if use_telegram:
            enviar_audio_telegram(audio, symbol)
        if senal_nueva:
            audio_url = subir_audio_supabase(audio, symbol)
    if senal_nueva:
        guardar_senal_supabase(symbol, report, audio_url, verificar_abierta=False)
    else:
        print(f"[Aviso] {symbol}: señal abierta o mismo plan ya registrado: no se guarda otra ni se sube su audio.")


def run_once(symbols: List[str], interval: str, limit: int, use_ai: bool, use_telegram: bool) -> None:
    for symbol in symbols:
        try:
            text, report = analyze_symbol(symbol, interval, limit, use_ai)
            print(text)
            publicar_reporte(symbol, text, report, use_telegram)
        except Exception as exc:
            print(f"[Error analizando {symbol}] {exc}")
    enviar_latido()


def seconds_until_next_aligned_run(watch_minutes: int) -> float:
    """
    Calcula cuántos segundos faltan para el próximo horario "redondo" según
    el intervalo configurado, para que los reportes salgan siempre en horas
    exactas (ej. 6:00, 7:00) o en múltiplos limpios (ej. 6:00, 6:15, 6:30)
    en vez de arrastrar la hora en que el proceso arrancó por casualidad.

    - watch=60  -> se alinea a cada hora en punto (:00)
    - watch=30  -> se alinea a :00 y :30
    - watch=15  -> se alinea a :00, :15, :30, :45
    - Cualquier otro valor que no divida 60 exactamente -> se alinea al
      minuto más cercano múltiplo de watch_minutes contando desde la
      medianoche UTC (igual de predecible, aunque no calce con el reloj).
    """
    now = datetime.now(timezone.utc)
    total_minutes_since_midnight = now.hour * 60 + now.minute
    next_slot = ((total_minutes_since_midnight // watch_minutes) + 1) * watch_minutes

    next_run = now.replace(hour=0, minute=0, second=0, microsecond=0)
    next_run += pd.Timedelta(minutes=next_slot)

    return max((next_run - now).total_seconds(), 0)


def main():
    parser = argparse.ArgumentParser(description="Analista SMC/ICT multi-cripto (Bybit)")
    parser.add_argument("--symbols", default=None,
                         help="Lista separada por comas. Si no se especifica, usa la variable SYMBOLS.")
    parser.add_argument("--interval", default="60", help="Timeframe en minutos ('15','60','240','D', etc.)")
    parser.add_argument("--limit", type=int, default=300, help="Número de velas a analizar (máx 1000)")
    parser.add_argument("--ai-narrative", action="store_true", help="Usa tu ANTHROPIC_API_KEY para redactar el reporte")
    parser.add_argument("--telegram", action="store_true", help="Envía el reporte a Telegram")
    parser.add_argument("--watch", type=int, default=0, help="Repite cada N minutos (0 = una sola vez)")
    parser.add_argument("--no-align", action="store_true",
                         help="Desactiva la alineación al reloj (usa el comportamiento anterior: "
                              "esperar N minutos desde que arrancó el proceso).")
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",")] if args.symbols else SYMBOLS

    print(
        "⚠ Herramienta educativa. No ejecuta órdenes ni gestiona fondos. No es asesoría financiera.\n"
        f"Símbolos: {', '.join(symbols)}\n"
    )

    if args.watch <= 0:
        run_once(symbols, args.interval, args.limit, args.ai_narrative, args.telegram)
        return

    while True:
        if not args.no_align:
            wait = seconds_until_next_aligned_run(args.watch)
            if wait > 1:
                mins = int(wait // 60)
                print(f"Esperando {mins} min para alinear el próximo reporte a un horario redondo...\n")
                time.sleep(wait)

        try:
            run_once(symbols, args.interval, args.limit, args.ai_narrative, args.telegram)
        except KeyboardInterrupt:
            print("\nDetenido por el usuario.")
            sys.exit(0)
        except Exception as exc:
            print(f"[Error en el ciclo de análisis] {exc}")

        if args.no_align:
            print(f"\n(Próxima actualización en {args.watch} min)\n")
            time.sleep(args.watch * 60)
        else:
            # Pequeña pausa de seguridad para no volver a calcular el mismo
            # slot dos veces si el análisis fue muy rápido.
            time.sleep(5)


if __name__ == "__main__":
    main()
