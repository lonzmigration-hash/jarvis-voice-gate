# ============================================================================
# JARVIS EN LA NUBE · FASE 3: SEGURIDAD BIOMÉTRICA — jarvis-voice-gate (v2)
# ============================================================================
# POR QUÉ CAMBIÓ ESTA VERSIÓN:
#   La primera versión de este servicio usaba Picovoice Eagle. Picovoice pasó
#   a ser una empresa exclusivamente B2B: su registro pide una cuenta de
#   "empresa" y en la práctica no deja pasar cuentas personales. Como este
#   proyecto es de un solo usuario (tú), esa pieza quedó inviable.
#
#   Esta versión reemplaza a Eagle por Resemblyzer (resemble-ai), una
#   librería 100% gratuita y de código abierto que calcula un "embedding de
#   hablante" con una red neuronal ya entrenada — no requiere NINGUNA cuenta
#   de terceros ni clave de API, ni entrenar nada. Solo necesitas una cuenta
#   normal (correo personal, sin restricciones) en el sitio donde alojes
#   este servicio.
#
#   NOTA HONESTA sobre una alternativa que se probó y se descartó: antes de
#   llegar a esto se probó calcular la huella "a mano" con estadísticas de
#   MFCC (sin redes neuronales, aún más liviano). Al probarlo con voces
#   sintéticas distintas, la separación entre "misma persona" y "persona
#   distinta" resultó demasiado angosta y poco confiable (casos donde una
#   voz distinta puntuaba más parecido que la propia voz en otra frase). Por
#   eso se cambió a Resemblyzer: en la misma prueba, mismo hablante dio
#   ~0.90–0.92 de similitud y hablantes distintos ~0.48–0.78, una separación
#   mucho más clara y confiable. El costo es que este servicio pesa más
#   (necesita PyTorch) — ver notas de despliegue en el README.
#
# ⚠️ Aun así, calibra el umbral de similitud (más abajo) con tu propia voz
#    real antes de confiar en el valor por defecto — grábate varias veces
#    diciendo cosas distintas y revisa qué puntaje te da. Esto es un filtro
#    razonable para uso personal, no una barrera de nivel bancario.
#
# Flujo (endpoint /chat), igual que en la v1:
#   1. Verifica tu identidad base por JWT de Supabase Auth.
#   2. Revisa que no haya demasiados intentos de voz fallidos recientes.
#   3. Compara tu huella guardada (jarvis.voice_prints) contra la muestra
#      de audio que mandaste.
#   4. Si NO coincide: nunca se llama a Claude — responde 403 y queda
#      registrado en jarvis.voice_verification_log.
#   5. Si SÍ coincide: reenvía tu mensaje a jarvis-chat (Fase 2) con tu
#      mismo JWT, y te devuelve su respuesta tal cual.
# ============================================================================

import base64
import io
import json
import os
from datetime import datetime, timedelta, timezone

import httpx
import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from resemblyzer import VoiceEncoder

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_ANON_KEY = os.environ.get("SUPABASE_ANON_KEY", "")
SUPABASE_SERVICE_ROLE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
JARVIS_CHAT_URL = os.environ.get("JARVIS_CHAT_URL", "")
PORT = int(os.environ.get("PORT", "8787"))

for nombre, valor in {
    "SUPABASE_URL": SUPABASE_URL,
    "SUPABASE_ANON_KEY": SUPABASE_ANON_KEY,
    "SUPABASE_SERVICE_ROLE_KEY": SUPABASE_SERVICE_ROLE_KEY,
    "JARVIS_CHAT_URL": JARVIS_CHAT_URL,
}.items():
    if not valor:
        raise SystemExit(f"Falta la variable de entorno {nombre} (ver .env.example).")

# Calíbralo con tu propia voz antes de confiar en JARVIS con esto activo.
# En pruebas con voces sintéticas distintas: mismo hablante ~0.90-0.92,
# hablantes distintos ~0.48-0.78. 0.82 es un punto de partida razonable,
# no un valor definitivo.
UMBRAL_SIMILITUD_VOZ = 0.82
DURACION_MINIMA_ENROLL_SEG = 5.0
DURACION_MINIMA_CHAT_SEG = 1.5
MAX_INTENTOS_FALLIDOS = 5
VENTANA_BLOQUEO_MINUTOS = 15
DIMENSION_HUELLA = 256  # tamaño del embedding de Resemblyzer — debe coincidir con la columna vector() en SQL

app = FastAPI(title="jarvis-voice-gate")

# El modelo es chico (~17MB) y se carga una sola vez al arrancar el servicio.
_encoder = VoiceEncoder("cpu")


# ----------------------------------------------------------------------------
# LA "HUELLA DE VOZ" — embedding de 256 dimensiones calculado por la red
# neuronal ya entrenada de Resemblyzer. La MISMA función se usa en /enroll y
# en /chat: si algún día cambias el modelo o esta función, hay que volver a
# enrolar la voz (los números dejan de ser comparables).
# ----------------------------------------------------------------------------
def extraer_huella(audio_bytes: bytes) -> tuple[np.ndarray, float]:
    datos, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    if datos.ndim > 1:
        datos = datos.mean(axis=1)  # a mono, por si llega estéreo

    duracion = len(datos) / sr
    if duracion < 0.5:
        raise ValueError("El audio es demasiado corto para analizarlo.")

    if sr != 16000:
        datos = librosa.resample(datos, orig_sr=sr, target_sr=16000)
        sr = 16000

    # Recorta silencio de las puntas para no diluir la huella con silencio.
    datos, _ = librosa.effects.trim(datos, top_db=30)
    if len(datos) / sr < 0.5:
        raise ValueError("El audio parece ser solo silencio o ruido.")

    # Resemblyzer ya entrega el embedding normalizado (norma 1).
    huella = _encoder.embed_utterance(datos).astype(np.float64)
    return huella, duracion


def similitud_coseno(a: np.ndarray, b: np.ndarray) -> float:
    # Ambas ya vienen normalizadas desde extraer_huella(), pero por seguridad:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def base64_a_bytes(audio_base64: str) -> bytes:
    return base64.b64decode(audio_base64)


# ----------------------------------------------------------------------------
# SUPABASE — dos clientes HTTP planos (httpx), sin SDK: uno con tu propio JWT
# (para verificar quién eres) y otro con la service_role key (el único que
# puede leer/escribir jarvis.voice_prints y jarvis.voice_verification_log,
# tal como definen las políticas RLS de la Fase 3).
# ----------------------------------------------------------------------------
async def obtener_usuario(authorization: str | None) -> dict | None:
    if not authorization:
        return None
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(
            f"{SUPABASE_URL}/auth/v1/user",
            headers={"apikey": SUPABASE_ANON_KEY, "Authorization": authorization},
        )
    if resp.status_code != 200:
        return None
    return resp.json()


def _headers_admin(schema: str = "jarvis") -> dict:
    return {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_ROLE_KEY}",
        "Content-Type": "application/json",
        "Accept-Profile": schema,
        "Content-Profile": schema,
    }


async def contar_fallos_recientes(user_id: str) -> int:
    desde = (datetime.now(timezone.utc) - timedelta(minutes=VENTANA_BLOQUEO_MINUTOS)).isoformat()
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/voice_verification_log",
            headers={**_headers_admin(), "Prefer": "count=exact"},
            params={
                "user_id": f"eq.{user_id}",
                "success": "eq.false",
                "created_at": f"gte.{desde}",
                "select": "id",
            },
        )
    if resp.status_code >= 300:
        return 0  # si falla el conteo, no bloqueamos por un error nuestro
    rango = resp.headers.get("content-range", "")
    try:
        return int(rango.split("/")[-1])
    except (ValueError, IndexError):
        return 0


async def obtener_huella_guardada(user_id: str) -> np.ndarray | None:
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(
            f"{SUPABASE_URL}/rest/v1/voice_prints",
            headers=_headers_admin(),
            params={"user_id": f"eq.{user_id}", "select": "profile"},
        )
    if resp.status_code != 200 or not resp.json():
        return None
    perfil = resp.json()[0]["profile"]
    # pgvector devuelve el vector como texto tipo "[0.1,0.2,...]"
    if isinstance(perfil, str):
        perfil = [float(x) for x in perfil.strip("[]").split(",")]
    return np.array(perfil, dtype=np.float64)


async def guardar_huella(user_id: str, huella: np.ndarray):
    cuerpo = {"user_id": user_id, "profile": huella.tolist(), "updated_at": datetime.now(timezone.utc).isoformat()}
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            f"{SUPABASE_URL}/rest/v1/voice_prints",
            headers={**_headers_admin(), "Prefer": "resolution=merge-duplicates"},
            json=cuerpo,
        )
    resp.raise_for_status()


async def registrar_intento(user_id: str, exito: bool, score: float, ip: str | None):
    cuerpo = {"user_id": user_id, "success": exito, "score": score, "ip_address": ip}
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            await client.post(
                f"{SUPABASE_URL}/rest/v1/voice_verification_log",
                headers=_headers_admin(),
                json=cuerpo,
            )
        except httpx.HTTPError:
            pass  # no crítico


# ----------------------------------------------------------------------------
# POST /enroll — registra o reemplaza tu huella de voz.
# Body: { "audio": "<wav en base64>" } — al menos ~8 segundos hablando con
# naturalidad (no hace falta decir una frase fija).
# ----------------------------------------------------------------------------
@app.post("/enroll")
async def enroll(request: Request):
    usuario = await obtener_usuario(request.headers.get("authorization"))
    if not usuario:
        return JSONResponse({"error": "Token inválido o expirado."}, status_code=401)

    cuerpo = await request.json()
    audio_b64 = cuerpo.get("audio")
    if not isinstance(audio_b64, str) or not audio_b64:
        return JSONResponse({"error": "Falta 'audio' (un wav en base64)."}, status_code=400)

    try:
        huella, duracion = extraer_huella(base64_a_bytes(audio_b64))
    except Exception as e:
        return JSONResponse({"error": f"No pude procesar el audio: {e}"}, status_code=422)

    if duracion < DURACION_MINIMA_ENROLL_SEG:
        return JSONResponse(
            {
                "error": f"Audio muy corto ({duracion:.1f}s). Manda al menos {DURACION_MINIMA_ENROLL_SEG:.0f} segundos hablando.",
            },
            status_code=422,
        )

    await guardar_huella(usuario["id"], huella)
    return {"ok": True, "mensaje": "Huella de voz registrada.", "segundos_analizados": round(duracion, 1)}


# ----------------------------------------------------------------------------
# POST /chat — el punto de entrada real de JARVIS con voz de por medio.
# Body: { "message": str, "chat_id": str|null, "audio": "<wav en base64>" }
# ----------------------------------------------------------------------------
@app.post("/chat")
async def chat(request: Request):
    usuario = await obtener_usuario(request.headers.get("authorization"))
    if not usuario:
        return JSONResponse({"error": "Token inválido o expirado."}, status_code=401)

    cuerpo = await request.json()
    audio_b64 = cuerpo.get("audio")
    mensaje = cuerpo.get("message")
    chat_id = cuerpo.get("chat_id")

    if not isinstance(audio_b64, str) or not audio_b64:
        return JSONResponse({"error": "Falta 'audio' (muestra de voz para verificar tu identidad)."}, status_code=400)
    if not isinstance(mensaje, str) or not mensaje.strip():
        return JSONResponse({"error": "Falta 'message'."}, status_code=400)

    # -------- Freno de fuerza bruta --------
    if await contar_fallos_recientes(usuario["id"]) >= MAX_INTENTOS_FALLIDOS:
        return JSONResponse(
            {"error": f"Demasiados intentos de voz fallidos recientes. Espera {VENTANA_BLOQUEO_MINUTOS} minutos."},
            status_code=429,
        )

    # -------- Cargar la huella registrada --------
    huella_guardada = await obtener_huella_guardada(usuario["id"])
    if huella_guardada is None:
        return JSONResponse(
            {"error": "Todavía no registraste tu huella de voz. Usa POST /enroll primero."}, status_code=412
        )

    # -------- Verificar la muestra contra la huella --------
    try:
        huella_muestra, duracion = extraer_huella(base64_a_bytes(audio_b64))
    except Exception as e:
        return JSONResponse({"error": f"No pude procesar el audio: {e}"}, status_code=422)

    if duracion < DURACION_MINIMA_CHAT_SEG:
        return JSONResponse(
            {"error": f"Audio muy corto ({duracion:.1f}s). Habla al menos {DURACION_MINIMA_CHAT_SEG:.1f} segundos."},
            status_code=422,
        )

    score = similitud_coseno(huella_muestra, huella_guardada)
    aprobado = score >= UMBRAL_SIMILITUD_VOZ

    await registrar_intento(usuario["id"], aprobado, score, request.client.host if request.client else None)

    if not aprobado:
        return JSONResponse({"error": "La voz no coincide con la huella registrada.", "score": round(score, 4)}, status_code=403)

    # -------- Voz verificada: recién ahora se contacta a jarvis-chat (Fase 2) --------
    # jarvis-chat ahora responde en modo streaming (SSE) cuando todo va bien —
    # aquí simplemente reenviamos ese mismo stream tal cual al navegador, sin
    # esperar a que termine, para que JARVIS empiece a hablar cuanto antes.
    # Si jarvis-chat responde con un error normal (JSON), se reenvía igual.
    cliente_arriba = httpx.AsyncClient(timeout=60)
    peticion_stream = cliente_arriba.stream(
        "POST",
        JARVIS_CHAT_URL,
        headers={
            "Content-Type": "application/json",
            "Authorization": request.headers.get("authorization"),
        },
        json={
            "message": mensaje,
            "chat_id": chat_id,
            "client_time_iso": cuerpo.get("client_time_iso"),
        },
    )
    try:
        resp_arriba = await peticion_stream.__aenter__()
    except httpx.HTTPError:
        await cliente_arriba.aclose()
        return JSONResponse({"error": "Tu voz se verificó, pero no pude contactar a JARVIS (Fase 2)."}, status_code=502)

    content_type = resp_arriba.headers.get("content-type", "")
    if content_type.startswith("text/event-stream"):

        async def generador_stream():
            try:
                async for trozo in resp_arriba.aiter_bytes():
                    yield trozo
            finally:
                await peticion_stream.__aexit__(None, None, None)
                await cliente_arriba.aclose()

        return StreamingResponse(
            generador_stream(),
            status_code=resp_arriba.status_code,
            media_type="text/event-stream",
            headers={"cache-control": "no-cache"},
        )

    # No es un stream (típicamente un error de jarvis-chat en JSON normal).
    cuerpo_bytes = await resp_arriba.aread()
    status_code = resp_arriba.status_code
    await peticion_stream.__aexit__(None, None, None)
    await cliente_arriba.aclose()
    try:
        datos = json.loads(cuerpo_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError):
        datos = {"error": cuerpo_bytes.decode("utf-8", errors="replace")}
    return JSONResponse(datos, status_code=status_code)


@app.get("/perfil")
async def perfil(request: Request):
    usuario = await obtener_usuario(request.headers.get("authorization"))
    if not usuario:
        return JSONResponse({"error": "Token inválido o expirado."}, status_code=401)
    huella = await obtener_huella_guardada(usuario["id"])
    return {"enrolado": huella is not None}


@app.get("/salud")
async def salud():
    return {"ok": True}


# ----------------------------------------------------------------------------
# Página web servida por este mismo servicio (mismo origen => sin líos de
# CORS con /enroll y /chat, y HTTPS real => el navegador sí deja usar el
# micrófono, a diferencia de un archivo abierto con doble clic).
# ----------------------------------------------------------------------------
_RUTA_INDEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.html")
try:
    with open(_RUTA_INDEX, encoding="utf-8") as f:
        _INDEX_HTML = f.read()
except FileNotFoundError:
    _INDEX_HTML = "<h1>Falta app.html</h1><p>Sube app.html junto a server.py en el repositorio.</p>"


@app.get("/", response_class=HTMLResponse)
async def index():
    return _INDEX_HTML


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)
