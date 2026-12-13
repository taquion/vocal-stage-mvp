#!/usr/bin/env python3
"""
make_karaoke_pack.py — Generador local de packs _karaoke para VOCAL STAGE.

Toma un archivo de audio local (.mp3/.wav/.m4a/.ogg) y opcionalmente un archivo .txt
con la letra, y genera una carpeta `<nombre>_karaoke/` con:
  - no_vocals.wav  (pista instrumental karaoke)
  - vocals.wav     (voz guía aislada)
  - lyrics.lrc     (letras sincronizadas por línea y palabra)
  - words.json     (palabras con timestamps exactos)
  - notes.json     (tubos MIDI limpios para el motor Rock Band)

Uso:
  python3 scripts/make_karaoke_pack.py mi_cancion.mp3 --lyrics mi_letra.txt --lang es
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import av
import librosa
import numpy as np
import soundfile as sf
import stable_whisper


def detect_demucs_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def decode_to_wav(input_path: Path, output_wav: Path, target_sr: int = 44100) -> Path:
    container = av.open(str(input_path))
    stream = container.streams.audio[0]
    resampler = av.audio.resampler.AudioResampler(
        format="fltp", layout="stereo", rate=target_sr
    )
    chunks = []
    for frame in container.decode(stream):
        for resampled in resampler.resample(frame) or []:
            chunks.append(resampled.to_ndarray().T)
    for resampled in resampler.resample(None) or []:
        chunks.append(resampled.to_ndarray().T)
    container.close()
    if not chunks:
        raise RuntimeError("No se pudo decodificar el audio.")
    sf.write(str(output_wav), np.concatenate(chunks, axis=0), target_sr, subtype="PCM_16")
    return output_wav


def separate_with_demucs(input_wav: Path, out_dir: Path, device: str):
    demucs_tmp = out_dir / "_demucs_tmp"
    demucs_tmp.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems=vocals",
        "-n", "htdemucs",
        "-d", device,
        "-o", str(demucs_tmp),
        str(input_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "Error en Demucs").strip()
        raise RuntimeError(f"Demucs falló: {err[-500:]}")

    stem_dir = demucs_tmp / "htdemucs" / input_wav.stem
    vocals_dst = out_dir / "vocals.wav"
    no_vocals_dst = out_dir / "no_vocals.wav"
    shutil.move(str(stem_dir / "vocals.wav"), str(vocals_dst))
    shutil.move(str(stem_dir / "no_vocals.wav"), str(no_vocals_dst))
    shutil.rmtree(demucs_tmp, ignore_errors=True)
    return vocals_dst, no_vocals_dst


def _fmt_lrc_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    return f"{int(seconds // 60):02d}:{seconds % 60:05.2f}"


def align_with_stable_ts(
    vocals_wav: Path,
    out_dir: Path,
    modelo: str = "base",
    custom_lyrics: Optional[str] = None,
    language: Optional[str] = None,
):
    model = stable_whisper.load_faster_whisper(modelo, device="cpu", compute_type="int8")
    lyrics_clean = (custom_lyrics or "").strip()

    if lyrics_clean:
        lang = (language or "es").strip() or "es"
        result = model.align(str(vocals_wav), lyrics_clean, language=lang)
        detected_lang = lang
    else:
        kwargs = {"word_timestamps": True}
        if language:
            kwargs["language"] = language
        result = model.transcribe(str(vocals_wav), **kwargs)
        detected_lang = getattr(result, "language", None) or "es"

    words_out, lrc_lines, plain_lines = [], [], []
    for seg in result.segments:
        seg_words = getattr(seg, "words", None) or []
        if seg_words:
            line_start = seg_words[0].start
            parts, text_parts = [], []
            for w in seg_words:
                token = (w.word or "").strip()
                if not token:
                    continue
                ws, we = round(float(w.start), 3), round(float(w.end), 3)
                words_out.append({"word": token, "start": ws, "end": we})
                parts.append(f"<{_fmt_lrc_time(ws)}> {token}")
                text_parts.append(token)
            if parts:
                lrc_lines.append(f"[{_fmt_lrc_time(line_start)}] " + " ".join(parts))
                plain_lines.append(" ".join(text_parts))
        else:
            txt = (seg.text or "").strip()
            if txt:
                st, en = round(float(seg.start), 3), round(float(seg.end), 3)
                words_out.append({"word": txt, "start": st, "end": en})
                lrc_lines.append(f"[{_fmt_lrc_time(st)}] {txt}")
                plain_lines.append(txt)

    (out_dir / "lyrics.lrc").write_text("\n".join(lrc_lines) + "\n", encoding="utf-8")
    (out_dir / "words.json").write_text(
        json.dumps({"language": detected_lang, "words": words_out}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "lyrics.txt").write_text("\n".join(plain_lines) + "\n", encoding="utf-8")


def extract_clean_pitch_tubes(
    vocals_wav: Path,
    out_dir: Path,
    min_note_dur: float = 0.12,
    max_gap_merge: float = 0.08,
    min_voiced_prob: float = 0.60,
    median_window: int = 5,
) -> Path:
    y, sr = librosa.load(str(vocals_wav), sr=22050, mono=True)
    hop_length = 512
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C6"),
        sr=sr,
        frame_length=2048,
        hop_length=hop_length,
    )
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0]
    rms_thresh = max(0.012, float(np.percentile(rms, 35)) * 1.4)
    times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop_length)
    frame_dur = hop_length / sr

    midi_frames = []
    for i, (freq, voiced, prob) in enumerate(zip(f0, voiced_flag, voiced_probs)):
        energy_ok = i < len(rms) and rms[i] >= rms_thresh
        if voiced and energy_ok and prob >= min_voiced_prob and freq is not None and np.isfinite(freq) and freq > 0:
            midi_frames.append(int(round(float(librosa.hz_to_midi(freq)))))
        else:
            midi_frames.append(None)

    # 5-frame median smoothing to remove vibrato jitter & octave spikes
    half = median_window // 2
    smoothed = list(midi_frames)
    for i in range(len(midi_frames)):
        lo, hi = max(0, i - half), min(len(midi_frames), i + half + 1)
        win = [m for m in midi_frames[lo:hi] if m is not None]
        if len(win) >= max(2, half + 1):
            smoothed[i] = int(round(float(np.median(win))))
        elif midi_frames[i] is not None and len(win) == 1:
            smoothed[i] = None

    raw_notes, cur_midi, cur_start = [], None, 0.0
    for i, m in enumerate(smoothed):
        t = float(times[i])
        if m != cur_midi:
            if cur_midi is not None:
                raw_notes.append({"start": cur_start, "end": t, "midi": cur_midi})
            cur_midi, cur_start = m, t
    if cur_midi is not None and len(times) > 0:
        raw_notes.append({"start": cur_start, "end": float(times[-1]) + frame_dur, "midi": cur_midi})

    merged = []
    for n in raw_notes:
        if merged and merged[-1]["midi"] == n["midi"] and (n["start"] - merged[-1]["end"]) <= max_gap_merge:
            merged[-1]["end"] = n["end"]
        else:
            merged.append(n)

    notes = [
        {
            "start": round(n["start"], 3),
            "end": round(n["end"], 3),
            "midi": int(n["midi"]),
            "note": librosa.midi_to_note(int(n["midi"])),
            "type": "sustain" if (n["end"] - n["start"]) >= 1.0 else "sung",
        }
        for n in merged
        if (n["end"] - n["start"]) >= min_note_dur
    ]

    midi_vals = [n["midi"] for n in notes]
    min_midi = min(midi_vals) if midi_vals else 48
    max_midi = max(midi_vals) if midi_vals else 72
    notes_path = out_dir / "notes.json"
    notes_path.write_text(
        json.dumps(
            {
                "min_midi": min_midi,
                "max_midi": max_midi,
                "count": len(notes),
                "notes": notes,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return notes_path, min_midi, max_midi


def main():
    parser = argparse.ArgumentParser(description="Genera una carpeta _karaoke compatible con VOCAL STAGE.")
    parser.add_argument("audio", type=Path, help="Ruta a tu archivo de audio local (.mp3, .wav, .m4a, etc.)")
    parser.add_argument("--lyrics", type=Path, default=None, help="Archivo .txt opcional con la letra")
    parser.add_argument("--lang", default="es", help="Idioma (es, en, etc.)")
    parser.add_argument("--model", default="base", choices=["tiny", "base", "small"], help="Modelo Whisper")
    parser.add_argument("--out", type=Path, default=None, help="Carpeta destino (por defecto <audio>_karaoke)")
    args = parser.parse_args()

    audio_path = args.audio.expanduser().resolve()
    if not audio_path.is_file():
        sys.exit(f"No se encontró el archivo de audio: {audio_path}")

    out_dir = (args.out or audio_path.parent / f"{audio_path.stem}_karaoke").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    custom_lyrics = args.lyrics.expanduser().read_text(encoding="utf-8") if args.lyrics else None

    device = detect_demucs_device()
    print(f"[1/4] Decodificando {audio_path.name} a WAV estéreo...")
    source_wav = out_dir / "_source.wav"
    decode_to_wav(audio_path, source_wav)

    print(f"[2/4] Demucs ({device}): separando vocals.wav y no_vocals.wav...")
    vocals_wav, _ = separate_with_demucs(source_wav, out_dir, device=device)
    source_wav.unlink(missing_ok=True)

    print(f"[3/4] stable-ts ({args.model}): alineando letras y generando lyrics.lrc + words.json...")
    align_with_stable_ts(vocals_wav, out_dir, modelo=args.model, custom_lyrics=custom_lyrics, language=args.lang)

    print("[4/4] librosa (pyin + filtro RMS/mediana): extrayendo tubos MIDI limpios...")
    _, min_midi, max_midi = extract_clean_pitch_tubes(vocals_wav, out_dir)

    meta = {
        "title": audio_path.stem.replace("_", " ").replace("-", " ").strip(),
        "language": args.lang,
        "vocal_range_midi": [min_midi, max_midi],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nListo: {out_dir}")
    print("Ahora abre https://taquion.github.io/vocal-stage-mvp/ -> pestaña 'Pack _karaoke' y selecciona esa carpeta.")


if __name__ == "__main__":
    main()
