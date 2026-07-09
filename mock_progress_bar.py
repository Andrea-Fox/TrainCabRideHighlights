#!/usr/bin/env python3
"""
mock_progress_bar.py — quickly preview the route-progress bar design
without generating a full highlight reel.

Given a project folder (with station_timeline.json and the raw source video
in videos/), this generates three short preview clips, each showing the bar
for a different situation:

  1. segment       — between the 1st and 2nd station (origin's neighbourhood)
  2. segment2      — between the 2nd and 3rd station
  3. arrival       — between the 2nd-to-last and last station (arrival)

For each case, a short snippet of REAL footage is extracted from the start
of that segment (so you see actual video, not a blank frame) and the bar is
overlaid with the cursor animated across the FULL station-to-station span —
compressed into the short preview's playback time. This means the cursor
moves faster than it would in the real video; that's expected and fine for
a design/layout preview. A note is printed for each case with the real
segment duration for reference.

Usage
-----
    python mock_progress_bar.py --project ~/train_highlights_data/MY_VIDEO
    python mock_progress_bar.py --project ~/train_highlights_data/MY_VIDEO --preview-sec 12
    python mock_progress_bar.py --project ~/train_highlights_data/MY_VIDEO --video /path/to/video.mp4
"""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Optional

import progress_bar as pb


DEFAULT_PREVIEW_SEC = 8.0   # length of real footage extracted for each mock clip


# ── Helpers ───────────────────────────────────────────────────────────────────

# Filename fragments that indicate a PIPELINE OUTPUT rather than the raw
# source video — e.g. a previous progress-bar-burned reel left in videos/
# from an earlier run. These are excluded from auto-selection since picking
# one by accident silently corrupts every duration/fraction calculation
# downstream (as opposed to the raw source, which is always the longest
# file — a highlight reel or bar-burned output is always shorter).
_OUTPUT_FILENAME_MARKERS = ('_with_bar', '_bar', '_faded', '_reel', '_highlights')


def _find_video(project_dir: Path, override: Optional[str]) -> Path:
    if override:
        p = Path(override).expanduser()
        if not p.exists():
            raise SystemExit(f'--video path not found: {p}')
        return p

    all_candidates = sorted((project_dir / 'videos').glob('*.mp4'))
    if not all_candidates:
        raise SystemExit(f'No .mp4 found in {project_dir / "videos"} — '
                         f'pass --video explicitly.')

    likely_source = [
        p for p in all_candidates
        if not any(marker in p.name.lower() for marker in _OUTPUT_FILENAME_MARKERS)
    ]
    pool = likely_source or all_candidates
    if not likely_source:
        print(f'  Warning: every video in videos/ matches a known output-filename '
              f'pattern ({", ".join(_OUTPUT_FILENAME_MARKERS)}) — none looked like '
              f'a raw source. Falling back to picking the longest of all of them, '
              f'but double check with --video if this looks wrong.')

    if len(pool) == 1:
        return pool[0]

    # Multiple candidates: the raw source is always the LONGEST video (any
    # pipeline output — a highlight reel, a bar-burned copy — is by
    # definition shorter than the original). Probe each and pick the longest.
    print(f'  Multiple video files found in videos/ — probing durations to '
          f'find the raw source (longest = most likely correct):')
    best_path, best_dur = None, -1.0
    for p in pool:
        try:
            dur = _probe_duration(p)
        except Exception as e:
            print(f'    {p.name}: could not probe ({e}) — skipping')
            continue
        print(f'    {p.name}: {_fmt(dur)}')
        if dur > best_dur:
            best_dur, best_path = dur, p

    if best_path is None:
        raise SystemExit('Could not probe the duration of any candidate video.')

    print(f'  Selected: {best_path.name} (longest, {_fmt(best_dur)})')
    return best_path


def _load_timeline(project_dir: Path) -> list[dict]:
    path = project_dir / 'station_timeline.json'
    if not path.exists():
        raise SystemExit(
            f'station_timeline.json not found in {project_dir}.\n'
            f'Run station_detector.py (or the full pipeline through step 2c) first — '
            f'this script needs real timestamp_sec values per station, which only '
            f'that file has (route.json alone is not enough).'
        )
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    timeline = data['timeline']
    if len(timeline) < 2:
        raise SystemExit(f'station_timeline.json only has {len(timeline)} station(s) — '
                         f'need at least 2 to render anything.')
    return timeline


def _probe_duration(path: Path) -> float:
    r = subprocess.run(
        ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
         '-of', 'default=noprint_wrappers=1:nokey=1', str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(r.stdout.strip())


def _extract_snippet(video_path: Path, start_sec: float, dur_sec: float,
                     out_path: Path) -> Path:
    """Extract dur_sec seconds of raw footage starting at start_sec — the
    real content the mock bar gets overlaid onto."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        'ffmpeg', '-y',
        '-ss', f'{start_sec:.3f}',
        '-i', str(video_path),
        '-t', f'{dur_sec:.3f}',
        '-c:v', 'libx264', '-c:a', 'aac',
        '-pix_fmt', 'yuv420p', '-loglevel', 'error',
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return out_path


def _fmt(sec: float) -> str:
    m, s = divmod(int(max(0, sec)), 60)
    h, m = divmod(m, 60)
    return f'{h:02d}:{m:02d}:{s:02d}' if h else f'{m:02d}:{s:02d}'


# ── Core: render one mock case ────────────────────────────────────────────────

def render_mock_case(
    label: str,
    video_path: Path,
    timeline: list[dict],
    seg_start_entry: dict,
    seg_end_entry: dict,
    total_video_duration: float,
    preview_sec: float,
    out_dir: Path,
    crf: int,
    preset: str,
) -> Optional[Path]:
    """
    Render one mock preview clip for the segment between seg_start_entry and
    seg_end_entry (both station_timeline.json entries), using the progress-bar
    design in progress_bar.render_static_overlay.
    """
    seg_start = seg_start_entry['timestamp_sec']
    seg_end   = seg_end_entry['timestamp_sec']
    seg_dur   = seg_end - seg_start

    print(f'\n[{label}] "{seg_start_entry["station"]}" -> "{seg_end_entry["station"]}"')
    print(f'  Real segment span: {_fmt(seg_start)} -> {_fmt(seg_end)}  '
          f'({seg_dur/60:.1f} min of real video)')

    if seg_dur <= 0:
        print(f'  Skipping — segment has zero/negative duration '
              f'(stations may share a timestamp).')
        return None

    actual_preview_sec = min(preview_sec, max(1.0, seg_dur))
    if actual_preview_sec < preview_sec:
        print(f'  Segment shorter than requested preview length — '
              f'using {actual_preview_sec:.1f}s instead of {preview_sec:.1f}s.')

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_snippet = out_dir / f'{label}_raw.mp4'
    final_out   = out_dir / f'{label}_mock.mp4'
    overlay_png = out_dir / f'{label}_static.png'

    print(f'  Extracting {actual_preview_sec:.1f}s of real footage from {_fmt(seg_start)}…')
    _extract_snippet(video_path, seg_start, actual_preview_sec, raw_snippet)

    video_w, video_h = pb._probe_dimensions(raw_snippet)
    clip_dur = _probe_duration(raw_snippet)

    print('  Rendering static bar overlay…')
    pb.render_static_overlay(
        timeline, seg_start, total_video_duration,
        video_w, video_h, overlay_png,
    )

    # NOTE: the cursor animates across the FULL station-to-station span
    # (seg_start -> seg_end) but is squeezed into the short preview clip's
    # actual playback duration (clip_dur) — this is intentionally faster
    # than real-time so you can see the whole sweep quickly. This is a
    # design-preview tool, not a timing-accurate simulation.
    #
    # The bar uses adaptive margins, so the timeline is passed through here
    # too — otherwise the moving fill would be computed with fixed margins
    # and drift off the track.
    animated_filt = pb.build_animated_filter(
        seg_start, seg_end, total_video_duration, video_w, video_h, clip_dur,
        all_stations_timeline=timeline,
    )

    print(f'  Encoding mock clip ({actual_preview_sec:.1f}s playback, '
          f'cursor sweeps the full {seg_dur/60:.1f} min segment)…')
    pb._encode_clip_with_bar(raw_snippet, final_out, overlay_png,
                             animated_filt, crf, preset)
    raw_snippet.unlink(missing_ok=True)

    print(f'  ✓ Saved: {final_out}')
    return final_out


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Preview the route-progress bar on 3 key segments without '
                     'generating a full highlight reel.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--project', '-p', required=True, metavar='DIR',
                        help='Project folder (needs station_timeline.json and videos/)')
    parser.add_argument('--video', metavar='FILE',
                        help='Override: explicit path to the source video '
                             '(default: first .mp4 in <project>/videos/)')
    parser.add_argument('--preview-sec', type=float, default=DEFAULT_PREVIEW_SEC,
                        metavar='SEC',
                        help=f'Length of real footage to extract per mock clip '
                             f'(default: {DEFAULT_PREVIEW_SEC}s)')
    parser.add_argument('--output-dir', metavar='DIR',
                        help='Where to save mock clips (default: '
                             '<project>/mock_progress_bar/)')
    parser.add_argument('--crf', type=int, default=23)
    parser.add_argument('--preset', default='fast')
    args = parser.parse_args()

    project_dir = Path(args.project).expanduser().resolve()
    if not project_dir.exists():
        raise SystemExit(f'Project folder not found: {project_dir}')

    video_path = _find_video(project_dir, args.video)
    timeline   = _load_timeline(project_dir)
    total_video_duration = _probe_duration(video_path)

    # Sanity check: the video's duration should be >= the last station's
    # timestamp (the timeline can't reference a moment past the end of the
    # video it was built from). A significant shortfall means the wrong
    # video file is being used — fail loudly rather than silently produce
    # garbage fraction/position calculations throughout every mock case.
    last_ts = timeline[-1]['timestamp_sec']
    if total_video_duration < last_ts - 5.0:  # small tolerance for rounding
        raise SystemExit(
            f'Video duration ({_fmt(total_video_duration)}) is shorter than the '
            f'last station\'s timestamp in station_timeline.json '
            f'({_fmt(last_ts)}, "{timeline[-1]["station"]}").\n'
            f'This almost certainly means the wrong video file was selected — '
            f'"{video_path.name}" is likely a processed output (highlight reel, '
            f'bar-burned copy, etc.), not the original raw source video that '
            f'station_timeline.json was built from.\n'
            f'Pass the correct file explicitly with --video, or remove/rename '
            f'processed outputs left in the videos/ folder.'
        )

    out_dir = Path(args.output_dir).expanduser() if args.output_dir \
        else project_dir / 'mock_progress_bar'

    print(f'Project: {project_dir}')
    print(f'Video:   {video_path}')
    print(f'Stations in timeline: {len(timeline)}')
    print(f'Video duration: {_fmt(total_video_duration)}')
    print(f'Output dir: {out_dir}')

    n = len(timeline)
    results: list[Optional[Path]] = []

    # ── Case 1: 1st -> 2nd station ─────────────────────────────────────────
    if n >= 2:
        results.append(render_mock_case(
            'case1_first_to_second', video_path, timeline,
            timeline[0], timeline[1], total_video_duration,
            args.preview_sec, out_dir, args.crf, args.preset,
        ))
    else:
        print('\n[case1] Skipped — need at least 2 stations.')

    # ── Case 2: 2nd -> 3rd station ─────────────────────────────────────────
    if n >= 3:
        results.append(render_mock_case(
            'case2_second_to_third', video_path, timeline,
            timeline[1], timeline[2], total_video_duration,
            args.preview_sec, out_dir, args.crf, args.preset,
        ))
    else:
        print('\n[case2] Skipped — need at least 3 stations.')

    # ── Case 3: arrival (2nd-to-last -> last station) ──────────────────────
    if n >= 2:
        results.append(render_mock_case(
            'case3_arrival', video_path, timeline,
            timeline[-2], timeline[-1], total_video_duration,
            args.preview_sec, out_dir, args.crf, args.preset,
        ))
    else:
        print('\n[case3] Skipped — need at least 2 stations.')

    made = [r for r in results if r is not None]
    print(f'\n{"─" * 60}')
    print(f'Done — {len(made)}/{len(results)} mock clip(s) generated in {out_dir}:')
    for p in made:
        print(f'  {p}')


if __name__ == '__main__':
    main()