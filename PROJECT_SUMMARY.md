# Train Cabride Highlights — Project Summary

## Concept
Automated pipeline to generate 10-15 minute highlight reels from long train cab ride YouTube videos. The channel "Train Cabride Highlights" uploads these reels non-monetized, crediting original creators. Goal: make scenic cab ride content accessible to people who don't have time for full-length videos.

## Pipeline Overview
```
YouTube URL / local file
    ↓ downloader.py      — yt-dlp download with progress bar
    ↓ extractor.py       — ffmpeg frame extraction (1 frame every 3s)
    ↓ embedder.py        — CLIP ViT-B/32 embeddings for all frames
    ↓ detector.py        — tunnel, bridge, map, stationary, graphic, non-scenic detection
    ↓ aesthetic.py       — LAION aesthetic predictor (CLIP ViT-L/14 + MLP) per-frame scores
    ↓ scorer.py          — global/local diversity scoring + k-means clustering
    ↓ highlighter.py     — candidate selection, merging, deduplication
    ↓ editor.py          — clip extraction + transitions + concatenation
    ↓ thumbnail.py       — A/B thumbnails with station names and flags
    ↓ description.py     — YouTube title and description generation
```

## File Structure
```
train_highlights/         # code (currently in Dropbox)
├── main.py
├── config.yaml
├── downloader.py
├── extractor.py
├── embedder.py
├── detector.py
├── scorer.py
├── highlighter.py
├── editor.py
├── thumbnail.py
├── description.py
├── make_reel.py          # standalone: regenerate reel from cached data
├── preview_intro.py      # standalone: preview intro frame selection
└── description.py        # standalone: generate description from URL

~/train_highlights_data/  # data (outside Dropbox)
└── <video_title>/
    ├── videos/
    ├── frames/
    ├── embeddings/       # cached .npy — skipped on re-runs
    ├── clips/
    ├── clips_faded/
    ├── thumbnails/
    │   ├── thumbnail_A.jpg  # most average frame
    │   └── thumbnail_B.jpg  # most diverse frame
    ├── highlight_reel.mp4
    ├── title.txt
    └── description.txt
```

## CLI Usage
```bash
# From YouTube URL
python main.py --url "https://www.youtube.com/watch?v=XXX"

# From local file
python main.py --input /path/to/video.mp4

# With options
python main.py --url "..." --map yes --skip 30 --skip-end 10

# Regenerate reel only (uses cached embeddings)
python make_reel.py --project ~/train_highlights_data/MY_VIDEO

# Generate thumbnails only
python thumbnail.py --project ~/train_highlights_data/MY_VIDEO --title "..."

# Generate description only
python description.py --url "https://www.youtube.com/watch?v=XXX"
```

## Key Parameters (config.yaml)
```yaml
frames:
  interval_sec: 3

detection:
  tunnel_brightness: 40
  tunnel_min_frames: 3
  optical_flow_thresh: 0.5
  bridge_top_n: 10
  map_score_threshold: 0.05
  map_check_frames: 60

scoring:
  n_clusters: 10
  top_n_global: 15
  top_n_local: 15
  segment_duration_sec: 300
  segment_overlap_sec: 60

highlights:
  dedup_min_gap_sec: 15
  merge_gap_sec: 15
  min_clip_duration_sec: 20
  target_clip_duration_sec: 25
  max_clip_duration_sec: 35
  clip_before_ratio: 0.4
  clip_after_ratio: 0.6
  max_tunnel_sec: 10
  tunnel_entry_grace_sec: 3.0

arrival:
  duration_sec: 60
  skip_end_sec: 10

transitions:
  fade_duration_sec: 0.5
  crf: 23
  preset: fast
  intro_transition: xfade   # or fade
  video_transition: fade    # or xfade

intro:
  n_preview_clips: 3
  preview_clip_sec: 5
```

## Final Video Structure
```
[preview intro]     — 3 best clips with xfade, one per cluster
[map intro]         — route map segment (if --map yes)
[highlight clips]   — variable duration, fade transitions
[arrival]           — last 60s of journey
```

## Detectors
- **Tunnel entry** — brightness drop below threshold for N consecutive frames
- **Tunnel interior** — frames beyond the entry (excluded from highlight selection)
- **Bridge** — CLIP zero-shot against bridge/viaduct prompts
- **Map** — CLIP zero-shot against route map prompts (only if --map yes)
- **Stationary** — optical flow magnitude below threshold
- **Graphic** — CLIP zero-shot against channel overlay/logo prompts
- **Non-scenic** — three-pronged exclusion: overexposed/blank frames (mean brightness > 220), frozen video feed (near-zero pixel diff between consecutive frames), and CLIP zero-shot against non-scenery prompts (cab interior, obscured lens, glitches)

## Scoring
- **Global score** — cosine distance from mean embedding of whole journey
- **Local score** — cosine distance from mean embedding of sliding 5-min window
- **Aesthetic score** — LAION improved-aesthetic-predictor MLP on CLIP ViT-L/14 embeddings, normalised to [0, 1] per video
- **Cluster highlight** — frame furthest from centroid in each k-means cluster
- **Cluster representative** — frame closest to centroid (average scene)
- **Combined score** — weighted sum: 0.25 global + 0.25 local + 0.20 aesthetic + 0.15 tunnel/bridge + 0.15 cluster highlight

## Thumbnails
- Two versions generated: A (most average) and B (most diverse)
- Station names extracted via regex then LLM fallback
- Country flags added automatically (same country: flag after destination only)
- Font: Montserrat Bold, resolution: 2560x1440
- User confirms station names before generation

## Known Issues / To Fix
- Tunnel content still occasionally appears in highlight clips (blackdetect trimming not fully reliable)
- Preview intro sometimes selects non-scenic frames despite CLIP scenic scoring filter
- `--skip` correctly sets journey_start but first boundary clip still needs explicit floor

## Next Steps
- Upload 1 video/day for a month to "Train Cabride Highlights" YouTube channel
- Track A/B thumbnail performance (CTR per thumbnail version)
- Awaiting response from Rail Relaxation for potential collaboration
- Open source the code once sufficiently refined
- Fix tunnel trimming robustness

## Hardware
- Development machine: Ubuntu, RTX A2000 12GB
- Pipeline runs fully on GPU for CLIP steps
- Embedding caching means re-runs skip the most expensive step








WHAT SHOULD HAPPEN TO IMPROVE THIS
 
1) have a reliable detector of when we are in a station (still + platform detected, not that hard...) 
2) have a reliable way of detecting the line we are considering (more or less there already)
3) improve matching between detected stations and expected stops
