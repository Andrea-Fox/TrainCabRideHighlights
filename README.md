# TTrain Cab Ride Highlights
Automated pipeline that turns long train cab ride videos into 10-15 minute highlight reels plus YouTube Shorts.

## What it does

Extracts frames and scores them using CLIP embeddings, an aesthetic predictor, and diversity/novelty metrics
Detects and handles tunnels, bridges, stations, map intros and channel overlays
Assembles a highlight reel with variable-length clips, transitions, a "best moments" preview, and an arrival segment
Generates two vertical Shorts per video (a longer "best moments" cut and a fast-paced multi-clip cut) with branded banners
Auto-generates titles, descriptions, route info (with country flags), and A/B thumbnails

## Pipeline
download → extract frames → embed (CLIP) → detect → score → select highlights → edit → thumbnails/descriptions → shorts
Modular Python scripts, configured via a single YAML file. Caches embeddings and scores so re-runs are fast.


## Requirements

Python 3.11
ffmpeg, yt-dlp
CUDA GPU recommended

## Status
v1 — actively used to produce content for a real YouTube channel. Some features (route-aware progress bars, OSM-based station detection) are planned but not yet implemented.

### Note
Intended for content you own or have permission to use. Generated videos credit original creators and link to source material — users are responsible for copyright/platform compliance.
