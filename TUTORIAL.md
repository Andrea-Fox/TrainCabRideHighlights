# Train Cab Ride Highlights — Command Reference

## Setup

```bash
cd ~/Dropbox/TrainCabRideHighlights
pip install -r requirements.txt   # yt-dlp, clip, torch, ffmpeg-python, huggingface_hub, scikit-learn, pillow, openai
```

Output data is always saved to `~/train_highlights_data/<Origin> - <Destination>/`.

---

## Main pipeline — `main.py`

Runs the full end-to-end pipeline: download → extract → embed → detect → score → select → edit → thumbnail → description.

```bash
# From a YouTube URL
python main.py --url "https://www.youtube.com/watch?v=VIDEO_ID"

# From a local video file
python main.py --input /path/to/video.mp4

# Skip the first N seconds (e.g. channel intro / pre-journey footage)
python main.py --url "..." --skip 45

# Skip the last N seconds (e.g. closing titles / end screen)
python main.py --url "..." --skip-end 15

# Video contains a route map intro that should be included
python main.py --url "..." --map yes

# Use a custom config file instead of config.yaml
python main.py --url "..." --config my_config.yaml

# Typical combined usage
python main.py --url "https://www.youtube.com/watch?v=VIDEO_ID" \
               --map yes --skip 30 --skip-end 10
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--url` | — | YouTube URL to download and process |
| `--input` | — | Path to a local video file |
| `--config` | `config.yaml` | Path to the YAML config file |
| `--skip` | `0` | Seconds to skip from the start of the video |
| `--skip-end` | `0` | Seconds to skip from the end of the video |
| `--map` | `no` | `yes` if the video starts with a route map intro |

---

## Content discovery — `automatic_content_discovery.py`

Searches YouTube for train cab ride videos for a given country and saves results to a CSV/JSON file.

```bash
# Basic search for a country
python automatic_content_discovery.py Switzerland

# Return more results
python automatic_content_discovery.py Norway --n 100

# Add extra keywords to the search query
python automatic_content_discovery.py Japan --keywords "cab ride" "driver view"

# Exclude videos with certain words in the title
python automatic_content_discovery.py Germany --exclude "compilation" "highlights"

# Only include videos uploaded from a certain date onward
python automatic_content_discovery.py France --min-date 2022-01-01

# Sort results by duration instead of view count
python automatic_content_discovery.py Austria --sort-by duration

# Save results to a specific file (CSV or JSON)
python automatic_content_discovery.py Italy --output ~/my_results.csv

# Skip videos already processed (pass a file with one URL/ID per line)
python automatic_content_discovery.py Sweden --seen ~/processed.txt

# Typical combined usage
python automatic_content_discovery.py Switzerland \
    --n 100 --sort-by duration --min-date 2021-01-01 \
    --exclude "compilation" --output possible_videos/switzerland.csv
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `country` | — | Country to search for (positional) |
| `--n` | `50` | Number of search results to scan |
| `--keywords` | — | Extra keywords appended to the query |
| `--exclude` | — | Skip videos whose title contains any of these words |
| `--min-date` | — | Only include videos uploaded on or after `YYYY-MM-DD` |
| `--sort-by` | `views` | Sort results by: `views`, `duration`, `date`, `resolution` |
| `--output` | `possible_videos/<country>_<date>.csv` | Output file path (`.csv` or `.json`) |
| `--seen` | — | File with already-processed video IDs/URLs to skip |

---

## Conversational discovery agent — `content_discovery_agent.py`

Interactive chat agent (GPT-4o) that helps you find and filter videos conversationally.

```bash
# Start the agent (uses GPT-4o by default)
python content_discovery_agent.py

# Use a cheaper/faster model
python content_discovery_agent.py --model gpt-4o-mini
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `gpt-4o` | OpenAI model to use |

---

## Thumbnail generator — `thumbnail.py`

Generates A/B thumbnails for an already-processed project. Useful when you want to regenerate or tweak thumbnails without re-running the full pipeline.

```bash
python thumbnail.py \
    --project ~/train_highlights_data/Paris\ -\ Lyon \
    --title "Paris to Lyon"
```

### Arguments

| Argument | Required | Description |
|----------|----------|-------------|
| `--project` | Yes | Path to the project folder |
| `--title` | Yes | Video title (used for station name extraction) |

---

## Description generator — `description.py`

Generates a YouTube title and description from a video URL. Runs standalone without processing the video.

```bash
python description.py --url "https://www.youtube.com/watch?v=VIDEO_ID"
```

### Arguments

| Argument | Required | Description |
|----------|----------|-------------|
| `--url` | Yes | YouTube video URL |

---

## Intro preview — `intro.py`

Previews which frames would be selected for the highlight reel intro, for an already-processed project.

```bash
# Preview with default 3 frames
python intro.py --project ~/train_highlights_data/Paris\ -\ Lyon

# Preview with a different number of frames
python intro.py --project ~/train_highlights_data/Paris\ -\ Lyon --n 5
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--project` | — (required) | Path to the project folder |
| `--n` | `3` | Number of preview frames to show |

---

## Key config parameters — `config.yaml`

```yaml
frames:
  interval_sec: 3            # extract one frame every N seconds

detection:
  tunnel_brightness: 40      # mean brightness below this → tunnel
  optical_flow_thresh: 0.5   # optical flow below this → stationary train
  bridge_top_n: 10           # how many bridge candidates to flag
  non_scenic_score_threshold: 0.05   # CLIP threshold for non-scenic frames
  overexposed_brightness: 220        # mean brightness above this → blank/overexposed
  frozen_frame_diff_thresh: 2.0      # pixel diff below this → frozen feed

aesthetic:
  enabled: true              # use LAION aesthetic predictor (CLIP ViT-L/14 + MLP)

scoring:
  n_clusters: 10             # k-means clusters for scene diversity
  top_n_global: 15           # top N globally diverse frames to consider
  top_n_local: 15            # top N locally diverse frames to consider

highlights:
  dedup_min_gap_sec: 15      # minimum gap between highlights
  min_clip_duration_sec: 20
  target_clip_duration_sec: 25
  max_clip_duration_sec: 35

arrival:
  duration_sec: 60           # always include the last N seconds of the journey
```

---

## Output folder structure

```
~/train_highlights_data/
└── Paris - Lyon/
    ├── videos/              original downloaded video
    ├── frames/              extracted JPEG frames (1 per N seconds)
    ├── embeddings/
    │   ├── embeddings.npy           CLIP ViT-B/32 embeddings (cached)
    │   └── aesthetic_scores.npy     LAION aesthetic scores (cached)
    ├── clips/               raw extracted clips
    ├── clips_faded/         clips with fade transitions
    ├── thumbnails/
    │   ├── thumbnail_avg.jpg        most representative frame
    │   ├── thumbnail_1.jpg          best scenic frame
    │   ├── thumbnail_2.jpg
    │   ├── thumbnail_3.jpg
    │   └── thumbnail_4.jpg
    ├── Paris - Lyon.mp4     final highlight reel
    ├── title.txt            generated YouTube title
    └── description.txt      generated YouTube description
```
