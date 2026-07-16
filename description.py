# description.py
from pathlib import Path

VIDEO_DESCRIPTION_TEMPLATE = """{route_header}

{channel_philosophy}

⚙️ This video has been generated automatically using a custom-built tool that identifies the most visually distinct moments of the journey — scenic views, bridges, tunnel entries and route changes — and combines them with representative scenes to preserve the feel of the full trip.

▶ Original video: {video_url}
📺 Original channel: {channel_url}

All credit for the footage goes to the original creator. This channel is and will always be non-monetized. If you are the creator and would like this video removed, please contact us."""


CHANNEL_PHILOSOPHY = """Train cab ride videos offer a unique and relaxing perspective on rail travel that most passengers never get to experience. However, the most scenic and interesting moments are often hidden inside hour-long videos that not everyone has time to watch. Many people are drawn to this content not for the journey itself, but for the views — the landscapes, the bridges, the dramatic tunnel entries — moments that can be scattered across hours of footage.

This channel was born out of a passion for this type of content and the desire to make it more accessible — bringing together the best moments of each journey so that more people can discover and appreciate the world of train cab rides.

#cabride #train #trainvideos #trainvideo #railway"""

def generate_video_title(origin: str, destination: str,
                          channel_name: str) -> str:
    """
    Generate a YouTube video title with station names and flags.
    """
    if origin and destination:
        station_line = format_stations_with_flags(origin, destination)
        return f'{station_line} | Train Cab Ride Highlights'
    else:
        return f'Train Cab Ride Highlights | {channel_name}'
    
def generate_video_title_file(origin: str, destination: str,
                               channel_name: str,
                               project_dir: Path) -> Path:
    title = generate_video_title(origin, destination, channel_name)
    output_path = project_dir / 'title.txt'
    output_path.write_text(title, encoding='utf-8')
    print(f'  Title saved: {output_path}')
    print(f'  Title: {title}')
    return output_path


def fetch_station_countries(origin: str, destination: str) -> tuple:
    """
    Use LLM to detect the country of each station.
    Returns (origin_country_code, destination_country_code) as ISO 3166-1 alpha-2.
    """
    import json
    import urllib.request

    payload = json.dumps({
        'model'     : 'claude-sonnet-4-20250514',
        'max_tokens': 100,
        'messages'  : [{
            'role'   : 'user',
            'content': (
                f'What countries are these train stations in? '
                f'Reply with ONLY a JSON object like '
                f'{{"origin": "CZ", "destination": "CZ"}} '
                f'using ISO 3166-1 alpha-2 country codes. '
                f'If you cannot determine a country, use null.\n\n'
                f'Origin station: {origin}\n'
                f'Destination station: {destination}'
            )
        }]
    }).encode()

    req = urllib.request.Request(
        'https://api.anthropic.com/v1/messages',
        data=payload,
        headers={'Content-Type': 'application/json'},
        method='POST'
    )

    try:
        with urllib.request.urlopen(req) as resp:
            data   = json.loads(resp.read())
            text   = data['content'][0]['text'].strip()
            result = json.loads(text)
            return result.get('origin'), result.get('destination')
    except Exception as e:
        print(f'  Country detection failed: {e}')
        return None, None


# ISO 3166-1 alpha-2 to flag emoji
def country_code_to_flag(code: str) -> str:
    if not code or len(code) != 2:
        return ''
    # Flag emoji = regional indicator letters
    return ''.join(
        chr(0x1F1E6 + ord(c) - ord('A'))
        for c in code.upper()
    )


def format_stations_with_flags(origin: str, destination: str) -> str:
    """
    Format station names with country flags.
    Same country: flag after destination only.
    Different countries: flag after each station.
    """
    if not origin or not destination:
        return f'{origin or "Unknown"} → {destination or "Unknown"}'

    print('  Detecting station countries...')
    origin_cc, dest_cc = fetch_station_countries(origin, destination)

    origin_flag = country_code_to_flag(origin_cc) if origin_cc else ''
    dest_flag   = country_code_to_flag(dest_cc)   if dest_cc   else ''

    if origin_cc and dest_cc and origin_cc == dest_cc:
        # Same country: flag only after destination
        return f'{origin} → {destination} {dest_flag}'.strip()
    else:
        # Different countries: flag after each
        origin_str = f'{origin} {origin_flag}'.strip()
        dest_str   = f'{destination} {dest_flag}'.strip()
        return f'{origin_str} → {dest_str}'

def fetch_video_info(url: str) -> dict:
    """
    Fetch video metadata from YouTube using yt-dlp.
    Returns dict with title, channel_name, channel_url.
    """
    import yt_dlp
    with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
        info = ydl.extract_info(url, download=False)
    return {
        'title'        : info.get('title', 'Unknown Title'),
        'channel_name' : info.get('uploader', 'Unknown Channel'),
        'channel_url'  : info.get('uploader_url', ''),
    }


def generate_video_description(title: str, channel_name: str,
                                video_url: str, channel_url: str,
                                project_dir: Path,
                                origin: str = None,
                                destination: str = None,
                                thumb_a: Path = None,
                                thumb_b: Path = None) -> Path:

    if origin and destination:
        station_line = format_stations_with_flags(origin, destination)
        route_header = f'Highlights of: {station_line} | {channel_name}'
    else:
        route_header = f'Highlights of: {title} by {channel_name}'

    desc = VIDEO_DESCRIPTION_TEMPLATE.format(
        route_header       = route_header,
        channel_philosophy = CHANNEL_PHILOSOPHY,
        video_url          = video_url,
        channel_url        = channel_url,
    )

    output_path = project_dir / 'description.txt'
    output_path.write_text(desc, encoding='utf-8')
    print(f'  Description saved: {output_path}')
    return output_path
# ── Standalone mode ───────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse
    import yt_dlp

    BASE_DIR = Path.home() / 'train_highlights_data'

    parser = argparse.ArgumentParser(
        description='Generate YouTube video description from a video URL'
    )
    parser.add_argument('--url', required=True, help='YouTube video URL')
    args = parser.parse_args()

    print('Fetching video info...')
    info = fetch_video_info(args.url)
    print(f'  Title:   {info["title"]}')
    print(f'  Channel: {info["channel_name"]} ({info["channel_url"]})')

    # Derive project folder from video title
    safe_title = ''.join(
        c for c in info['title'] if c.isalnum() or c in (' ', '-', '_')
    ).strip().replace(' ', '_')

    project_dir = BASE_DIR / safe_title
    project_dir.mkdir(parents=True, exist_ok=True)
    print(f'  Project folder: {project_dir}')

    output_path = generate_video_description(
        title        = info['title'],
        channel_name = info['channel_name'],
        video_url    = args.url,
        channel_url  = info['channel_url'],
        project_dir  = project_dir
    )

    print(f'\nDone! Description saved to: {output_path}')