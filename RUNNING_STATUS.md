# Freezam Project - Running Instructions

## Project Status: ✅ RUNNING

The Freezam audio recognition project is now set up and running successfully!

## What Works:
- ✅ Audio analysis and spectrogram generation
- ✅ Audio fingerprinting (2 different methods)
- ✅ Spectrogram visualization 
- ✅ MP3 to WAV conversion (with ffmpeg)
- ⚠️ Database functions (requires PostgreSQL connection)

## Quick Start Commands:

### 1. Show available commands:
```bash
python interface.py -h
```

### 2. Run audio analysis demo:
```bash
python demo.py
```

### 3. Create spectrogram visualization:
```bash
python visualize.py
```

### 4. Individual command help:
```bash
python interface.py identify -h
python interface.py add -h
python interface.py construct -h
```

## Available Audio Files:
- **WAV files**: 10 songs in `music/wav/` 
- **MP3 files**: 10 songs in `music/mp3/`
- **Test snippets**: 2 files in `music/snippet/`

## Main Features:

### Audio Analysis
The core audio processing works without database:
- Spectrogram generation from WAV files
- Audio fingerprinting (2 algorithms)
- Frequency analysis and visualization

### Database Features (Offline)
These require PostgreSQL connection to sculptor.stat.cmu.edu:
- Song identification from snippets
- Building music database
- Song metadata management

## Dependencies Installed:
- ✅ pydub (audio processing)
- ✅ numpy (numerical operations)  
- ✅ scipy (signal processing)
- ✅ matplotlib (visualization)
- ✅ psycopg2-binary (PostgreSQL adapter)
- ✅ eyed3 (MP3 metadata)
- ✅ ffmpeg (audio conversion)

## Next Steps:
1. For full functionality, you would need access to a PostgreSQL database
2. You can modify `database.py` to use a local database instead
3. The audio analysis and fingerprinting work independently of the database

The project is fully functional for audio analysis and visualization tasks!
