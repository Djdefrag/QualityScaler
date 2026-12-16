# commonCore

## Come lavorare
- Rispondi in italiano, in modo conciso. Cerca prima simboli e chiamanti in QualityScaler e FluidFrames; leggi solo i file e gli intervalli pertinenti.
- Questa libreria è usata da più app: mantieni compatibili le API, aggiorna i chiamanti di entrambe le app e la documentazione quando una firma cambia.
- Usa verifiche mirate e leggere; non eseguire benchmark o test pesanti senza richiesta. Indica cosa non hai verificato.

## Mappa
- `commonCore/status.py`, `system.py`, `gpu.py`, `media.py`, `ffmpeg_tools.py`, `pipeline.py`, `preferences.py`, `process_runner.py`: blocchi condivisi senza UI (`process_runner.py`: processo figlio dell'orchestratore, code, stop e thread di stato, con hook verso l'app). `README.md`: uso e convenzioni; `pyproject.toml`: dipendenze.
- Test e benchmark di questa libreria stanno in `..\commonTest` (`commonTest\tests`); quando aggiungi o cambi un modulo qui, aggiungi o aggiorna il test lì.

## Vincoli
- Niente nomi, percorsi, testi o impostazioni specifici di una app: arrivano come parametri (es. `ffmpeg_path`, `app_name`, `icon_path`).
- I builder FFmpeg sono funzioni pure (le sonde I/O, come `get_subtitle_streams`, sono separate). Il video sorgente è sempre l'input FFmpeg 1.
- DirectML non è thread-safe nello stesso processo: i worker AI multipli sono processi (`WorkerProcess`); mantieni bounded memoria e ordine dei frame in `process_in_order`.
- Non presumere una marca di GPU. Codifica UTF-8 esplicita per file e output dei processi, niente BOM nei sorgenti, percorsi con emoji/accenti/CJK sempre supportati.
- Niente `import` di moduli delle app: la libreria non dipende da QualityScaler o FluidFrames; l'app passa percorsi, nomi e opzioni come parametri.

## Stile
- Commenti e docstring brevi, su una sola riga; niente `print` di tracciamento (restano solo gli avvisi dentro gli `except`). Non nascondere gli errori.
- `if` semplici con una sola azione su una riga; firme con al massimo quattro parametri espliciti su una riga.
- Import raggruppati con parentesi, un nome per riga e `as` allineati; alias con prefisso del modulo, come negli import esistenti.
