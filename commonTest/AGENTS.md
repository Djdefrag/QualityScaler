# commonTest

## Come lavorare
- Rispondi in italiano, in modo conciso. Cerca prima simboli e chiamanti in QualityScaler e FluidFrames; leggi solo i file e gli intervalli pertinenti.
- Questa libreria è usata da più app: mantieni compatibili le API, aggiorna i chiamanti di entrambe le app e la documentazione quando una firma cambia.
- Usa verifiche mirate e leggere; non eseguire benchmark o test pesanti (smoke con modello reale, benchmark) senza richiesta. Indica cosa non hai verificato.

## Mappa
- `commonTest/support.py`, `fakes.py`, `clips.py`, `contracts.py`: kit di test (cartella temporanea internazionale, coda di stato finta, `slow_test`, sessione ONNX finta, clip con video+audio+sottotitoli, `describe_video`, `PreferencesContract`).
- `commonTest/runner.py` (`run_to_completion`) e `benchmark.py` (`BenchmarkApp`, `run_pipelines`): esecuzione di un orchestratore in un processo e benchmark condiviso.
- `tests/`: test delle librerie condivise (`commonCore`) e degli strumenti stessi; `python -m unittest discover -s tests -t .`. `README.md`: uso e checklist per una nuova app.

## Vincoli
- Niente `import` di moduli delle app: i test della logica di una app restano nella sua cartella `tests/`; qui entrano solo strumenti, contratti e test delle librerie. L'app passa orchestratore, argomenti e percorsi con adattatori e hook.
- I test con il modello reale sono opt-in (`COMMONTEST_SLOW=1`) e quelli che codificano video partono solo se si trova un `ffmpeg.exe`.
- Il kit dipende solo da `commonCore`, `numpy`, `opencv-python-headless` e `psutil`; non aggiungere dipendenze non necessarie.
- Codifica UTF-8 esplicita, niente BOM nei sorgenti, percorsi con emoji/accenti/CJK sempre supportati; copri sempre il caso di una cartella internazionale.

## Stile
- Commenti e docstring brevi, su una sola riga; niente `print` di tracciamento (restano solo i report dei benchmark). Non nascondere gli errori.
- `if` semplici con una sola azione su una riga; firme con al massimo quattro parametri espliciti su una riga.
- Import raggruppati con parentesi, un nome per riga e `as` allineati; alias con prefisso del modulo, come negli import esistenti.
