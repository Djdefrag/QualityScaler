# commonUI

## Come lavorare
- Rispondi in italiano, in modo conciso. Cerca prima simboli e chiamanti; leggi solo i file e gli intervalli pertinenti.
- Mantieni modifiche piccole, riusa gli helper e preserva la compatibilità delle API usate dalle app. Se cambia un'API, aggiorna i relativi chiamanti e la documentazione.
- Usa verifiche mirate e leggere; non eseguire benchmark o test pesanti senza richiesta. Indica cosa non hai verificato.

## Mappa
- `commonUI/theme.py`: tema, colori, font e `Style`; `animation.py`: easing e colori; `runtime.py`: inizializzazione e zoom.
- `controls.py`, `fluent_option_menu.py`, `settings.py`, `sliding_tabs.py`: controlli e layout.
- `dialogs.py`, `info_dialog.py`, `empty_state.py`, `busy_overlay.py`, `theme_toggle.py`, `file_widget.py`, `image_compare.py`: componenti riutilizzabili.
- `tool_window.py`, `tool_contracts.py`, `tool_icons.py`: finestra a due pannelli condivisa da QualityScaler e FluidFrames; le app la estendono con sottoclassi (pagine impostazioni, card file, stato vuoto) senza testi o dati propri nella libreria.
- `commonUI/__init__.py`: API pubblica; `README.md`: uso e configurazione; `pyproject.toml`: dipendenze e versione Python supportata.

## Vincoli
- La libreria è generica: niente logica, testi o dipendenze specifiche di QualityScaler, FluxScaler o altre app. Stato e callback arrivano dall'app.
- Mantieni configurabili colori, font, spaziature, testi e animazioni tramite tema, opzioni o parametri, seguendo le API esistenti.
- Preserva temi chiaro/scuro, accessibilità del contrasto e comportamento con zoom e ridimensionamento. `Style.create` richiede una finestra Tk già creata.
- Tk/CustomTkinter non è thread-safe: usa i componenti sul thread UI; dai worker pianifica le operazioni con `window.after`. Per pannelli condizionali usa `grid_forget()` e ripristina esplicitamente il layout.
- Rispetta la versione minima Python e le dipendenze in `pyproject.toml`; evita nuove dipendenze non necessarie.

## Stile
- Commenti e docstring brevi, su una sola riga; niente `print` di tracciamento. Non nascondere gli errori.
- `if` semplici con una sola azione su una riga; firme con al massimo quattro parametri espliciti su una riga.
- Import raggruppati con parentesi, un nome per riga e `as` allineati; segui gli alias e le convenzioni presenti nel modulo.
