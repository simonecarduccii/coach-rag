# Prova sul Mac: il coach con le citazioni PubMed

Una domanda al coach, una risposta con il consiglio e gli studi PubMed che lo
sostengono. Tutto gira in locale: Ollama per il modello, Running Coach per il
contesto atleta. Non si paga nulla e nessun dato personale viene salvato.

## Prima volta (una sola volta)

```bash
cd coach-rag
python -m pip install -e ".[dev]"
ollama pull qwen3:8b && ollama pull nomic-embed-text
python -m coach_rag.evidence fetch --quick   # ~11.000 abstract PubMed, pochi minuti
python -m coach_rag.evidence index           # embedding, poi restano in cache
```

Il corpus completo (`fetch` senza `--quick`) richiede circa un'ora per via dei
limiti di velocità di PubMed ed Europe PMC. Finché non c'è, il coach usa da solo
quello rapido e lo segnala.

## Il comando

Con Running Coach acceso sul Mac (porta predefinita 8765):

```bash
python -m coach_rag.evidence coach --question "Con il mio HRV sotto la baseline, faccio il lungo di domenica?"
```

- `--port 8766` se Running Coach ascolta su un'altra porta.
- `--example` usa il contesto finto `examples/athlete_context.json` anche con il server acceso.
- `--json` per l'output strutturato (lo stesso che userà Running Coach).

Il contesto viene letto da `GET http://127.0.0.1:<porta>/api/data`. Sono ammessi
solo indirizzi locali e il contesto resta in memoria: non viene scritto né su
disco né nel repo. Se il server non risponde, il comando usa il contesto di
esempio e lo dice nella riga `Contesto:`.

La prima volta che fai una domanda nuova servono 2-4 minuti su un Mac con qwen3:8b
(30 chiamate di ri-ordinamento, poi messe in cache); ripetendola, o con domande che
cercano gli stessi studi, bastano circa 30 secondi. Di più se Ollama è occupata da
altri lavori.

## Cosa fa, passo per passo

1. **Contesto.** L'adattatore legge dal contesto i segnali che servono (HRV rispetto
   alla baseline di 28 giorni, FC a riposo, sonno, CTL/ATL/TSB, prossimi
   allenamenti, gara obiettivo). I campi mancanti vengono ignorati.
2. **Ricerca.** La domanda viene riscritta come query inglese per PubMed, poi passa
   per la ricerca ibrida (BM25 + vettori), il ri-ordinamento con qwen3 e i filtri
   per anno e tipo di studio.
3. **Estrazione.** Da ogni studio trovato si prendono 1-2 frasi dei risultati o
   delle conclusioni dell'abstract.
4. **Decisione e riformulazione.** Il modello scrive prima la decisione (sì, no,
   sì ma ridotto, con le quantità: km, minuti, intensità), poi riscrive solo le
   frasi estratte, citando lo studio da cui vengono, e chiude con una riga "Per
   questo atleta" che collega l'evidenza ai segnali.
5. **Verifica.** Ogni frase citata viene controllata contro l'abstract dello studio
   citato. Le frasi non supportate vengono scartate e contate. La riga della
   decisione non ha citazioni: è il giudizio del coach, non un dato degli studi.
6. **Traduzione.** Le frasi rimaste vengono tradotte in italiano, citazioni
   comprese. Il testo inglese verificato resta in `answer_en` nel JSON.

## Un caso: HRV sotto baseline e lungo di domenica

Estratto incollato dall'esecuzione con `--example`, cioè con un atleta **inventato**
(HRV 51 contro baseline 62, TSB −23, lungo di 30 km il giorno dopo, maratona fra
tre settimane). Non sono valori reali.

```text
Domanda: Con il mio HRV sotto la baseline, faccio il lungo di domenica?
Contesto: contesto di ESEMPIO athlete_context.json
Ricerca: low HRV below baseline, should I do long run on Sunday?

Decisione: No: Saltare la lunga distanza domenica.

Motivi:
- Segnali dell'atleta: fatica accumulata alta (TSB -23); carico in crescita rapida (ramp rate 7.5); HRV sotto la baseline (51 contro 62); livello di recupero 'leggero': HRV sotto baseline, TSB molto negativo; gara obiettivo fra 22 giorni
- Dagli studi: La fitness cardiorespiratoria può essere migliorata efficacemente utilizzando l'HRV per la prescrizione quotidiana dell'allenamento [PMID:17849143]. Il BRS sembra essere un parametro più sensibile dell'HRV per il monitoraggio precoce delle risposte all'allenamento [PMID:29397314]. Per questo atleta: l'HRV è significativamente al di sotto della baseline e combinato con un alto punteggio di fatica accumulata e un TSB molto negativo, indicando una scarsa recupero, quindi la lunga distanza dovrebbe essere saltata per evitare l'iperallenamento.

Fonti:
 * PMID 17849143 (2007, rct) Endurance training guided individually by daily heart rate variability measurements.
     https://pubmed.ncbi.nlm.nih.gov/17849143/
 * PMID 29397314 (2018, other) Overload blunts baroreflex only in overreached athletes.
     https://pubmed.ncbi.nlm.nih.gov/29397314/
   PMID 23159164 (2013, other) Interest of analyses of heart rate variability in the prevention of fatigue states in seni
     https://pubmed.ncbi.nlm.nih.gov/23159164/
   PMID 28570494 (2019, rct) Endurance Running Training Individually Guided by HRV in Untrained Women.
     https://pubmed.ncbi.nlm.nih.gov/28570494/
   PMID 23715265 (2013, other) Heart rate variability threshold values for early-warning nonfunctional overreaching in el
     https://pubmed.ncbi.nlm.nih.gov/23715265/
   PMID 26488766 (2015, other) The Development of Functional Overreaching Is Associated with a Faster Heart Rate Recovery
     https://pubmed.ncbi.nlm.nih.gov/26488766/
(* = citata nel consiglio)
```

Con il corpus completo (17.456 abstract) e i punteggi già in cache la risposta
arriva in circa 30 secondi. Qui nessuna
frase è stata scartata; quando succede compare la riga `Frasi scartate ...`. La
traduzione la fa lo stesso modello locale da 8 miliardi di parametri: la lingua
non è sempre elegante ("lunga distanza" per "lungo"). Il testo inglese verificato
è in `answer_en` con `--json`.

Come leggerlo:

- **Decisione** (prima riga): la risposta alla domanda. `Sì`, `No` o `Sì, ma ridotto`,
  seguita da cosa fare e quanto.
- **Motivi**: prima i segnali dell'atleta estratti dal contesto, poi le frasi degli
  studi. Ogni frase sugli studi ha un `[PMID:…]` ed è stata verificata contro
  l'abstract citato. L'ultima frase ("Per questo atleta") applica l'evidenza
  all'atleta e non ha citazione, perché è un ragionamento, non un dato.
- **Frasi scartate**: quante frasi generate non erano sostenute dall'abstract
  citato e sono state tolte prima di mostrare la risposta. Se non resta nessuna
  frase citata, il coach lo scrive: la decisione si basa allora solo sui segnali.
- **Fonti**: gli studi trovati; `*` indica quelli citati. Il link porta alla
  pagina PubMed per controllare.

## Limiti

- Gli abstract non sono gli articoli completi: la verifica controlla che la frase
  sia sostenuta dall'abstract, non dallo studio intero.
- La verifica è fatta dallo stesso modello locale (qwen3:8b), quindi può sbagliare.
  Le misure sono in `README.md` (sezione "Evaluation"): sulle domande da coach, in
  forma "decisione + motivi", il 96% delle frasi citate è supportato dall'abstract
  (48% senza estrazione), prima di scartare quelle non supportate.
- La decisione stessa non è misurata: serve il giudizio di un allenatore.
- Non sostituisce un medico: con sintomi o malattia, il consiglio corretto è
  fermarsi.
